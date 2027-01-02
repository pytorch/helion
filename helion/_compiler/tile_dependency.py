from __future__ import annotations

import contextlib
import dataclasses
import enum
import functools
import hashlib
import itertools
import logging
import math
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import TypeVar
from typing import cast

import sympy
import torch
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import Max as SymbolicMax
from torch.utils._sympy.functions import Min as SymbolicMin
from torch.utils._sympy.functions import PythonMod
from torch.utils._sympy.numbers import int_oo
from torch.utils._sympy.value_ranges import ValueRanges
from torch.utils._sympy.value_ranges import bound_sympy

from .. import exc
from .compile_environment import CompileEnvironment
from .compile_environment import shape_env_var_hints
from .host_function import HostFunction
from .variable_origin import BlockSizeOrigin
from .variable_origin import GridOrigin
from .variable_origin import TensorSizeOrigin
from .variable_origin import TensorStrideOrigin
from .variable_origin import TileCountOrigin
from .variable_origin import TileEndOrigin
from .variable_origin import TileExtentOrigin
from .variable_origin import TileIdOrigin

if TYPE_CHECKING:
    import ast
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..autotuner.config_spec import TransportEntry
    from ..runtime.config import Config
    from .device_ir import DeviceIR
    from .device_ir import GraphInfo

log = logging.getLogger(__name__)

TILE_DEPENDENCY_SITE_IDS_META = "_tile_dependency_site_ids"
TILE_DEPENDENCY_SITE_ID_ATTR = "_tile_dependency_site_id"
# FX node meta key: the TileAccess ids a memory op contributes.
TILE_ACCESS_META = "tile_access_ids"
_MAX_RELATION_PIECES = 4_096
_MAX_RELATION_PRODUCT_STATES = 65_536
# A memory bound on peer state: the tagged words each rank pushes per buffer, which
# bounds its mailbox (two parities per rank; past it a buffer is no inband
# candidate, R7), and a kernel's tagged mirrors (two parities in every rank's
# state; past it a config with mirrors on tagged words is refused). Sized for the
# Muse TP4 layer's expert exchange at 4 and 8 requests (about 72 and 151 MB of
# mirrors), where tagged beat peer counters by 44-49 us a layer at 4. Inband
# still beat peer counters at 26 MB (16-token TP4 logits). The roadmap is
# legality alone, with peer state that does not fit symmetric memory failing as
# out of resources.
_INBAND_PUSH_BYTES = 1 << 28
DependencyObligation = tuple[int, int | None, int | None]
# Local counters, tagged data pushed to every rank, counters every rank sees, or
# tagged words a producer pushes into every rank's mirror of its tile.
Transport = Literal["cluster", "counter", "inband", "peer_counter", "tagged"]
IntegerExpression = Any
_F = TypeVar("_F", bound="Callable[..., object]")
RelationBounds = tuple[tuple[int, IntegerExpression, IntegerExpression, int], ...]
ConcreteRelationBounds = tuple[tuple[int, int, int, int], ...]
TargetRanges = tuple[tuple[int, sympy.Expr, sympy.Expr, int], ...]
RectangularAxis = tuple[int, int, Literal["block", "quotient"], int]
RectangularFiberSpec = tuple[tuple[RectangularAxis, ...], tuple[int, ...]]


def _relation_product_is_within_budget(*factor_sizes: int) -> bool:
    """Check a prospective Cartesian product without forming it."""
    product_size = 1
    for factor_size in factor_sizes:
        if factor_size < 0:
            raise ValueError("relation product factors must be nonnegative")
        if factor_size == 0:
            return True
        if product_size > _MAX_RELATION_PRODUCT_STATES // factor_size:
            return False
        product_size *= factor_size
    return True


def _positive_integer_shift_is_nonnegative(expression: sympy.Expr) -> bool:
    """Prove a small polynomial nonnegative over positive integer symbols and
    nonnegative others: shifted to nonnegative variables, its coefficients
    are."""
    positive_symbols = tuple(
        sorted(
            (
                symbol
                for symbol in expression.free_symbols
                if isinstance(symbol, sympy.Symbol)
                and symbol.is_integer  # pyrefly: ignore [missing-attribute]
                and symbol.is_positive  # pyrefly: ignore [missing-attribute]
            ),
            key=str,
        )
    )
    if not positive_symbols:
        return False
    positive = frozenset(positive_symbols)
    # Nonnegative coefficients bound it only over nonnegative variables.
    if not all(
        symbol in positive or symbol.is_nonnegative  # pyrefly: ignore [missing-attribute]
        for symbol in expression.free_symbols
    ):
        return False

    def expansion_bound(node: sympy.Basic) -> int | None:
        if not node.free_symbols:
            return 1
        if isinstance(node, sympy.Symbol):
            return 2 if node in positive else 1
        if isinstance(node, sympy.Add):
            bounds = tuple(expansion_bound(child) for child in node.args)
            if any(bound is None for bound in bounds):
                return None
            concrete_bounds = cast("tuple[int, ...]", bounds)
            return (
                None
                if sum(concrete_bounds) > _MAX_RELATION_PRODUCT_STATES
                else sum(concrete_bounds)
            )
        if isinstance(node, sympy.Mul):
            product = 1
            for child in node.args:
                bound = expansion_bound(child)
                if bound is None or not _relation_product_is_within_budget(
                    product, bound
                ):
                    return None
                product *= bound
            return product
        if isinstance(node, sympy.Pow):
            base, exponent = node.args
            bound = expansion_bound(base)
            if not isinstance(exponent, sympy.Integer) or exponent < 0 or bound is None:
                return None
            result = bound ** int(exponent)
            return result if result <= _MAX_RELATION_PRODUCT_STATES else None
        return None

    if expansion_bound(expression) is None:
        return False
    shifted_symbols = tuple(
        sympy.Dummy(f"{s.name}_minus_one", integer=True, nonnegative=True)
        for s in positive_symbols
    )
    shifted = sympy.expand(
        expression.xreplace(
            # pyrefly: ignore [unsupported-operation]
            dict(zip(positive_symbols, (s + 1 for s in shifted_symbols), strict=True))
        )
    )
    try:
        polynomial = sympy.Poly(shifted, *sorted(shifted.free_symbols, key=str))
    except sympy.PolynomialError:
        return False
    return len(polynomial.terms()) <= _MAX_RELATION_PRODUCT_STATES and all(
        coefficient.is_nonnegative is True
        for _powers, coefficient in polynomial.terms()
    )


_MEMOIZED: list[functools._lru_cache_wrapper[object]] = []


def _memoized(function: _F) -> _F:
    """``function`` (pure, of hashable relation terms: expressions, domains,
    pieces) with its answers kept: the scheduler asks each relation the same
    questions many times.  An unhashable argument is answered uncached;
    forget_memoized() drops the answers.  A plan starts afresh, so an earlier
    compile's answers never reach it; the last compile's (and its environment,
    through known_nonnegative) stay until the next plan."""
    cached = functools.lru_cache(maxsize=1 << 16)(function)
    _MEMOIZED.append(cached)

    @functools.wraps(function)
    def call(*args: object, **kwargs: object) -> object:
        try:
            hash((args, tuple(kwargs.items())))
        except TypeError:
            return function(*args, **kwargs)
        return cached(*args, **kwargs)

    return cast("_F", call)


def forget_memoized() -> None:
    for cached in _MEMOIZED:
        cached.cache_clear()


@_memoized
def _is_provably_nonnegative(
    expression: sympy.Expr,
    prove_nonnegative: Callable[[sympy.Expr], bool] | None,
) -> bool:
    """Use intrinsic SymPy facts, then an optional enclosing shape proof."""
    expression = sympy.sympify(expression)
    if expression.is_nonnegative is True:  # pyrefly: ignore[missing-attribute]
        return True
    if expression.func in (sympy.Min, SymbolicMin):
        return all(
            _is_provably_nonnegative(cast("sympy.Expr", argument), prove_nonnegative)
            for argument in expression.args
        )
    if expression.func in (sympy.Max, SymbolicMax):
        return any(
            _is_provably_nonnegative(cast("sympy.Expr", argument), prove_nonnegative)
            for argument in expression.args
        )
    quotient_difference = _static_quotient_difference(expression)
    if quotient_difference is not None:
        return True
    if isinstance(expression, sympy.Add):
        for term in expression.args:
            coefficient, primitive = term.as_coeff_Mul()
            if coefficient.is_negative is not True or primitive.func not in (
                sympy.Min,
                SymbolicMin,
            ):
                continue
            # pyrefly: ignore [unsupported-operation]
            remainder = expression - term
            if any(
                _is_provably_nonnegative(
                    # pyrefly: ignore [unsupported-operation]
                    remainder + coefficient * argument,
                    prove_nonnegative,
                )
                for argument in primitive.args
            ):
                return True
        for term in expression.args:
            coefficient, primitive = term.as_coeff_Mul()
            quotient = _static_integer_quotient(cast("sympy.Expr", primitive))
            # pyrefly: ignore [unsupported-operation]
            remainder = expression - term
            if (
                coefficient == 1
                and quotient is not None
                and isinstance(remainder, sympy.Integer)
                and _is_provably_nonnegative(
                    quotient[0] + remainder * quotient[1],  # pyrefly: ignore [unsupported-operation]
                    prove_nonnegative,
                )
            ):
                # floor(n / d) + c >= 0 exactly when n + c*d >= 0 for
                # integer c and positive integer d.
                return True
    if not any(
        node.func in (sympy.Min, sympy.Max, SymbolicMin, SymbolicMax)
        for node in sympy.preorder_traversal(expression)
    ):
        quotient_simplified = _simplify_integer_quotients(expression)
        if (
            quotient_simplified != expression
            and quotient_simplified.is_nonnegative is True  # pyrefly: ignore [missing-attribute]
        ):
            return True
    if _positive_integer_shift_is_nonnegative(expression):
        return True
    interval = _analyze_integer_expression(expression)[1]
    # pyrefly: ignore [missing-attribute]
    return (interval is not None and interval[0].is_nonnegative is True) or (
        prove_nonnegative is not None and prove_nonnegative(expression)
    )


def _integer_expression(value: IntegerExpression, *, description: str) -> sympy.Expr:
    """Return an integer-valued SymPy expression without specializing it."""
    if isinstance(value, int):
        return sympy.Integer(value)
    if not isinstance(value, sympy.Expr) or value.is_integer is not True:  # pyrefly: ignore[missing-attribute]
        raise ValueError(f"{description} must be an integer expression")
    return value


def _concrete_integer(value: IntegerExpression, *, description: str) -> int:
    """Require an integer expression to have no remaining parameters."""
    expression = _integer_expression(value, description=description)
    if expression.free_symbols:
        raise ValueError(
            f"{description} is symbolic; substitute parameters before enumeration"
        )
    if not isinstance(expression, sympy.Integer):
        raise ValueError(f"{description} did not evaluate to an integer: {expression}")
    return int(expression)


def _projected_source_span(
    bounds: tuple[sympy.Expr, sympy.Expr, int],
    count: sympy.Expr,
) -> tuple[int, int] | None:
    """The first and last value of a source axis's ``(begin, end, step)``
    bounds inside its ``count`` values (a piece's bounds may run past the
    axis), when they are concrete and the run is nonempty."""
    begin, end, step = bounds
    try:
        first = _concrete_integer(begin, description="projected source begin")
        stop = _concrete_integer(end, description="projected source end")
    except ValueError:
        return None
    count = sympy.sympify(count)
    if isinstance(count, sympy.Integer):
        stop = min(stop, int(count))
    elif not _is_provably_nonnegative(count - stop, None):
        return None
    first = first % step if first < 0 else first
    if stop <= first:
        return None
    return first, first + (stop - first - 1) // step * step


def _projected_floor_range(
    begin: sympy.Expr,
    symbol: sympy.Symbol,
    bounds: tuple[sympy.Expr, sympy.Expr, int],
    count: sympy.Expr,
) -> tuple[sympy.Expr, sympy.Expr] | None:
    """The union of ``[f(x), f(x) + 1)``, ``f(x) = r + (s * x + b) // w`` (a
    block mapping, as ``Incidence.from_fibers`` derives; sympy moves the
    multiples of ``w`` out of the floor into ``r``), over ``x`` in ``bounds``
    (of ``count`` values): one range while a step of ``x`` moves ``f`` by at
    most one."""
    floors = [t for t in sympy.Add.make_args(begin) if symbol in t.free_symbols]
    quotient = (
        _static_integer_quotient(cast("sympy.Expr", floors[0]))
        if len(floors) == 1
        else None
    )
    if quotient is None:
        return None
    numerator, divisor = quotient
    numerator = sympy.expand(numerator)
    stride = numerator.coeff(symbol)
    span = _projected_source_span(bounds, count)
    if (
        span is None
        or not isinstance(stride, sympy.Integer)
        or not 0 < stride * bounds[2] <= divisor
        or symbol in (numerator - stride * symbol).free_symbols
    ):
        return None
    first, last = span
    return (
        cast("sympy.Expr", begin.subs(symbol, first)),
        sympy.Add(begin.subs(symbol, last), 1),
    )


@_memoized
def _analyze_integer_expression(
    expression: sympy.Expr,
    domain: CoordinateDomain | None = None,
    source_bounds: RelationBounds = (),
    simplify: bool = False,
) -> tuple[sympy.Expr, tuple[sympy.Expr, sympy.Expr] | None]:
    """Rewrite and bound the integer grammar used by relation expressions."""
    logical = domain is not None
    parameters = domain.parameter_symbols if domain is not None else frozenset()
    coordinates = {
        coordinate_axis_symbol(axis): (begin, end, step)
        for axis, begin, end, step in source_bounds
    }

    def quotient_bounds(value: sympy.Expr) -> tuple[sympy.Expr, sympy.Expr] | None:
        if (parsed := _static_quotient_difference(value)) is None:
            return None
        _base, divisor, offset = parsed
        result = sympy.Integer(0 if offset.is_zero is True else 1)
        # pyrefly: ignore [unsupported-operation]
        exact = offset.is_zero is True or offset - divisor == 0
        return (result, result) if exact else (sympy.Integer(0), sympy.Integer(1))

    def combine(
        values: tuple[sympy.Basic, ...], operation: Callable[..., object]
    ) -> tuple[sympy.Expr, sympy.Expr] | None:
        intervals = tuple(bounds(cast("sympy.Expr", value)) for value in values)
        if None in intervals:
            return None
        concrete = cast("tuple[tuple[sympy.Expr, sympy.Expr], ...]", intervals)
        return (
            cast("sympy.Expr", operation(*(item[0] for item in concrete))),
            cast("sympy.Expr", operation(*(item[1] for item in concrete))),
        )

    def bounds(value: sympy.Expr) -> tuple[sympy.Expr, sympy.Expr] | None:
        value = cast("sympy.Expr", sympy.sympify(value))
        symbols = value.free_symbols
        if value.is_number or (
            logical
            and symbols
            and symbols.isdisjoint(coordinates)
            and symbols <= parameters
        ):
            return value, value
        if not logical and (interval := quotient_bounds(value)) is not None:
            return interval
        if isinstance(value, sympy.Symbol):
            if (coordinate := coordinates.get(value)) is None:
                return None
            begin, end, step = coordinate
            return sympy.sympify(begin), sympy.sympify(
                begin + (end - begin - 1) // step * step
            )
        if isinstance(value, (sympy.Mod, PythonMod)) and len(value.args) == 2:
            dividend, modulus = value.args
            if not isinstance(modulus, sympy.Integer) or modulus <= 0:
                return None
            child = bounds(cast("sympy.Expr", dividend)) if logical else None
            if child is not None:
                # pyrefly: ignore [unsupported-operation]
                quotients = tuple(sympy.floor(item / modulus) for item in child)
                if quotients[0] - quotients[1] == 0:  # pyrefly: ignore [unsupported-operation]
                    return (
                        child[0] - quotients[0] * modulus,  # pyrefly: ignore [unsupported-operation]
                        child[1] - quotients[0] * modulus,  # pyrefly: ignore [unsupported-operation]
                    )
            return sympy.Integer(0), modulus - 1
        if logical and value.func in (sympy.floor, sympy.ceiling):
            child = bounds(cast("sympy.Expr", value.args[0]))
            return (
                None
                if child is None
                else (
                    cast("sympy.Expr", value.func(child[0])),
                    cast("sympy.Expr", value.func(child[1])),
                )
            )
        quotient = _static_integer_quotient(value)
        if quotient is not None:
            if (child := bounds(quotient[0])) is None:
                return None
            return (
                cast(
                    "sympy.Expr",
                    FloorDiv(child[0], quotient[1])
                    if logical
                    else sympy.floor(child[0] / quotient[1]),  # pyrefly: ignore [unsupported-operation]
                ),
                cast(
                    "sympy.Expr",
                    FloorDiv(child[1], quotient[1])
                    if logical
                    else sympy.floor(child[1] / quotient[1]),  # pyrefly: ignore [unsupported-operation]
                ),
            )
        if isinstance(value, sympy.Add):
            if logical:
                return combine(value.args, sympy.Add)
            if (collapsed := _exact_quotient_remainder_replacement(value)) is not None:
                return bounds(collapsed)
            terms, intervals = list(value.args), []
            while terms:
                term = terms.pop(0)
                interval = None
                for index, other in enumerate(terms):
                    # pyrefly: ignore [unsupported-operation]
                    interval = quotient_bounds(term + other)
                    if (
                        interval is None
                        and (reverse := quotient_bounds(-term - other))  # pyrefly: ignore [unsupported-operation]
                        is not None
                    ):
                        interval = -reverse[1], -reverse[0]
                    if interval is not None:
                        terms.pop(index)
                        break
                interval = interval or bounds(cast("sympy.Expr", term))
                if interval is None:
                    return None
                intervals.append(interval)
            return (
                cast("sympy.Expr", sympy.Add(*(item[0] for item in intervals))),
                cast("sympy.Expr", sympy.Add(*(item[1] for item in intervals))),
            )
        if isinstance(value, sympy.Mul):
            if not logical:
                result = (sympy.Integer(1), sympy.Integer(1))
                for item in value.args:
                    interval = bounds(cast("sympy.Expr", item))
                    if interval is None:
                        return None
                    products = tuple(a * b for a in result for b in interval)  # pyrefly: ignore [unsupported-operation]
                    if any(not product.is_number for product in products):
                        return None
                    result = min(products), max(products)
                return result
            varying = tuple(
                item for item in value.args if item.free_symbols & coordinates.keys()
            )
            constant = sympy.prod(
                item
                for item in value.args
                if not item.free_symbols & coordinates.keys()
            )
            child = (
                bounds(cast("sympy.Expr", varying[0])) if len(varying) == 1 else None
            )
            if child is None or not (
                not constant.free_symbols - parameters
                and (constant.is_nonnegative or constant.is_nonpositive)
            ):
                return None
            result = constant * child[0], constant * child[1]
            return result if constant.is_nonnegative else result[::-1]
        if value.func in (sympy.Min, sympy.Max, SymbolicMin, SymbolicMax):
            operation = (
                value.func
                if logical
                else (lambda *items: min(items))
                if value.func in (sympy.Min, SymbolicMin)
                else (lambda *items: max(items))
            )
            return combine(value.args, operation)
        return None

    def rewrite(value: sympy.Expr) -> sympy.Expr:
        value = cast("sympy.Expr", sympy.sympify(value))
        children = tuple(rewrite(cast("sympy.Expr", child)) for child in value.args)
        rebuilt = (
            sympy.Mod(*children, evaluate=False)
            if value.func is sympy.Mod
            else value.func(*children)
            if children
            else value
        )
        rebuilt = cast("sympy.Expr", rebuilt)
        interval = bounds(rebuilt)
        if interval is not None and interval[1] - interval[0] == 0:  # pyrefly: ignore[unsupported-operation]
            return interval[0]
        if rebuilt.func in (sympy.Mod, PythonMod) and len(children) == 2:
            child = bounds(cast("sympy.Expr", children[0]))
            in_range = (
                child is not None
                and children[1].is_integer is True  # pyrefly: ignore [missing-attribute]
                and _is_provably_nonnegative(child[0], None)
                and _is_provably_nonnegative(
                    children[1] - 1 - child[1],  # pyrefly: ignore [unsupported-operation]
                    None,  # pyrefly: ignore [unsupported-operation]
                )
            )
            return cast("sympy.Expr", children[0]) if in_range else rebuilt
        if rebuilt.has(sympy.Mod, PythonMod):
            return rebuilt
        if rebuilt.func not in (sympy.Min, sympy.Max):
            return rebuilt
        intervals = tuple(bounds(cast("sympy.Expr", child)) for child in children)
        if None in intervals:
            return rebuilt
        concrete = cast("tuple[tuple[sympy.Expr, sympy.Expr], ...]", intervals)
        smaller = rebuilt.func == sympy.Min
        for index, child in enumerate(children):
            # A symbolic comparison has no truth value: prove it instead.
            if all(
                _is_provably_nonnegative(
                    # pyrefly: ignore [unsupported-operation]
                    other[0] - concrete[index][1]
                    if smaller
                    # pyrefly: ignore [unsupported-operation]
                    else concrete[index][0] - other[1],
                    None,
                )
                for other_index, other in enumerate(concrete)
                if other_index != index
            ):
                return cast("sympy.Expr", child)
        return rebuilt

    root = cast("sympy.Expr", sympy.sympify(expression))
    return (rewrite(root) if simplify else root), bounds(root)


class TileDependencyKind(enum.Enum):
    """The memory hazard represented by a cross-loop dependency edge."""

    READ_AFTER_WRITE = "read_after_write"
    WRITE_AFTER_READ = "write_after_read"
    WRITE_AFTER_WRITE = "write_after_write"


def tile_dependency_site_id(node: ast.AST) -> int | None:
    """Return the stable DeviceIR execution site attached to a lowered loop."""
    site_id = getattr(node, TILE_DEPENDENCY_SITE_ID_ATTR, None)
    return site_id if isinstance(site_id, int) else None


def owner_roots_by_graph_id(device_ir: DeviceIR) -> tuple[tuple[int, ...], ...]:
    """Resolve every DeviceIR graph to all reachable top-level roots."""
    roots_by_graph: list[set[int]] = [set() for _ in device_ir.graphs]
    for site in build_execution_sites(device_ir):
        roots_by_graph[site.graph_id].add(site.root)
    return tuple(tuple(sorted(roots)) for roots in roots_by_graph)


@dataclasses.dataclass(frozen=True)
class TaskAxis:
    """One source-level axis in a root's logical task space."""

    block_id: int
    extent: sympy.Expr | str | None
    canonical_origin: bool = True


@dataclasses.dataclass(frozen=True)
class TaskFamily:
    """One opaque top-level loop and its authoritative logical task domain."""

    axes: tuple[TaskAxis, ...]

    @property
    def logical_axis_order(self) -> tuple[int, ...]:
        return tuple(axis.block_id for axis in self.axes)

    def axis(self, block_id: int) -> TaskAxis | None:
        return next((axis for axis in self.axes if axis.block_id == block_id), None)


@dataclasses.dataclass(frozen=True)
class CoordinateDomain:
    """A typed Cartesian domain in canonical logical coordinates."""

    axis_order: tuple[int, ...]
    axis_counts_items: tuple[tuple[int, IntegerExpression], ...]
    block_sizes_items: tuple[tuple[int, int], ...] = ()
    kind: Literal["site", "allocation", "event", "task_order", "worker", "value"] = (
        "site"
    )
    identity: int | None = None
    _allow_empty: bool = dataclasses.field(default=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(set(self.axis_order)) != len(self.axis_order):
            raise ValueError("coordinate-domain axes must be unique")
        if tuple(axis for axis, _count in self.axis_counts_items) != self.axis_order:
            raise ValueError("coordinate-domain counts must follow axis order")
        if (
            self.block_sizes_items
            and tuple(axis for axis, _size in self.block_sizes_items) != self.axis_order
        ):
            raise ValueError("coordinate-domain block sizes must follow axis order")
        normalized_counts = tuple(
            (
                axis,
                _integer_expression(count, description="coordinate-domain axis count"),
            )
            for axis, count in self.axis_counts_items
        )
        object.__setattr__(self, "axis_counts_items", normalized_counts)
        for _axis, expression in normalized_counts:
            if not _is_provably_nonnegative(expression, None) or (
                expression.is_zero is True and not self._allow_empty
            ):
                raise ValueError("coordinate-domain axis counts must be positive")
        if any(size <= 0 for _axis, size in self.block_sizes_items):
            raise ValueError("coordinate-domain block sizes must be positive")

    @classmethod
    def scalar(
        cls,
        size: IntegerExpression,
        *,
        axis: int = 0,
        kind: Literal[
            "site", "allocation", "event", "task_order", "worker", "value"
        ] = "value",
        identity: int | None = None,
    ) -> CoordinateDomain:
        """Return the canonical one-dimensional domain ``[0, size)``."""
        expression = _integer_expression(size, description="scalar-domain size")
        return cls(
            (axis,),
            ((axis, expression),),
            kind=kind,
            identity=identity,
            _allow_empty=expression.is_zero is True,
        )

    @property
    def axis_count_expressions(self) -> dict[int, IntegerExpression]:
        """Return axis counts without requiring parameter substitution."""
        return dict(self.axis_counts_items)

    @property
    def block_sizes(self) -> dict[int, int]:
        return dict(self.block_sizes_items)

    @property
    def shape_expr(self) -> tuple[IntegerExpression, ...]:
        """Return the possibly parameterized Cartesian shape."""
        return tuple(count for _axis, count in self.axis_counts_items)

    @property
    def axis_counts(self) -> dict[int, int]:
        """Return concrete axis counts for legacy finite-domain operations."""
        return {
            axis: _concrete_integer(count, description="coordinate-domain axis count")
            for axis, count in self.axis_counts_items
        }

    @property
    def size_expr(self) -> sympy.Expr:
        """Return the possibly parameterized number of domain points."""
        return sympy.Mul(*self.shape_expr)

    @property
    def size(self) -> int:
        return _concrete_integer(self.size_expr, description="coordinate-domain size")

    @property
    def parameter_symbols(self) -> frozenset[sympy.Symbol]:
        """Return parameters used by this domain's axis counts."""
        return frozenset(
            symbol for count in self.shape_expr for symbol in count.free_symbols
        )


def coordinate_axis_symbol(axis: int) -> sympy.Symbol:
    """Return the canonical integer symbol for one coordinate-domain axis."""
    suffix = str(axis) if axis >= 0 else f"m{-axis}"
    return sympy.Symbol(f"coordinate_axis_{suffix}", integer=True, nonnegative=True)


def _full_bounds(
    domain: CoordinateDomain,
) -> RelationBounds:
    return tuple((axis, 0, count, 1) for axis, count in domain.axis_counts_items)


def _domain_contains_axes(
    domain: CoordinateDomain, contained: CoordinateDomain
) -> bool:
    counts = domain.axis_count_expressions
    return all(
        axis in counts and counts[axis] - count == 0
        for axis, count in contained.axis_counts_items
    )


def _positional_axis_renaming(
    current: CoordinateDomain, replacement: CoordinateDomain
) -> dict[int, int] | None:
    if len(current.axis_order) != len(replacement.axis_order) or any(
        left - right != 0
        for left, right in zip(current.shape_expr, replacement.shape_expr, strict=True)
    ):
        return None
    return dict(zip(current.axis_order, replacement.axis_order, strict=True))


def _next_axis(*axis_orders: tuple[int, ...]) -> int:
    return max(itertools.chain.from_iterable(axis_orders), default=-1) + 1


def _full_point_map(
    source: CoordinateDomain,
    target: CoordinateDomain,
    expressions: tuple[sympy.Expr, ...],
) -> CoordinateRelation:
    return CoordinateRelation.point_map(
        source, target, ((_full_bounds(source), expressions),)
    )


def _scalar_point_expression(piece: _CoordinateRelationPiece) -> sympy.Expr | None:
    if len(piece.target_ranges) != 1:
        return None
    _axis, begin, end, step = piece.target_ranges[0]
    # pyrefly: ignore [unsupported-operation]
    return begin if step == 1 and end - begin == 1 else None


def _total_relation(
    source: CoordinateDomain, target: CoordinateDomain
) -> CoordinateRelation:
    return CoordinateRelation(
        source,
        target,
        (_CoordinateRelationPiece(_full_bounds(source), _full_bounds(target)),),
    )


def _constant_value_map(
    domain: CoordinateDomain,
    value: IntegerExpression,
    *,
    other_axes: tuple[int, ...] = (),
) -> CoordinateRelation:
    axis = _next_axis(domain.axis_order, other_axes)
    value = sympy.sympify(value)
    return _full_point_map(
        domain, CoordinateDomain.scalar(value + 1, axis=axis, kind="value"), (value,)
    )


def nested_logical_axes(
    root_domain: CoordinateDomain,
    site_domain: CoordinateDomain,
) -> tuple[int, ...]:
    """Return site axes that are not part of its owning root domain."""
    root_axes = frozenset(root_domain.axis_order)
    return tuple(axis for axis in site_domain.axis_order if axis not in root_axes)


@dataclasses.dataclass(frozen=True)
class _CoordinateRelationPiece:
    """One guarded source box mapped to a Cartesian target range."""

    source_bounds_items: RelationBounds
    target_ranges: TargetRanges

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "source_bounds_items",
            tuple(
                (
                    axis,
                    _integer_expression(begin, description="relation source bound"),
                    _integer_expression(end, description="relation source bound"),
                    _concrete_integer(step, description="relation source stride"),
                )
                for axis, begin, end, step in self.source_bounds_items
            ),
        )
        object.__setattr__(
            self,
            "target_ranges",
            tuple(
                (
                    axis,
                    _integer_expression(begin, description="relation target bound"),
                    _integer_expression(end, description="relation target bound"),
                    _concrete_integer(step, description="relation target stride"),
                )
                for axis, begin, end, step in self.target_ranges
            ),
        )


def _recombined(expression: sympy.Expr) -> sympy.Expr:
    """Euclid at one sum: d * (x // d) + x % d is x."""
    while (collapsed := _exact_quotient_remainder_replacement(expression)) is not None:
        expression = collapsed
    return expression


@_memoized
def _canonical_piece(
    piece: _CoordinateRelationPiece, source_domain: CoordinateDomain
) -> _CoordinateRelationPiece:
    """Equal pieces spelled alike: a strided range of one element has step 1,
    a Min/Max, whole bound or inside one, drops the arguments the source box
    proves never win, and a quotient or remainder whose value the source box
    fixes (or, for a remainder, keeps below its modulus) folds."""

    def one_element(
        ranges: tuple[tuple[int, sympy.Expr, sympy.Expr, int], ...],
    ) -> tuple[tuple[int, sympy.Expr, sympy.Expr, int], ...]:
        return tuple(
            (axis, begin, begin + 1, 1)  # pyrefly: ignore [unsupported-operation]
            if step != 1
            and (width := end - begin).is_Integer  # pyrefly: ignore [unsupported-operation]
            and 0 < width <= step
            else (axis, begin, end, step)
            for axis, begin, end, step in ranges
        )

    clips = (sympy.Min, sympy.Max, SymbolicMin, SymbolicMax)

    def unclipped(expression: sympy.Expr) -> sympy.Expr:
        smaller = expression.func in (sympy.Min, SymbolicMin)
        arguments = cast("tuple[sympy.Expr, ...]", expression.args)
        intervals = [
            _logical_expression_bounds(argument, source_domain, source_bounds)
            for argument in arguments
        ]
        kept = [
            argument
            for index, (argument, interval) in enumerate(
                zip(arguments, intervals, strict=True)
            )
            if interval is None
            or not any(
                other is not None
                and other_index != index
                and _is_provably_nonnegative(
                    # pyrefly: ignore [unsupported-operation]
                    interval[0] - other[1] if smaller else other[0] - interval[1],
                    None,
                )
                and (other_index < index or other != interval)
                for other_index, other in enumerate(intervals)
            )
        ]
        return kept[0] if len(kept) == 1 else cast("sympy.Expr", expression.func(*kept))

    source_bounds = one_element(piece.source_bounds_items)
    if source_bounds != piece.source_bounds_items or any(
        step != 1 for *_bounds, step in piece.target_ranges
    ):
        piece = _CoordinateRelationPiece(
            source_bounds, one_element(piece.target_ranges)
        )
    if not any(
        bound.has(*clips, FloorDiv, sympy.Mod, PythonMod)
        for _axis, begin, end, _step in piece.target_ranges
        for bound in (begin, end)
    ):
        return piece

    def bounded(bound: sympy.Expr) -> sympy.Expr:
        # A quotient or remainder the source box fixes folds (the interval
        # analysis of the scheduler's proofs); a clip inside a sum folds as a
        # whole bound does: else one point's begin and end spell differently
        # (4 and Min(4, 64 - 4 t) + 1).
        if bound.has(FloorDiv, sympy.Mod, PythonMod):
            bound = _simplify_logical_expression(
                bound, source_domain, cast("ConcreteRelationBounds", source_bounds)
            )
        bound = cast("sympy.Expr", bound.replace(lambda e: e.func in clips, unclipped))
        # One spelling for one bound, at every sum in it.
        return cast(
            "sympy.Expr", bound.replace(lambda e: e.func is sympy.Add, _recombined)
        )

    folded = _CoordinateRelationPiece(
        source_bounds,
        tuple(
            (axis, bounded(begin), bounded(end), step)
            for axis, begin, end, step in piece.target_ranges
        ),
    )
    tightened = _without_emptying_clips(folded, source_domain)
    return folded if tightened is None else _canonical_piece(tightened, source_domain)


def _without_emptying_clips(
    piece: _CoordinateRelationPiece, source_domain: CoordinateDomain
) -> _CoordinateRelationPiece | None:
    """A one-element range ``[b, Min(c, b + 1))`` or ``[Max(c, b), b + 1)`` is
    empty exactly where its clip wins: where ``b`` moves monotonically with
    one source coordinate of constant bounds, that coordinate keeps the values
    where it does not (the piece pairs nothing at the others), and the range
    drops its clip (None: no such range)."""
    coordinates = {
        coordinate_axis_symbol(axis): axis for axis in source_domain.axis_order
    }
    for index, (axis, begin, end, step) in enumerate(piece.target_ranges):
        below = end.func is sympy.Min  # (else the clip keeps b at least c)
        clip = end if below else begin
        # A Min begin, [Min(c, b), b + 1), is never empty: no such range.
        if step != 1 or clip.func is not (sympy.Min if below else sympy.Max):
            continue
        if len(clip.args) != 2:
            continue
        for unclipped, edge in (clip.args, tuple(reversed(clip.args))):
            point = begin if below else unclipped
            if (
                not edge.free_symbols
                # pyrefly: ignore [unsupported-operation]
                and (unclipped if below else end) - point - 1 == 0
            ):
                break
        else:
            continue
        point = cast("sympy.Expr", point)
        if len(point.free_symbols) != 1 or not point.free_symbols <= coordinates.keys():
            continue
        symbol = cast("sympy.Symbol", next(iter(point.free_symbols)))
        source_axis = coordinates[symbol]
        ((low, high, source_step),) = (
            tuple(map(sympy.sympify, (b, e, st)))
            for a, b, e, st in piece.source_bounds_items
            if a == source_axis
        )
        direction = _monotonicity(point, symbol)
        if not (low.is_Integer and high.is_Integer and source_step == 1 and direction):
            continue
        # b stays below the edge (at least at it) on a prefix of the
        # coordinate's values or on a suffix: their boundary, by bisection.
        prefix = (direction > 0) == below
        lo, hi = int(low), int(high)
        while lo < hi:
            middle = (lo + hi) // 2
            at = point.xreplace({symbol: middle})
            # pyrefly: ignore [unsupported-operation]
            if bool(at < edge if below else at >= edge) == prefix:
                lo = middle + 1
            else:
                hi = middle
        first, stop = (int(low), lo) if prefix else (lo, int(high))
        if first >= stop:
            continue
        return _CoordinateRelationPiece(
            tuple(
                (a, sympy.Integer(first), sympy.Integer(stop), 1)
                if a == source_axis
                else (a, b, e, st)
                for a, b, e, st in piece.source_bounds_items
            ),
            tuple(
                (axis, point, point + 1, 1) if i == index else target_range  # pyrefly: ignore [unsupported-operation]
                for i, target_range in enumerate(piece.target_ranges)
            ),
        )
    return None


@dataclasses.dataclass(frozen=True)
class CoordinateRelation:
    """A bounded symbolic relation between typed Cartesian domains."""

    source_domain: CoordinateDomain
    target_domain: CoordinateDomain
    pieces: tuple[_CoordinateRelationPiece, ...]

    def __post_init__(self) -> None:
        # A relation denotes a set, so repeated pieces carry no information,
        # and one set has one form (_canonical_piece).  Canonicalize here
        # instead of requiring every producer and every proof to account for
        # duplicate union paths and spellings independently.
        object.__setattr__(
            self,
            "pieces",
            tuple(
                dict.fromkeys(
                    _canonical_piece(piece, self.source_domain) for piece in self.pieces
                )
            ),
        )
        for piece in self.pieces:
            if (
                tuple(axis for axis, _begin, _end, _step in piece.source_bounds_items)
                != self.source_domain.axis_order
            ):
                raise ValueError("relation source bounds must follow domain order")
            if (
                tuple(axis for axis, _begin, _end, _step in piece.target_ranges)
                != self.target_domain.axis_order
            ):
                raise ValueError("relation target ranges must follow domain order")
            if any(
                step <= 0 for _axis, _begin, _end, step in piece.source_bounds_items
            ):
                raise ValueError("relation source strides must be positive")
            if any(step <= 0 for _axis, _begin, _end, step in piece.target_ranges):
                raise ValueError("relation target strides must be positive")

    @classmethod
    def scalar_floor_div(
        cls,
        source_domain: CoordinateDomain,
        divisor: int,
        *,
        offset: int = 0,
        target_domain: CoordinateDomain | None = None,
        target_kind: Literal[
            "site", "allocation", "event", "task_order", "worker", "value"
        ] = "value",
    ) -> CoordinateRelation:
        """Map a concrete scalar domain through ``i -> offset + i // divisor``."""
        if len(source_domain.axis_order) != 1:
            raise ValueError("scalar floor division requires a scalar source")
        if divisor <= 0:
            raise ValueError("scalar floor division divisor must be positive")
        if offset < 0:
            raise ValueError("scalar floor division offset must be nonnegative")
        size = source_domain.size
        # pyrefly: ignore [unsupported-operation]
        value_count = offset + _ceil_div(size, divisor)
        if target_domain is None:
            target_domain = CoordinateDomain.scalar(
                value_count, kind=target_kind, identity=source_domain.identity
            )
        elif len(target_domain.axis_order) != 1 or target_domain.size < value_count:
            raise ValueError("scalar floor-division target domain is too small")
        (source_axis,) = source_domain.axis_order
        source = coordinate_axis_symbol(source_axis)
        return _full_point_map(
            source_domain,
            target_domain,
            (offset + FloorDiv(source, divisor),),  # pyrefly: ignore [bad-argument-type, unsupported-operation]
        )

    @classmethod
    def identity(
        cls,
        source_domain: CoordinateDomain,
        target_domain: CoordinateDomain,
    ) -> CoordinateRelation:
        """Return the pointwise identity between equivalent coordinate spaces."""
        if (
            source_domain.axis_order != target_domain.axis_order
            or source_domain.axis_counts_items != target_domain.axis_counts_items
        ):
            raise ValueError("identity relation requires equal coordinate geometry")
        return _full_point_map(
            source_domain,
            target_domain,
            tuple(coordinate_axis_symbol(axis) for axis in target_domain.axis_order),
        )

    @classmethod
    def point_map(
        cls,
        source_domain: CoordinateDomain,
        target_domain: CoordinateDomain,
        pieces: tuple[
            tuple[RelationBounds, tuple[sympy.Expr, ...]],
            ...,
        ],
    ) -> CoordinateRelation:
        """Build a piecewise single-valued relation in domain axis order."""
        return cls(
            source_domain,
            target_domain,
            tuple(
                _CoordinateRelationPiece(
                    source_bounds,
                    tuple(
                        (axis, expression, expression + 1, 1)  # pyrefly: ignore[unsupported-operation]
                        for axis, expression in zip(
                            target_domain.axis_order, target_expressions, strict=True
                        )
                    ),
                )
                for source_bounds, target_expressions in pieces
            ),
        )

    @classmethod
    def projection(
        cls,
        source_domain: CoordinateDomain,
        target_domain: CoordinateDomain,
    ) -> CoordinateRelation | None:
        """Project a domain onto a coordinate-compatible subdomain."""
        if not _domain_contains_axes(source_domain, target_domain):
            return None
        return _full_point_map(
            source_domain,
            target_domain,
            tuple(coordinate_axis_symbol(axis) for axis in target_domain.axis_order),
        )

    def converse(self) -> CoordinateRelation | None:
        """Return an exact construction-supported relational inverse."""
        source = self.source_domain
        projection = KeyPartition.projection(self.target_domain, source)
        if projection is not None and projection.fine_keys_by_coarse_key == self:
            return projection.coarse_key_by_fine_key
        separable = _separable_converse(self)
        if separable is not None:
            return separable
        parameters = source.parameter_symbols | self.target_domain.parameter_symbols
        pieces = []
        for piece in self.pieces:
            if any(
                # pyrefly: ignore [unsupported-operation]
                step != 1 or end - begin != 1
                for _axis, begin, end, step in (
                    piece.source_bounds_items + piece.target_ranges
                )
            ):
                return None
            source_bounds = tuple(
                # pyrefly: ignore [unsupported-operation]
                (axis, value, value + 1, 1)
                for axis, begin, _end, _step in piece.target_ranges
                if (
                    value := _simplify_logical_expression(
                        begin,
                        domain=source,
                        source_bounds=piece.source_bounds_items,
                    )
                ).free_symbols
                <= parameters
                and value.is_integer is True  # pyrefly: ignore [missing-attribute]
            )
            if len(source_bounds) != len(piece.target_ranges):
                return None
            pieces.append(
                _CoordinateRelationPiece(source_bounds, piece.source_bounds_items)
            )
        return CoordinateRelation(self.target_domain, source, tuple(pieces))

    def rename_target_axes(
        self, target_domain: CoordinateDomain
    ) -> CoordinateRelation | None:
        """Rename target axes positionally without changing coordinates."""
        renamed_axes = _positional_axis_renaming(self.target_domain, target_domain)
        if renamed_axes is None:
            return None
        return CoordinateRelation(
            self.source_domain,
            target_domain,
            tuple(
                dataclasses.replace(
                    piece,
                    target_ranges=tuple(
                        (renamed_axes[axis], begin, end, step)
                        for axis, begin, end, step in piece.target_ranges
                    ),
                )
                for piece in self.pieces
            ),
        )

    def rename_source_axes(
        self, source_domain: CoordinateDomain
    ) -> CoordinateRelation | None:
        """Rename source axes positionally without changing coordinates."""
        renamed_axes = _positional_axis_renaming(self.source_domain, source_domain)
        if renamed_axes is None:
            return None
        substitutions = {
            coordinate_axis_symbol(axis): coordinate_axis_symbol(renamed_axes[axis])
            for axis in self.source_domain.axis_order
        }
        return CoordinateRelation(
            source_domain,
            self.target_domain,
            tuple(
                dataclasses.replace(
                    piece,
                    source_bounds_items=tuple(
                        (renamed_axes[axis], begin, end, step)
                        for axis, begin, end, step in piece.source_bounds_items
                    ),
                    target_ranges=tuple(
                        (
                            axis,
                            begin.xreplace(substitutions),
                            end.xreplace(substitutions),
                            step,
                        )
                        for axis, begin, end, step in piece.target_ranges
                    ),
                )
                for piece in self.pieces
            ),
        )

    def project_target(
        self,
        target_domain: CoordinateDomain,
    ) -> CoordinateRelation | None:
        """Drop target axes only when their clipped fibers stay nonempty."""
        if not _domain_contains_axes(self.target_domain, target_domain):
            return None
        retained_axes = frozenset(target_domain.axis_order)
        if any(
            not _target_ranges_are_valid(
                tuple(
                    target_range
                    for target_range in piece.target_ranges
                    if target_range[0] not in retained_axes
                ),
                source_domain=self.source_domain,
                source_bounds=piece.source_bounds_items,
                target_domain=self.target_domain,
                clipped=True,
            )
            for piece in self.pieces
        ):
            return None
        return CoordinateRelation(
            self.source_domain,
            target_domain,
            tuple(
                _CoordinateRelationPiece(
                    piece.source_bounds_items,
                    tuple(
                        target_range
                        for target_range in piece.target_ranges
                        if target_range[0] in retained_axes
                    ),
                )
                for piece in self.pieces
            ),
        )

    def project_source(
        self,
        source_domain: CoordinateDomain,
    ) -> CoordinateRelation | None:
        """Union dropped source axes when their images remain rectilinear."""
        source = self.source_domain
        current_counts = source.axis_count_expressions
        retained_axes = frozenset(source_domain.axis_order)
        dropped_axes = frozenset(source.axis_order) - retained_axes
        if (
            len(self.pieces) > _MAX_RELATION_PIECES
            or not _domain_contains_axes(source, source_domain)
            or any(
                not _is_provably_nonnegative(current_counts[axis] - 1, None)
                for axis in dropped_axes
            )
        ):
            return None
        symbols = {coordinate_axis_symbol(axis): axis for axis in source.axis_order}
        parameters = source.parameter_symbols | self.target_domain.parameter_symbols
        pieces: list[_CoordinateRelationPiece] = []
        for piece in self.pieces:
            source_bounds = {
                axis: (begin, end, step)
                for axis, begin, end, step in piece.source_bounds_items
            }
            eliminated_uses: set[int] = set()
            target_ranges: list[tuple[int, sympy.Expr, sympy.Expr, int]] = []
            for target_axis, begin, end, target_step in piece.target_ranges:
                begin = _simplify_logical_expression(
                    begin,
                    domain=source,
                    source_bounds=piece.source_bounds_items,
                )
                end = _simplify_logical_expression(
                    end,
                    domain=source,
                    source_bounds=piece.source_bounds_items,
                )
                free_symbols = begin.free_symbols | end.free_symbols
                if not free_symbols <= symbols.keys() | parameters:
                    return None
                eliminated_axes = {
                    symbols[symbol] for symbol in free_symbols if symbol in symbols
                } & dropped_axes
                if not eliminated_axes:
                    target_ranges.append((target_axis, begin, end, target_step))
                    continue
                if len(eliminated_axes) != 1 or not eliminated_axes.isdisjoint(
                    eliminated_uses
                ):
                    return None
                (eliminated_axis,) = eliminated_axes
                eliminated_uses.add(eliminated_axis)
                eliminated_symbol = coordinate_axis_symbol(eliminated_axis)
                if target_step != 1:
                    return None
                width_expression = end - begin  # pyrefly: ignore[unsupported-operation]
                if width_expression == 1 and (
                    floor_range := _projected_floor_range(
                        begin,
                        eliminated_symbol,
                        source_bounds[eliminated_axis],
                        current_counts[eliminated_axis],
                    )
                ):
                    target_ranges.append((target_axis, *floor_range, 1))
                    continue
                expanded_begin = sympy.expand(begin)
                stride_expression = expanded_begin.coeff(eliminated_symbol)
                base_expression = expanded_begin - stride_expression * eliminated_symbol
                if (
                    stride_expression.free_symbols
                    or width_expression.free_symbols
                    or stride_expression.is_integer is not True
                    or width_expression.is_integer is not True
                    or eliminated_symbol in base_expression.free_symbols
                ):
                    return None
                stride = int(stride_expression)
                width = int(width_expression)
                if stride <= 0 or width <= 0:
                    return None
                source_begin, source_end, source_step = source_bounds[eliminated_axis]
                source_count = current_counts[eliminated_axis]
                target_count = self.target_domain.axis_count_expressions[target_axis]
                if (
                    source_step == 1
                    and stride == 1
                    and width == 1
                    and source_begin == 0
                    and source_end - source_count == 0  # pyrefly: ignore[unsupported-operation]
                    and base_expression == 0
                    and target_count - source_count == 0  # pyrefly: ignore[unsupported-operation]
                ):
                    target_ranges.append(
                        (
                            target_axis,
                            sympy.Integer(0),
                            _integer_expression(
                                target_count, description="coordinate-domain axis count"
                            ),
                            1,
                        )
                    )
                    continue
                span = _projected_source_span(
                    source_bounds[eliminated_axis], current_counts[eliminated_axis]
                )
                if span is None:
                    return None
                concrete_begin, final_source = span
                if width not in (1, stride * source_step):
                    return None
                target_ranges.append(
                    (
                        target_axis,
                        base_expression + concrete_begin * stride,
                        base_expression + final_source * stride + width,
                        1 if width == stride * source_step else stride * source_step,
                    )
                )
            pieces.append(
                _CoordinateRelationPiece(
                    tuple(
                        (axis, *source_bounds[axis])
                        for axis in source_domain.axis_order
                    ),
                    tuple(target_ranges),
                )
            )
        return CoordinateRelation(source_domain, self.target_domain, tuple(pieces))

    def lift_source(self, source_domain: CoordinateDomain) -> CoordinateRelation | None:
        """Add unused source axes without changing any related target set."""
        source_counts = source_domain.axis_count_expressions
        if not _domain_contains_axes(source_domain, self.source_domain):
            return None
        current_axes = frozenset(self.source_domain.axis_order)
        pieces = []
        for piece in self.pieces:
            bounds = {
                axis: (begin, end, step)
                for axis, begin, end, step in piece.source_bounds_items
            }
            pieces.append(
                _CoordinateRelationPiece(
                    tuple(
                        (axis, *bounds[axis])
                        if axis in current_axes
                        else (axis, 0, source_counts[axis], 1)
                        for axis in source_domain.axis_order
                    ),
                    piece.target_ranges,
                )
            )
        return CoordinateRelation(source_domain, self.target_domain, tuple(pieces))

    def then(self, following: CoordinateRelation) -> CoordinateRelation | None:
        """Compose supported point/projection relations without enumeration."""
        if self.target_domain != following.source_domain:
            return None
        if following.is_positional_bijection():
            return self.rename_target_axes(following.target_domain)
        point_composition = _compose_point_relations(self, following)
        if point_composition is not None:
            return point_composition
        if len(following.pieces) == 1:
            (constant_piece,) = following.pieces
            intermediate_symbols = {
                coordinate_axis_symbol(axis)
                for axis in following.source_domain.axis_order
            }
            if (
                constant_piece.source_bounds_items
                == _full_bounds(following.source_domain)
                and not any(
                    (begin.free_symbols | end.free_symbols) & intermediate_symbols
                    for _axis, begin, end, _step in constant_piece.target_ranges
                )
                and self.has_total_source()
            ):
                return CoordinateRelation(
                    self.source_domain,
                    following.target_domain,
                    (
                        _CoordinateRelationPiece(
                            _full_bounds(self.source_domain),
                            constant_piece.target_ranges,
                        ),
                    ),
                )
        if len(self.pieces) != 1:
            return None
        piece = self.pieces[0]
        if piece.source_bounds_items != _full_bounds(self.source_domain):
            return None

        retained_axes: list[tuple[int, int]] = []
        source_counts = self.source_domain.axis_count_expressions
        source_symbols = {coordinate_axis_symbol(axis) for axis in source_counts}
        for axis, begin, end, step in piece.target_ranges:
            if step != 1:
                return None
            count = self.target_domain.axis_count_expressions[axis]
            source_axis = next(
                (
                    source_axis
                    for source_axis, source_count in source_counts.items()
                    if source_count == count
                    and source_axis not in (source for _target, source in retained_axes)
                    and begin - coordinate_axis_symbol(source_axis) == 0  # pyrefly: ignore [unsupported-operation]
                    and end - coordinate_axis_symbol(source_axis) - 1 == 0  # pyrefly: ignore [unsupported-operation]
                ),
                None,
            )
            if source_axis is not None:
                retained_axes.append((axis, source_axis))
            # Else the whole axis, once clipped to it (a masked tile past the
            # end reaches beyond it), from a begin no source coordinate moves.
            elif begin.free_symbols & source_symbols or not (
                _is_provably_nonnegative(-begin, None)
                and _is_provably_nonnegative(end - count, None)  # pyrefly: ignore[unsupported-operation]
            ):
                return None

        retained_target_domain = CoordinateDomain(
            axis_order=tuple(target for target, _source in retained_axes),
            axis_counts_items=tuple(
                (target, self.target_domain.axis_count_expressions[target])
                for target, _source in retained_axes
            ),
            block_sizes_items=tuple(
                (target, self.target_domain.block_sizes[target])
                for target, _source in retained_axes
                if target in self.target_domain.block_sizes
            ),
            kind=self.target_domain.kind,
            identity=self.target_domain.identity,
        )
        retained_source_domain = CoordinateDomain(
            axis_order=tuple(source for _target, source in retained_axes),
            axis_counts_items=tuple(
                (source, source_counts[source]) for _target, source in retained_axes
            ),
            block_sizes_items=tuple(
                (source, self.source_domain.block_sizes[source])
                for _target, source in retained_axes
                if source in self.source_domain.block_sizes
            ),
            kind=self.source_domain.kind,
            identity=self.source_domain.identity,
        )
        projected = following.project_source(retained_target_domain)
        renamed = (
            None
            if projected is None
            else projected.rename_source_axes(retained_source_domain)
        )
        return None if renamed is None else renamed.lift_source(self.source_domain)

    def covers(self, required: CoordinateRelation) -> bool:
        """Conservatively prove that this relation contains ``required``."""
        if (
            self.source_domain != required.source_domain
            or self.target_domain != required.target_domain
        ):
            return False
        return all(
            any(
                _relation_piece_covers(
                    available,
                    needed,
                    target_domain=self.target_domain,
                )
                for available in self.pieces
            )
            for needed in required.pieces
        )

    def source_axes_affecting_targets(self) -> tuple[int, ...] | None:
        """Return source axes that can change the related target set."""
        source = self.source_domain
        symbols: dict[sympy.Basic, int] = {
            coordinate_axis_symbol(axis): axis for axis in source.axis_order
        }
        parameters = source.parameter_symbols | self.target_domain.parameter_symbols
        used: set[int] = set()
        full_source_bounds = {
            axis: (0, source.axis_count_expressions[axis], 1)
            for axis in source.axis_order
        }
        for piece in self.pieces:
            for axis, begin, end, step in piece.source_bounds_items:
                if (begin, end, step) != full_source_bounds[axis]:
                    used.add(axis)
            for _axis, begin, end, _step in piece.target_ranges:
                for expression in (begin, end):
                    simplified = _simplify_logical_expression(
                        expression,
                        domain=source,
                        source_bounds=piece.source_bounds_items,
                    )
                    for symbol in simplified.free_symbols:
                        if symbol in symbols:
                            used.add(symbols[symbol])
                        elif symbol not in parameters:
                            return None
        return tuple(axis for axis in source.axis_order if axis in used)

    @classmethod
    def union_all(
        cls,
        relations: tuple[CoordinateRelation, ...],
    ) -> CoordinateRelation | None:
        """Return one budgeted batch union without quadratic prefix proofs."""
        if not relations:
            return None
        source_domain = relations[0].source_domain
        target_domain = relations[0].target_domain
        input_piece_count = sum(len(relation.pieces) for relation in relations)
        if input_piece_count > _MAX_RELATION_PIECES or any(
            relation.source_domain != source_domain
            or relation.target_domain != target_domain
            for relation in relations
        ):
            return None
        pieces = tuple(
            dict.fromkeys(piece for relation in relations for piece in relation.pieces)
        )
        return cls(source_domain, target_domain, pieces)

    def has_disjoint_source_support(self, other: CoordinateRelation) -> bool:
        """Prove that no source coordinate participates in both relations."""
        if self.source_domain != other.source_domain:
            return False
        return all(
            _source_bounds_are_disjoint(
                left.source_bounds_items, right.source_bounds_items
            )
            for left in self.pieces
            for right in other.pieces
        )

    def source_support_is_empty(self) -> bool | None:
        """Return whether every guarded target fiber is provably empty."""
        if not self.pieces:
            return True
        for piece in self.pieces:
            if _target_ranges_are_valid(
                piece.target_ranges,
                source_domain=self.source_domain,
                source_bounds=piece.source_bounds_items,
                target_domain=self.target_domain,
                clipped=True,
            ):
                return False
        return None

    def shift_source_scalar(
        self, offset: int, *, ambient_domain: CoordinateDomain
    ) -> CoordinateRelation | None:
        """Translate scalar source guards and coordinate uses by ``offset``."""
        if (
            offset < 0
            or len(self.source_domain.axis_order) != 1
            or len(ambient_domain.axis_order) != 1
            or len(self.pieces) > _MAX_RELATION_PIECES
        ):
            return None
        source_axis, ambient_axis = (
            self.source_domain.axis_order[0],
            ambient_domain.axis_order[0],
        )
        source, ambient = (
            coordinate_axis_symbol(source_axis),
            coordinate_axis_symbol(ambient_axis),
        )
        if source_axis != ambient_axis and any(
            ambient in begin.free_symbols | end.free_symbols
            for piece in self.pieces
            for _axis, begin, end, _step in piece.target_ranges
        ):
            return None
        ambient_count = ambient_domain.axis_count_expressions[ambient_axis]
        # pyrefly: ignore [unsupported-operation]
        substitutions = {source: ambient - offset}
        pieces = []
        for piece in self.pieces:
            _axis, begin, end, step = piece.source_bounds_items[0]
            shifted_begin, shifted_end = (
                begin + offset,
                end + offset,
            )
            if not _is_provably_nonnegative(
                shifted_begin, None
            ) or not _is_provably_nonnegative(ambient_count - shifted_end, None):
                return None
            pieces.append(
                _CoordinateRelationPiece(
                    ((ambient_axis, shifted_begin, shifted_end, step),),
                    tuple(
                        (
                            axis,
                            low.xreplace(substitutions),
                            high.xreplace(substitutions),
                            target_step,
                        )
                        for axis, low, high, target_step in piece.target_ranges
                    ),
                )
            )
        return CoordinateRelation(ambient_domain, self.target_domain, tuple(pieces))

    def is_total(self) -> bool:
        """Return whether one canonical piece covers the complete product."""
        if len(self.pieces) != 1:
            return False
        (piece,) = self.pieces
        return piece.source_bounds_items == _full_bounds(
            self.source_domain
        ) and piece.target_ranges == _full_bounds(self.target_domain)

    def has_total_source(self) -> bool:
        """Return whether every source coordinate has at least one target."""
        cells = _relation_source_cells(self, include_domain=True)
        if cells is None:
            return False
        return all(
            any(
                _source_box_covers(piece.source_bounds_items, bounds)
                and _target_ranges_are_valid(
                    piece.target_ranges,
                    source_domain=self.source_domain,
                    source_bounds=bounds,
                    target_domain=self.target_domain,
                    clipped=True,
                )
                for piece in self.pieces
            )
            for bounds in cells
        )

    def is_single_valued(self) -> bool:
        """Return whether every source instance maps to at most one target."""
        if not _relation_product_is_within_budget(len(self.pieces), len(self.pieces)):
            return False
        normalized_targets = tuple(
            tuple(
                (
                    axis,
                    _simplify_logical_expression(
                        begin,
                        domain=self.source_domain,
                        source_bounds=piece.source_bounds_items,
                    ),
                    _simplify_logical_expression(
                        end,
                        domain=self.source_domain,
                        source_bounds=piece.source_bounds_items,
                    ),
                    step,
                )
                for axis, begin, end, step in piece.target_ranges
            )
            for piece in self.pieces
        )
        if any(
            step != 1
            or (
                bounds := _analyze_integer_expression(
                    _simplify_integer_quotients(
                        _normalize_integer_rounding(end)  # pyrefly: ignore [unsupported-operation]
                        - _normalize_integer_rounding(begin)
                    )
                )[1]
            )
            is None
            or not _is_provably_nonnegative(bounds[0], None)
            or not _is_provably_nonnegative(1 - bounds[1], None)  # pyrefly: ignore [unsupported-operation]
            for target_ranges in normalized_targets
            for _axis, begin, end, step in target_ranges
        ):
            return False
        for left_index, left in enumerate(self.pieces):
            for right_index, right in enumerate(
                self.pieces[left_index + 1 :],
                start=left_index + 1,
            ):
                if _source_bounds_are_disjoint(
                    left.source_bounds_items, right.source_bounds_items
                ):
                    continue
                left_support = _in_domain_point_support(
                    left, self.source_domain, self.target_domain
                )
                right_support = _in_domain_point_support(
                    right, self.source_domain, self.target_domain
                )
                if (
                    left_support is not None
                    and right_support is not None
                    and _source_bounds_are_disjoint(left_support, right_support)
                ):
                    continue
                if normalized_targets[left_index] == normalized_targets[right_index]:
                    continue
                if any(
                    left_step != 1 or right_step != 1
                    for (*_left, left_step), (*_right, right_step) in zip(
                        left.source_bounds_items, right.source_bounds_items, strict=True
                    )
                ):
                    return False
                overlap = tuple(
                    (axis, max(left_begin, right_begin), min(left_end, right_end), 1)
                    for (axis, left_begin, left_end, _left_step), (
                        _axis,
                        right_begin,
                        right_end,
                        _right_step,
                    ) in zip(
                        left.source_bounds_items, right.source_bounds_items, strict=True
                    )
                )
                for left_range, right_range in zip(
                    normalized_targets[left_index],
                    normalized_targets[right_index],
                    strict=True,
                ):
                    width = _simplify_integer_quotients(
                        # pyrefly: ignore [unsupported-operation]
                        _normalize_integer_rounding(left_range[2])
                        - _normalize_integer_rounding(left_range[1])
                        + _normalize_integer_rounding(right_range[2])
                        - _normalize_integer_rounding(right_range[1])
                    )
                    bounds = _logical_expression_bounds(
                        width, domain=self.source_domain, source_bounds=overlap
                    )
                    if bounds is None or not _is_provably_nonnegative(
                        1 - bounds[1],  # pyrefly: ignore [unsupported-operation]
                        None,  # pyrefly: ignore [unsupported-operation]
                    ):
                        bounds = _analyze_integer_expression(width)[1]
                    if bounds is not None and _is_provably_nonnegative(
                        1 - bounds[1],  # pyrefly: ignore [unsupported-operation]
                        None,  # pyrefly: ignore [unsupported-operation]
                    ):
                        break
                else:
                    return False
        return True

    def canonical_single_valued(self) -> CoordinateRelation | None:
        """Return this relation when every source has at most one target."""
        return self if self.is_single_valued() else None

    def is_total_function(self) -> bool:
        """Return whether every source instance maps to exactly one target."""
        if _source_boxes_partition_domain(
            tuple(piece.source_bounds_items for piece in self.pieces),
            self.source_domain,
        ) and all(
            all(
                step == 1 and end - begin == 1  # pyrefly: ignore [unsupported-operation]
                for _axis, begin, end, step in piece.target_ranges
            )
            and _target_ranges_are_valid(
                piece.target_ranges,
                source_domain=self.source_domain,
                source_bounds=piece.source_bounds_items,
                target_domain=self.target_domain,
                clipped=False,
            )
            for piece in self.pieces
        ):
            return True
        return self.is_single_valued() and self.has_total_source()

    def is_positional_bijection(self) -> bool:
        """Return whether coordinates are renamed position-for-position."""
        if (
            len(self.source_domain.axis_order) != len(self.target_domain.axis_order)
            or self.source_domain.shape_expr != self.target_domain.shape_expr
            or len(self.pieces) != 1
        ):
            return False
        (piece,) = self.pieces
        if piece.source_bounds_items != _full_bounds(self.source_domain):
            return False
        return all(
            target_axis == expected_target_axis
            and step == 1
            # FloorDiv and Mod as floor: ``8 * (x // 8) + x % 8`` is ``x``.
            and (
                (begin - coordinate_axis_symbol(source_axis))  # pyrefly: ignore[unsupported-operation]
                .replace(FloorDiv, lambda a, b: sympy.floor(a / b))
                .rewrite(sympy.floor)
            )
            == 0
            and end - begin == 1  # pyrefly: ignore[unsupported-operation]
            for source_axis, expected_target_axis, (
                target_axis,
                begin,
                end,
                step,
            ) in zip(
                self.source_domain.axis_order,
                self.target_domain.axis_order,
                piece.target_ranges,
                strict=True,
            )
        )

    def max_target_value_by_source(
        self,
        values: CoordinateRelation,
    ) -> CoordinateRelation | None:
        """Return maxima after composing to a scalar range relation."""
        if (
            self.target_domain != values.source_domain
            or len(values.target_domain.axis_order) != 1
            or not values.is_total_function()
        ):
            return None
        mapped = self if values.is_positional_bijection() else self.then(values)
        if mapped is None or len(mapped.target_domain.axis_order) != 1:
            return None

        def maximum(piece: _CoordinateRelationPiece, _bounds: object) -> object:
            if len(piece.target_ranges) != 1 or piece.target_ranges[0][3] != 1:
                return None
            # pyrefly: ignore [unsupported-operation]
            return piece.target_ranges[0][2] - 1

        return _max_by_source_cell(mapped, values.target_domain, maximum)

    def last_ordinal_by_source(
        self, ordinal_by_target: CoordinateRelation
    ) -> CoordinateRelation | None:
        """Per source point, the largest ordinal of its targets (a
        ``max_target_value_by_source`` into a task order's ordinals).

        Derived where the ordinal is one affine form with non-negative integer
        coefficients over the whole target domain (a PID order without L2
        grouping): a piece's targets then peak at its upper corner (each target
        range's last element, clipped to the domain), and a source cell takes
        the largest corner of the pieces covering it.  A corner the cell's
        bounds do not prove inside the domain, or another order, gives None."""
        if (
            self.target_domain.axis_counts_items
            != ordinal_by_target.source_domain.axis_counts_items
            or len(ordinal_by_target.pieces) != 1
            or len(ordinal_by_target.target_domain.axis_order) != 1
        ):
            return None
        (order,) = ordinal_by_target.pieces
        ((_axis, ordinal, ordinal_end, ordinal_step),) = order.target_ranges
        if (
            order.source_bounds_items != _full_bounds(ordinal_by_target.source_domain)
            or ordinal_step != 1
            or ordinal_end - ordinal != 1  # pyrefly: ignore[unsupported-operation]
        ):
            return None
        affine = _static_affine_coefficients(ordinal, domain=self.target_domain)
        if affine is None:
            return None
        coefficients, constant = affine
        counts = self.target_domain.axis_count_expressions

        def corner(
            piece: _CoordinateRelationPiece, bounds: ConcreteRelationBounds
        ) -> sympy.Expr | None:
            """The ordinal at the piece's upper corner over the cell ``bounds``."""
            total: sympy.Expr = sympy.Integer(constant)
            for axis, begin, end, step in piece.target_ranges:
                width = end - begin  # pyrefly: ignore[unsupported-operation]
                if step == 1:
                    last = end - 1  # pyrefly: ignore[unsupported-operation]
                elif isinstance(width, sympy.Integer):
                    last = begin + step * ((int(width) - 1) // step)  # pyrefly: ignore[unsupported-operation]
                else:
                    return None
                domain = self.source_domain
                first_extrema = _box_extrema(begin, domain, bounds)
                last_extrema = _box_extrema(last, domain, bounds)
                span = _box_extrema(last - begin, domain, bounds)  # pyrefly: ignore[unsupported-operation]
                count = counts[axis]
                if (
                    first_extrema is None
                    or last_extrema is None
                    or span is None
                    or not isinstance(count, (int, sympy.Integer))
                    or first_extrema[0] < 0
                    or first_extrema[1] >= count
                    or span[0] < 0
                ):
                    return None
                value = last if last_extrema[1] < count else sympy.Min(last, count - 1)
                total += coefficients[axis] * value  # pyrefly: ignore[unsupported-operation]
            return sympy.expand(total)

        return _max_by_source_cell(self, ordinal_by_target.target_domain, corner)

    def value_bounds(
        self,
        fixed_coordinates: dict[int, int] | None = None,
    ) -> tuple[int, int] | None:
        """Return exact-enough scalar bounds under fixed source coordinates."""
        if len(self.target_domain.axis_order) != 1:
            return None
        fixed_coordinates = {} if fixed_coordinates is None else fixed_coordinates
        substitutions = {
            coordinate_axis_symbol(axis): sympy.Integer(coordinate)
            for axis, coordinate in fixed_coordinates.items()
        }
        minima: list[sympy.Expr] = []
        maxima: list[sympy.Expr] = []
        for piece in self.pieces:
            bounds: list[tuple[int, int, int, int]] = []
            active = True
            for axis, begin, end, step in piece.source_bounds_items:
                fixed = fixed_coordinates.get(axis)
                if fixed is None:
                    bounds.append((axis, begin, end, step))
                elif begin <= fixed < end and (fixed - begin) % step == 0:
                    bounds.append((axis, fixed, fixed + 1, 1))
                else:
                    active = False
                    break
            if not active or len(piece.target_ranges) != 1:
                continue
            _axis, begin, end, step = piece.target_ranges[0]
            if (
                step != 1
                or end - begin  # pyrefly: ignore[unsupported-operation]
                != 1
            ):
                return None
            value_range = _logical_expression_bounds(
                begin.xreplace(substitutions),
                domain=self.source_domain,
                source_bounds=tuple(bounds),
            )
            if value_range is None:
                return None
            minima.append(value_range[0])
            maxima.append(value_range[1])
        if not minima:
            return None
        minimum = sympy.Min(*minima)
        maximum = sympy.Max(*maxima)
        if (
            minimum.free_symbols
            or maximum.free_symbols
            or minimum.is_integer is not True  # pyrefly: ignore[missing-attribute]
            or maximum.is_integer is not True  # pyrefly: ignore[missing-attribute]
        ):
            return None
        return int(minimum), int(maximum)

    def is_pointwise_strictly_less_than_where_defined(
        self, other: CoordinateRelation
    ) -> bool:
        """Prove strict scalar order over this relation's exact support."""
        left = self.canonical_single_valued()
        right = other.canonical_single_valued()
        if (
            left is None
            or right is None
            or left.source_domain != right.source_domain
            or len(left.target_domain.axis_order) != 1
            or len(right.target_domain.axis_order) != 1
            or not right.is_total_function()
        ):
            return False
        cells = _relation_source_cells(left)
        if cells is None:
            return False
        for bounds in cells:
            left_pieces = tuple(
                piece
                for piece in left.pieces
                if _source_box_covers(piece.source_bounds_items, bounds)
            )
            right_pieces = tuple(
                piece
                for piece in right.pieces
                if _source_box_covers(piece.source_bounds_items, bounds)
            )
            if len(left_pieces) != 1 or len(right_pieces) != 1:
                return False
            left_range, right_range = (
                left_pieces[0].target_ranges,
                right_pieces[0].target_ranges,
            )
            if len(left_range) != 1 or len(right_range) != 1:
                return False
            _, left_value, left_end, left_step = left_range[0]
            _, right_value, right_end, right_step = right_range[0]
            if (
                left_step != right_step
                or left_step != 1
                or left_end - left_value != 1  # pyrefly: ignore [unsupported-operation]
                or right_end - right_value != 1  # pyrefly: ignore [unsupported-operation]
            ):
                return False
            difference = _logical_expression_bounds(
                # pyrefly: ignore [unsupported-operation]
                left_value - right_value,
                domain=left.source_domain,
                source_bounds=bounds,
            )
            if difference is None or not _is_provably_nonnegative(
                -difference[1] - 1,  # pyrefly: ignore [unsupported-operation]
                None,  # pyrefly: ignore [unsupported-operation]
            ):
                return False
        return bool(cells)

    def prefix_before(self, threshold: int) -> int | None:
        """Return the exact nondecreasing scalar prefix below ``threshold``."""
        if not isinstance(threshold, int) or isinstance(threshold, bool):
            return None
        if (
            len(self.source_domain.axis_order) != 1
            or len(self.target_domain.axis_order) != 1
        ):
            return None
        try:
            extent = self.source_domain.size
        except ValueError:
            return None
        if extent == 0:
            return 0
        canonical = self.canonical_single_valued()
        if canonical is None:
            return None
        if not _scalar_relation_is_nondecreasing(canonical):
            return None
        (source_axis,) = canonical.source_domain.axis_order

        def is_before(index: int) -> bool | None:
            bounds = canonical.value_bounds({source_axis: index})
            if bounds is None or bounds[0] != bounds[1]:
                return None
            return bounds[0] < threshold

        first = is_before(0)
        last = is_before(extent - 1)
        if first is None or last is None:
            return None
        if not first:
            return 0
        if last:
            return extent
        lower, upper = 0, extent - 1
        while lower + 1 < upper:
            middle = (lower + upper) // 2
            before = is_before(middle)
            if before is None:
                return None
            if before:
                lower = middle
            else:
                upper = middle
        return upper


def _scalar_relation_is_nondecreasing(relation: CoordinateRelation) -> bool:
    """Prove monotonicity on every piece and across all piece boundaries."""
    if (
        len(relation.source_domain.axis_order) != 1
        or len(relation.target_domain.axis_order) != 1
        or len(relation.pieces) > _MAX_RELATION_PIECES
    ):
        return False
    try:
        if not relation.is_total_function():
            return False
        extent = relation.source_domain.size
        (source_axis,) = relation.source_domain.axis_order

        def concrete(expression: IntegerExpression) -> int:
            return _concrete_integer(expression, description="scalar relation value")

        ordered = sorted(
            relation.pieces,
            key=lambda piece: concrete(piece.source_bounds_items[0][1]),
        )
    except ValueError:
        return False
    source_symbol = coordinate_axis_symbol(source_axis)
    cursor = 0
    previous_last: int | None = None
    for piece in ordered:
        if len(piece.source_bounds_items) != 1 or len(piece.target_ranges) != 1:
            return False
        piece_axis, begin_expr, end_expr, source_step = piece.source_bounds_items[0]
        _target_axis, value, value_end, target_step = piece.target_ranges[0]
        try:
            begin, end = concrete(begin_expr), concrete(end_expr)
            first = concrete(value.xreplace({source_symbol: sympy.Integer(begin)}))
            last = concrete(value.xreplace({source_symbol: sympy.Integer(end - 1)}))
        except ValueError:
            return False
        if (
            piece_axis != source_axis
            or begin != cursor
            or begin >= end
            or source_step != 1
            or target_step != 1
            or value_end - value != 1  # pyrefly: ignore [unsupported-operation]
            or (previous_last is not None and first < previous_last)
            or (end - begin > 1 and _monotonicity(value, source_symbol) not in (0, 1))
        ):
            return False
        previous_last = last
        cursor = end
    return cursor == extent


@dataclasses.dataclass(frozen=True, init=False)
class DenseTaskOrder:
    """A complete scalar task order and its construction-supplied inverse."""

    tasks_by_ordinal: CoordinateRelation
    ordinal_by_task: CoordinateRelation

    @classmethod
    def _from_constructed(
        cls, tasks_by_ordinal: CoordinateRelation, ordinal_by_task: CoordinateRelation
    ) -> DenseTaskOrder:
        ordinal_domain, task_domain = (
            tasks_by_ordinal.source_domain,
            tasks_by_ordinal.target_domain,
        )
        if (
            ordinal_domain.kind != "task_order"
            or len(ordinal_domain.axis_order) != 1
            or ordinal_by_task.source_domain != task_domain
            or ordinal_by_task.target_domain != ordinal_domain
            or ordinal_domain.size != task_domain.size
        ):
            raise ValueError("dense task order must be a complete scalar bijection")
        result = object.__new__(cls)
        object.__setattr__(result, "tasks_by_ordinal", tasks_by_ordinal)
        object.__setattr__(result, "ordinal_by_task", ordinal_by_task)
        return result

    @property
    def task_count(self) -> int:
        return self.tasks_by_ordinal.source_domain.size

    @classmethod
    def from_pid(
        cls,
        logical_domain: CoordinateDomain,
        pid_axis_order: tuple[int, ...],
        *,
        l2_group_size: int | None = None,
    ) -> DenseTaskOrder | None:
        """Construct a configured scalar PID order and inverse in one pass."""
        if set(logical_domain.axis_order) != set(pid_axis_order):
            raise ValueError("PID axis order must permute the logical task axes")
        try:
            task_count = logical_domain.size
            counts = logical_domain.axis_counts
        except ValueError:
            return None
        ordinal_axis = max(logical_domain.axis_order, default=-1) + 1
        ordinal_domain = CoordinateDomain.scalar(
            task_count,
            axis=ordinal_axis,
            kind="task_order",
            identity=logical_domain.identity,
        )
        if task_count == 0:
            forward = CoordinateRelation(ordinal_domain, logical_domain, ())
            inverse = CoordinateRelation(logical_domain, ordinal_domain, ())
            return cls._from_constructed(forward, inverse)
        ordinal = coordinate_axis_symbol(ordinal_axis)
        stride = 1
        strides = {}
        coordinates = {}
        for axis in pid_axis_order:
            strides[axis] = stride
            # pyrefly: ignore [unsupported-operation]
            coordinates[axis] = sympy.Mod(FloorDiv(ordinal, stride), counts[axis])
            stride *= counts[axis]
        inverse_expression = sum(
            # pyrefly: ignore [unsupported-operation]
            (coordinate_axis_symbol(axis) * strides[axis] for axis in pid_axis_order),
            sympy.Integer(0),
        )
        inverse_pieces = (
            (
                _full_bounds(logical_domain),
                (inverse_expression,),
            ),
        )

        if l2_group_size is not None and len(pid_axis_order) >= 2:
            if l2_group_size <= 0:
                raise ValueError("L2 group size must be positive")
            first_axis, second_axis, *outer_axes = pid_axis_order
            first_count, second_count = counts[first_axis], counts[second_axis]
            group = min(l2_group_size, first_count)
            span = group * second_count
            inner = sympy.Mod(ordinal, first_count * second_count)
            # pyrefly: ignore [unsupported-operation]
            coordinates[first_axis] = FloorDiv(inner, span) * group + sympy.Mod(
                inner,
                group,
            )
            # pyrefly: ignore [unsupported-operation]
            coordinates[second_axis] = sympy.Mod(FloorDiv(inner, group), second_count)
            for axis in outer_axes:
                # pyrefly: ignore [unsupported-operation]
                coordinates[axis] = sympy.Mod(
                    FloorDiv(ordinal, strides[axis]), counts[axis]
                )
            first, second = (
                coordinate_axis_symbol(first_axis),
                coordinate_axis_symbol(second_axis),
            )
            inner_inverse = (
                # pyrefly: ignore [unsupported-operation]
                FloorDiv(first, group) * span + second * group + sympy.Mod(first, group)
            )
            outer_offset = sum(
                # pyrefly: ignore [unsupported-operation]
                (coordinate_axis_symbol(axis) * strides[axis] for axis in outer_axes),
                sympy.Integer(0),
            )
            inverse_pieces = (
                (
                    _full_bounds(logical_domain),
                    (inner_inverse + outer_offset,),
                ),
            )
            tail = first_count % group
            if tail:
                full = first_count - tail
                tail_begin = full * second_count
                selector = FloorDiv(inner, tail_begin)
                # pyrefly: ignore [unsupported-operation]
                tail_first = full + sympy.Mod(inner - tail_begin, tail)
                # pyrefly: ignore [unsupported-operation]
                tail_second = FloorDiv(inner - tail_begin, tail)
                coordinates[first_axis] += selector * (
                    tail_first - coordinates[first_axis]  # pyrefly: ignore [unsupported-operation]
                )
                coordinates[second_axis] += selector * (
                    tail_second - coordinates[second_axis]  # pyrefly: ignore [unsupported-operation]
                )

                def bounds(begin: int, end: int) -> ConcreteRelationBounds:
                    return tuple(
                        (
                            axis,
                            begin if axis == first_axis else 0,
                            end if axis == first_axis else counts[axis],
                            1,
                        )
                        for axis in logical_domain.axis_order
                    )

                # pyrefly: ignore [unsupported-operation]
                tail_inverse = tail_begin + second * tail + first - full
                inverse_pieces = (
                    (bounds(0, full), (inner_inverse + outer_offset,)),
                    (bounds(full, first_count), (tail_inverse + outer_offset,)),
                )
        forward = _full_point_map(
            ordinal_domain,
            logical_domain,
            tuple(coordinates[a] for a in logical_domain.axis_order),
        )
        inverse = CoordinateRelation.point_map(
            logical_domain, ordinal_domain, inverse_pieces
        )
        return cls._from_constructed(forward, inverse)


@dataclasses.dataclass(frozen=True, init=False)
class Incidence:
    """One set membership relation with optional constructive capabilities."""

    items_by_key: CoordinateRelation
    keys_by_item: CoordinateRelation | None = None
    count_by_key: CoordinateRelation | None = None
    grouped_items: DenseTaskOrder | None = None

    @classmethod
    def _from_constructed(
        cls,
        items_by_key: CoordinateRelation,
        *,
        keys_by_item: CoordinateRelation | None = None,
        count_by_key: CoordinateRelation | None = None,
        grouped_items: DenseTaskOrder | None = None,
    ) -> Incidence:
        key_domain, item_domain = items_by_key.source_domain, items_by_key.target_domain
        if keys_by_item is not None and (
            keys_by_item.source_domain != item_domain
            or keys_by_item.target_domain != key_domain
        ):
            raise ValueError("incidence reverse has incompatible domains")
        if count_by_key is not None and (
            keys_by_item is None
            or count_by_key.source_domain != key_domain
            or len(count_by_key.target_domain.axis_order) != 1
        ):
            raise ValueError("incidence count has incompatible domains")
        if grouped_items is not None and (
            grouped_items.tasks_by_ordinal.target_domain != item_domain
            or keys_by_item is None
            or count_by_key is None
        ):
            raise ValueError("incidence grouped order has incompatible item domain")
        result = object.__new__(cls)
        for name, value in (
            ("items_by_key", items_by_key),
            ("keys_by_item", keys_by_item),
            ("count_by_key", count_by_key),
            ("grouped_items", grouped_items),
        ):
            object.__setattr__(result, name, value)
        return result

    @classmethod
    def from_fibers(
        cls,
        items_by_key: CoordinateRelation,
        *,
        keys_by_item: CoordinateRelation | None = None,
        prove_nonnegative: Callable[[sympy.Expr], bool] | None = None,
    ) -> Incidence:
        """Construct an incidence, deriving separable reverse/count facts once."""
        items_by_key, structure = _rectangular_fiber_spec(
            items_by_key, prove_nonnegative=prove_nonnegative
        )
        count_by_key = None
        if structure is not None:
            mappings, full_item_axes = structure
            by_key = {
                key_axis: (item_axis, mode, width)
                for key_axis, item_axis, mode, width in mappings
            }
            fan_in = sympy.prod(
                items_by_key.target_domain.axis_count_expressions[axis]
                for axis in full_item_axes
            ) * sympy.prod(
                width for _key, _item, mode, width in mappings if mode == "block"
            )

            def inverse_range(key_axis: int) -> tuple[int, sympy.Expr, sympy.Expr, int]:
                mapping = by_key.get(key_axis)
                if mapping is None:
                    return (
                        key_axis,
                        sympy.Integer(0),
                        items_by_key.source_domain.axis_count_expressions[key_axis],
                        1,
                    )
                item_axis, mode, width = mapping
                item = coordinate_axis_symbol(item_axis)
                if mode == "block":
                    value = FloorDiv(item, width)
                    return key_axis, value, value + 1, 1  # pyrefly: ignore [bad-return, unsupported-operation]
                # pyrefly: ignore [unsupported-operation]
                return key_axis, width * item, width * (item + 1), 1

            keys_by_item = CoordinateRelation(
                items_by_key.target_domain,
                items_by_key.source_domain,
                (
                    _CoordinateRelationPiece(
                        _full_bounds(items_by_key.target_domain),
                        tuple(
                            inverse_range(axis)
                            for axis in items_by_key.source_domain.axis_order
                        ),
                    ),
                ),
            )
            count_by_key = _constant_value_map(
                items_by_key.source_domain,
                fan_in,
                other_axes=items_by_key.target_domain.axis_order,
            )
        if keys_by_item is None:
            keys_by_item = items_by_key.converse()
        return cls._attach_key_major_order(
            items_by_key, keys_by_item, count_by_key, structure
        )

    @classmethod
    def _attach_key_major_order(
        cls,
        items: CoordinateRelation,
        keys: CoordinateRelation | None,
        count: CoordinateRelation | None,
        structure: RectangularFiberSpec | None,
    ) -> Incidence:
        """Attach uniform count and order facts proved from paired fibers."""
        fiber_size, grouped = _key_major_order(items, keys, count, structure)
        if fiber_size is not None and keys is not None:
            if count is None:
                count = _constant_value_map(
                    items.source_domain,
                    fiber_size,
                    other_axes=items.target_domain.axis_order,
                )
            elif count.value_bounds() != (fiber_size, fiber_size):
                grouped = None
        return cls._from_constructed(
            items, keys_by_item=keys, count_by_key=count, grouped_items=grouped
        )

    @classmethod
    def complete(
        cls,
        key_domain: CoordinateDomain,
        item_domain: CoordinateDomain,
        *,
        identity: bool = False,
    ) -> Incidence:
        """Construct an identity or complete Cartesian incidence directly."""
        constructor = CoordinateRelation.identity if identity else _total_relation
        items = constructor(key_domain, item_domain)
        keys = constructor(item_domain, key_domain)
        item_count = 1 if identity else item_domain.size
        certified = identity or key_domain.size == 1
        count = (
            _constant_value_map(
                key_domain, item_count, other_axes=item_domain.axis_order
            )
            if certified
            else None
        )
        return cls._from_constructed(
            items,
            keys_by_item=keys,
            count_by_key=count,
            grouped_items=(
                DenseTaskOrder.from_pid(item_domain, item_domain.axis_order)
                if certified
                else None
            ),
        )

    @classmethod
    def fixed_embedding(
        cls,
        key_domain: CoordinateDomain,
        item_domain: CoordinateDomain,
        fixed_coordinates: dict[int, int],
    ) -> Incidence | None:
        """Embed a domain by fixing every additional item coordinate."""
        key_counts, item_counts = (
            key_domain.axis_count_expressions,
            item_domain.axis_count_expressions,
        )
        if not _domain_contains_axes(item_domain, key_domain) or set(
            fixed_coordinates
        ) != set(item_domain.axis_order) - set(key_domain.axis_order):
            return None
        if any(
            not 0 <= value < item_domain.axis_counts[axis]
            for axis, value in fixed_coordinates.items()
        ):
            return None
        item_bounds = tuple(
            (axis, 0, item_counts[axis], 1)
            if axis in key_counts
            else (axis, fixed_coordinates[axis], fixed_coordinates[axis] + 1, 1)
            for axis in item_domain.axis_order
        )
        items = _full_point_map(
            key_domain,
            item_domain,
            # pyrefly: ignore [bad-argument-type]
            tuple(
                coordinate_axis_symbol(axis)
                if axis in key_counts
                else fixed_coordinates[axis]
                for axis in item_domain.axis_order
            ),
        )
        keys = CoordinateRelation.point_map(
            item_domain,
            key_domain,
            (
                (
                    item_bounds,
                    tuple(
                        coordinate_axis_symbol(axis) for axis in key_domain.axis_order
                    ),
                ),
            ),
        )
        return cls._from_constructed(items, keys_by_item=keys)

    def project_keys(self, key_domain: CoordinateDomain) -> Incidence | None:
        """Project the key side while preserving a supplied reverse."""
        items = self.items_by_key.project_source(key_domain)
        keys = (
            None
            if self.keys_by_item is None
            else self.keys_by_item.project_target(key_domain)
        )
        return (
            None
            if items is None or (self.keys_by_item is not None and keys is None)
            else Incidence._from_constructed(items, keys_by_item=keys)
        )

    def project_items(self, item_domain: CoordinateDomain) -> Incidence | None:
        """Project the item side while preserving a supplied reverse."""
        items = self.items_by_key.project_target(item_domain)
        keys = (
            None
            if self.keys_by_item is None
            else self.keys_by_item.project_source(item_domain)
        )
        return (
            None
            if items is None or (self.keys_by_item is not None and keys is None)
            else Incidence._from_constructed(items, keys_by_item=keys)
        )

    def reversed(self) -> Incidence | None:
        """Swap a construction-supplied pair without deriving an inverse."""
        return (
            None
            if self.keys_by_item is None
            else Incidence._from_constructed(
                self.keys_by_item, keys_by_item=self.items_by_key
            )
        )

    def coarsen(self, partition: KeyPartition) -> Incidence | None:
        """Compose a partition with a uniform fine incidence and its count."""
        if (
            self.items_by_key.source_domain
            != partition.coarse_key_by_fine_key.source_domain
        ):
            return None

        fine = self if self.count_by_key is not None else self.with_key_major_order()
        count_bounds = (
            None if fine.count_by_key is None else fine.count_by_key.value_bounds()
        )
        composed = partition.as_incidence().then(fine)
        if (
            composed is not None
            and count_bounds is not None
            and count_bounds[0] == count_bounds[1]
        ):
            assert fine.keys_by_item is not None
            partition_counts = partition.fine_key_count_by_coarse_key
            if (
                not fine.keys_by_item.is_single_valued()
                and partition_counts.value_bounds() != (1, 1)
            ):
                derived = composed.with_key_major_order()
                if derived.count_by_key is not None:
                    return derived
            else:
                factor = count_bounds[0]
                counts = partition_counts
                if factor != 1:
                    (axis,) = partition_counts.target_domain.axis_order
                    counts = CoordinateRelation.point_map(
                        partition_counts.source_domain,
                        CoordinateDomain.scalar(
                            factor * (partition_counts.target_domain.size - 1) + 1,
                            axis=axis,
                            kind="value",
                        ),
                        tuple(
                            (
                                piece.source_bounds_items,
                                # pyrefly: ignore [unsupported-operation]
                                (factor * piece.target_ranges[0][1],),
                            )
                            for piece in partition_counts.pieces
                        ),
                    )
                return Incidence._from_constructed(
                    composed.items_by_key,
                    keys_by_item=composed.keys_by_item,
                    count_by_key=counts,
                )
        coarse_domain = partition.coarse_key_by_fine_key.target_domain
        projection = CoordinateRelation.projection(
            self.items_by_key.source_domain, coarse_domain
        )
        affecting = self.items_by_key.source_axes_affecting_targets()
        projected = (
            self.items_by_key.project_source(coarse_domain)
            if projection == partition.coarse_key_by_fine_key
            and affecting is not None
            and frozenset(affecting) <= frozenset(coarse_domain.axis_order)
            else None
        )
        result = None if projected is None else Incidence.from_fibers(projected)
        return (
            result if result is not None and result.count_by_key is not None else None
        )

    def rename_domains(
        self, key_domain: CoordinateDomain, item_domain: CoordinateDomain
    ) -> Incidence | None:
        """Rename both typed domains while preserving supplied capabilities."""
        items = self.items_by_key.rename_source_axes(key_domain)
        items = None if items is None else items.rename_target_axes(item_domain)
        keys = self.keys_by_item
        if keys is not None:
            keys = keys.rename_source_axes(item_domain)
            keys = None if keys is None else keys.rename_target_axes(key_domain)
        count = self.count_by_key
        if count is not None:
            count = count.rename_source_axes(key_domain)
        grouped = self.grouped_items
        if grouped is not None:
            tasks = grouped.tasks_by_ordinal.rename_target_axes(item_domain)
            ordinals = grouped.ordinal_by_task.rename_source_axes(item_domain)
            grouped = (
                None
                if tasks is None or ordinals is None
                else DenseTaskOrder._from_constructed(tasks, ordinals)
            )
        if (
            items is None
            or (self.keys_by_item is not None and keys is None)
            or (self.count_by_key is not None and count is None)
            or (self.grouped_items is not None and grouped is None)
        ):
            return None
        return Incidence._from_constructed(
            items, keys_by_item=keys, count_by_key=count, grouped_items=grouped
        )

    def reindex_items(self, order: DenseTaskOrder) -> Incidence | None:
        """Replace logical items by their certified dense ordinals."""
        keys = self.keys_by_item
        if (
            keys is None
            or self.items_by_key.target_domain != order.ordinal_by_task.source_domain
        ):
            return None
        items = self.items_by_key.then(order.ordinal_by_task)
        if items is None:
            items = _linearize_fibers(self.items_by_key, order.ordinal_by_task)
        reverse = order.tasks_by_ordinal.then(keys)
        return (
            None
            if items is None or reverse is None
            else Incidence._from_constructed(
                items,
                keys_by_item=reverse,
                count_by_key=self.count_by_key,
            )
        )

    def with_key_major_order(self) -> Incidence:
        """Attach construction-certified count and key-major item order."""
        if self.grouped_items is not None or self.keys_by_item is None:
            return self
        result = Incidence._attach_key_major_order(
            self.items_by_key,
            self.keys_by_item,
            self.count_by_key,
            None,
        )
        if result.count_by_key is None or (
            result.grouped_items is None and self.count_by_key is not None
        ):
            return self
        return result

    def then(self, following: Incidence) -> Incidence | None:
        """Compose two paired incidences without rediscovering either reverse."""
        if self.keys_by_item is None or following.keys_by_item is None:
            return None
        items = self.items_by_key.then(following.items_by_key)
        if items is None:
            items = _linearize_fibers(self.items_by_key, following.items_by_key)
        keys = following.keys_by_item.then(self.keys_by_item)
        if keys is None:
            projection = CoordinateRelation.projection(
                self.keys_by_item.source_domain,
                self.keys_by_item.target_domain,
            )
            if projection == self.keys_by_item:
                keys = following.keys_by_item.project_target(
                    self.keys_by_item.target_domain
                )
        if items is not None and keys is None:
            derived = Incidence.from_fibers(items)
            keys = derived.keys_by_item
        if items is None and keys is not None:
            items = (
                CoordinateRelation.identity(
                    keys.target_domain, keys.target_domain
                ).rename_target_axes(keys.source_domain)
                if keys.is_positional_bijection()
                else keys.converse()
            )
        if items is None or keys is None:
            return None
        return Incidence.from_fibers(items, keys_by_item=keys)

    def shift_items_scalar(
        self, offset: int, *, ambient_domain: CoordinateDomain
    ) -> Incidence | None:
        """Translate scalar item ordinals while retaining both orientations."""
        item_domain = self.items_by_key.target_domain
        if (
            self.keys_by_item is None
            or len(item_domain.axis_order) != 1
            or len(ambient_domain.axis_order) != 1
        ):
            return None
        ambient_axis = ambient_domain.axis_order[0]
        items = CoordinateRelation(
            self.items_by_key.source_domain,
            ambient_domain,
            tuple(
                _CoordinateRelationPiece(
                    piece.source_bounds_items,
                    tuple(
                        # pyrefly: ignore [unsupported-operation]
                        (ambient_axis, begin + offset, end + offset, step)
                        for _axis, begin, end, step in piece.target_ranges
                    ),
                )
                for piece in self.items_by_key.pieces
            ),
        )
        keys = self.keys_by_item.shift_source_scalar(
            offset, ambient_domain=ambient_domain
        )
        if keys is None:
            return None
        return Incidence._from_constructed(
            items, keys_by_item=keys, count_by_key=self.count_by_key
        )

    @classmethod
    def union_all(cls, incidences: tuple[Incidence, ...]) -> Incidence | None:
        """Union compatible paired incidences without dropping the reverse."""
        if not incidences:
            return None
        if len(incidences) == 1:
            return incidences[0]
        items = CoordinateRelation.union_all(tuple(i.items_by_key for i in incidences))
        supplied_keys = tuple(
            incidence.keys_by_item
            for incidence in incidences
            if incidence.keys_by_item is not None
        )
        keys = (
            CoordinateRelation.union_all(
                cast("tuple[CoordinateRelation, ...]", supplied_keys)
            )
            if len(supplied_keys) == len(incidences)
            else None
        )
        return None if items is None else cls.from_fibers(items, keys_by_item=keys)

    def last_item_by_residue(self, modulus: int) -> Incidence | None:
        """Map each occupied residue class to its greatest item and unique key."""
        keys = self.keys_by_item
        if keys is None or len(keys.source_domain.axis_order) != 1 or modulus <= 0:
            return None
        item_axis = keys.source_domain.axis_order[0]
        try:
            item_count = keys.source_domain.size
        except ValueError:
            return None
        worker_count = min(modulus, item_count)
        if worker_count > _MAX_RELATION_PIECES:
            return None
        result = []
        for worker in range(worker_count):
            candidates = []
            for key_piece in keys.pieces:
                support = _in_domain_point_support(
                    key_piece, keys.source_domain, keys.target_domain
                )
                if support is None:
                    return None
                _axis, key_begin, key_end, key_step = support[0]
                try:
                    begin, end = int(key_begin), int(key_end)
                except TypeError:
                    return None
                gcd = math.gcd(modulus, key_step)
                difference = begin - worker
                if difference % gcd:
                    continue
                reduced_modulus = key_step // gcd
                multiplier = (
                    0
                    if reduced_modulus == 1
                    else difference
                    // gcd
                    * pow(modulus // gcd, -1, reduced_modulus)
                    % reduced_modulus
                )
                period = modulus // gcd * key_step
                first = worker + modulus * multiplier
                if first < begin:
                    # pyrefly: ignore [unsupported-operation]
                    first += _ceil_div(begin - first, period) * period
                if first >= end:
                    continue
                last = first + (end - 1 - first) // period * period
                intersection = ((item_axis, last, last + 1, 1),)
                target = []
                for axis, start, stop, step in key_piece.target_ranges:
                    bounds = tuple(
                        _logical_expression_bounds(
                            expression,
                            domain=keys.source_domain,
                            source_bounds=intersection,
                        )
                        for expression in (start, stop)
                    )
                    if None in bounds or any(
                        value[1] - value[0] != 0  # pyrefly: ignore [unsupported-operation]
                        for value in bounds
                        if value is not None
                    ):
                        return None
                    target.append((axis, bounds[0][0], bounds[1][0], step))  # type: ignore[index]
                candidates.append((last, tuple(target)))
            if not candidates:
                continue
            all_targets = {target for _value, target in candidates}
            if len(all_targets) != 1:
                return None
            last = max(value for value, _target in candidates)
            result.append(
                _CoordinateRelationPiece(
                    ((item_axis, last, last + 1, 1),), all_targets.pop()
                )
            )
        keys_by_item = CoordinateRelation(
            keys.source_domain, keys.target_domain, tuple(result)
        )
        items_by_key = CoordinateRelation(
            keys.target_domain,
            keys.source_domain,
            tuple(
                _CoordinateRelationPiece(
                    piece.target_ranges,
                    tuple(
                        (item_axis, begin, end, step)
                        for _axis, begin, end, step in piece.source_bounds_items
                    ),
                )
                for piece in result
            ),
        )
        return Incidence._from_constructed(items_by_key, keys_by_item=keys_by_item)


def _monotonicity(expression: sympy.Expr, symbol: sympy.Symbol) -> int | None:
    """1 if ``expression`` never decreases as ``symbol`` grows (every other
    symbol held), -1 if it never increases, 0 if it does not use it, else None."""
    if symbol not in expression.free_symbols:
        return 0
    if expression == symbol:
        return 1
    arguments = cast("tuple[sympy.Expr, ...]", expression.args)
    if isinstance(expression, sympy.Add) or expression.func in (
        sympy.Min,
        sympy.Max,
        SymbolicMin,
        SymbolicMax,
    ):
        directions = {_monotonicity(term, symbol) for term in arguments} - {0}
        return directions.pop() if len(directions) == 1 else None
    if isinstance(expression, sympy.Mul):
        varying = [f for f in arguments if symbol in f.free_symbols]
        constant = cast(
            "sympy.Expr",
            sympy.Mul(*(f for f in arguments if symbol not in f.free_symbols)),
        )
        direction = _monotonicity(varying[0], symbol) if len(varying) == 1 else None
        # A number of unknown sign (or 0) gives no direction.
        # pyrefly: ignore [missing-attribute]
        sign = 1 if constant.is_positive else -1 if constant.is_negative else None
        if direction is None or not constant.is_number or sign is None:
            return None
        return direction * sign
    if expression.func in (sympy.floor, sympy.ceiling):
        return _monotonicity(arguments[0], symbol)
    # pyrefly: ignore [missing-attribute]
    if expression.func is FloorDiv and arguments[1].is_positive is True:
        divisor = arguments[1]
        return _monotonicity(arguments[0], symbol) if divisor.is_number else None
    return None


def _hull_over(
    expression: sympy.Expr,
    extremes: dict[sympy.Symbol, tuple[sympy.Expr, sympy.Expr]],
    *,
    upper: bool,
) -> sympy.Expr | None:
    """The least (``upper``: greatest) value of a monotone ``expression`` as
    each symbol of ``extremes`` runs from its first to its last value."""
    for symbol, (first, last) in extremes.items():
        direction = _monotonicity(expression, symbol)
        if direction is None:
            return None
        if direction:
            pick = last if (direction > 0) == upper else first
            expression = expression.xreplace({symbol: pick})
    return expression


def _source_extremes(
    piece: _CoordinateRelationPiece, domain: CoordinateDomain, axes: frozenset[int]
) -> dict[sympy.Symbol, tuple[sympy.Expr, sympy.Expr]] | None:
    """The first and last coordinate of each axis of ``axes`` in ``piece``."""
    counts = domain.axis_count_expressions
    result: dict[sympy.Symbol, tuple[sympy.Expr, sympy.Expr]] = {}
    for axis, begin, end, step in piece.source_bounds_items:
        if axis not in axes:
            continue
        if step == 1:
            stop = end if end - counts[axis] == 0 else sympy.Min(end, counts[axis])
            # pyrefly: ignore [unsupported-operation]
            result[coordinate_axis_symbol(axis)] = (begin, stop - 1)
            continue
        span = _projected_source_span((begin, end, step), counts[axis])
        if span is None:
            return None
        result[coordinate_axis_symbol(axis)] = (
            sympy.Integer(span[0]),
            sympy.Integer(span[1]),
        )
    return result


def coarser_incidence(
    incidence: Incidence,
    rung: int,
    *,
    consumer_root: CoordinateDomain,
    producer_root: CoordinateDomain,
) -> Incidence | None:
    """A dependency's incidence on a coarser rung of the scheduler's ladder,
    or None if that rung has no form or adds no pairs.

    Rung 1 waits for one box of producer tasks per consumer task: whole nested
    producer loops (every coordinate of a producer axis outside
    ``producer_root``), the hull of what the task's nested iterations read
    (the targets no longer move with a consumer axis outside
    ``consumer_root``), the hull of a remainder of consumer coordinates over
    its period, and the hull of a source box's pieces and steps, when that
    box still has keys.  Rung 2 waits for one box of producer tasks, the
    hull over every consumer task: a single readiness key.  A bound with no
    monotone hull widens to the whole axis.  Each rung contains the previous
    one, so a wait on it is still sufficient.
    """
    items = incidence.items_by_key
    consumer_domain, producer_domain = items.source_domain, items.target_domain
    dropped = frozenset(
        axis
        for axis in consumer_domain.axis_order
        if rung == 2 or axis not in consumer_root.axis_order
    )
    whole = frozenset(producer_domain.axis_order) - frozenset(producer_root.axis_order)
    producer_counts = producer_domain.axis_count_expressions
    coordinates = {coordinate_axis_symbol(axis) for axis in consumer_domain.axis_order}
    pieces = []
    for piece in items.pieces:
        extremes = _source_extremes(piece, consumer_domain, dropped)
        if extremes is None:
            return None
        # A remainder of consumer coordinates, which no converse inverts,
        # runs over its whole period: [0, m) for ``x mod m``.
        remainders = {
            remainder: sympy.Dummy("remainder", integer=True)
            for _axis, begin, end, _step in piece.target_ranges
            for remainder in (
                begin.atoms(sympy.Mod, PythonMod) | end.atoms(sympy.Mod, PythonMod)
            )
            if remainder.args[0].free_symbols & coordinates
            and remainder.args[1].is_Integer
            and remainder.args[1] > 0
        }
        for remainder, symbol in remainders.items():
            extremes[symbol] = (
                sympy.Integer(0),
                sympy.Integer(int(remainder.args[1]) - 1),
            )
        ranges: list[tuple[int, sympy.Expr, sympy.Expr, int]] = []
        for axis, begin, end, _step in piece.target_ranges:
            if axis in whole:
                ranges.append((axis, sympy.Integer(0), producer_counts[axis], 1))
                continue
            begin, end = begin.xreplace(remainders), end.xreplace(remainders)
            if not (begin.free_symbols | end.free_symbols) & extremes.keys():
                ranges.append((axis, begin, end, 1))
                continue
            # A bound with no monotone hull widens to the whole axis.
            low = _hull_over(begin, extremes, upper=False)
            high = _hull_over(end, extremes, upper=True)
            if high is not None and (end.free_symbols & set(remainders.values())):
                # A remainder's whole period may reach past the axis.
                high = sympy.Min(producer_counts[axis], high)
            ranges.append(
                (
                    axis,
                    sympy.Integer(0) if low is None else low,
                    producer_counts[axis] if high is None else high,
                    1,
                )
            )
        pieces.append(
            _CoordinateRelationPiece(piece.source_bounds_items, tuple(ranges))
        )
    # One box per source box: its pieces merge into their hull.
    boxes: dict[RelationBounds, _CoordinateRelationPiece] = {}
    for piece in pieces:
        prior = boxes.get(piece.source_bounds_items)
        boxes[piece.source_bounds_items] = (
            piece
            if prior is None
            else _CoordinateRelationPiece(
                piece.source_bounds_items,
                tuple(
                    (axis, sympy.Min(begin, other_begin), sympy.Max(end, other_end), 1)
                    for (axis, begin, end, _step), (
                        _axis,
                        other_begin,
                        other_end,
                        _s,
                    ) in zip(prior.target_ranges, piece.target_ranges, strict=True)
                ),
            )
        )
    pieces = list(boxes.values())
    if rung == 2:
        if not pieces:
            return None
        box = []
        for i, axis in enumerate(producer_domain.axis_order):
            low = sympy.Min(*(p.target_ranges[i][1] for p in pieces))
            high = sympy.Max(*(p.target_ranges[i][2] for p in pieces))
            if not _is_provably_nonnegative(low, None):
                low = sympy.Max(0, low)
            if not _is_provably_nonnegative(producer_counts[axis] - high, None):
                high = sympy.Min(producer_counts[axis], high)
            box.append((axis, low, high, 1))
        box = tuple(box)
        coarse = CoordinateRelation(
            consumer_domain,
            producer_domain,
            (_CoordinateRelationPiece(_full_bounds(consumer_domain), box),),
        )
        keys = CoordinateRelation(
            producer_domain,
            consumer_domain,
            (_CoordinateRelationPiece(box, _full_bounds(consumer_domain)),),
        )
    else:
        coarse = CoordinateRelation(consumer_domain, producer_domain, tuple(pieces))
        keys = None
        if Incidence.from_fibers(coarse).keys_by_item is None:
            # The hull may cover part of a block a consumer coordinate steps
            # by: the whole block keeps keys (one per consumer task).
            coarse = CoordinateRelation(
                consumer_domain,
                producer_domain,
                tuple(
                    dataclasses.replace(
                        piece,
                        target_ranges=tuple(
                            _aligned_block(target_range, consumer_domain)
                            for target_range in piece.target_ranges
                        ),
                    )
                    for piece in pieces
                ),
            )
    if coarse == items and (keys is None or incidence.keys_by_item is not None):
        # No coarser relation, and no keys the relation lacks: no rung.  (A
        # constant box the relation is already, e.g. every consumer task
        # reading producers 0..9, has none of its own: its rung is its keys.)
        return None
    result = Incidence.from_fibers(coarse, keys_by_item=keys)
    return None if result.keys_by_item is None else result


def _aligned_block(
    target_range: tuple[int, sympy.Expr, sympy.Expr, int], domain: CoordinateDomain
) -> tuple[int, sympy.Expr, sympy.Expr, int]:
    """``[a x + b, a x + b + a)`` for a range ``[a x + b, a x + b + w)``,
    ``w <= a``, that one coordinate ``x`` of ``domain`` moves (else as is)."""
    axis, begin, end, step = target_range
    symbols = {coordinate_axis_symbol(a) for a in domain.axis_order}
    moving = begin.free_symbols & symbols
    if step != 1 or len(moving) != 1:
        return target_range
    (symbol,) = moving
    stride = sympy.expand(begin).coeff(symbol)
    width = end - begin  # pyrefly: ignore [unsupported-operation]
    if (
        not stride.is_Integer
        or symbol in sympy.expand(begin - stride * symbol).free_symbols
        or not width.is_Integer
        or not 0 < width <= stride
    ):
        return target_range
    return axis, begin, begin + stride, 1


def _interval_hull(
    first: tuple[sympy.Expr, sympy.Expr],
    second: tuple[sympy.Expr, sympy.Expr],
    prove_nonnegative: Callable[[sympy.Expr], bool] | None,
) -> tuple[sympy.Expr, sympy.Expr] | None:
    """Return the hull of two overlapping half-open intervals if it is provable."""

    def at_most(a: sympy.Expr, b: sympy.Expr) -> bool:
        # pyrefly: ignore [unsupported-operation]
        return _is_provably_nonnegative(b - a, prove_nonnegative)

    if not (at_most(first[0], second[1]) and at_most(second[0], first[1])):
        return None
    lows = ((first[0], second[0]), (second[0], first[0]))
    highs = ((first[1], second[1]), (second[1], first[1]))
    low = next((a for a, b in lows if at_most(a, b)), None)
    high = next((b for a, b in highs if at_most(a, b)), None)
    return None if low is None or high is None else (low, high)


@_memoized
def _rectangular_fiber_spec(
    relation: CoordinateRelation,
    *,
    prove_nonnegative: Callable[[sympy.Expr], bool] | None = None,
    allow_block_tail: bool = False,
) -> tuple[CoordinateRelation, RectangularFiberSpec | None]:
    """Normalize rectangular fibers and recognize their separable axes."""
    pieces = list(dict.fromkeys(relation.pieces))
    comparisons = 0
    while True:
        if not _relation_product_is_within_budget(len(pieces), len(pieces)):
            return relation, None
        replacement: tuple[int, int, _CoordinateRelationPiece] | None = None
        for (left_index, left), (right_index, right) in itertools.combinations(
            enumerate(pieces), 2
        ):
            comparisons += 1
            if comparisons > _MAX_RELATION_PRODUCT_STATES:
                return relation, None
            differing = tuple(
                index
                for index, pair in enumerate(
                    zip(left.target_ranges, right.target_ranges, strict=True)
                )
                if pair[0] != pair[1]
            )
            if (
                left.source_bounds_items != right.source_bounds_items
                or len(differing) != 1
            ):
                continue
            (index,) = differing
            axis, begin, end, step = left.target_ranges[index]
            other_axis, other_begin, other_end, other_step = right.target_ranges[index]
            if axis != other_axis or step != 1 or other_step != 1:
                continue
            # pyrefly: ignore [unsupported-operation]
            left_first = end - other_begin == 0
            # pyrefly: ignore [unsupported-operation]
            right_first = other_end - begin == 0
            hull = (begin, other_end) if left_first else (other_begin, end)
            if not (left_first or right_first):
                hull = _interval_hull(
                    (begin, end), (other_begin, other_end), prove_nonnegative
                )
            if hull is None or not all(
                _is_provably_nonnegative(width, prove_nonnegative)
                for width in (end - begin, other_end - other_begin)  # pyrefly: ignore [unsupported-operation]
            ):
                continue
            ranges = list(left.target_ranges)
            ranges[index] = (axis, *hull, 1)
            replacement = (
                left_index,
                right_index,
                _CoordinateRelationPiece(left.source_bounds_items, tuple(ranges)),
            )
            break
        if replacement is None:
            break
        left_index, right_index, merged = replacement
        pieces = [
            merged if index == left_index else piece
            for index, piece in enumerate(pieces)
            if index != right_index
        ]
    normalized = CoordinateRelation(
        relation.source_domain, relation.target_domain, tuple(pieces)
    )
    if (
        not normalized.source_domain.axis_order
        or len(normalized.pieces) != 1
        or normalized.pieces[0].source_bounds_items
        != _full_bounds(normalized.source_domain)
    ):
        return normalized, None
    (piece,) = normalized.pieces
    source_symbols = {
        coordinate_axis_symbol(axis): axis
        for axis in normalized.source_domain.axis_order
    }
    used_sources: set[int] = set()
    mappings, full_targets = [], []
    for target_axis, begin, end, step in piece.target_ranges:
        target_count = normalized.target_domain.axis_count_expressions[target_axis]
        if (
            step == 1
            and _is_provably_nonnegative(-begin, prove_nonnegative)
            and _is_provably_nonnegative(end - target_count, prove_nonnegative)
        ):
            full_targets.append(target_axis)
            continue
        interval = _single_axis_interval(begin, end, domain=normalized.source_domain)
        if interval is not None:
            source_axis, stride, offset, width = interval
            remaining = (
                target_count
                - width * normalized.source_domain.axis_count_expressions[source_axis]
            )
            if (
                step != 1
                or source_axis in used_sources
                or offset
                or width != stride
                or width <= 0
                or not _is_provably_nonnegative(remaining, None)
                or (not allow_block_tail and remaining != 0)
            ):
                return normalized, None
            used_sources.add(source_axis)
            mappings.append((source_axis, target_axis, "block", width))
            continue
        source_axes = tuple(source_symbols.keys() & begin.free_symbols)
        if (
            step != 1
            or end - begin != 1  # pyrefly: ignore [unsupported-operation]
            or len(source_axes) != 1
            or source_symbols[source_axes[0]] in used_sources
        ):
            return normalized, None
        source_symbol = source_axes[0]
        source_axis = source_symbols[source_symbol]
        quotient = _static_integer_quotient(begin)
        width = (
            1
            if begin - source_symbol == 0  # pyrefly: ignore [unsupported-operation]
            else (
                quotient[1]
                if quotient is not None and quotient[0] - source_symbol == 0  # pyrefly: ignore [unsupported-operation]
                else None
            )
        )
        if width is None or not _integer_partition_expressions_equal(
            normalized.source_domain.axis_count_expressions[source_axis],
            width * target_count,
        ):
            return normalized, None
        used_sources.add(source_axis)
        mappings.append((source_axis, target_axis, "quotient", width))
    return normalized, (tuple(mappings), tuple(full_targets))


@dataclasses.dataclass(frozen=True, init=False)
class KeyPartition:
    """A complete fine-to-coarse key partition with exact fiber counts."""

    fine_keys_by_coarse_key: CoordinateRelation
    coarse_key_by_fine_key: CoordinateRelation
    fine_key_count_by_coarse_key: CoordinateRelation

    def as_incidence(self, *, grouped_items: DenseTaskOrder | None = None) -> Incidence:
        """Return coarse keys and their fine members as one incidence."""
        return Incidence._from_constructed(
            self.fine_keys_by_coarse_key,
            keys_by_item=self.coarse_key_by_fine_key,
            count_by_key=self.fine_key_count_by_coarse_key,
            grouped_items=grouped_items,
        )

    def rekey_fine(self, fine_keys: Incidence) -> KeyPartition | None:
        """Pull a partition back through a total fine-key incidence."""
        reverse = fine_keys.reversed()
        if (
            reverse is None
            or fine_keys.items_by_key.target_domain
            != self.coarse_key_by_fine_key.source_domain
            or not fine_keys.items_by_key.is_total_function()
        ):
            return None
        composed = self.as_incidence().then(reverse)
        bijective = (
            _integer_partition_expressions_equal(
                fine_keys.items_by_key.source_domain.size_expr,
                fine_keys.items_by_key.target_domain.size_expr,
            )
            and reverse.items_by_key.is_total_function()
        )
        count = (
            self.fine_key_count_by_coarse_key
            if bijective
            else None
            if composed is None
            else composed.count_by_key
        )
        if composed is None or composed.keys_by_item is None or count is None:
            return None
        return KeyPartition._from_constructed(
            composed.items_by_key,
            composed.keys_by_item,
            count,
        )

    @classmethod
    def _from_constructed(
        cls,
        fine_keys_by_coarse_key: CoordinateRelation,
        coarse_key_by_fine_key: CoordinateRelation,
        fine_key_count_by_coarse_key: CoordinateRelation,
    ) -> KeyPartition:
        coarse_domain = fine_keys_by_coarse_key.source_domain
        fine_domain = fine_keys_by_coarse_key.target_domain
        if (
            coarse_key_by_fine_key.source_domain != fine_domain
            or coarse_key_by_fine_key.target_domain != coarse_domain
            or fine_key_count_by_coarse_key.source_domain != coarse_domain
            or len(fine_key_count_by_coarse_key.target_domain.axis_order) != 1
        ):
            raise ValueError("key partition requires complete compatible maps")
        result = object.__new__(cls)
        for name, value in (
            ("fine_keys_by_coarse_key", fine_keys_by_coarse_key),
            ("coarse_key_by_fine_key", coarse_key_by_fine_key),
            ("fine_key_count_by_coarse_key", fine_key_count_by_coarse_key),
        ):
            object.__setattr__(result, name, value)
        return result

    @classmethod
    def _rectangular(
        cls,
        fine_domain: CoordinateDomain,
        coarse_domain: CoordinateDomain,
        coarse_by_fine: CoordinateRelation,
        widths: dict[int, int],
        full_axes: frozenset[int],
        *,
        clipped_axes: frozenset[int],
        other_axes: tuple[int, ...] = (),
    ) -> KeyPartition:
        fine_counts = fine_domain.axis_count_expressions
        fine_by_coarse = CoordinateRelation(
            coarse_domain,
            fine_domain,
            (
                _CoordinateRelationPiece(
                    _full_bounds(coarse_domain),
                    # pyrefly: ignore [bad-argument-type]
                    tuple(
                        (axis, 0, fine_counts[axis], 1)
                        if axis in full_axes
                        else (
                            axis,
                            widths[axis] * coordinate_axis_symbol(axis),  # pyrefly: ignore [unsupported-operation]
                            widths[axis] * (coordinate_axis_symbol(axis) + 1),  # pyrefly: ignore [unsupported-operation]
                            1,
                        )
                        for axis in fine_domain.axis_order
                    ),
                ),
            ),
        )
        fiber = capacity = sympy.Integer(1)
        for axis, count in fine_domain.axis_counts_items:
            if axis in full_axes:
                factor = count
            else:
                # pyrefly: ignore [unsupported-operation]
                capacity *= widths[axis]
                factor = (
                    sympy.Min(
                        widths[axis],
                        count - widths[axis] * coordinate_axis_symbol(axis),  # pyrefly: ignore [unsupported-operation]
                    )
                    if axis in clipped_axes
                    else widths[axis]
                )
            # pyrefly: ignore [unsupported-operation]
            fiber *= factor
        capacity *= sympy.prod(fine_counts[axis] for axis in full_axes)
        count_axis = _next_axis(
            fine_domain.axis_order, coarse_domain.axis_order, other_axes
        )
        counts = _full_point_map(
            coarse_domain,
            CoordinateDomain.scalar(capacity + 1, axis=count_axis, kind="value"),
            (fiber,),
        )
        return cls._from_constructed(fine_by_coarse, coarse_by_fine, counts)

    @classmethod
    def projection(
        cls, fine_domain: CoordinateDomain, coarse_domain: CoordinateDomain
    ) -> KeyPartition | None:
        """Construct a coordinate projection and its complete fibers together."""
        coarse_by_fine = CoordinateRelation.projection(fine_domain, coarse_domain)
        if coarse_by_fine is None:
            return None
        coarse_axes = frozenset(coarse_domain.axis_order)
        return cls._rectangular(
            fine_domain,
            coarse_domain,
            coarse_by_fine,
            dict.fromkeys(coarse_axes, 1),
            frozenset(fine_domain.axis_order) - coarse_axes,
            clipped_axes=frozenset(),
        )

    @classmethod
    def contiguous_segments(
        cls,
        fine_domain: CoordinateDomain,
        coarse_domain: CoordinateDomain,
        segmented_axis: int,
        segments: tuple[tuple[int, int], ...],
    ) -> KeyPartition | None:
        """Construct a contiguous partition of one fine-domain axis."""
        try:
            coarse_stage, *coarse_outer = coarse_domain.axis_order
            segmented_extent = fine_domain.axis_counts[segmented_axis]
            stage_count = coarse_domain.axis_counts[coarse_stage]
        except (KeyError, ValueError):
            return None
        fine_outer = tuple(
            axis for axis in fine_domain.axis_order if axis != segmented_axis
        )
        if (
            not segments
            or segments[0][0] != 0
            or segments[-1][1] != segmented_extent
            or any(begin >= end for begin, end in segments)
            or any(left[1] != right[0] for left, right in itertools.pairwise(segments))
            or len(segments) != stage_count
            or len(fine_outer) != len(coarse_outer)
            or any(
                fine_domain.axis_count_expressions[fine_axis]
                != coarse_domain.axis_count_expressions[coarse_axis]
                for fine_axis, coarse_axis in zip(fine_outer, coarse_outer, strict=True)
            )
        ):
            return None
        coarse_counts = coarse_domain.axis_count_expressions
        fine_counts = fine_domain.axis_count_expressions
        outer_axes = dict(zip(fine_outer, coarse_outer, strict=True))

        def stage_bounds(stage: int) -> ConcreteRelationBounds:
            return tuple(
                (axis, stage, stage + 1, 1)
                if axis == coarse_stage
                else (axis, 0, coarse_counts[axis], 1)
                for axis in coarse_domain.axis_order
            )

        fine_by_coarse = CoordinateRelation(
            coarse_domain,
            fine_domain,
            tuple(
                _CoordinateRelationPiece(
                    stage_bounds(stage),
                    # pyrefly: ignore [bad-argument-type]
                    tuple(
                        (axis, begin, end, 1)
                        if axis == segmented_axis
                        else (
                            axis,
                            coordinate_axis_symbol(outer_axes[axis]),
                            coordinate_axis_symbol(outer_axes[axis]) + 1,  # pyrefly: ignore [unsupported-operation]
                            1,
                        )
                        for axis in fine_domain.axis_order
                    ),
                )
                for stage, (begin, end) in enumerate(segments)
            ),
        )
        coarse_by_fine = CoordinateRelation.point_map(
            fine_domain,
            coarse_domain,
            # pyrefly: ignore [bad-argument-type]
            tuple(
                (
                    tuple(
                        (axis, begin, end, 1)
                        if axis == segmented_axis
                        else (axis, 0, fine_counts[axis], 1)
                        for axis in fine_domain.axis_order
                    ),
                    (stage, *(coordinate_axis_symbol(axis) for axis in fine_outer)),
                )
                for stage, (begin, end) in enumerate(segments)
            ),
        )
        count_axis = _next_axis(fine_domain.axis_order, coarse_domain.axis_order)
        counts = CoordinateRelation.point_map(
            coarse_domain,
            CoordinateDomain.scalar(
                max(end - begin for begin, end in segments) + 1,
                axis=count_axis,
                kind="value",
            ),
            # pyrefly: ignore [bad-argument-type]
            tuple(
                (stage_bounds(stage), (end - begin,))
                for stage, (begin, end) in enumerate(segments)
            ),
        )
        return cls._from_constructed(fine_by_coarse, coarse_by_fine, counts)

    @classmethod
    def from_fixed_width_publication(
        cls, publication: CoordinateRelation
    ) -> tuple[KeyPartition, Incidence] | None:
        """Construct a fixed-width key quotient with exact clipped-tail counts."""
        publication, structure = _rectangular_fiber_spec(
            publication, allow_block_tail=True
        )
        if structure is None:
            return None
        mappings, full_axes = structure
        if not mappings:
            return None
        producer, fine = publication.source_domain, publication.target_domain
        fine_counts = fine.axis_count_expressions
        axes = tuple(target for _source, target, _mode, _width in mappings)
        partition_widths = {
            target: width if mode == "block" else 1
            for _source, target, mode, width in mappings
        }
        coarse = CoordinateDomain(
            axes,
            tuple(
                (axis, _ceil_div(fine_counts[axis], partition_widths[axis]))
                for axis in axes
            ),
            kind="event",
            identity=fine.identity,
            _allow_empty=any(fine_counts[axis].is_zero is True for axis in axes),
        )
        coarse_by_fine = _full_point_map(
            fine,
            coarse,
            # pyrefly: ignore [bad-argument-type]
            tuple(
                FloorDiv(coordinate_axis_symbol(axis), partition_widths[axis])
                for axis in axes
            ),
        )
        partition = cls._rectangular(
            fine,
            coarse,
            coarse_by_fine,
            partition_widths,
            frozenset(full_axes),
            clipped_axes=frozenset(axes) - frozenset(full_axes),
            other_axes=producer.axis_order,
        )
        source_axes = tuple(source for source, _target, _mode, _width in mappings)
        producer_keys = CoordinateDomain(
            source_axes,
            tuple(
                (source, coarse.axis_count_expressions[target])
                for source, target, _mode, _width in mappings
            ),
            kind="event",
            identity=coarse.identity,
            _allow_empty=coarse._allow_empty,
        )
        producer_key_by_item = _full_point_map(
            producer,
            producer_keys,
            # pyrefly: ignore [bad-argument-type]
            tuple(
                coordinate_axis_symbol(source)
                if mode == "block"
                else FloorDiv(coordinate_axis_symbol(source), width)
                for source, _target, mode, width in mappings
            ),
        )
        producer_partition = cls._rectangular(
            producer,
            producer_keys,
            producer_key_by_item,
            {
                source: 1 if mode == "block" else width
                for source, _target, mode, width in mappings
            },
            frozenset(producer.axis_order) - frozenset(source_axes),
            clipped_axes=frozenset(
                source for source, _target, mode, _width in mappings if mode == "block"
            ),
            other_axes=fine.axis_order,
        )
        incidence = producer_partition.as_incidence().rename_domains(coarse, producer)
        return None if incidence is None else (partition, incidence)


def _in_domain_point_support(
    piece: _CoordinateRelationPiece,
    source_domain: CoordinateDomain,
    target_domain: CoordinateDomain,
) -> ConcreteRelationBounds | None:
    """Tighten a point-map guard by its affine target-domain bounds."""
    try:
        target_counts = target_domain.axis_counts
    except ValueError:
        return None
    bounds = {
        axis: [begin, end, step] for axis, begin, end, step in piece.source_bounds_items
    }
    for target_axis, begin, end, step in piece.target_ranges:
        # pyrefly: ignore [unsupported-operation]
        if step != 1 or end - begin != 1:
            return None
        if not begin.free_symbols:
            if not isinstance(begin, sympy.Integer):
                return None
            if not 0 <= int(begin) < target_counts[target_axis]:
                first_axis = source_domain.axis_order[0]
                bounds[first_axis][1] = bounds[first_axis][0]
            continue
        value_bounds = _logical_expression_bounds(
            begin,
            domain=source_domain,
            # pyrefly: ignore [bad-argument-type]
            source_bounds=tuple((axis, *values) for axis, values in bounds.items()),
        )
        if (
            value_bounds is not None
            and _is_provably_nonnegative(value_bounds[0], None)
            and _is_provably_nonnegative(
                target_counts[target_axis] - value_bounds[1] - 1,  # pyrefly: ignore [unsupported-operation]
                None,  # pyrefly: ignore [unsupported-operation]
            )
        ):
            continue
        preimage = _point_expression_preimage(
            begin,
            lower=0,
            upper=target_counts[target_axis],
            domain=source_domain,
        )
        if preimage is True:
            continue
        if preimage is False:
            first_axis = source_domain.axis_order[0]
            bounds[first_axis][1] = bounds[first_axis][0]
            continue
        if preimage is None:
            return None
        source_axis, lower, upper, preimage_step = preimage
        source_begin, source_end, source_step = bounds[source_axis]
        lower, upper = max(source_begin, lower), min(source_end, upper)
        period = math.lcm(source_step, preimage_step)
        if period > _MAX_RELATION_PRODUCT_STATES:
            return None
        first = next(
            (
                value
                for value in range(lower, min(upper, lower + period))
                if (value - source_begin) % source_step == 0
                and (value - preimage[1]) % preimage_step == 0
            ),
            upper,
        )
        bounds[source_axis] = [first, upper, period]
    # pyrefly: ignore [bad-return]
    return tuple((axis, *bounds[axis]) for axis in source_domain.axis_order)


def _separable_converse(relation: CoordinateRelation) -> CoordinateRelation | None:
    """The converse of pieces whose every target bound is a box no source
    coordinate moves or a function of source coordinates of its own that
    inverts (_factor_inverse): such a piece pairs its source box with its
    target box and each function's arguments with its image, so the converse
    piece swaps them (else None)."""
    source = relation.source_domain
    coordinates = {coordinate_axis_symbol(axis): axis for axis in source.axis_order}
    pieces = []
    for piece in relation.pieces:
        preimage: dict[int, tuple[sympy.Expr, sympy.Expr, int]] = {
            axis: (sympy.sympify(begin), sympy.sympify(end), step)
            for axis, begin, end, step in piece.source_bounds_items
        }
        used: set[int] = set()
        image: list[tuple[int, sympy.Expr, sympy.Expr, int]] = []
        for axis, begin, end, step in piece.target_ranges:
            begin, end = sympy.sympify(begin), sympy.sympify(end)
            moving = (begin.free_symbols | end.free_symbols) & coordinates.keys()
            if not moving:
                image.append((axis, begin, end, step))
                continue
            arguments = {coordinates[symbol] for symbol in moving}
            inverse = (
                None
                if arguments & used or step != 1
                else _factor_inverse(
                    begin,
                    end - begin,  # pyrefly: ignore [unsupported-operation]
                    {argument: preimage[argument] for argument in arguments},
                    coordinate_axis_symbol(axis),
                    source,
                )
            )
            if inverse is None:
                return None
            used |= arguments
            (low, high), points = inverse
            image.append((axis, low, high, 1))
            preimage.update(points)
        pieces.append(
            _CoordinateRelationPiece(
                tuple(image), tuple((axis, *preimage[axis]) for axis in preimage)
            )
        )
    return CoordinateRelation(relation.target_domain, source, tuple(pieces))


def _factor_inverse(
    begin: sympy.Expr,
    width: sympy.Expr,
    bounds: dict[int, tuple[sympy.Expr, sympy.Expr, int]],
    target: sympy.Symbol,
    domain: CoordinateDomain,
) -> (
    tuple[tuple[sympy.Expr, sympy.Expr], dict[int, tuple[sympy.Expr, sympy.Expr, int]]]
    | None
):
    """The image of a target range ``[begin, begin + width)`` over the unit-step
    ``bounds`` of its arguments, and each argument's range for target
    coordinate ``target``, when the range inverts: a dense mixed radix
    ``x_1 + n_1 x_2 + ... + c`` (every argument but the outermost over
    ``[0, n_i)``; a shift is one argument) or a quotient ``x // d + c``, both
    of width 1 (else None)."""
    if width != 1 or any(step != 1 for _low, _high, step in bounds.values()):
        return None
    affine = _static_affine_coefficients(begin, domain=domain)
    if affine is not None:
        # A dense mixed radix: the arguments are the digits of target - c.
        coefficients, offset = affine
        order = sorted((coefficients[axis], axis) for axis in bounds)
        strides: list[sympy.Expr] = [sympy.Integer(1)]
        for _c, axis in order[:-1]:
            # pyrefly: ignore [unsupported-operation]
            strides.append(strides[-1] * bounds[axis][1])
        if any(
            coefficient != stride or (axis != order[-1][1] and bounds[axis][0] != 0)
            for (coefficient, axis), stride in zip(order, strides, strict=True)
        ):
            return None
        outer_coefficient, outer = order[-1]
        low, high, _step = bounds[outer]
        # pyrefly: ignore [unsupported-operation]
        digits = target - offset
        points = {
            axis: (
                digit := cast(
                    "sympy.Expr",
                    sympy.Mod(FloorDiv(digits, coefficient), bounds[axis][1]),
                ),
                # pyrefly: ignore [unsupported-operation]
                digit + 1,
                1,
            )
            for coefficient, axis in order[:-1]
        }
        outer_digit = cast("sympy.Expr", FloorDiv(digits, outer_coefficient))
        # pyrefly: ignore [unsupported-operation]
        points[outer] = (outer_digit, outer_digit + 1, 1)
        return (
            # pyrefly: ignore [unsupported-operation]
            offset + outer_coefficient * low,
            # pyrefly: ignore [unsupported-operation]
            offset + outer_coefficient * high,
        ), points
    offset, quotient = begin.as_independent(*begin.free_symbols, as_Add=True)
    if (
        quotient.func is not FloorDiv
        or len(bounds) != 1
        or quotient.args[0] != coordinate_axis_symbol(next(iter(bounds)))
        or not quotient.args[1].is_Integer
        # pyrefly: ignore [unsupported-operation]
        or quotient.args[1] <= 0
        or offset.free_symbols
    ):
        return None
    # A quotient: the arguments of one target form a block of d.
    ((axis, (low, high, _step)),) = bounds.items()
    divisor = quotient.args[1]
    # pyrefly: ignore [unsupported-operation]
    first = divisor * (target - offset)
    return (
        # pyrefly: ignore [unsupported-operation]
        cast("sympy.Expr", FloorDiv(low, divisor)) + offset,
        # pyrefly: ignore [unsupported-operation]
        FloorDiv(high - 1, divisor) + offset + 1,
    ), {axis: (sympy.Max(low, first), sympy.Min(high, first + divisor), 1)}


def _source_bounds_are_disjoint(
    left: ConcreteRelationBounds,
    right: ConcreteRelationBounds,
) -> bool:
    """Prove two concrete strided source bounds have no common point."""
    for lhs, rhs in zip(left, right, strict=True):
        left_axis, left_begin, left_end, left_step = lhs
        right_axis, right_begin, right_end, right_step = rhs
        if (
            left_axis != right_axis
            or max(left_begin, right_begin) >= min(left_end, right_end)
            or (right_begin - left_begin) % math.gcd(left_step, right_step)
        ):
            return True
    return False


def _source_boxes_partition_domain(
    boxes: tuple[ConcreteRelationBounds, ...],
    domain: CoordinateDomain,
) -> bool:
    """Prove that distinct concrete boxes partition a finite domain."""
    if not boxes or not _relation_product_is_within_budget(len(boxes), len(boxes)):
        return False
    if boxes == (_full_bounds(domain),):
        return True
    try:
        counts = domain.axis_counts
    except ValueError:
        return False
    if any(
        tuple(axis for axis, _begin, _end, _step in box) != domain.axis_order
        or any(
            step <= 0 or begin < 0 or end > counts[axis] or begin >= end
            for axis, begin, end, step in box
        )
        for box in boxes
    ) or any(
        not _source_bounds_are_disjoint(*pair)
        for pair in itertools.combinations(boxes, 2)
    ):
        return False
    return (
        sum(
            math.prod(_ceil_div(end - begin, step) for _axis, begin, end, step in box)  # pyrefly: ignore [no-matching-overload]
            for box in boxes
        )
        == domain.size
    )


@_memoized
def _key_major_order(
    items: CoordinateRelation,
    keys: CoordinateRelation | None,
    counts: CoordinateRelation | None,
    structure: RectangularFiberSpec | None,
) -> tuple[int | None, DenseTaskOrder | None]:
    """Construct an order for a separable layout or regular scalar spans."""
    if not items.pieces or any(
        not _target_ranges_are_valid(
            piece.target_ranges,
            source_domain=items.source_domain,
            source_bounds=piece.source_bounds_items,
            target_domain=items.target_domain,
            clipped=False,
        )
        for piece in items.pieces
    ):
        return None, None
    key_domain, item_domain = items.source_domain, items.target_domain
    count_bounds = None if counts is None else counts.value_bounds()
    if structure is not None and count_bounds is not None:
        mappings, full_axes = structure
        by_key = {source: (target, width) for source, target, _mode, width in mappings}
        if set(by_key) == set(key_domain.axis_order) and (
            len(key_domain.axis_order) == 1
            or all(width == 1 for _target, width in by_key.values())
        ):
            order = (*full_axes, *(by_key[axis][0] for axis in key_domain.axis_order))
            fiber_size = count_bounds[0]
            if (
                count_bounds[0] == count_bounds[1]
                and _integer_partition_expressions_equal(
                    fiber_size * key_domain.size_expr,  # pyrefly: ignore [unsupported-operation]
                    item_domain.size_expr,  # pyrefly: ignore [unsupported-operation]
                )
                and set(order) == set(item_domain.axis_order)
            ):
                return fiber_size, DenseTaskOrder.from_pid(item_domain, order)
    if (
        counts is not None
        and keys is not None
        and len(key_domain.axis_order) == 1
        and len(item_domain.axis_order) == 1
        and _scalar_relation_is_nondecreasing(keys)
    ):
        return None, DenseTaskOrder.from_pid(item_domain, item_domain.axis_order)
    if len(key_domain.axis_order) != 1 or len(item_domain.axis_order) != 1:
        key_order = DenseTaskOrder.from_pid(key_domain, key_domain.axis_order)
        item_order = DenseTaskOrder.from_pid(item_domain, item_domain.axis_order)
        if key_order is None or item_order is None:
            return None, None
        scalar_items = key_order.tasks_by_ordinal.then(items)
        scalar_items = (
            None
            if scalar_items is None
            else _linearize_fibers(scalar_items, item_order.ordinal_by_task)
        )
        scalar_keys = None if keys is None else item_order.tasks_by_ordinal.then(keys)
        scalar_keys = (
            None if scalar_keys is None else scalar_keys.then(key_order.ordinal_by_task)
        )
        scalar_counts = (
            None if counts is None else key_order.tasks_by_ordinal.then(counts)
        )
        if scalar_items is None:
            return None, None
        fiber_size, grouped = _key_major_order(
            scalar_items, scalar_keys, scalar_counts, None
        )
        if grouped is None:
            return fiber_size, None
        tasks = grouped.tasks_by_ordinal.then(item_order.tasks_by_ordinal)
        inverse = item_order.ordinal_by_task.then(grouped.ordinal_by_task)
        return (
            (fiber_size, None)
            if tasks is None or inverse is None
            else (fiber_size, DenseTaskOrder._from_constructed(tasks, inverse))
        )
    (key_axis,), (item_axis,) = key_domain.axis_order, item_domain.axis_order
    key_symbol = coordinate_axis_symbol(key_axis)
    source_bounds = _full_bounds(key_domain)
    if any(piece.source_bounds_items != source_bounds for piece in items.pieces):
        return None, None
    ranges = []
    for piece in items.pieces:
        if len(piece.target_ranges) != 1:
            return None, None
        _axis, begin, end, step = piece.target_ranges[0]
        ranges.append((begin, end, step))
    base = ranges[0][0]
    spans = []
    for begin, end, step in ranges:
        # pyrefly: ignore [unsupported-operation]
        offset = begin - base
        # pyrefly: ignore [unsupported-operation]
        count = _ceil_div(end - begin, step)
        if (
            step <= 0
            or not isinstance(offset, sympy.Integer)
            or not isinstance(count, sympy.Integer)
            or count <= 0
        ):
            return None, None
        spans.append((int(offset), int(count), step))
    spans.sort()
    span_width, item_step = spans[0][1:]
    segment_stride = 0 if len(spans) == 1 else spans[1][0] - spans[0][0]
    if any(
        count != span_width or step != item_step for _offset, count, step in spans
    ) or (
        len(spans) > 1
        and (
            segment_stride <= (span_width - 1) * item_step
            or any(
                right[0] - left[0] != segment_stride
                for left, right in itertools.pairwise(spans)
            )
        )
    ):
        return None, None
    fiber_size = len(spans) * span_width
    if not _integer_partition_expressions_equal(
        # pyrefly: ignore [unsupported-operation]
        fiber_size * key_domain.size_expr,
        item_domain.size_expr,
    ):
        return fiber_size, None
    try:
        _ = key_domain.size, item_domain.size
    except ValueError:
        return fiber_size, None
    if keys is None or not keys.is_total_function():
        return fiber_size, None
    # pyrefly: ignore [unsupported-operation]
    begin = base + spans[0][0]
    segment_count = len(spans)
    grouped_domain = CoordinateDomain.scalar(
        item_domain.size,
        axis=_next_axis(key_domain.axis_order, item_domain.axis_order),
        kind="task_order",
        identity=item_domain.identity,
    )
    grouped_axis = grouped_domain.axis_order[0]
    grouped_symbol = coordinate_axis_symbol(grouped_axis)
    key = FloorDiv(grouped_symbol, fiber_size)
    # pyrefly: ignore [unsupported-operation]
    local = grouped_symbol - fiber_size * key
    segment = FloorDiv(local, span_width) if segment_count > 1 else 0
    value = (
        begin.xreplace({key_symbol: key})
        # pyrefly: ignore [unsupported-operation]
        + segment_stride * segment
        + item_step * (local - span_width * segment)  # pyrefly: ignore [unsupported-operation]
    )
    tasks = _full_point_map(grouped_domain, item_domain, (value,))
    item = coordinate_axis_symbol(item_axis)
    inverse_specs = []
    for piece in keys.pieces:
        key = _scalar_point_expression(piece)
        if key is None:
            return fiber_size, None
        delta = item - begin.xreplace({key_symbol: key})
        segment = FloorDiv(delta, segment_stride) if segment_count > 1 else 0
        # pyrefly: ignore [unsupported-operation]
        within_delta = delta - segment * segment_stride
        within = within_delta if item_step == 1 else FloorDiv(within_delta, item_step)
        # pyrefly: ignore [unsupported-operation]
        local = segment * span_width + within
        inverse_specs.append(
            (
                piece.source_bounds_items,
                (
                    _simplify_logical_expression(
                        # pyrefly: ignore [unsupported-operation]
                        key * fiber_size + local,
                        domain=item_domain,
                        source_bounds=piece.source_bounds_items,
                    ),
                ),
            )
        )
    inverse = CoordinateRelation.point_map(
        item_domain, grouped_domain, tuple(dict.fromkeys(inverse_specs))
    )
    return fiber_size, DenseTaskOrder._from_constructed(tasks, inverse)


def _source_box_covers(
    outer: ConcreteRelationBounds,
    inner: ConcreteRelationBounds,
) -> bool:
    """Return whether one unit-stride source box contains another."""
    return all(
        outer_axis == inner_axis
        and outer_step == inner_step == 1
        and outer_begin <= inner_begin
        and inner_end <= outer_end
        for (
            outer_axis,
            outer_begin,
            outer_end,
            outer_step,
        ), (
            inner_axis,
            inner_begin,
            inner_end,
            inner_step,
        ) in zip(outer, inner, strict=True)
    )


def _box_extrema(
    expression: sympy.Expr, domain: CoordinateDomain, bounds: ConcreteRelationBounds
) -> tuple[int, int] | None:
    """Integer bounds on an expression over a unit-stride box of ``domain``
    (``_logical_expression_bounds``); a Min (Max) plus a term first takes the
    term inside, so its least (greatest) value stays exact."""
    expression = sympy.expand(expression)
    lattice = (sympy.Min, SymbolicMin, sympy.Max, SymbolicMax)
    terms = [term for term in sympy.Add.make_args(expression) if term.func in lattice]
    if isinstance(expression, sympy.Add) and len(terms) == 1:
        rest = expression - terms[0]  # pyrefly: ignore[unsupported-operation]
        expression = cast(
            "sympy.Expr",
            terms[0].func(*(argument + rest for argument in terms[0].args)),
        )
    result = _logical_expression_bounds(expression, domain, bounds)
    if result is None or not all(isinstance(value, sympy.Integer) for value in result):
        return None
    return int(result[0]), int(result[1])


def _max_by_source_cell(
    relation: CoordinateRelation,
    value_domain: CoordinateDomain,
    maximum: Callable[[_CoordinateRelationPiece, ConcreteRelationBounds], object],
) -> CoordinateRelation | None:
    """Per source cell (``_relation_source_cells``), the largest of the values
    ``maximum`` gives the pieces covering it, as a point relation into the
    one-axis ``value_domain`` (None: a cell or a piece with no value)."""
    cells = _relation_source_cells(relation)
    if cells is None:
        return None
    (value_axis,) = value_domain.axis_order
    result = []
    for bounds in cells:
        maxima = [
            maximum(piece, bounds)
            for piece in relation.pieces
            if _source_box_covers(piece.source_bounds_items, bounds)
        ]
        if any(value is None for value in maxima):
            return None
        # Every cell has a covering piece (``_relation_source_cells``).
        value = sympy.Max(*maxima)
        result.append(
            _CoordinateRelationPiece(
                # pyrefly: ignore [unsupported-operation]
                bounds,
                # pyrefly: ignore [unsupported-operation]
                ((value_axis, value, value + 1, 1),),
            )
        )
    return CoordinateRelation(relation.source_domain, value_domain, tuple(result))


def _relation_source_cells(
    relation: CoordinateRelation,
    *,
    include_domain: bool = False,
) -> tuple[ConcreteRelationBounds, ...] | None:
    """Partition source space at relation-piece boundaries without enumeration."""
    if any(
        step != 1
        for piece in relation.pieces
        for _axis, _begin, _end, step in piece.source_bounds_items
    ):
        return None
    cuts: dict[int, set[int]] = {
        axis: ({0, count} if include_domain else set())
        for axis, count in relation.source_domain.axis_counts_items
    }
    for piece in relation.pieces:
        for axis, begin, end, _step in piece.source_bounds_items:
            cuts[axis].update((begin, end))
    if any(len(axis_cuts) < 2 for axis_cuts in cuts.values()):
        return ()
    intervals = tuple(
        tuple(
            (axis, begin, end, 1)
            for begin, end in itertools.pairwise(sorted(cuts[axis]))
            if begin < end
        )
        for axis in relation.source_domain.axis_order
    )
    sizes = tuple(map(len, intervals))
    if (
        not _relation_product_is_within_budget(*sizes)
        or math.prod(sizes) > _MAX_RELATION_PIECES
    ):
        return None
    return tuple(
        tuple(cell)
        for cell in itertools.product(*intervals)
        if any(
            _source_box_covers(piece.source_bounds_items, tuple(cell))
            for piece in relation.pieces
        )
        or include_domain
    )


def _logical_expression_bounds(
    expression: sympy.Expr,
    domain: CoordinateDomain,
    source_bounds: RelationBounds,
) -> tuple[sympy.Expr, sympy.Expr] | None:
    return _analyze_integer_expression(expression, domain, source_bounds)[1]


def _simplify_logical_expression(
    expression: sympy.Expr,
    domain: CoordinateDomain,
    source_bounds: ConcreteRelationBounds,
) -> sympy.Expr:
    return _analyze_integer_expression(expression, domain, source_bounds, True)[0]


def _target_ranges_are_valid(
    target_ranges: TargetRanges,
    *,
    source_domain: CoordinateDomain,
    source_bounds: ConcreteRelationBounds,
    target_domain: CoordinateDomain,
    clipped: bool,
) -> bool:
    for axis, begin, end, step in target_ranges:
        if step <= 0 or (clipped and step != 1):
            return False
        # pyrefly: ignore [unsupported-operation]
        count = _ceil_div(end - begin, step)
        bounds = tuple(
            _logical_expression_bounds(
                expression, domain=source_domain, source_bounds=source_bounds
            )
            for expression in (
                (begin, end, end - begin)  # pyrefly: ignore[unsupported-operation]
                if clipped
                else (begin, count, begin + (count - 1) * step)  # pyrefly: ignore [unsupported-operation]
            )
        )
        if None in bounds:
            return False
        first, middle, last = cast("tuple[tuple[sympy.Expr, sympy.Expr], ...]", bounds)
        checks = (
            (
                target_domain.axis_count_expressions[axis] - 1 - first[1],
                middle[0] - 1,  # pyrefly: ignore [unsupported-operation]
                last[0] - 1,  # pyrefly: ignore [unsupported-operation]
            )
            if clipped
            else (
                first[0],
                middle[0] - 1,  # pyrefly: ignore [unsupported-operation]
                target_domain.axis_count_expressions[axis] - 1 - last[1],
            )
        )
        if not all(_is_provably_nonnegative(value, None) for value in checks):
            return False
    return True


@_memoized
def _relation_piece_covers(
    available: _CoordinateRelationPiece,
    required: _CoordinateRelationPiece,
    *,
    target_domain: CoordinateDomain,
) -> bool:
    available_bounds = {
        axis: (begin, end, step)
        for axis, begin, end, step in available.source_bounds_items
    }
    for axis, begin, end, step in required.source_bounds_items:
        available_begin, available_end, available_step = available_bounds[axis]
        if (
            available_begin > begin
            or available_end < end
            or (
                available_step != 1
                and (
                    step % available_step != 0
                    or (begin - available_begin) % available_step != 0
                )
            )
        ):
            return False

    available_ranges = {
        axis: (begin, end, step) for axis, begin, end, step in available.target_ranges
    }
    for axis, begin, end, step in required.target_ranges:
        available_begin, available_end, available_step = available_ranges[axis]
        if available_step != 1:
            phase = begin - available_begin  # pyrefly: ignore[unsupported-operation]
            if step % available_step != 0 or sympy.Mod(phase, available_step) != 0:
                return False
        if (
            available_begin == 0
            and available_end - target_domain.axis_count_expressions[axis] == 0
        ):
            continue
        begin_delta = begin - available_begin  # pyrefly: ignore[unsupported-operation]
        end_delta = available_end - end  # pyrefly: ignore[unsupported-operation]
        if (
            begin_delta.is_nonnegative is not True
            or end_delta.is_nonnegative is not True
        ):
            return False
    return True


def _single_axis_interval(
    begin: sympy.Expr,
    end: sympy.Expr,
    *,
    domain: CoordinateDomain,
) -> tuple[int, int, int, int] | None:
    """Recognize ``[stride * axis + offset, ... + width)`` exactly."""
    affine = _static_affine_coefficients(begin, domain=domain)
    width_expression = end - begin  # pyrefly: ignore[unsupported-operation]
    if (
        affine is None
        or width_expression.free_symbols
        or width_expression.is_integer is not True
    ):
        return None
    coefficients, offset = affine
    varying = tuple((axis, value) for axis, value in coefficients.items() if value)
    if len(varying) != 1:
        return None
    axis, stride = varying[0]
    width = int(width_expression)
    return (axis, stride, offset, width) if width > 0 else None


def _static_affine_coefficients(
    expression: sympy.Expr,
    *,
    domain: CoordinateDomain,
) -> tuple[dict[int, int], int] | None:
    """Return nonnegative static coefficients for one affine expression."""
    expanded = sympy.expand(expression)
    remainder = expanded
    coefficients: dict[int, int] = {}
    for axis in domain.axis_order:
        symbol = coordinate_axis_symbol(axis)
        coefficient = expanded.coeff(symbol)
        if coefficient.free_symbols or coefficient.is_integer is not True:
            return None
        value = int(coefficient)
        if value < 0:
            return None
        coefficients[axis] = value
        remainder -= coefficient * symbol  # pyrefly: ignore[unsupported-operation]
    if remainder.free_symbols or remainder.is_integer is not True:
        return None
    return coefficients, int(remainder)


def _linearize_fibers(
    incidence: CoordinateRelation,
    ordinal_by_item: CoordinateRelation,
) -> CoordinateRelation | None:
    """Map rectangular item fibers through a dense affine ordinal codec."""
    if (
        incidence.target_domain != ordinal_by_item.source_domain
        or len(ordinal_by_item.target_domain.axis_order) != 1
        or len(ordinal_by_item.pieces) != 1
    ):
        return None
    order_piece = ordinal_by_item.pieces[0]
    if (
        order_piece.source_bounds_items != _full_bounds(incidence.target_domain)
        or len(order_piece.target_ranges) != 1
    ):
        return None
    target_axis, expression, end, step = order_piece.target_ranges[0]
    affine = _static_affine_coefficients(expression, domain=incidence.target_domain)
    # pyrefly: ignore [unsupported-operation]
    if step != 1 or end - expression != 1 or affine is None:
        return None
    coefficients, offset = affine
    pieces = []
    for piece in incidence.pieces:
        start = sympy.Integer(offset)
        ranked = []
        for axis, begin, stop, axis_step in piece.target_ranges:
            # pyrefly: ignore [unsupported-operation]
            extent = _ceil_div(stop - begin, axis_step)
            if (
                extent.free_symbols
                or not isinstance(extent, sympy.Integer)
                or extent <= 0
            ):
                return None
            ranked.append((coefficients[axis], axis_step, int(extent), begin))
            # pyrefly: ignore [unsupported-operation]
            start += coefficients[axis] * begin
        varying = sorted(
            (coefficient * axis_step, extent)
            for coefficient, axis_step, extent, _begin in ranked
            if extent > 1
        )
        output_step = varying[0][0] if varying else 1
        if output_step <= 0:
            return None
        span = output_step
        for actual_stride, extent in varying:
            if actual_stride != span:
                return None
            span *= extent
        pieces.append(
            _CoordinateRelationPiece(
                piece.source_bounds_items,
                (
                    (
                        target_axis,
                        start,
                        start + span,
                        output_step,
                    ),
                ),
            )
        )
    return CoordinateRelation(
        incidence.source_domain, ordinal_by_item.target_domain, tuple(pieces)
    )


def _single_axis_floor_point(
    expression: sympy.Expr,
    *,
    domain: CoordinateDomain,
) -> tuple[int, int, int, int, int] | None:
    """Recognize ``floor((a * axis + b) / d) + c`` point mappings."""
    source_symbols = {coordinate_axis_symbol(axis): axis for axis in domain.axis_order}
    if len(expression.free_symbols) != 1:
        return None
    (symbol,) = expression.free_symbols
    # pyrefly: ignore [bad-argument-type]
    axis = source_symbols.get(symbol)
    if axis is None:
        return None
    floor_terms = tuple(
        term
        for term in sympy.Add.make_args(expression)
        if term.func in (sympy.floor, FloorDiv)
    )
    if len(floor_terms) != 1:
        return None
    (floor_term,) = floor_terms
    quotient = _static_integer_quotient(cast("sympy.Expr", floor_term))
    affine = (
        None
        if quotient is None
        else _static_affine_coefficients(quotient[0], domain=domain)
    )
    output_offset = expression - floor_term  # pyrefly: ignore [unsupported-operation]
    if (
        quotient is None
        or affine is None
        or output_offset.free_symbols
        or output_offset.is_integer is not True
    ):
        return None
    coefficients, offset = affine
    varying = tuple((key, value) for key, value in coefficients.items() if value)
    if len(varying) != 1 or varying[0][0] != axis:
        return None
    return axis, varying[0][1], offset, quotient[1], int(output_offset)


def _point_expression_preimage(
    expression: sympy.Expr,
    *,
    lower: int,
    upper: int,
    domain: CoordinateDomain,
) -> tuple[int, int, int, int] | bool | None:
    """Invert one point expression over a constant half-open target interval."""
    if not expression.free_symbols:
        if expression.is_integer is not True:  # pyrefly: ignore[missing-attribute]
            return None
        return lower <= int(expression) < upper
    if isinstance(expression, sympy.Mod) and upper == lower + 1:
        dividend, modulus = expression.args
        affine = _single_axis_interval(
            # pyrefly: ignore [bad-argument-type]
            dividend,
            # pyrefly: ignore [bad-argument-type, unsupported-operation]
            dividend + 1,
            domain=domain,  # pyrefly: ignore[unsupported-operation]
        )
        if (
            isinstance(modulus, sympy.Integer)
            and modulus > 0
            and affine is not None
            and affine[1] == affine[3] == 1
        ):
            axis, _stride, offset, _width = affine
            residue = (lower - offset) % int(modulus)
            try:
                extent = domain.axis_counts[axis]
            except ValueError:
                return None
            return axis, residue, extent, int(modulus)
    if len(expression.free_symbols) == 1:
        (symbol,) = expression.free_symbols
        axis = next(
            (
                axis
                for axis in domain.axis_order
                if coordinate_axis_symbol(axis) == symbol
            ),
            None,
        )
        coefficient = sympy.expand(expression).coeff(symbol)
        offset = expression - coefficient * symbol
        if (
            axis is not None
            and coefficient.is_integer is True
            and not coefficient.free_symbols
            and coefficient.is_negative is True
            and offset.is_integer is True
            and not offset.free_symbols
        ):
            stride = -int(coefficient)
            constant = int(offset)
            # pyrefly: ignore [bad-return]
            return (
                axis,
                _ceil_div(constant - upper + 1, stride),
                (constant - lower) // stride + 1,
                1,
            )
    affine = _single_axis_interval(
        expression,
        expression + 1,  # pyrefly: ignore[unsupported-operation]
        domain=domain,
    )
    if affine is not None:
        axis, stride, offset, _width = affine
        # pyrefly: ignore [bad-return]
        return (
            axis,
            _ceil_div(lower - offset, stride),
            _ceil_div(upper - offset, stride),
            1,
        )
    floor_point = _single_axis_floor_point(
        expression,
        domain=domain,
    )
    if floor_point is None:
        return None
    axis, stride, offset, divisor, output_offset = floor_point
    # pyrefly: ignore [bad-return]
    return (
        axis,
        _ceil_div(divisor * (lower - output_offset) - offset, stride),
        _ceil_div(divisor * (upper - output_offset) - offset, stride),
        1,
    )


def _substitute_composed_expression(
    expression: sympy.Expr,
    *,
    substitutions: dict[sympy.Basic, sympy.Expr],
    source_domain: CoordinateDomain,
    source_bounds: ConcreteRelationBounds,
) -> sympy.Expr:
    """Substitute a point map, simplifying only bounded piecewise operators."""
    result = cast("sympy.Expr", expression.xreplace(substitutions))
    rewritten, bounds = _analyze_integer_expression(
        result,
        source_domain,
        source_bounds,
        result.has(sympy.Mod, sympy.Min, sympy.Max),
    )
    return bounds[0] if bounds is not None and bounds[0] == bounds[1] else rewritten


@_memoized
def _compose_point_relations(
    first: CoordinateRelation,
    following: CoordinateRelation,
) -> CoordinateRelation | None:
    """Compose point-valued relation pieces by exact box preimage."""
    pair_count = len(first.pieces) * len(following.pieces)
    if pair_count > _MAX_RELATION_PIECES or not _relation_product_is_within_budget(
        len(first.pieces), len(following.pieces)
    ):
        return None
    if any(
        step != 1
        or (
            end != begin + 1  # pyrefly: ignore[unsupported-operation]
            and end - begin  # pyrefly: ignore[unsupported-operation]
            != 1
        )
        for piece in first.pieces
        for _axis, begin, end, step in piece.target_ranges
    ):
        return None
    pieces: list[_CoordinateRelationPiece] = []
    for first_piece in first.pieces:
        first_targets = {
            axis: begin for axis, begin, _end, _step in first_piece.target_ranges
        }
        substitutions: dict[sympy.Basic, sympy.Expr] = {
            coordinate_axis_symbol(axis): expression
            for axis, expression in first_targets.items()
        }
        for following_piece in following.pieces:
            bounds = {
                axis: [begin, end, step]
                for axis, begin, end, step in first_piece.source_bounds_items
            }
            valid = True
            for axis, begin, end, step in following_piece.source_bounds_items:
                if step != 1:
                    return None
                # A full intermediate-domain guard still clips a point map
                # that reaches outside that domain. Dropping this guard can
                # invent source support when the following map projects it away.
                source_expression = _simplify_logical_expression(
                    first_targets[axis],
                    domain=first.source_domain,
                    source_bounds=first_piece.source_bounds_items,
                )
                expression_bounds = _logical_expression_bounds(
                    source_expression,
                    domain=first.source_domain,
                    source_bounds=first_piece.source_bounds_items,
                )
                if expression_bounds is not None:
                    minimum, maximum = expression_bounds
                    if minimum >= begin and maximum < end:  # pyrefly: ignore[unsupported-operation]
                        continue
                    if maximum < begin or minimum >= end:  # pyrefly: ignore[unsupported-operation]
                        valid = False
                        break
                preimage = _point_expression_preimage(
                    source_expression,
                    lower=begin,
                    upper=end,
                    domain=first.source_domain,
                )
                if preimage is None:
                    return None
                if isinstance(preimage, bool):
                    if not preimage:
                        valid = False
                        break
                    continue
                source_axis, preimage_begin, preimage_end, preimage_step = preimage
                source_begin, source_end, source_step = bounds[source_axis]
                restricted_end = min(source_end, preimage_end)
                lower = max(source_begin, preimage_begin)
                period = math.lcm(source_step, preimage_step)
                if period > _MAX_RELATION_PRODUCT_STATES:
                    return None
                restricted_begin = next(
                    (
                        value
                        for value in range(lower, min(restricted_end, lower + period))
                        if (value - source_begin) % source_step == 0
                        and (value - preimage_begin) % preimage_step == 0
                    ),
                    restricted_end,
                )
                if restricted_begin >= restricted_end:
                    valid = False
                    break
                bounds[source_axis] = [
                    restricted_begin,
                    restricted_end,
                    period,
                ]
            if not valid:
                continue
            source_bounds = tuple(
                (
                    axis,
                    bounds[axis][0],
                    bounds[axis][1],
                    bounds[axis][2],
                )
                for axis in first.source_domain.axis_order
            )

            pieces.append(
                _CoordinateRelationPiece(
                    source_bounds_items=source_bounds,
                    target_ranges=tuple(
                        (
                            axis,
                            _substitute_composed_expression(
                                begin,
                                substitutions=substitutions,
                                source_domain=first.source_domain,
                                source_bounds=source_bounds,
                            ),
                            _substitute_composed_expression(
                                end,
                                substitutions=substitutions,
                                source_domain=first.source_domain,
                                source_bounds=source_bounds,
                            ),
                            step,
                        )
                        for axis, begin, end, step in following_piece.target_ranges
                    ),
                )
            )
    return CoordinateRelation(
        source_domain=first.source_domain,
        target_domain=following.target_domain,
        pieces=tuple(pieces),
    )


def _integer_partition_expressions_equal(
    left: IntegerExpression,
    right: IntegerExpression,
) -> bool:
    """Compare integer expressions after canonical quotient simplification."""
    difference = _simplify_integer_quotients(sympy.sympify(left) - sympy.sympify(right))
    return difference == 0


def _normalize_integer_rounding(expression: sympy.Expr) -> sympy.Expr:
    """Canonicalize floor/ceiling of an integer expression over a static divisor."""
    if expression.func not in (sympy.floor, sympy.ceiling) or len(expression.args) != 1:
        return expression
    numerator, denominator = sympy.fraction(sympy.together(expression.args[0]))
    if (
        # pyrefly: ignore [missing-attribute]
        numerator.is_integer is not True
        or denominator.is_integer is not True  # pyrefly: ignore [missing-attribute]
        or denominator.free_symbols
        or int(denominator) <= 0
    ):
        return expression
    divisor = int(denominator)
    if expression.func == sympy.ceiling:
        # pyrefly: ignore [unsupported-operation]
        numerator = sympy.expand(numerator + divisor - 1)
    integer_part: sympy.Expr = sympy.Integer(0)
    remainder: sympy.Expr = sympy.Integer(0)
    for term in sympy.Add.make_args(sympy.expand(numerator)):
        # pyrefly: ignore [missing-attribute]
        coefficient, primitive = term.as_coeff_Mul()
        if coefficient.is_Integer and primitive.is_integer is True:
            quotient, residue = divmod(int(coefficient), divisor)
            integer_part += quotient * primitive
            remainder += residue * primitive
        else:
            # pyrefly: ignore [unsupported-operation]
            remainder += term
    return integer_part + sympy.floor(remainder / divisor)  # pyrefly: ignore [bad-argument-type, unsupported-operation]


def _static_integer_quotient(
    expression: sympy.Expr,
) -> tuple[sympy.Expr, int] | None:
    """Parse either spelling of floor division by a positive static integer."""
    expression = sympy.sympify(expression)
    if expression.func == FloorDiv and len(expression.args) == 2:
        numerator, denominator = expression.args
    elif expression.func == sympy.floor and len(expression.args) == 1:
        numerator, denominator = sympy.fraction(sympy.together(expression.args[0]))
    else:
        return None
    if (
        # pyrefly: ignore [missing-attribute]
        numerator.is_integer is not True
        or denominator.free_symbols
        or denominator.is_integer is not True  # pyrefly: ignore [missing-attribute]
        or int(denominator) <= 0
    ):
        return None
    return cast("sympy.Expr", numerator), int(denominator)


def _static_quotient_difference(
    expression: sympy.Expr,
) -> tuple[sympy.Expr, int, sympy.Expr] | None:
    """Recognize a bounded monotone difference of two static quotients."""
    terms = sympy.Add.make_args(sympy.expand(sympy.sympify(expression)))
    if len(terms) != 2:
        return None
    positive: tuple[sympy.Expr, int] | None = None
    negative: tuple[sympy.Expr, int] | None = None
    for term in terms:
        # pyrefly: ignore [missing-attribute]
        coefficient, primitive = term.as_coeff_Mul()
        quotient = _static_integer_quotient(cast("sympy.Expr", primitive))
        if quotient is None:
            return None
        if coefficient == 1 and positive is None:
            positive = quotient
        elif coefficient == -1 and negative is None:
            negative = quotient
        else:
            return None
    if positive is None or negative is None or positive[1] != negative[1]:
        return None
    base, denominator = negative
    # pyrefly: ignore [unsupported-operation]
    offset = positive[0] - base
    if (
        offset.is_integer is not True
        or offset.is_nonnegative is not True
        or (denominator - offset).is_nonnegative is not True
    ):
        return None
    return base, denominator, offset


def _exact_quotient_remainder_replacement(expression: sympy.Expr) -> sympy.Expr | None:
    """Collapse one exact ``d * (x // d) + x % d`` pair."""
    if expression.func != sympy.Add:
        return None
    terms = expression.args
    for modulo_index, term in enumerate(terms):
        # pyrefly: ignore [missing-attribute]
        coefficient, modulo = term.as_coeff_Mul()
        if not isinstance(modulo, sympy.Mod) or len(modulo.args) != 2:
            continue
        dividend, modulus = modulo.args
        if (
            not coefficient.is_number
            or not dividend.is_integer  # pyrefly: ignore [missing-attribute]
            or modulus.free_symbols
            or not modulus.is_integer  # pyrefly: ignore [missing-attribute]
            or not modulus.is_positive  # pyrefly: ignore [missing-attribute]
        ):
            continue
        for quotient_index, candidate in enumerate(terms):
            # pyrefly: ignore [missing-attribute]
            candidate_coefficient, primitive = candidate.as_coeff_Mul()
            quotient = _static_integer_quotient(cast("sympy.Expr", primitive))
            if (
                quotient_index == modulo_index
                or quotient is None
                or quotient[1] != int(modulus)  # pyrefly: ignore [bad-argument-type]
                or candidate_coefficient - coefficient * modulus != 0
                or sympy.Mod(quotient[0], modulus) - modulo != 0  # pyrefly: ignore [unsupported-operation]
            ):
                continue
            return sympy.Add(
                *(
                    value
                    for index, value in enumerate(terms)
                    if index not in (modulo_index, quotient_index)
                ),
                coefficient * quotient[0],
            )
    return None


def _simplify_integer_quotients(expression: sympy.Expr) -> sympy.Expr:
    """Apply the exact Euclidean identities needed by relation constructors."""
    result = sympy.sympify(expression).xreplace(
        {
            # pyrefly: ignore [unsupported-operation]
            node: sympy.floor(numerator / divisor)
            for node in sympy.preorder_traversal(expression)
            if (quotient := _static_integer_quotient(cast("sympy.Expr", node)))
            is not None
            for numerator, divisor in (quotient,)
            if node.func == FloorDiv
        }
    )
    while True:
        replacement = _exact_quotient_remainder_replacement(result)
        if replacement is None and result.func == sympy.Add:
            terms = result.args
            for left_index, left in enumerate(terms):
                left_coefficient, left_quotient = left.as_coeff_Mul()  # pyrefly: ignore [missing-attribute]
                if _static_integer_quotient(cast("sympy.Expr", left_quotient)) is None:
                    continue
                for right_index, right in enumerate(
                    terms[left_index + 1 :], left_index + 1
                ):
                    right_coefficient, right_quotient = right.as_coeff_Mul()  # pyrefly: ignore [missing-attribute]
                    difference = _static_quotient_difference(
                        left_quotient - right_quotient
                    )
                    if (
                        right_coefficient == -left_coefficient
                        and difference is not None
                        and difference[2] - difference[1] == 0  # pyrefly: ignore [unsupported-operation]
                    ):
                        replacement = sympy.Add(
                            *(
                                value
                                for index, value in enumerate(terms)
                                if index not in (left_index, right_index)
                            ),
                            left_coefficient,
                        )
                        break
                if replacement is not None:
                    break
        if replacement is None:
            break
        simplified = replacement
        if simplified == result:
            break
        result = simplified
    for node in sympy.preorder_traversal(result):
        if node.func not in (sympy.Min, sympy.Max, SymbolicMin, SymbolicMax):
            continue
        for candidate in node.args:
            smaller = node.func in (sympy.Min, SymbolicMin)
            if all(
                _is_provably_nonnegative(
                    (other - candidate if smaller else candidate - other),
                    None,
                )
                for other in node.args
                if other != candidate
            ):
                return _simplify_integer_quotients(result.xreplace({node: candidate}))
    return result


def _ceil_div(
    numerator: IntegerExpression,
    denominator: int,
) -> sympy.Expr:
    """Return exact integer ceil division for concrete or symbolic numerators."""
    return _normalize_integer_rounding(
        # pyrefly: ignore [bad-argument-type]
        -FloorDiv(-sympy.sympify(numerator), denominator)  # pyrefly: ignore [unsupported-operation]
    )


@dataclasses.dataclass(frozen=True)
class ExecutionSite:
    """One reachable DeviceIR callsite in an outer task's program order."""

    site_id: int
    root: int
    graph_id: int
    callsite_path: tuple[tuple[int, int], ...]
    parent_site_id: int | None
    kind: Literal["root", "loop", "branch", "while_condition", "while_body"]
    logical_axis_order: tuple[int, ...]
    executes_unconditionally: bool
    can_split_loop: bool

    @property
    def is_root(self) -> bool:
        return self.kind == "root"


def build_execution_sites(device_ir: DeviceIR) -> tuple[ExecutionSite, ...]:
    """Build the reachable DeviceIR callsite tree used by dependency analysis."""
    from ..language import _tracing_ops
    from .device_ir import ForLoopGraphInfo

    sites: list[ExecutionSite] = []

    def add_site(
        *,
        root: int,
        graph_id: int,
        callsite_path: tuple[tuple[int, int], ...],
        parent_site_id: int | None,
        kind: Literal["root", "loop", "branch", "while_condition", "while_body"],
        logical_axis_order: tuple[int, ...],
        executes_unconditionally: bool,
        can_split_loop: bool,
    ) -> int:
        site_id = len(sites)
        sites.append(
            ExecutionSite(
                site_id=site_id,
                root=root,
                graph_id=graph_id,
                callsite_path=callsite_path,
                parent_site_id=parent_site_id,
                kind=kind,
                logical_axis_order=logical_axis_order,
                executes_unconditionally=executes_unconditionally,
                can_split_loop=can_split_loop,
            )
        )
        return site_id

    def walk(
        *,
        root: int,
        site_id: int,
        ancestor_graph_ids: frozenset[int],
    ) -> None:
        site = sites[site_id]
        graph = device_ir.graphs[site.graph_id].graph
        for node_index, node in enumerate(graph.nodes):
            if node.op != "call_function":
                continue

            child_specs: list[
                tuple[
                    int,
                    int,
                    Literal["loop", "branch", "while_condition", "while_body"],
                    bool,
                ]
            ] = []
            if (
                _tracing_ops.is_for_loop_target(node.target)
                and node.args
                and isinstance(node.args[0], int)
            ):
                child_specs.append(
                    (0, node.args[0], "loop", site.executes_unconditionally)
                )
            elif node.target is _tracing_ops._if and len(node.args) >= 3:
                if isinstance(node.args[1], int):
                    child_specs.append((1, node.args[1], "branch", False))
                if isinstance(node.args[2], int):
                    child_specs.append((2, node.args[2], "branch", False))
            elif node.target is _tracing_ops._while_loop and len(node.args) >= 2:
                if isinstance(node.args[0], int):
                    child_specs.append((0, node.args[0], "while_condition", False))
                if isinstance(node.args[1], int):
                    child_specs.append((1, node.args[1], "while_body", False))

            callsite_site_ids: list[tuple[int, int]] = []
            for (
                child_slot,
                child_graph_id,
                kind,
                executes_unconditionally,
            ) in child_specs:
                if not 0 <= child_graph_id < len(device_ir.graphs):
                    continue
                child_info = device_ir.graphs[child_graph_id]
                local_axes = (
                    tuple(child_info.block_ids)
                    if kind == "loop" and isinstance(child_info, ForLoopGraphInfo)
                    else ()
                )
                axes_are_unique = not set(local_axes).intersection(
                    site.logical_axis_order
                )
                child_site_id = add_site(
                    root=root,
                    graph_id=child_graph_id,
                    callsite_path=(*site.callsite_path, (node_index, child_slot)),
                    parent_site_id=site_id,
                    kind=kind,
                    logical_axis_order=(*site.logical_axis_order, *local_axes),
                    executes_unconditionally=executes_unconditionally,
                    can_split_loop=(
                        kind == "loop"
                        and executes_unconditionally
                        and axes_are_unique
                        and not any(
                            axis in device_ir.noncanonical_task_origin_block_ids
                            for axis in local_axes
                        )
                    ),
                )
                callsite_site_ids.append((child_slot, child_site_id))
                if child_graph_id not in ancestor_graph_ids:
                    walk(
                        root=root,
                        site_id=child_site_id,
                        ancestor_graph_ids=ancestor_graph_ids
                        | frozenset((child_graph_id,)),
                    )
            if callsite_site_ids:
                node.meta[TILE_DEPENDENCY_SITE_IDS_META] = tuple(callsite_site_ids)

    for root, graph_id in enumerate(device_ir.root_ids):
        family = device_ir.task_families[root]
        root_site_id = add_site(
            root=root,
            graph_id=graph_id,
            callsite_path=(),
            parent_site_id=None,
            kind="root",
            logical_axis_order=family.logical_axis_order,
            executes_unconditionally=True,
            can_split_loop=False,
        )
        walk(
            root=root,
            site_id=root_site_id,
            ancestor_graph_ids=frozenset((graph_id,)),
        )
    return tuple(sites)


@dataclasses.dataclass(frozen=True)
class TileAccess:
    """The memory facts needed to prove a cross-root readiness relation."""

    access_id: int
    memory_op_index: int
    graph_id: int
    root: int
    allocation_id: int
    kind: Literal["load", "store"]
    tensor_name: str | None
    tensor_shape: tuple[IntegerExpression, ...]
    tensor_strides: tuple[IntegerExpression, ...]
    storage_offset: IntegerExpression
    has_explicit_mask: bool
    layout_is_symbolically_exact: bool
    is_atomic: bool = False
    # Distinct coordinates of the view are distinct elements in every call
    # (``CompileEnvironment.layout_is_non_overlapping``).
    layout_is_injective: bool = False
    graph_node_index: int = -1
    # Position in codegen's lowering order of memory ops (program order).
    program_index: int = -1
    # The rank whose copy of a symmetric allocation a peer view reads or
    # writes; None is this rank's own copy.
    owner_rank: int | None = None
    # An endpoint of the peer graph (``peer_counter_graph``): every rank
    # compiles its own constants into the index, so its footprint keeps only
    # what no rank constant can move (``_rank_free``).
    rank_invariant: bool = False
    dtype: torch.dtype | None = None
    # A prefetch-only root's load (its values only steer prefetches): it waits
    # for earlier writes, but no later write waits for it.
    hint: bool = False
    # The conjuncts of the explicit mask that hold one value for the whole
    # launch (``device_ir_analysis._launch_uniform_terms``), and whether every
    # conjunct does: such a mask gates the access as a whole.
    mask_uniform_terms: frozenset[object] = frozenset()
    mask_is_uniform: bool = False
    # Per dimension of the view, the indices a task takes (``Span``; None:
    # no such run), and the dimensions whose index is data
    # (``memory_op_spans``).
    spans: tuple[Span | None, ...] = ()
    data_dims: frozenset[int] = frozenset()
    # Per dimension, the axis of the op's value along which lane after lane
    # takes its next index, or None, and the dimensions a scalar indexes
    # (``memory_op_lanes``): words pack lanes only along a dimension's own axis.
    lane_axes: tuple[int | None, ...] = ()
    point_dims: frozenset[int] = frozenset()
    # The new axes (``None``) of the subscript: axes of the access's value
    # that are no dim of the tensor.
    new_axes: int = 0

    def __post_init__(self) -> None:
        """Canonicalize layout values once at the dependency-analysis boundary."""
        object.__setattr__(
            self,
            "tensor_shape",
            tuple(
                _integer_expression(value, description="access shape")
                for value in self.tensor_shape
            ),
        )
        object.__setattr__(
            self,
            "tensor_strides",
            tuple(
                _integer_expression(value, description="access stride")
                for value in self.tensor_strides
            ),
        )
        object.__setattr__(
            self,
            "storage_offset",
            _integer_expression(
                self.storage_offset,
                description="access storage offset",
            ),
        )


@dataclasses.dataclass(frozen=True)
class AllocationRegion:
    """A conservative region in allocation-address coordinates."""

    address_interval: tuple[int, int] | None
    is_exact_contiguous: bool
    layout: tuple[tuple[int, ...], tuple[int, ...], int] | None = None
    coordinate_bounds: tuple[tuple[int, int], ...] = ()
    coordinates_are_exact: bool = False
    # Distinct coordinates of ``layout`` are distinct addresses in every call
    # (``TileAccess.layout_is_injective``).
    injective: bool = False
    element_size: int | None = None


@dataclasses.dataclass(frozen=True)
class AccessDependency:
    """One source-ordered memory hazard over an allocation region."""

    kind: TileDependencyKind
    producer_access_id: int
    consumer_access_id: int
    region: AllocationRegion
    dependency_id: int = -1


@dataclasses.dataclass(frozen=True)
class TileDependencyRelation:
    """One symbolic dependency between execution-site instance domains."""

    dependency_id: int
    consumer_access_id: int
    producer_root: int
    consumer_root: int
    producer_site_id: int | None
    consumer_site_id: int | None
    incidence: Incidence | None
    # Why ``incidence`` is None (the scheduler's root-barrier explanations).
    failure: str | None = None


@dataclasses.dataclass(frozen=True)
class TileDependency:
    """One allocation hazard between two source-ordered root families."""

    producer_root: int
    consumer_root: int
    allocation_id: int
    tensor_names: frozenset[str]
    access_dependencies: tuple[AccessDependency, ...]


@dataclasses.dataclass(frozen=True)
class TileDependencyGraph:
    """Allocation-derived dependencies and DeviceIR execution sites."""

    task_families: tuple[TaskFamily, ...]
    accesses: tuple[TileAccess, ...]
    edges: tuple[TileDependency, ...]
    execution_sites: tuple[ExecutionSite, ...] = ()
    site_ids_by_access: tuple[tuple[int, ...], ...] = ()
    # Loop axes whose coordinates are shifted by a begin or a step.
    noncanonical_axes: frozenset[int] = frozenset()
    # Symmetric allocations whose cross-rank dependencies poll tagged data: all
    # that may (R1-R11) in the bound graph, those a config leaves in band in
    # its codegen graph (``with_transports``).
    inband_allocation_ids: frozenset[int] = frozenset()
    # Inband allocations every rank polls at root, unmasked, every launch (the
    # mirrors' parity credit), and those of them it surely reads in full.
    inband_read_ids: frozenset[int] = frozenset()
    read_in_full_ids: frozenset[int] = frozenset()
    # The symmetric allocations with a dependency across ranks in the bound
    # graph (kept by graphs that drop dependencies: ``with_dependencies``).
    crossing_allocation_ids: frozenset[int] = frozenset()
    # Inband allocations whose words may travel as Lamport words (_lamport_failure).
    lamport_candidate_ids: frozenset[int] = frozenset()
    # Symmetric allocations whose pushes may travel as tagged words in a mirror
    # (rules T1-T3, T5 and T8 of _tagged_failure).
    tagged_candidate_ids: frozenset[int] = frozenset()
    # The candidates a config sends so: their dependency is "tagged".
    tagged_allocation_ids: frozenset[int] = frozenset()
    # The loads this config carries in launch clusters (``cross_loop_dsmem``):
    # their dependencies on their allocations' stores are "cluster".
    dsmem_load_ids: frozenset[int] = frozenset()
    # (root, allocation id) of each hint load (``TileAccess.hint``) that a
    # later write in its phase overlaps: without hints that write would wait.
    unordered_hint_reads: frozenset[tuple[int, int]] = frozenset()
    # The roots an explicit hl.barrier() precedes in a megakernel: a same-rank
    # dependency crossing one is ordered by a root barrier (``barrier_ordered``).
    barrier_starts: frozenset[int] = frozenset()

    @property
    def inband_read_roots(self) -> frozenset[int]:
        """Roots of inband stores every task of which each rank's launch waits
        for: polls at root on every rank that surely read each polled rank's
        whole buffer.  A root that also accesses an allocation crossing ranks
        through keyed counters (a peer load or its local store) is left out:
        keyed peer data may arrive after the push."""
        keyed = {
            access.root
            for access in self.accesses
            if access.allocation_id in self.crossing_allocation_ids
            and access.allocation_id not in self.inband_allocation_ids
        }
        return frozenset(
            access.root
            for access in self.accesses
            if access.allocation_id
            in self.read_in_full_ids & self.inband_allocation_ids
            and access.kind == "store"
            and access.root not in keyed
        )

    @property
    def inband_poll_roots(self) -> frozenset[int]:
        """Roots whose own polls of an inband allocation read in full (at
        root, unmasked, every launch: ``read_in_full_ids``) cover every rank
        its polls do (every rank), in tasks that run (``_polled_ranks``): once
        their tasks ended, every rank's launch pushed its words, so it started
        (``cross_loop_scheduler._unordered_reuse_roots``)."""
        full = self.read_in_full_ids & self.inband_allocation_ids
        polls: dict[tuple[int, int], list[TileAccess]] = {}
        for access in self.accesses:
            if access.allocation_id in full and access.owner_rank is not None:
                polls.setdefault((access.allocation_id, access.root), []).append(access)
        ranks = {
            key: _polled_ranks(
                tuple(accesses), {key[0]}, self.task_families, self.runs_at_root
            )
            for key, accesses in polls.items()
        }
        every: dict[int, set[int]] = {}
        for (allocation_id, _root), polled in ranks.items():
            every.setdefault(allocation_id, set()).update(polled)
        return frozenset(
            root
            for (allocation_id, root), polled in ranks.items()
            if polled >= every[allocation_id]
        )

    def transport_entries(self, mirrors: bool) -> tuple[TransportEntry, ...]:
        """The allocations whose transport a config chooses
        (``cross_loop_transport``), in allocation order: the inband ones and,
        where a Gluon ring's producers poll them (``mirrors``), the tagged
        candidates."""
        from ..autotuner.config_spec import TransportEntry

        names: dict[int, set[str]] = {}
        for access in self.accesses:
            if access.tensor_name is not None:
                names.setdefault(access.allocation_id, set()).add(access.tensor_name)
        mirrored = self.tagged_candidate_ids if mirrors else frozenset()
        entries = []
        for allocation_id in sorted(self.inband_allocation_ids | mirrored):
            name = "/".join(sorted(names.get(allocation_id, ())))
            if allocation_id in mirrored:
                entries.append(TransportEntry(allocation_id, name, mirror=True))
                continue
            polled = _polled_ranks(
                self.accesses, {allocation_id}, self.task_families, self.runs_at_root
            )
            entries.append(
                TransportEntry(
                    allocation_id,
                    name,
                    lamport=allocation_id in self.lamport_candidate_ids,
                    polled_ranks=frozenset(polled),
                    credit=allocation_id in self.inband_read_ids,
                    scatter=self.scatter_position(allocation_id) is not None,
                )
            )
        return tuple(entries)

    def with_transports(self, transports: Mapping[int, str]) -> TileDependencyGraph:
        """This graph under a config's transports by allocation
        (``configured_transports``): an inband allocation on keyed peer
        counters leaves the inband ones, a tagged candidate on tagged words
        joins the tagged ones."""
        return dataclasses.replace(
            self,
            inband_allocation_ids=frozenset(
                allocation_id
                for allocation_id in self.inband_allocation_ids
                if transports.get(allocation_id) != "counter"
            ),
            tagged_allocation_ids=frozenset(
                allocation_id
                for allocation_id in self.tagged_candidate_ids
                if transports.get(allocation_id) == "tagged"
            ),
        )

    def barrier_ordered(self, producer_root: int, consumer_root: int) -> bool:
        """Whether an hl.barrier() lies between the two roots in source order."""
        return any(producer_root < s <= consumer_root for s in self.barrier_starts)

    def __post_init__(self) -> None:
        if tuple(site.site_id for site in self.execution_sites) != tuple(
            range(len(self.execution_sites))
        ):
            raise ValueError("execution site IDs must be contiguous")
        if any(
            not 0 <= site_id < len(self.execution_sites)
            for site_ids in self.site_ids_by_access
            for site_id in site_ids
        ):
            raise ValueError("access references an unknown execution site")

    def obligations(
        self, dependency: AccessDependency
    ) -> frozenset[DependencyObligation]:
        """One obligation per pair of the accesses' execution sites."""
        producer_sites = self.site_ids_by_access[dependency.producer_access_id]
        consumer_sites = self.site_ids_by_access[dependency.consumer_access_id]
        return frozenset(
            (dependency.dependency_id, producer_site, consumer_site)
            for producer_site in producer_sites or (None,)
            for consumer_site in consumer_sites or (None,)
        )

    def obligations_by_root_pair(
        self,
    ) -> tuple[tuple[tuple[int, int], frozenset[DependencyObligation]], ...]:
        """Return the canonical dependency manifest grouped by root pair."""
        grouped: dict[tuple[int, int], set[DependencyObligation]] = {}
        for edge in self.edges:
            obligations = grouped.setdefault(
                (edge.producer_root, edge.consumer_root), set()
            )
            for dependency in edge.access_dependencies:
                obligations |= self.obligations(dependency)
        return tuple((pair, frozenset(grouped[pair])) for pair in sorted(grouped))

    def transport(self, dependency: AccessDependency) -> Transport:
        """How the scheduler must order one dependency."""
        producer = self.accesses[dependency.producer_access_id]
        if (
            dependency.consumer_access_id in self.dsmem_load_ids
            and producer.kind == "store"
        ):
            return "cluster"
        if not _crosses_ranks(producer, self.accesses[dependency.consumer_access_id]):
            return "counter"
        if producer.allocation_id in self.inband_allocation_ids:
            return "inband"
        if producer.allocation_id in self.tagged_allocation_ids:
            return "tagged"
        return "peer_counter"

    def runs_at_root(self, access: TileAccess) -> bool:
        """Whether ``access`` runs directly in its root, outside any branch."""
        return _runs_at_root(
            self.site_ids_by_access[access.access_id], self.execution_sites
        )

    def tagged_stores(self, allocation_id: int) -> tuple[TileAccess, ...]:
        """A tagged allocation's pushes, one per destination rank, rank order."""
        return tuple(
            sorted(
                (
                    access
                    for access in self.accesses
                    if access.allocation_id == allocation_id and access.kind == "store"
                ),
                key=lambda access: cast("int", access.owner_rank),
            )
        )

    def tagged_loads(self, allocation_id: int) -> tuple[TileAccess, ...]:
        return tuple(
            access
            for access in self.accesses
            if access.allocation_id == allocation_id and access.kind == "load"
        )

    def is_inband(self, access: TileAccess) -> bool:
        """Whether codegen emits an access as an inband push or poll."""
        return access.allocation_id in self.inband_allocation_ids and (
            access.kind == "store" or access.owner_rank is not None
        )

    def inband_store(self, allocation_id: int) -> TileAccess:
        return next(
            access
            for access in self.accesses
            if access.allocation_id == allocation_id and access.kind == "store"
        )

    def inband_numel(self, allocation_id: int) -> int:
        """Elements per mailbox slot: R2 makes the store fill the buffer."""
        return math.prod(
            _concrete_integer(extent, description="inband shape")
            for extent in self.inband_store(allocation_id).tensor_shape
        )

    def inband_extent(
        self, store: TileAccess, dim: int, block_size: Callable[[int], int]
    ) -> int | None:
        """Elements a store tile writes along ``dim`` from a multiple of their
        count, or None if unknown."""
        return _inband_extent(store, dim, block_size)

    def inband_row(self, store: TileAccess, block_size: Callable[[int], int]) -> int:
        """Consecutive elements each store tile writes along its value's last
        axis, lane after lane, aligned to their count."""
        return _inband_row(store, block_size)

    def scatter_position(self, allocation_id: int) -> int | None:
        """The data-dependent row subscript of an inband scatter store, else None."""
        if allocation_id not in self.inband_allocation_ids:
            return None
        return _scatter_position(self.inband_store(allocation_id))

    @property
    def dsmem_candidates(self) -> tuple[tuple[tuple[TileAccess, ...], TileAccess], ...]:
        """The (stores, load) pairs a launch cluster may carry from one root to
        a later one (one ``cross_loop_dsmem`` entry each, in this order: by
        allocation, then load): a load of this rank's own copy, in a root after
        the one root whose plain stores to this rank's copy are every write of
        the allocation.  Its other loads keep their counters.  Normalize and
        codegen check the rest for a config."""
        by_allocation: dict[int, list[TileAccess]] = {}
        for access in self.accesses:
            by_allocation.setdefault(access.allocation_id, []).append(access)
        candidates = []
        for _allocation_id, accesses in sorted(by_allocation.items()):
            stores = tuple(access for access in accesses if access.kind == "store")
            if (
                not stores
                or len({store.root for store in stores}) != 1
                or any(s.is_atomic or s.owner_rank is not None for s in stores)
            ):
                continue
            candidates.extend(
                (stores, load)
                for load in accesses
                if load.kind == "load"
                and not load.hint
                and load.owner_rank is None
                and load.root > stores[0].root
                # The author's barrier orders the pair (``barrier_ordered``).
                and not self.barrier_ordered(stores[0].root, load.root)
            )
        return tuple(candidates)

    def crosses_ranks(self) -> bool:
        """Whether any dependency needs a cross-rank transport."""
        return any(
            self.transport(dependency) not in ("counter", "cluster")
            for edge in self.edges
            for dependency in edge.access_dependencies
        )

    def with_dependencies(
        self, keep: Callable[[AccessDependency], bool]
    ) -> TileDependencyGraph:
        """This graph with only the access dependencies ``keep`` selects (an
        edge left with none goes)."""
        return dataclasses.replace(
            self,
            edges=tuple(
                dataclasses.replace(edge, access_dependencies=kept)
                for edge in self.edges
                if (kept := tuple(d for d in edge.access_dependencies if keep(d)))
            ),
        )

    def peer_counter_graph(self) -> TileDependencyGraph:
        """The peer_counter dependencies over rank-invariant endpoint accesses."""
        graph = self.with_dependencies(lambda d: self.transport(d) == "peer_counter")
        endpoints = {
            access_id
            for edge in graph.edges
            for dependency in edge.access_dependencies
            for access_id in (
                dependency.producer_access_id,
                dependency.consumer_access_id,
            )
        }
        return dataclasses.replace(
            graph,
            accesses=tuple(
                dataclasses.replace(access, rank_invariant=True)
                if access.access_id in endpoints
                else access
                for access in self.accesses
            ),
            # An hl.barrier() orders same-rank dependencies only.
            barrier_starts=frozenset(),
        )

    def rank_digest(
        self, lamport: tuple[object, ...], peer_counters: tuple[object, ...]
    ) -> str:
        """Hash the facts every rank must agree on; owners and regions may differ,
        so codegen adds the Lamport mailboxes those regions chose, and the peer
        synchronization of its schedule (``peer_counters``: peer edges, done
        roots and the keyed peer counters' relations), which each rank derives
        from its own build."""
        facts = (
            tuple(
                (a.root, a.allocation_id, a.kind, a.is_atomic, a.owner_rank is None)
                for a in self.accesses
            ),
            tuple((a.dtype, a.tensor_shape, a.tensor_strides) for a in self.accesses),
            # A gated inband store pushes only when its gate holds: every rank
            # must gate on the same predicate. Other masks (a peer load's extra
            # terms, a local store's) may differ, by a rank constant say.
            tuple(
                tuple(sorted(map(repr, a.mask_uniform_terms)))
                if a.kind == "store" and a.allocation_id in self.inband_allocation_ids
                else ()
                for a in self.accesses
            ),
            repr(self.task_families),
            tuple(
                (allocation_id, self.inband_numel(allocation_id))
                for allocation_id in sorted(self.inband_allocation_ids)
            ),
            # Each rank's own peer-load subscripts decide which roots end, and
            # the done barrier counts their arrivals on every rank.
            tuple(sorted(self.inband_read_roots)),
            # A rank's keyed peer waits count every rank's arrivals on their
            # keys: the relations, from the endpoints' footprints and views
            # (a view's offset may be a rank's), must agree.
            peer_counters,
            tuple(
                sorted(
                    {
                        (edge.producer_root, edge.consumer_root, transport)
                        for edge in self.edges
                        for dependency in edge.access_dependencies
                        if (transport := self.transport(dependency)) != "counter"
                    }
                )
            ),
            lamport,
        )
        return hashlib.sha256(repr(facts).encode()).hexdigest()[:16]


@dataclasses.dataclass(frozen=True)
class _ReachingAccess:
    root: int
    access: TileAccess
    region: AllocationRegion


def _access_region(
    access: TileAccess,
    task_family: TaskFamily,
) -> AllocationRegion:
    """Conservatively summarize one root's union of an access: per dimension
    its span's union (``Span.union``), exact unless masked or its axis also
    moves another dimension (a diagonal of a box)."""
    if not access.layout_is_symbolically_exact:
        return AllocationRegion(None, False)
    try:
        shape = tuple(
            _concrete_integer(size, description="access shape")
            for size in access.tensor_shape
        )
        strides = tuple(
            _concrete_integer(stride, description="access stride")
            for stride in access.tensor_strides
        )
        storage_offset = _concrete_integer(
            access.storage_offset,
            description="access storage offset",
        )
    except ValueError:
        # Reaching-definition analysis may conservatively retain an edge while
        # configured symbolic dependency analysis later proves its exact map.
        return AllocationRegion(None, False)
    if len(shape) != len(strides) or any(size < 0 for size in shape):
        return AllocationRegion(None, False)
    spans = access.spans or (None,) * len(shape)
    axes = [span.axis for span in spans if span is not None]
    bounds: list[tuple[int, int]] = []
    exact_dimensions: list[bool] = []
    for size, span in zip(shape, spans, strict=True):
        union = None
        if span is not None and (
            span.axis is None
            or (
                (axis := task_family.axis(span.axis)) is not None
                and axis.canonical_origin
            )
        ):
            # pyrefly: ignore [missing-attribute]
            union = span.union(None if span.axis is None else axis.extent)
        if union is None or not all(sympy.sympify(e).is_Integer for e in union):
            bounds.append((0, size))
            exact_dimensions.append(False)
            continue
        begin, end = map(int, union)
        if not 0 <= begin <= end <= size:
            bounds.append((0, size))
            exact_dimensions.append(False)
            continue
        bounds.append((begin, end))
        exact_dimensions.append(
            not access.has_explicit_mask
            # pyrefly: ignore[bad-argument-type, missing-attribute]
            and (span.axis is None or axes.count(span.axis) == 1)
        )

    return _allocation_region_from_bounds(
        dataclasses.replace(
            access,
            tensor_shape=shape,
            tensor_strides=strides,
            storage_offset=storage_offset,
        ),
        tuple(bounds),
        tuple(exact_dimensions),
    )


def task_interval(
    access: TileAccess, dim: int, domain: CoordinateDomain
) -> tuple[sympy.Expr, sympy.Expr] | None:
    """The indices one task of ``domain`` takes along dimension ``dim``
    (``Span``, at the domain's block sizes; unclipped, as codegen's tiles are
    with their masks), or None.  A domain axis of one tile is coordinate 0,
    and its tile overshooting the whole dimension from 0 is the dimension."""
    span = access.spans[dim] if dim < len(access.spans) else None
    if span is None:
        return None
    size = sympy.sympify(span.size).xreplace(
        {block_symbol(b): sympy.sympify(n) for b, n in domain.block_sizes.items()}
    )
    lo = span.offset
    if span.axis is not None:
        counts = domain.axis_count_expressions
        if span.axis not in counts:
            return None
        if counts[span.axis] - 1 != 0:
            # pyrefly: ignore [unsupported-operation]
            lo = lo + coordinate_axis_symbol(span.axis) * size
        elif lo == 0 and _nonnegative(size - access.tensor_shape[dim]):
            # One tile overshooting the whole dimension: its mask keeps it in.
            return sympy.Integer(0), access.tensor_shape[dim]
    # pyrefly: ignore [unsupported-operation]
    return lo, lo + size


def _element_size(access: TileAccess) -> int | None:
    """The bytes per element of the view ``access`` indexes (None: unknown)."""
    return None if access.dtype is None else access.dtype.itemsize


# ---------------------------------------------------------------------------
# Symbolic footprints of memory accesses.
#
# A footprint gives, per dimension of the tensor view an access indexes, the
# indices one task may touch: a ``Range`` whose bounds are expressions in the
# task's coordinates (``coordinate_axis_symbol``) and the kernel's sizes.  It is
# evaluated once per access and domain from the memory op's own FX index graph,
# the graph codegen lowers, so every reader of an access's place agrees with the
# code.  A range is ``exact`` (the values ``lo + step * k < hi``), ``bounded`` (a
# superset of the values in ``[lo, hi)``) or ``data`` (a loaded index: the whole
# dimension).  ``Footprint.must`` holds when the touched set equals the box of
# the ranges for every task: no explicit mask, every range exact, no two
# dimensions varying along one lane axis (a diagonal).
#
# Integer division is ``FloorDiv`` / ``PythonMod`` only, built structurally; no
# decision depends on SymPy simplifying a quotient.
# ---------------------------------------------------------------------------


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


@functools.cache
def _tile_functions() -> tuple[frozenset[object], frozenset[object]]:
    """The tile functions, and those whose values are residues (a loop's
    begin plus a multiple of its block)."""
    from ..language import tile_ops

    residues = frozenset((tile_ops.tile_begin, tile_ops.tile_index))
    return residues | {
        tile_ops.tile_end,
        tile_ops.tile_id,
        tile_ops.tile_count,
    }, residues


class Unsupported(Exception):
    """An index the footprint rules do not model (the reason is the message)."""


class Unbounded(Unsupported):
    """An index that may leave its dimension: no dimension bounds the access."""


@dataclasses.dataclass(frozen=True)
class Range:
    """Index values along one dimension: every lane's, the lanes past a
    loop's end included.  ``tile``, in a value: the block whose lanes past
    its loop's end the values come from (lanes the program has not: no
    in-bounds contract bounds the indices they take); ``cap``, with it, the
    values' clip where they are those lanes plus or times a constant
    (``tile_index``): a memory op whose tile mask cuts the lanes keeps the
    values below it (``_Evaluator.masked``).  In a memory op's range
    (``index_ranges``), ``cap`` bounds every index it touches.  ``axes``: the
    axes of the index tensor (counted from the right, -1 last) the values
    vary along; ranges varying along disjoint axes add as an outer sum.
    ``wraps``: the integer dtype the device computes the values in, where
    they may leave it (a sum, difference or product): the device's are
    these modulo its ``2**bits``.  ``from_end``, in a memory op's range for
    the barrier walk: the size of the dimension, where a negative value
    counts from its end (``ways``)."""

    lo: sympy.Expr
    hi: sympy.Expr
    step: int = 1
    kind: Kind = "exact"
    axes: frozenset[int] = frozenset()
    cap: sympy.Expr | None = None
    wraps: torch.dtype | None = None
    tile: int | None = None
    from_end: sympy.Expr | None = None

    @property
    def ways(self) -> tuple[Range, ...]:
        """The indices that the values are, one range for each way to take them: as
        they are or, for ``x[i - 4]``, row ``i`` of four, with the size added."""
        if self.from_end is None:
            return (self,)
        plain = dataclasses.replace(self, from_end=None)
        # pyrefly: ignore [unsupported-operation]
        lo, hi = self.lo + self.from_end, self.hi + self.from_end
        return plain, dataclasses.replace(plain, lo=lo, hi=hi)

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
        return dataclasses.replace(self, hi=self.end, cap=None, tile=None)

    def unclipped(self) -> Range:
        """The same values, every lane's: no clip."""
        return dataclasses.replace(self, cap=None)

    @staticmethod
    def at(value: sympy.Expr | int) -> Range:
        value = sympy.sympify(value)
        return Range(value, value + 1)

    def xreplace(self, values: Mapping[sympy.Basic, sympy.Expr]) -> Range:
        """The same values with the symbols of ``values`` taking theirs."""
        if not values:
            return self
        return dataclasses.replace(
            self,
            lo=self.lo.xreplace(values),
            hi=self.hi.xreplace(values),
            cap=None if self.cap is None else self.cap.xreplace(values),
            from_end=None if self.from_end is None else self.from_end.xreplace(values),
        )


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
        sympy.Max(first.hi, second.hi),
        1,
        _join("bounded", first.kind, second.kind),
        first.axes | second.axes,
        wraps=_narrowest(first.wraps, second.wraps),
    )


def _narrowest(*widths: torch.dtype | None) -> torch.dtype | None:
    """The narrowest of the dtypes values wrap in (None: none wraps): their
    residues modulo its ``2**bits`` are the ones every operand keeps."""
    return min(
        (width for width in widths if width is not None),
        key=lambda width: width.itemsize,
        default=None,
    )


def _nonnegative(expression: sympy.Expr | int) -> bool:
    return _is_provably_nonnegative(sympy.sympify(expression), None)


def _holds(expression: sympy.Expr | int, domain: CoordinateDomain | None) -> bool:
    """``expression >= 0`` for every task of ``domain`` (its coordinates
    bounded by their counts)."""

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
    that is a factor of a term of ``c`` is its dividend
    (``(k (x % (j m))) % m = (k x) % m``; not inside a quotient, say)."""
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

    def dividend(factor: sympy.Expr) -> sympy.Expr:
        divisor = factor.args[1] if factor.func is PythonMod else None
        # pyrefly: ignore [bad-argument-type]
        if divisor is not None and divisor.is_Integer and int(divisor) % m == 0:
            # pyrefly: ignore [bad-return]
            return factor.args[0]
        return factor

    rest = sympy.expand(
        sympy.Add(
            *(
                # pyrefly: ignore [bad-argument-type]
                sympy.Mul(*map(dividend, sympy.Mul.make_args(term)))
                for term in sympy.Add.make_args(sympy.expand(rest))
            )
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
    """The values of ``first <operation> second`` element-wise (a sum,
    difference or product of values the device wraps keeps them modulo
    ``2**bits``; any other operation needs the device's)."""
    if operation not in ("add", "sub", "mul") and (first.wraps or second.wraps):
        raise Unsupported("an operand the device's integers may wrap")
    # A tile's clip stays where the values stay its lanes moved by one value.
    if not (second.point and operation in ("add", "sub", "mul", "floordiv")):
        first = first.unclipped()
    if not (first.point and operation in ("add", "mul")):
        second = second.unclipped()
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
                tile=other.tile,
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
                tile=first.tile,
            )
        first = first.unclipped()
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
            tile=first.tile,
        )
    first = first.unclipped()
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
    """The ranges of one index graph's values over the tasks of a domain,
    with ``blocks`` the block sizes it knows (the domain's by default; a
    symbol stands for a size no config has picked)."""

    def __init__(
        self,
        domain: CoordinateDomain,
        blocks: Mapping[int, sympy.Expr | int] | None = None,
        graphs: Sequence[GraphInfo] | None = None,
        begins: Mapping[int, object] | None = None,
        renames: Mapping[sympy.Basic, sympy.Expr] | None = None,
        opaque: bool = False,
    ) -> None:
        self.domain = domain
        self.host = HostFunction.current()
        self.env = CompileEnvironment.current()
        self.counts = domain.axis_count_expressions
        self.blocks = domain.block_sizes if blocks is None else blocks
        self.cache: dict[torch.fx.Node, Range] = {}
        self.graphs = self.host.device_ir.graphs if graphs is None else graphs
        self.graph_info = {info.graph: info for info in self.graphs}
        self._parents: dict[int, int] | None = None
        self.begins = {} if begins is None else begins
        self._carried: dict[int, set[torch.fx.Node]] | None = None
        self._extent_cache: dict[int, sympy.Expr] | None = None
        self._uppers: dict[sympy.Basic, sympy.Expr] | None = None
        # With ``opaque``, the opaque symbols made so far and the ops they stand
        # for (``opaque_symbol``).
        self.opaque: dict[sympy.Symbol, torch.fx.Node] | None = {} if opaque else None
        # The runtime's values as the device reads them (``_device_symbols``).
        self.renames = dict(renames or {})
        self.originals = {new: old for old, new in self.renames.items()}
        hints = shape_env_var_hints(self.env.shape_env)
        # Block sizes a config picks: the compiler's integers, not the device's.
        self.constants: set[sympy.Basic] = {
            symbol
            for block in self.blocks.values()
            for symbol in sympy.sympify(block).free_symbols
            if self.originals.get(symbol, symbol) not in hints
        }

    def block(self, block_id: int) -> sympy.Expr:
        if block_id in self.blocks:
            return sympy.sympify(self.blocks[block_id])
        raise Unsupported(f"block {block_id} has no size in the task domain")

    def extent(self, block_id: int) -> sympy.Expr:
        if (extent := _size(self.env.block_sizes[block_id].size)) is None:
            raise Unsupported(f"block {block_id} has no extent")
        return extent.xreplace(self.renames)

    def origin(self, block_id: int) -> sympy.Expr:
        """Where the loop over ``block_id`` begins its tiles: 0 for a loop from
        0 in unit steps, else its begin (``begins``; an opaque symbol for one
        the rules do not model)."""
        if block_id not in self.host.device_ir.noncanonical_task_origin_block_ids:
            return sympy.Integer(0)
        if block_id not in self.begins:
            raise Unsupported("a loop that does not start at 0 or steps")
        with contextlib.suppress(Unsupported):
            if (begin := self.exact(self.begins[block_id])).point:
                return begin.lo
        return sympy.Symbol(f"origin_{block_id}", integer=True)

    def coordinate(self, block_id: int) -> sympy.Expr | None:
        """The task coordinate of a domain axis (None: no domain axis)."""
        self.origin(block_id)
        if block_id not in self.counts:
            return None
        if sympy.sympify(self.counts[block_id]) == 1:
            return sympy.Integer(0)
        return coordinate_axis_symbol(block_id)

    def tile_begin(self, block_id: int) -> Range:
        coordinate = self.coordinate(block_id)
        origin = self.origin(block_id)
        if coordinate is None:
            # Every tile of a loop the task runs whole.
            return Range(
                origin,
                # pyrefly: ignore [unsupported-operation]
                origin + self.extent(block_id),
                1,
                "bounded",
                frozenset({-1}),
            )
        # pyrefly: ignore [unsupported-operation]
        return Range.at(origin + coordinate * self.block(block_id))

    def tile_index(self, block_id: int) -> Range:
        """A tile's lanes (the union of a whole loop's tiles' for a loop the
        task runs whole), clipped at the loop's end where it has a partial
        tile."""
        extent = self.extent(block_id)
        coordinate = self.coordinate(block_id)
        origin = self.origin(block_id)
        block = (
            self.blocks.get(block_id) if coordinate is None else self.block(block_id)
        )
        if block is None:
            name = self.env.block_sizes[block_id].symbol().name
            block = sympy.Symbol(f"block_{name}", integer=True, positive=True)
        block = sympy.sympify(block)
        whole = block.is_Integer and extent.is_Integer and int(extent) % int(block) == 0
        # pyrefly: ignore [unsupported-operation]
        end = None if whole else origin + extent
        tile = None if whole else block_id
        if coordinate is None:
            # pyrefly: ignore [unsupported-operation]
            lanes = FloorDiv(extent + block - 1, block) * block
            # pyrefly: ignore [unsupported-operation]
            return Range(
                origin, origin + lanes, 1, "exact", frozenset({-1}), end, tile=tile
            )
        # pyrefly: ignore [unsupported-operation]
        begin = origin + coordinate * block
        return Range(begin, begin + block, 1, "exact", frozenset({-1}), end, tile=tile)

    def masked(
        self, item: Range, sizes: tuple[object, ...] | None, node: torch.fx.Node
    ) -> Range:
        """``item``, the values of an index tensor of the memory op ``node``
        whose dims take output positions of ``sizes``
        (``index_position_sizes``), under the tile masks codegen gives them: a
        position a block sizes is masked inside a loop over that block (none
        where its tiles are whole).  Its tile's clip holds where that tile's
        mask alone cuts the values' lanes; other values a mask cuts only bound
        the lanes it keeps; along positions no mask cuts every lane runs."""
        if item.kind == "data":
            return item
        sizes = sizes or ()
        env = self.env
        if self._parents is None:
            from .device_ir import control_flow_parent_ids

            self._parents = control_flow_parent_ids(self.graphs)
        # A rolled loop's copy shares its graph: a graph's first info owns it.
        graph_id = next(
            (info.graph_id for info in self.graphs if info.graph is node.graph), None
        )
        blocks = (
            None
            if graph_id is None
            else loop_blocks(self.graphs, graph_id, self._parents)
        )
        cut: list[int] = []
        for axis in item.axes:
            size = sizes[axis] if -axis <= len(sizes) else 1
            block_id = _tile_of(env, size) if isinstance(size, torch.SymInt) else None
            if block_id is None:
                continue
            block_id = env.canonical_block_id(block_id)
            if blocks is not None and block_id not in blocks:
                continue
            with contextlib.suppress(Unsupported):
                block, extent = self.block(block_id), self.extent(block_id)
                if block.is_Integer and extent.is_Integer:
                    if int(extent) % int(block) == 0:
                        continue  # whole tiles: no mask
            cut.append(block_id)
        if (
            blocks is not None
            and item.cap is not None
            and item.tile is not None
            and cut == [env.canonical_block_id(item.tile)]
            and not self._boxed_below(item)
        ):
            if self.coordinate(item.tile) is None:
                # A whole loop's tiles: every value below the clip.
                return dataclasses.replace(item, hi=item.cap, cap=None, tile=None)
            return dataclasses.replace(item, tile=None)
        unclipped = item.unclipped()
        if cut:
            return dataclasses.replace(unclipped, kind=_join("bounded", item.kind))
        return unclipped

    def tile_id(self, block_id: int) -> sympy.Expr:
        """The tile index code generation computes: the begin over the block
        size, the coordinate for a loop from 0."""
        coordinate = self.coordinate(block_id)
        if coordinate is None:
            raise Unsupported("a tile id outside the task domain")
        origin = self.origin(block_id)
        if origin == 0:
            return coordinate
        # pyrefly: ignore [unsupported-operation]
        begin = origin + coordinate * self.block(block_id)
        if not _holds(begin, self.domain):
            raise Unsupported("a tile id of a negative begin")
        # pyrefly: ignore [bad-return]
        return FloorDiv(begin, self.block(block_id))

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
                replacements[symbol] = self.tile_id(origin.block_id)
            elif isinstance(origin, GridOrigin):  # (a grid index, a tile begin)
                begin = self.tile_begin(origin.block_id)
                if not begin.point:
                    varying.append(begin)
                    continue
                replacements[symbol] = begin.lo
            elif isinstance(origin, BlockSizeOrigin):
                replacements[symbol] = self.block(origin.block_id)
            elif isinstance(origin, TensorStrideOrigin):
                # A dynamic binding serves every stride, 0 too: no sign.
                replacements[symbol] = sympy.Symbol(symbol.name, integer=True)
            elif (block_id := self.env.get_block_id(symbol)) is not None:
                replacements[symbol] = self.block(block_id)
        if varying:
            if expression.is_Symbol:
                return varying[0]
            raise Unsupported("an expression of a loop the task runs whole")
        # pyrefly: ignore [no-matching-overload]
        replacements.update(self.renames)
        result = expression.xreplace(replacements)
        if not (result.free_symbols and result.free_symbols <= self.constants):
            # The device computes it in int32 (an argument below 2**31 is
            # one): a residue through sums, products and powers, but a
            # minimum, a quotient or an absolute value reads its operands'
            # values, before the coordinates it folds become numbers.
            for piece in sympy.preorder_traversal(expression):
                if piece.is_Atom or isinstance(piece, (sympy.Add, sympy.Mul)):
                    continue
                if isinstance(piece, sympy.Pow) and piece.exp.is_Integer:
                    # pyrefly: ignore [unsupported-operation]
                    if piece.exp >= 0:
                        continue
                if not all(
                    self.fits(Range.at(item.xreplace(replacements)), torch.int32)
                    for item in (piece, *piece.args)
                ):
                    raise Unsupported(f"a scalar whose {piece.func} may wrap")
        return Range.at(result)

    def value(self, item: object) -> Range:
        if isinstance(item, torch.fx.Node):
            if item not in self.cache:
                self.cache[item] = self.node(item)
            return self.cache[item]
        if isinstance(item, (int, torch.SymInt)) and not isinstance(item, bool):
            return self.scalar(item)
        raise Unsupported(f"a constant {type(item).__name__}")

    def node(self, node: torch.fx.Node) -> Range:
        """``_node``, in the device's integers (``_device_value``); with
        ``opaque``, a 0-d integer value of no other range (data, or no value
        the rules model) is the opaque symbol of its op (``opaque_symbol``)."""
        try:
            result = self._device_value(node)
        except Unsupported:
            if (symbol := self.opaque_symbol(node)) is None:
                raise
            return Range.at(symbol)
        if result.kind == "data" and (symbol := self.opaque_symbol(node)) is not None:
            return Range.at(symbol)
        return result

    def opaque_symbol(self, node: torch.fx.Node) -> sympy.Symbol | None:
        """With ``opaque``, a symbol standing for the 0-d integer value of
        ``node``: the device's value of the op, any value of its dtype, which
        every use in one run of its graph reads (one SSA value); None for
        any other value."""
        val = node.meta.get("val")
        if (
            self.opaque is None
            or not isinstance(val, torch.Tensor)
            or val.ndim != 0
            or val.dtype.is_floating_point
            or val.dtype.is_complex
            or val.dtype is torch.bool
        ):
            return None
        symbol = sympy.Symbol(f"opaque_{len(self.opaque)}", integer=True)
        self.opaque[symbol] = node
        return symbol

    def opaque_loops(self, symbol: sympy.Symbol) -> frozenset[int] | None:
        """The canonical blocks of the loops around the op ``symbol`` stands
        for (``loop_blocks``; None: not known): over the iterations of any
        other loop it holds one value."""
        from .device_ir import control_flow_parent_ids

        assert self.opaque is not None
        graph = self.opaque[symbol].graph
        graph_id = next(
            (info.graph_id for info in self.graphs if info.graph is graph), None
        )
        if graph_id is None:
            return None
        if self._parents is None:
            self._parents = control_flow_parent_ids(self.graphs)
        return loop_blocks(self.graphs, graph_id, self._parents)

    def _device_value(self, node: torch.fx.Node) -> Range:
        """``_node``, in the device's integers.  Every integer value is
        computed in its dtype (a tensor's; a scalar's: the index dtype; an
        expression of block sizes alone is the compiler's).  One that may
        leave it ``wraps`` where the operation keeps residues (a sum,
        difference, product or negation, an iota, a loop's tile values, a
        scalar the device computes as a polynomial); from any other
        operation it is no value the rules model.  A dtype narrower than 32
        bits must hold its values."""
        result = self._lanes(node, self._node(node))
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor):
            dtype = val.dtype
        elif isinstance(val, (int, torch.SymInt)) and not isinstance(val, bool):
            # Triton computes a scalar of int32 arguments in int32.
            dtype = torch.int32
            free = result.lo.free_symbols | result.hi.free_symbols
            if free and free <= self.constants:
                return result
        else:
            return result
        if dtype.is_floating_point or dtype.is_complex or dtype is torch.bool:
            return result
        # pyrefly: ignore [bad-argument-type]
        ring = _ARITHMETIC.get(node.target) in ("add", "sub", "mul") or (
            node.target in (_ATEN.neg.default, operator.neg)
        )
        if ring:
            # Its values stay those modulo the narrowest dtype an operand wraps in.
            narrowest = _narrowest(
                *(
                    self.value(arg).wraps
                    for arg in node.args
                    if isinstance(arg, torch.fx.Node)
                )
            )
            if narrowest is not None and narrowest.itemsize < dtype.itemsize:
                return dataclasses.replace(result, wraps=narrowest)
        elif result.wraps:
            return result  # an operand's (a view, a where, a fill)
        tiles, residues = _tile_functions()
        # A tile function's value is computed through its loop's begins.
        if (
            self._loop_fits(node, dtype)
            if node.target in tiles
            else self.fits(result, dtype)
        ):
            return result
        if dtype.itemsize < 4:
            raise Unsupported(f"a {dtype} value that may wrap")
        if not (
            ring
            or node.target in residues
            or node.target is torch.ops.prims.iota.default
            # A scalar ``scalar`` reads: a polynomial past its other pieces.
            or (
                not isinstance(val, torch.Tensor)
                and node.target not in _ARITHMETIC
                and node.target not in tiles
                and getattr(node.target, "__name__", "")
                not in ("sym_min", "sym_max", "_new_var")
            )
        ):
            raise Unsupported(f"a {node.name} that may leave {dtype}")
        return dataclasses.replace(result, wraps=dtype)

    def _shift(self, item: Range) -> sympy.Expr | None:
        """The one value ``item`` (a value with a clip) adds to its tile's
        indices, None for any other map of them."""
        with contextlib.suppress(Unsupported):
            tile = self.tile_index(cast("int", item.tile))
            # pyrefly: ignore [unsupported-operation]
            if item.step == 1 and _same(item.hi - item.lo, tile.hi - tile.lo):
                # pyrefly: ignore [unsupported-operation]
                return sympy.expand(item.lo - tile.lo)
        return None

    def _boxed_below(self, item: Range) -> bool:
        """Whether a descriptor (TMA, block_ptr) may store or load ``item``'s
        tile shifted below its clip: its box takes the shifted tile whole and
        is cut at the tensor's end only, so lanes past the loop's end land
        below the clip unless the shift is provably nonnegative."""
        shift = self._shift(item)
        return shift is not None and not _holds(shift, self.domain)

    def _lanes(self, node: torch.fx.Node, result: Range) -> Range:
        """``result`` taking the lanes past a loop's end of the operands it
        is computed from (``Range.tile``).  Codegen lays out a block-sized
        operand by its block (``t.index + hl.zeros([B, 1])`` runs the tile's
        lanes along either dim of B): a value whose shape names its tile's
        block in other than one dim keeps no clip."""
        val = node.meta.get("val")
        if result.cap is not None and result.tile is not None:
            block = self.env.canonical_block_id(result.tile)
            dims = [
                size
                for size in (val.shape if isinstance(val, torch.Tensor) else ())
                if isinstance(size, torch.SymInt)
                and (found := _tile_of(self.env, size)) is not None
                and self.env.canonical_block_id(found) == block
            ]
            if len(dims) != 1:
                result = result.unclipped()
        if result.tile is None and result.kind != "data":
            for arg in node.all_input_nodes:
                found = self.cache.get(arg)
                if found is not None and found.tile is not None:
                    return dataclasses.replace(result, tile=found.tile)
        return result

    def _loop_fits(self, node: torch.fx.Node, dtype: torch.dtype) -> bool:
        """Whether every integer the device computes for a tile function fits
        ``dtype``: its loop's begin, its end and every tile value between
        them (inclusive spans)."""
        from ..language import tile_ops

        block_id = self.env.resolve_block_id(
            cast("torch.fx.Node", node.args[0]).meta.get("val")
        )
        if block_id is None:
            return False
        try:
            origin = self.origin(block_id)
            extent = self.extent(block_id)
            # pyrefly: ignore [unsupported-operation]
            spans = [(origin, origin + extent)]
            # A tile's end passes through a begin plus the block; the count,
            # cdiv(end - begin, block), through end - begin plus the block.
            if node.target is tile_ops.tile_end:
                # pyrefly: ignore [unsupported-operation]
                spans = [(origin, origin + extent + self.block(block_id) - 1)]
            elif node.target is tile_ops.tile_count:
                # pyrefly: ignore [unsupported-operation]
                spans.append((extent, extent + self.block(block_id) - 1))
        except Unsupported:
            return False
        # pyrefly: ignore [unsupported-operation]
        return all(self.fits(Range(lo, hi + 1), dtype) for lo, hi in spans)

    def exact(self, item: object) -> Range:
        """``value``, which must be the device's (no ``wraps``)."""
        result = self.value(item)
        if result.wraps:
            raise Unsupported("an operand the device's integers may wrap")
        return result

    def fits(self, item: Range, dtype: torch.dtype) -> bool:
        """Whether ``item``'s values (every lane's) are ``dtype``'s for every
        task (data are any value of it).  A tile's lanes past its loop's end
        moved down by one value (or not at all) a dtype as wide as the index
        dtype holds as codegen's own indices do (it computes them there): their
        clip bounds them."""
        info = torch.iinfo(dtype)
        wide = dtype.itemsize >= self.env.index_dtype.itemsize
        shift = self._shift(item) if item.cap is not None else None
        own = shift is not None and self.holds(-shift)
        # pyrefly: ignore [unsupported-operation]
        top = item.end if wide and own else item.hi
        return item.kind == "data" or (
            # pyrefly: ignore [unsupported-operation]
            self.holds(item.lo - info.min) and self.holds(info.max + 1 - top)
        )

    def holds(self, expression: sympy.Expr) -> bool:
        """``expression >= 0`` for every task (``_holds``), or for every value
        the language allows its symbols: a loop's coordinate below its count
        (and its tiles, a fixed block apart, below its extent), a tensor's
        size or a block size within the index dtype (the runtime picks the
        index dtype from the tensors' sizes), and any other integer any
        value its sign allows (an integer argument may exceed the index
        dtype)."""
        if _holds(expression, self.domain):
            return True
        axes = {coordinate_axis_symbol(a): a for a in self.counts}
        ranges = {
            symbol: self._opaque_range(symbol)
            or ValueRanges(
                1 if symbol.is_positive else 0 if symbol.is_nonnegative else -int_oo,
                self._upper(symbol),
            )
            for item in [expression, *self.counts.values(), *self._extents().values()]
            for symbol in sympy.sympify(item).free_symbols
            if symbol not in axes
        }
        try:
            for symbol, axis in axes.items():
                last = bound_sympy(sympy.sympify(self.counts[axis]), ranges).upper - 1
                block = sympy.sympify(self.blocks.get(axis, 0))
                if block.is_Integer and block > 0 and axis in self._extents():
                    extent = bound_sympy(self._extents()[axis], ranges).upper
                    last = min(last, (extent - 1) // int(block))
                if last < 0:
                    # A loop no value lets run a task (an empty extent) has
                    # no coordinate to range over: the claim is refused.
                    return False
                ranges[symbol] = ValueRanges(0, last)
            return bool(bound_sympy(expression, ranges).lower >= 0)
        except (AssertionError, KeyError, NotImplementedError, TypeError, ValueError):
            return False

    def _opaque_range(self, symbol: sympy.Symbol) -> ValueRanges | None:
        """An opaque symbol's values: its op's dtype's (None: no opaque symbol)."""
        if not self.opaque or symbol not in self.opaque:
            return None
        info = torch.iinfo(self.opaque[symbol].meta["val"].dtype)
        return ValueRanges(info.min, info.max)

    def _upper(self, symbol: sympy.Symbol) -> sympy.Expr:
        """The largest value the language allows ``symbol``: the index
        dtype's for a block size or a tensor's size, less for a size whose
        tensor's other sizes are fixed (the runtime picks the index dtype
        from the inputs' element counts); none for any other, nor for a
        size when an empty input may be wider than the index dtype."""
        info = torch.iinfo(self.env.index_dtype)
        if self._uppers is None:
            self._uppers = dict.fromkeys(self.constants, sympy.Integer(info.max))
            for tensor in () if self.env.wide_empty_grid else self.env.input_sources:
                sizes = [
                    sympy.sympify(
                        size._sympy_() if isinstance(size, torch.SymInt) else size
                    )
                    for size in tensor.size()
                ]
                for size in sizes:
                    if not size.is_Symbol:
                        continue
                    others = [other for other in sizes if other is not size]
                    # Its tensor's element count fits: with fixed other sizes,
                    # so does their product times it.
                    fixed = math.prod(int(o) for o in others if o.is_Integer)
                    spread = fixed > 0 and all(o.is_Integer for o in others)
                    bound = info.max // fixed if spread else info.max
                    key = self.renames.get(size, size)
                    # pyrefly: ignore [bad-specialization]
                    self._uppers[key] = min(
                        self._uppers.get(key, sympy.Integer(info.max)),
                        sympy.Integer(bound),
                    )
        if symbol in self._uppers:
            return self._uppers[symbol]
        origin = self.host.expr_to_origin.get(self.originals.get(symbol, symbol))
        if not self.env.wide_empty_grid and isinstance(
            None if origin is None else origin.origin, TensorSizeOrigin
        ):
            return sympy.Integer(info.max)
        return int_oo

    def _extents(self) -> dict[int, sympy.Expr]:
        """Each loop's extent its tiles begin below (the loops that have one)."""
        if self._extent_cache is None:
            self._extent_cache = {}
            for axis in self.counts:
                if axis < 0:
                    continue  # the walk's copy of a coordinate
                with contextlib.suppress(Unsupported):
                    self._extent_cache[axis] = self.extent(axis)
        return self._extent_cache

    def _node(self, node: torch.fx.Node) -> Range:
        from ..language import memory_ops
        from ..language import tile_ops
        from ..language._tracing_ops import _host_tensor
        from .device_ir import HelperFunctionGraphInfo
        from .device_ir import NodeArgsGraphInfo

        target = node.target
        name = getattr(target, "__name__", str(target))
        base_name = name.split(".")[0]
        val = node.meta.get("val")
        if node.op == "placeholder":
            info = self.graph_info.get(node.graph)
            # A combine function's parameters capture nothing.
            if not isinstance(info, NodeArgsGraphInfo) or isinstance(
                info, HelperFunctionGraphInfo
            ):
                if isinstance(val, (int, torch.SymInt)):
                    return self.scalar(val)
                raise Unsupported("a placeholder without an outer argument")
            outer = info.placeholder_to_outer_arg(node)
            if self._carried is None:
                self._carried = loop_carried(self.graphs)
            if outer in self._carried.get(info.graph_id, ()):
                return Range(sympy.Integer(0), sympy.Integer(0), 1, "data")
            return self.value(outer)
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
        if target in _tile_functions()[0] or target is tile_ops.tile_block_size:
            block_id = self.env.resolve_block_id(
                cast("torch.fx.Node", node.args[0]).meta.get("val")
            )
            if block_id is None:
                raise Unsupported(f"no block for {node.name}")
            if target is tile_ops.tile_index:
                return self.tile_index(block_id)
            if target is tile_ops.tile_block_size:
                return Range.at(self.block(block_id))
            if target is tile_ops.tile_count:
                block = self.block(block_id)
                # pyrefly: ignore[bad-argument-type, unsupported-operation]
                return Range.at(FloorDiv(self.extent(block_id) + block - 1, block))
            begin = self.tile_begin(block_id)
            if target is tile_ops.tile_begin:
                return begin
            if not begin.point:
                raise Unsupported("a tile id or end of a loop the task runs whole")
            if target is tile_ops.tile_id:
                return Range.at(self.tile_id(block_id))
            return Range.at(
                sympy.Min(
                    # pyrefly: ignore [unsupported-operation]
                    begin.lo + self.block(block_id),
                    # pyrefly: ignore [unsupported-operation]
                    self.origin(block_id) + self.extent(block_id),
                )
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
            operand = self.value(node.args[0]).unclipped()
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
            length = self.exact(node.args[0])
            if not length.point:
                raise Unsupported("an iota of varying length")
            count = length.lo
            start = node.kwargs.get("start", 0)
            step = node.kwargs.get("step", 1)
            if not (isinstance(start, int) and isinstance(step, int) and step):
                raise Unsupported("an iota of symbolic start or step")
            # pyrefly: ignore [unsupported-operation]
            last = start + (count - 1) * step
            lo, hi = (last, start + 1) if step < 0 else (start, last + 1)
            return Range(
                sympy.sympify(lo),
                sympy.sympify(hi),
                abs(step),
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
            if base_name == "squeeze" and isinstance(source, torch.Tensor):
                # The dims of one element go; the others keep their lanes (a
                # 0-d tensor's dim 0 or -1 names its one element).
                given = node.args[1] if len(node.args) > 1 else range(source.ndim)
                candidates = {
                    cast("int", dim) % max(source.ndim, 1)
                    for dim in (
                        given if isinstance(given, (list, tuple, range)) else [given]
                    )
                }
                kept = [
                    dim
                    for dim in range(source.ndim)
                    if not (
                        dim in candidates and self.env.known_equal(source.size(dim), 1)
                    )
                ]
                if len(kept) == val.ndim:
                    return dataclasses.replace(
                        operand,
                        axes=frozenset(
                            kept.index(axis + source.ndim) - val.ndim
                            for axis in operand.axes
                            if axis + source.ndim in kept
                        ),
                    )
            # A reshape moves a tile's lanes off the position its mask cuts,
            # and its values' lanes off their axes: every axis may vary.
            operand = operand.unclipped()
            if not operand.axes:
                return operand
            return dataclasses.replace(operand, axes=frozenset(range(-val.ndim, 0)))
        if base_name in _CASTS:
            dtype = node.kwargs.get(
                "dtype", node.args[1] if len(node.args) > 1 else None
            )
            operand = self.exact(node.args[0])
            if dtype is torch.bool:
                kind = _join("bounded", operand.kind)
                return Range(sympy.Integer(0), sympy.Integer(2), 1, kind, operand.axes)
            if dtype is not None and not self.fits(operand, cast("torch.dtype", dtype)):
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
            operand = self.exact(node.args[0])
            low = node.args[1] if len(node.args) > 1 else node.kwargs.get("min")
            high = node.args[2] if len(node.args) > 2 else node.kwargs.get("max")
            if target is _ATEN.clamp_max.default:
                low, high = None, node.args[1]
            lo, hi = operand.lo, operand.hi
            if low is not None:
                bound = self.exact(low)
                if not bound.point:
                    raise Unsupported("a clamp to a varying bound")
                # pyrefly: ignore [unsupported-operation]
                lo, hi = sympy.Max(lo, bound.lo), sympy.Max(hi, bound.lo + 1)
            if high is not None:
                bound = self.exact(high)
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


def loop_carried(graphs: Sequence[GraphInfo]) -> dict[int, set[torch.fx.Node]]:
    """Per graph a loop runs (its body or condition), the outer values the
    loop carries: those a phi after it merges with its outputs.  A body's
    placeholder of one holds what the earlier iterations computed (data),
    not the outer value."""
    from ..language._tracing_ops import _phi
    from ..language._tracing_ops import _while_loop
    from ..language._tracing_ops import is_for_loop_target
    from .device_ir import control_flow_child_graph_ids

    carried: dict[int, set[torch.fx.Node]] = {}
    for info in graphs:
        for loop in info.graph.nodes:
            if is_for_loop_target(loop.target) or loop.target is _while_loop:
                merged = {
                    phi.args[0]
                    for output in loop.users
                    for phi in output.users
                    if phi.target is _phi and phi.args[1] is output
                }
                for child in control_flow_child_graph_ids(loop):
                    carried[child] = merged
    return carried


def kernel_evaluator(
    graphs: Sequence[GraphInfo] = (),
    copies: Callable[[int], tuple[int, ...]] = lambda axis: (axis,),
    sizes: Mapping[int, int] | None = None,
    fold: bool = True,
    opaque: bool = False,
) -> _Evaluator:
    """The evaluator of a kernel's index values in one iteration of every
    loop over ``graphs`` (the device IR's by default): a coordinate per tile
    of each loop (root grids and device loops), on each axis of
    ``copies(block_id)``.  A block size no config fixes is its size in
    ``sizes`` (a config's), else ``block_symbol``, so the values hold for
    every config; one fixed to a value not provably positive (a step), or a
    reduction's (its chunks, or the whole dim), has none.  A reduction is no
    loop here: its tile is its whole dim.  Without ``fold``, a loop of one
    tile keeps its coordinate too, over a count it does not know.  With
    ``opaque``, 0-d integer values of no other range are opaque symbols
    (``_Evaluator.opaque_symbol``)."""
    from ..language._tracing_ops import is_for_loop_target
    from .compile_environment import FixedBlockSizeSource
    from .device_ir import ForLoopGraphInfo

    env = CompileEnvironment.current()
    device_ir = HostFunction.current().device_ir
    graphs = graphs or device_ir.graphs
    renames = _device_symbols(env)
    blocks: dict[int, sympy.Expr] = {}
    for info in env.block_sizes:
        source = info.block_size_source
        if info.reduction:
            continue
        if isinstance(source, FixedBlockSizeSource):
            fixed = _size(source.value)
            fixed = (
                None
                if fixed is None
                else env.definition_constants(fixed).xreplace(renames)
            )
            # pyrefly: ignore [unsupported-operation]
            if fixed is not None and _nonnegative(fixed - 1):
                blocks[info.block_id] = fixed
        elif sizes and info.block_id in sizes:
            blocks[info.block_id] = sympy.Integer(sizes[info.block_id])
        else:
            blocks[info.block_id] = block_symbol(info.block_id)
    loops = {block_id for ids in device_ir.grid_block_ids for block_id in ids}
    # A loop that does not begin at 0 begins at its begin, when every loop
    # over its block begins at that one (None: not known, as a root's).
    begins: dict[int, list[object]] = {block_id: [None] for block_id in loops}
    for info in graphs:
        if isinstance(info, ForLoopGraphInfo):
            loops.update(info.block_ids)
        for call in info.graph.nodes:
            if call.op == "call_function" and is_for_loop_target(call.target):
                block_ids = graphs[call.args[0]].block_ids
                for block_id, begin in zip(block_ids, call.args[1], strict=True):
                    begins.setdefault(block_id, []).append(begin)
    loops -= {info.block_id for info in env.block_sizes if info.reduction}
    origins: dict[int, object] = {}
    for block_id in loops & device_ir.noncanonical_task_origin_block_ids:
        first, *rest = begins.get(block_id, [None])
        same = all(b is first or (type(b) is int and b == first) for b in rest)
        origins[block_id] = first if same else None
    counts: list[tuple[int, sympy.Expr]] = []
    for block_id in sorted(loops):
        block = blocks.get(block_id)
        count = _size(env.block_sizes[block_id].size)
        count = None if count is None else count.xreplace(renames)
        if count is None or block is None:
            count = sympy.Symbol(f"count_{block_id}", integer=True, positive=True)
        elif count.is_Integer and block.is_Integer:
            count = sympy.Integer(-(-int(count) // int(block)))
        # The tiles never outnumber the extent; an empty loop issues nothing.
        # pyrefly: ignore [unsupported-operation]
        count = count if _nonnegative(count - 1) else sympy.Max(count, 1)
        if count == 1 and not fold:
            # A loop of one tile keeps its coordinate (an upper bound).
            count = sympy.Symbol(f"count_{block_id}", integer=True, positive=True)
        counts += [(axis, count) for axis in copies(block_id)]
    domain = CoordinateDomain(
        tuple(axis for axis, _count in counts), tuple(counts), kind="value"
    )
    return _Evaluator(domain, blocks, graphs, origins, renames, opaque)


def _device_symbols(env: CompileEnvironment) -> dict[sympy.Basic, sympy.Expr]:
    """The shape environment's symbols as a kernel reads them: a dynamic
    kernel serves sizes 0 and 1 too, so one the shape environment declares
    positive is only nonnegative."""
    return {
        symbol: sympy.Symbol(symbol.name, integer=True, nonnegative=True)
        for symbol in shape_env_var_hints(env.shape_env)
        # pyrefly: ignore [missing-attribute]
        if symbol.is_positive
    }


def _size(value: object) -> sympy.Expr | None:
    """A block's size or extent as an expression (None: no integer)."""
    if isinstance(value, int):
        return sympy.Integer(value)
    if isinstance(value, torch.SymInt):
        return sympy.sympify(value._sympy_())
    return None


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
            value = evaluator.exact(item)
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
    if (
        isinstance(value, torch.SymInt)
        and (block_id := _tile_of(evaluator.env, value)) is not None
    ):
        # A tile used as an index is its lanes, not its begin.
        return evaluator.tile_index(block_id)
    result = evaluator.value(entry)
    if result.kind == "data":
        return Range(sympy.Integer(0), size, 1, "data", result.axes)
    return result


def loop_blocks(
    graphs: Sequence[GraphInfo], graph_id: int, parents: Mapping[int, int]
) -> frozenset[int] | None:
    """The canonical blocks whose loops run around graph ``graph_id`` of
    ``graphs`` (``parents``: ``control_flow_parent_ids``): its root's grid
    and the device loops it is in, its own included (None: no root reaches
    it).  Inside them codegen masks an index position such a block sizes."""
    from .device_ir import ForLoopGraphInfo

    device_ir = HostFunction.current().device_ir
    env = CompileEnvironment.current()
    roots = dict(zip(device_ir.root_ids, device_ir.grid_block_ids, strict=True))
    blocks: set[int] = set()
    seen: set[int] = set()
    while graph_id not in roots:
        if graph_id in seen or graph_id not in parents:
            return None
        seen.add(graph_id)
        if isinstance(info := graphs[graph_id], ForLoopGraphInfo):
            blocks.update(info.block_ids)
        graph_id = parents[graph_id]
    blocks.update(roots[graph_id])
    return frozenset(env.canonical_block_id(block) for block in blocks)


def _tile_of(env: CompileEnvironment, value: torch.SymInt) -> int | None:
    """The block whose tile ``value`` is (its block size's variable), else None."""
    block_id = env.get_block_id(value)
    if block_id is None or env.block_sizes[block_id].var._sympy_() != value._sympy_():
        return None
    return block_id


def index_position_sizes(index: Sequence[object]) -> list[tuple[object, ...] | None]:
    """Per entry of a memory op's index, the sizes of the output positions
    its dims take, as codegen sizes them: a tile's, its block size; a
    tensor's, its own, but the tensors of a broadcast group share positions,
    each sized by the first tensor that runs along it
    (``tensor_indexer_broadcast_shape``); None for any other entry."""
    env = CompileEnvironment.current()
    fakes = [e.meta.get("val") if isinstance(e, torch.fx.Node) else e for e in index]
    sizes: list[tuple[object, ...] | None] = [
        tuple(fake.size())
        if isinstance(fake, torch.Tensor)
        else (fake,)
        if isinstance(fake, torch.SymInt) and _tile_of(env, fake) is not None
        else None
        for fake in fakes
    ]
    group = env.tensor_indexer_broadcast_group(fakes)
    if group is not None:
        start, tensors = group
        shape = env.tensor_indexer_broadcast_shape(tensors)

        def one(size: object) -> bool:
            # pyrefly: ignore [bad-argument-type]
            return env.size_hint(size) == 1

        # Codegen's Cartesian group (tensors of at most one dim of more than
        # one element) runs a one-dimensional tensor along its own position;
        # any other tensor lies right-aligned.
        cartesian = (
            len(shape) >= 2
            and len(tensors) == len(shape)
            and all(
                tensor.ndim == 1
                or (
                    tensor.ndim > 1
                    and sum(not one(size) for size in tensor.size()) <= 1
                )
                for tensor in tensors
            )
        )
        for i, tensor in enumerate(tensors):
            sizes[start + i] = (
                (shape[i],)
                if cartesian and tensor.ndim == 1
                else tuple(shape[len(shape) - tensor.ndim :])
            )
    return sizes


def index_ranges(
    evaluator: _Evaluator,
    node: torch.fx.Node,
    shape: list[sympy.Expr],
    rank_invariant: bool = False,
) -> tuple[list[object], list[Range]]:
    """The index entries of the memory op ``node`` (``_index_entries``) and,
    per dimension of its tensor of ``shape``, the indices one task may touch
    (``_index_range``; raises ``Unsupported``).  A packed load reads
    anywhere in its tensor (its offsets count 16-value groups of all of it)."""
    from .loop_dependency_checker import flat_offset_loads

    if node.target in flat_offset_loads():
        return [], [
            Range(
                sympy.Integer(0),
                sympy.sympify(size).xreplace(evaluator.renames),
                1,
                "bounded",
            )
            for size in shape
        ]
    index, positions = _index_entries(node, len(shape))
    return index, [
        _index_range(evaluator, node, entry, size, sizes, rank_invariant)
        for entry, size, sizes in itertools.zip_longest(index, shape, positions)
    ]


def _index_entries(
    node: torch.fx.Node, rank: int
) -> tuple[list[object], list[tuple[object, ...] | None]]:
    """The index entries of the memory op ``node`` into its tensor of
    ``rank`` dimensions, new axes dropped (a missing trailing one is a
    whole slice), and the sizes of the output positions each takes
    (``index_position_sizes``).  Only loads, stores and atomics index their
    tensor."""
    from ..language import memory_ops
    from ..language.atomic_ops import ATOMIC_OPS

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
    kept = [
        (entry, sizes)
        for entry, sizes in zip(index, index_position_sizes(index), strict=True)
        if entry is not None
    ]
    if len(kept) > rank:
        raise Unsupported("more indices than dimensions")
    return [entry for entry, _ in kept], [sizes for _, sizes in kept]


def without_zeros(value: object) -> object:
    """``value`` without the integer zeros added to it (``x + y * 0``, which
    broadcasts ``x`` alone: lane for lane the same values; a zero is the
    literal or an integer product with it): the form of a broadcast index the
    barrier walk compares (``loop_dependency_checker._mask_comparison``)."""

    def zero(term: object) -> bool:
        if type(term) is int:
            return term == 0
        fake = term.meta.get("val") if isinstance(term, torch.fx.Node) else None
        return (
            isinstance(term, torch.fx.Node)
            and term.target in (_ATEN.mul.Tensor, _ATEN.mul.Scalar)
            and isinstance(fake, torch.Tensor)
            and not fake.dtype.is_floating_point
            and not fake.dtype.is_complex
            and any(type(a) is int and a == 0 for a in term.args)
        )

    while (
        isinstance(value, torch.fx.Node)
        and value.target in (_ATEN.add.Tensor, _ATEN.add.Scalar)
        and len(value.args) == 2
        and value.kwargs.get("alpha", 1) == 1
    ):
        first, second = value.args
        if zero(second):
            value = first
        elif zero(first):
            value = second
        else:
            break
    return value


def _index_range(
    evaluator: _Evaluator,
    node: torch.fx.Node,
    entry: object,
    size: sympy.Expr,
    sizes: tuple[object, ...] | None,
    rank_invariant: bool,
) -> Range:
    """The indices one task's index ``entry`` (None: a whole slice) of the
    memory op ``node`` touches along a dimension of ``size``, under the tile
    masks codegen gives the output positions of ``sizes``
    (``_Evaluator.masked``).  Indexing in bounds is the language's
    contract, so the range is clipped to the dimension; one of lanes past a
    loop's end no mask cuts (lanes the program has not), or one that
    ``wraps``, must lie within it (the language keeps every dimension in the
    index dtype, so its values there are the device's).  No clip for a scalar
    that counts from the end where it is negative: only the barrier walk
    takes both of its ways (``Range.ways``)."""
    domain = evaluator.domain
    size = sympy.sympify(size).xreplace(evaluator.renames)
    entry = slice(None) if entry is None else entry
    item = evaluator.masked(_dimension(evaluator, entry, size), sizes, node)
    if item.tile is not None:
        # Lanes past a loop's end no mask cuts: no contract keeps their
        # indices in the dimension.
        if not (evaluator.holds(item.lo) and evaluator.holds(size - item.end)):
            raise Unbounded("lanes past a loop's end may leave the dimension")
        item = dataclasses.replace(item, tile=None)
    if evaluator.opaque and (
        sympy.sympify(item.lo).free_symbols | sympy.sympify(item.hi).free_symbols
    ) & set(evaluator.opaque):
        # An index of opaque values (``_Evaluator.opaque_symbol``): no bound
        # places it in the dimension, so no clip; where it ``wraps``, the
        # device's indices are its values modulo 2**32 (the barrier walk's
        # ``_disjoint``).  A loaded number may be below 0, where the device code counts
        # from the end.
        if _counts_from_the_end(evaluator, entry):
            return dataclasses.replace(item, kind="bounded", from_end=size)
        return item
    if item.wraps and not (
        item.wraps.itemsize >= evaluator.env.index_dtype.itemsize
        and evaluator.holds(item.lo)
        # pyrefly: ignore [unsupported-operation]
        and evaluator.holds(size - item.end)
    ):
        raise Unsupported("an index the device's integers may wrap")
    if evaluator.opaque is not None:
        # Within the dimension the values are the device's.
        item = dataclasses.replace(item, wraps=None)
    if not _holds(item.lo, domain):
        if _counts_from_the_end(evaluator, entry):
            if evaluator.opaque is None:
                raise Unsupported("a scalar index that counts from the end if negative")
            return dataclasses.replace(item, kind="bounded", from_end=size)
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
    if rank_invariant and not _rank_free(evaluator, item, size):
        item = Range(sympy.Integer(0), size, 1, "bounded")
    return item


def _counts_from_the_end(evaluator: _Evaluator, entry: object) -> bool:
    """Whether the device code counts an index ``entry`` from the end of its dimension
    where it is negative (``indexing_strategy.scalar_index_from_the_end``)."""
    from .indexing_strategy import scalar_index_may_be_negative

    value = entry.meta.get("val") if isinstance(entry, torch.fx.Node) else entry
    return (
        isinstance(value, torch.SymInt)
        and _tile_of(evaluator.env, value) is None
        and scalar_index_may_be_negative(value)
    )


def footprint(access: TileAccess, domain: CoordinateDomain) -> Footprint:
    """Per dimension of ``access``'s view, the indices one task of ``domain``
    may touch (``index_ranges``)."""
    evaluator = _Evaluator(domain)
    index, dims = index_ranges(
        evaluator,
        _access_node(access),
        [sympy.sympify(size) for size in access.tensor_shape],
        access.rank_invariant,
    )
    must = (
        not access.has_explicit_mask
        and not _coupled(index, dims)
        and all(item.kind == "exact" for item in dims)
    )
    return Footprint(tuple(dims), must)


def _coupled(index: list[object], dims: Sequence[Range | None]) -> set[int]:
    """The dims whose ranges are coupled (a diagonal): tensor indices of more
    than one dim broadcast as a group, and dims of it whose indices vary
    along one of its axes take their values together, not as a box."""
    fakes = [e.meta.get("val") if isinstance(e, torch.fx.Node) else e for e in index]
    group = CompileEnvironment.current().tensor_indexer_broadcast_group(fakes)
    if group is None or all(t.ndim == 1 for t in group[1]):
        return set()
    positions = range(group[0], group[0] + len(group[1]))
    if any(dims[p] is None for p in positions):
        return set(positions)
    return {
        p
        for p in positions
        for q in positions
        # pyrefly: ignore [missing-attribute]
        if p != q and dims[p].axes & dims[q].axes
    }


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


def block_symbol(block_id: int) -> sympy.Symbol:
    """The size of block ``block_id`` before a config picks it."""
    symbol = sympy.Symbol(f"block_{block_id}", integer=True, positive=True)
    _BLOCKS[symbol] = block_id
    return symbol


_BLOCKS: dict[sympy.Basic, int] = {}


@dataclasses.dataclass(frozen=True)
class Span:
    """The indices a memory op takes along one dimension of its view in one
    task, from its footprint (``TileAccess.spans``): for the task's
    coordinate ``c`` of the loop over block ``axis``, exactly ``[offset + c
    * size, offset + (c + 1) * size)`` (a mask may still drop some), clipped
    below ``end`` when set; with no axis the same in every task.  ``offset``
    and ``size`` are free of coordinates; ``block`` is the axis's block size
    (a number, or ``block_symbol``), in which ``size`` may count."""

    axis: int | None
    size: sympy.Expr
    offset: sympy.Expr
    end: sympy.Expr | None = None
    block: sympy.Expr | None = None

    def whole(self, size: IntegerExpression) -> bool:
        """Every index of a dimension of ``size``, in every task."""
        return (
            self.axis is None
            and self.offset == 0
            and _same(self.size, size)
            and (self.end is None or _nonnegative(self.end - self.size))
        )

    def scale(self) -> int | None:
        """``size`` in blocks of its axis (a positive integer), or None."""
        if self.axis is None or self.block is None:
            return None
        scale = sympy.sympify(self.size) / sympy.sympify(self.block)
        return int(scale) if scale.is_Integer and scale >= 1 else None

    def is_tile(self, axis: int) -> bool:
        """Exactly the tile of ``axis``: task ``c`` indexes ``[c, c + 1) *
        block``."""
        return self.axis == axis and self.offset == 0 and self.scale() == 1

    def elements(self, block_size: Callable[[int], int]) -> int | None:
        """``size`` at the block sizes of ``block_size`` (None: no number)."""
        size = sympy.sympify(self.size)
        size = size.xreplace(
            {
                s: sympy.Integer(block_size(_BLOCKS[s]))
                for s in size.free_symbols & _BLOCKS.keys()
            }
        )
        return int(size) if size.is_Integer else None

    def union(self, extent: object) -> tuple[sympy.Expr, sympy.Expr] | None:
        """The indices every tile of its axis takes together, one exact
        interval (one tile without an axis), for an axis over ``extent``
        from 0: up to its clip when its tiles reach it (their count times
        the block reaches the extent), or a whole count of tiles of a fixed
        block, clipped; None otherwise."""
        # pyrefly: ignore [unsupported-operation]
        hi = self.offset + self.size
        if self.axis is not None:
            if self.block is None or not isinstance(extent, int | sympy.Integer):
                return None
            scale = self.scale()
            if (
                self.end is not None
                and scale is not None
                # pyrefly: ignore [unsupported-operation]
                and _nonnegative(self.offset + scale * extent - self.end)
            ):
                return self.offset, self.end
            if not sympy.sympify(self.block).is_Integer:
                return None
            # pyrefly: ignore [unsupported-operation]
            hi = self.offset + -(-int(extent) // int(self.block)) * self.size
        return self.offset, hi if self.end is None else sympy.Min(hi, self.end)


def memory_op_ranges(
    evaluator: _Evaluator, node: torch.fx.Node, shape: Sequence[sympy.Expr]
) -> tuple[list[object], list[Range | None]]:
    """The index entries of the memory op ``node`` (``_index_entries``; none
    for an op that indexes no dimension) and, per dimension of its tensor of
    ``shape``, the indices one task takes along it (``_index_range``; None
    where the evaluator has none, everywhere for an index that may leave its
    dimension), each dimension on its own (``_coupled`` names the dimensions
    a broadcast index tensor moves together)."""
    try:
        index, positions = _index_entries(node, len(shape))
    except Unsupported:
        return [], [None] * len(shape)
    ranges: list[Range | None] = []
    for entry, size, sizes in itertools.zip_longest(index, shape, positions):
        try:
            ranges.append(_index_range(evaluator, node, entry, size, sizes, False))
        except Unbounded:
            return index, [None] * len(shape)
        except Unsupported:
            ranges.append(None)
    return index, ranges


def memory_op_lanes(
    node: torch.fx.Node, rank: int
) -> tuple[tuple[int | None, ...], frozenset[int]]:
    """Per dimension of the tensor (of ``rank`` dimensions) of the memory op
    ``node``, the axis of the op's value (from the right, -1 last) along
    which lane after lane takes the dimension's next index (``_in_order``),
    else None; and the dimensions a scalar indexes (one index each time the
    op runs, whatever its value).  An index tensor of more than one
    dimension broadcasts with its neighbors: no axis is known."""
    from ..language import memory_ops
    from ..language.atomic_ops import ATOMIC_OPS

    index = node.args[1] if len(node.args) > 1 else None
    if isinstance(index, torch.fx.Node):
        index = [index]
    if node.target not in (memory_ops.load, memory_ops.store, *ATOMIC_OPS) or (
        not isinstance(index, (list, tuple))
    ):
        return (None,) * rank, frozenset()
    entries = [*index]
    entries += [slice(None)] * (rank - sum(entry is not None for entry in entries))
    env = CompileEnvironment.current()
    places: dict[int, int] = {}
    points: set[int] = set()
    dim = axes = 0
    broadcast = False
    for entry in entries:
        if entry is None:
            axes += 1  # a new axis
            continue
        value = entry.meta.get("val") if isinstance(entry, torch.fx.Node) else entry
        if isinstance(value, torch.Tensor) and value.ndim > 1:
            broadcast = True
        elif (
            isinstance(entry, slice)
            or (isinstance(value, torch.Tensor) and value.ndim == 1)
            or (isinstance(value, torch.SymInt) and _tile_of(env, value) is not None)
        ):
            # An axis of the value: in order, or not.
            if _in_order(env, entry):
                places[dim] = axes
            axes += 1
        elif isinstance(value, (int, torch.SymInt, torch.Tensor)):
            points.add(dim)
        dim += 1
    if broadcast:
        places = {}
    lanes = tuple(places[d] - axes if d in places else None for d in range(rank))
    return lanes, frozenset(points)


def _in_order(env: CompileEnvironment, entry: object) -> bool:
    """Whether lane after lane of the subscript entry ``entry`` takes the next
    index: a slice of step 1, a tile, or a one-dimensional tensor that is an
    iota of step 1 or a tile's indices, plus or minus one value for every
    lane (through casts)."""
    if isinstance(entry, slice):
        return entry.step in (None, 1)
    if not isinstance(entry, torch.fx.Node):
        return False
    from ..language import tile_ops

    value = entry.meta.get("val")
    if isinstance(value, torch.SymInt):
        return _tile_of(env, value) is not None

    def uniform(item: object) -> bool:
        value = item.meta.get("val") if isinstance(item, torch.fx.Node) else item
        if isinstance(value, torch.Tensor):
            return all(type(size) is int and size == 1 for size in value.shape)
        return isinstance(value, (int, torch.SymInt)) and not isinstance(value, bool)

    node: object = entry
    while isinstance(node, torch.fx.Node):
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor) or value.ndim != 1:
            return False
        if node.target is tile_ops.tile_index:
            return True
        if node.target is torch.ops.prims.iota.default:
            # pyrefly: ignore [bad-return]
            return node.kwargs.get("step", 1) == 1
        # pyrefly: ignore [bad-argument-type]
        operation = _ARITHMETIC.get(node.target)
        name = getattr(node.target, "__name__", "").split(".")[0]
        if operation in ("add", "sub") and len(node.args) == 2:
            if node.kwargs.get("alpha", 1) != 1:
                return False
            first, second = node.args
            if uniform(second):
                node = first
            elif operation == "add" and uniform(first):
                node = second
            else:
                return False
        elif name in _CASTS or name in _PASS_THROUGH:
            node = node.args[0]
        else:
            return False
    return False


def memory_op_spans(
    evaluator: _Evaluator, node: torch.fx.Node, shape: Sequence[sympy.Expr]
) -> tuple[tuple[Span | None, ...], frozenset[int]]:
    """Per dimension of the memory op ``node``'s tensor of ``shape``, its
    ``Span`` (None where its index is no such run, each dimension on its
    own), and the dimensions whose index is data.  ``evaluator`` is
    ``kernel_evaluator(fold=False)``: a loop of one tile keeps its axis."""
    index, ranges = memory_op_ranges(evaluator, node, shape)
    data = frozenset(
        dim for dim, item in enumerate(ranges) if item and item.kind == "data"
    )
    coupled = _coupled(index, ranges)
    # The shape environment's sizes as the kernel's own (not the device's).
    names = evaluator.originals
    coordinates = {coordinate_axis_symbol(axis): axis for axis in evaluator.counts}
    spans: list[Span | None] = []
    for dim, item in enumerate(ranges):
        if item is None or dim in coupled or item.kind != "exact" or item.step != 1:
            spans.append(None)
            continue
        offset = sympy.expand(item.lo)
        # pyrefly: ignore [unsupported-operation]
        size = sympy.expand(item.hi - item.lo)
        moving = sorted(offset.free_symbols & coordinates.keys(), key=str)
        if moving:
            # pyrefly: ignore [unsupported-operation]
            offset = sympy.expand(offset - size * moving[0])
        end = sympy.sympify(item.cap) if item.cap is not None else sympy.Integer(0)
        if len(moving) > 1 or (
            offset.free_symbols | size.free_symbols | end.free_symbols
        ) & {*coordinates}:
            # A clip that moves with the task is no run of one form.
            spans.append(None)
            continue
        axis = coordinates[moving[0]] if moving else None
        spans.append(
            Span(
                axis,
                size.xreplace(names),
                offset.xreplace(names),
                None if item.cap is None else item.cap.xreplace(names),
                # pyrefly: ignore [bad-argument-type]
                None if axis is None else evaluator.blocks.get(axis),
            )
        )
    return tuple(spans), data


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
    itemsize = _element_size(access)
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

    for side, access in (("producer", producer), ("consumer", consumer)):
        if not access.layout_is_symbolically_exact:
            return f"the {side}'s place in its allocation is unknown"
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


def _coordinate_domain_for_axes(
    axis_order: tuple[int, ...],
    *,
    axis_geometry: dict[int, tuple[IntegerExpression, int]],
    identity: int,
) -> CoordinateDomain | None:
    geometry = tuple(axis_geometry.get(axis) for axis in axis_order)
    if any(item is None for item in geometry):
        return None
    concrete_geometry = tuple(item for item in geometry if item is not None)
    for count, block_size in concrete_geometry:
        count_expression = _integer_expression(
            count,
            description="coordinate-domain axis count",
        )
        # pyrefly: ignore [missing-attribute]
        if count_expression.is_nonnegative is not True or block_size <= 0:
            return None
        if count_expression.is_zero is True:
            return None
    return CoordinateDomain(
        axis_order=axis_order,
        axis_counts_items=tuple(
            (axis, concrete_geometry[index][0]) for index, axis in enumerate(axis_order)
        ),
        block_sizes_items=tuple(
            (axis, concrete_geometry[index][1]) for index, axis in enumerate(axis_order)
        ),
        kind="site",
        identity=identity,
    )


def instantiate_coordinate_domains(
    dependency_graph: TileDependencyGraph,
    *,
    axis_geometry: dict[int, tuple[IntegerExpression, int]],
) -> tuple[
    tuple[CoordinateDomain | None, ...],
    tuple[CoordinateDomain | None, ...],
]:
    """Bind root and execution-site domains to selected tile geometry."""
    site_domains = tuple(
        _coordinate_domain_for_axes(
            site.logical_axis_order,
            axis_geometry=axis_geometry,
            identity=site.site_id,
        )
        for site in dependency_graph.execution_sites
    )
    root_site_ids = {
        site.root: site.site_id
        for site in dependency_graph.execution_sites
        if site.is_root
    }
    root_domains = tuple(
        (
            site_domains[root_site_ids[root]]
            if root in root_site_ids
            else _coordinate_domain_for_axes(
                family.logical_axis_order,
                axis_geometry=axis_geometry,
                identity=root,
            )
        )
        for root, family in enumerate(dependency_graph.task_families)
    )
    if any(
        domain is not None and domain.axis_order != family.logical_axis_order
        for domain, family in zip(
            root_domains,
            dependency_graph.task_families,
            strict=True,
        )
    ):
        raise ValueError("root site axes disagree with the task-family domain")
    return root_domains, site_domains


def instantiate_symbolic_dependencies(
    dependency_graph: TileDependencyGraph,
    *,
    root_domains: tuple[CoordinateDomain | None, ...],
    site_domains: tuple[CoordinateDomain | None, ...],
    prove_nonnegative: Callable[[sympy.Expr], bool] | None = None,
) -> tuple[TileDependencyRelation, ...]:
    """Instantiate site dependencies without enumerating task instances."""
    if len(root_domains) != len(dependency_graph.task_families):
        raise ValueError("root domain count disagrees with the dependency graph")
    if len(site_domains) != len(dependency_graph.execution_sites):
        raise ValueError("site domain count disagrees with the dependency graph")

    access_by_id = {access.access_id: access for access in dependency_graph.accesses}

    def endpoints(
        access: TileAccess,
    ) -> tuple[tuple[int | None, CoordinateDomain], ...]:
        site_ids = (
            dependency_graph.site_ids_by_access[access.access_id]
            if 0 <= access.access_id < len(dependency_graph.site_ids_by_access)
            else ()
        )
        if not site_ids:
            root_domain = root_domains[access.root]
            return () if root_domain is None else ((None, root_domain),)
        result: list[tuple[int | None, CoordinateDomain]] = []
        for site_id in site_ids:
            domain = site_domains[site_id]
            # Conditional sites still describe the conservative set of memory
            # accesses that may occur. Counter selection separately requires a
            # site that can publish or wait on every execution.
            if domain is not None:
                result.append((site_id, domain))
        return tuple(result)

    result: list[TileDependencyRelation] = []
    for edge in dependency_graph.edges:
        axes_have_canonical_origins = all(
            axis.canonical_origin
            for root in (edge.producer_root, edge.consumer_root)
            for axis in dependency_graph.task_families[root].axes
        )
        for access_dependency in edge.access_dependencies:
            producer_access = access_by_id[access_dependency.producer_access_id]
            consumer_access = access_by_id[access_dependency.consumer_access_id]
            producer_endpoints = endpoints(producer_access)
            consumer_endpoints = endpoints(consumer_access)
            if not producer_endpoints or not consumer_endpoints:
                result.append(
                    TileDependencyRelation(
                        dependency_id=access_dependency.dependency_id,
                        consumer_access_id=consumer_access.access_id,
                        producer_root=edge.producer_root,
                        consumer_root=edge.consumer_root,
                        producer_site_id=None,
                        consumer_site_id=None,
                        incidence=None,
                    )
                )
                continue
            for producer_site_id, producer_domain in producer_endpoints:
                for consumer_site_id, consumer_domain in consumer_endpoints:
                    found: Incidence | str = "a loop does not start at 0 or has a step"
                    if axes_have_canonical_origins and (
                        dependency_graph.noncanonical_axes.isdisjoint(
                            (*producer_domain.axis_order, *consumer_domain.axis_order)
                        )
                    ):
                        found = incidence(
                            producer_access,
                            producer_domain,
                            consumer_access,
                            consumer_domain,
                            prove_nonnegative,
                        )
                    result.append(
                        TileDependencyRelation(
                            dependency_id=access_dependency.dependency_id,
                            consumer_access_id=consumer_access.access_id,
                            producer_root=edge.producer_root,
                            consumer_root=edge.consumer_root,
                            producer_site_id=producer_site_id,
                            consumer_site_id=consumer_site_id,
                            incidence=None if isinstance(found, str) else found,
                            failure=found if isinstance(found, str) else None,
                        )
                    )
    return tuple(result)


def consumer_to_preceding_site_relation(
    dependency_graph: TileDependencyGraph,
    *,
    site_domains: tuple[CoordinateDomain | None, ...],
    preceding_site_id: int,
    consumer_site_id: int,
    consumer_access_id: int,
) -> CoordinateRelation | None:
    """Map a consumer site to a preceding site in local program order."""
    sites = dependency_graph.execution_sites
    if len(site_domains) != len(sites):
        raise ValueError("site domain count disagrees with the dependency graph")
    preceding_site = sites[preceding_site_id]
    consumer_site = sites[consumer_site_id]
    preceding_domain = site_domains[preceding_site_id]
    consumer_domain = site_domains[consumer_site_id]
    if (
        preceding_site.root != consumer_site.root
        or preceding_domain is None
        or consumer_domain is None
        or preceding_domain.parameter_symbols
        or consumer_domain.parameter_symbols
    ):
        return None
    try:
        consumer_access = next(
            access
            for access in dependency_graph.accesses
            if access.access_id == consumer_access_id
        )
    except StopIteration:
        return None
    if consumer_access.graph_node_index < 0:
        return None

    def lineage(site_id: int) -> tuple[int, ...]:
        result: list[int] = []
        current: int | None = site_id
        while current is not None:
            result.append(current)
            current = sites[current].parent_site_id
        result.reverse()
        return tuple(result)

    preceding_lineage = lineage(preceding_site_id)
    consumer_lineage = lineage(consumer_site_id)
    common_length = 0
    for preceding_ancestor, consumer_ancestor in zip(
        preceding_lineage, consumer_lineage, strict=False
    ):
        if preceding_ancestor != consumer_ancestor:
            break
        common_length += 1
    if not common_length:
        return None

    if common_length == len(preceding_lineage):
        equal_axes = preceding_domain.axis_order
    else:
        preceding_child = sites[preceding_lineage[common_length]]
        preceding_node_index = preceding_child.callsite_path[-1][0]
        if common_length == len(consumer_lineage):
            consumer_node_index = consumer_access.graph_node_index
        else:
            consumer_child = sites[consumer_lineage[common_length]]
            consumer_node_index = consumer_child.callsite_path[-1][0]
        if preceding_node_index >= consumer_node_index:
            return None
        common_site_id = preceding_lineage[common_length - 1]
        common_domain = site_domains[common_site_id]
        if common_domain is None:
            return None
        equal_axes = common_domain.axis_order

    if any(axis not in consumer_domain.axis_counts for axis in equal_axes):
        return None
    equal_axis_set = frozenset(equal_axes)
    return CoordinateRelation(
        source_domain=consumer_domain,
        target_domain=preceding_domain,
        pieces=(
            _CoordinateRelationPiece(
                source_bounds_items=_full_bounds(consumer_domain),
                target_ranges=tuple(
                    (
                        axis,
                        coordinate_axis_symbol(axis),
                        coordinate_axis_symbol(axis) + 1,  # pyrefly: ignore[unsupported-operation]
                        1,
                    )
                    if axis in equal_axis_set
                    else (
                        axis,
                        sympy.Integer(0),
                        sympy.Integer(preceding_domain.axis_counts[axis]),
                        1,
                    )
                    for axis in preceding_domain.axis_order
                ),
            ),
        ),
    )


def _allocation_region_from_bounds(
    access: TileAccess,
    bounds: tuple[tuple[int, int], ...],
    exact_dimensions: tuple[bool, ...],
) -> AllocationRegion:
    shape = access.tensor_shape
    strides = access.tensor_strides
    element_size = _element_size(access)
    if any(begin >= end for begin, end in bounds):
        return AllocationRegion(
            (access.storage_offset, access.storage_offset),
            True,
            (shape, strides, access.storage_offset),
            bounds,
            all(exact_dimensions),
            access.layout_is_injective,
            element_size=element_size,
        )

    address_begin = access.storage_offset
    address_end = access.storage_offset
    for (begin, end), stride in zip(bounds, strides, strict=True):
        first = begin * stride
        last = (end - 1) * stride
        address_begin += min(first, last)
        address_end += max(first, last)
    address_end += 1

    coordinates_are_exact = all(exact_dimensions)
    active_strides = sorted(
        (abs(stride), end - begin)
        for (begin, end), stride in zip(bounds, strides, strict=True)
        if end - begin > 1
    )
    expected_stride = 1
    is_contiguous = coordinates_are_exact
    for stride, length in active_strides:
        if stride != expected_stride:
            is_contiguous = False
            break
        expected_stride *= length

    return AllocationRegion(
        (address_begin, address_end),
        is_contiguous,
        (shape, strides, access.storage_offset),
        bounds,
        coordinates_are_exact,
        access.layout_is_injective,
        element_size=element_size,
    )


def disjoint_2d_row_major_column_slices(
    *,
    left_row_stride_bytes: int,
    left_offset_bytes: int,
    left_col_begin_bytes: int,
    left_col_end_bytes: int,
    right_row_stride_bytes: int,
    right_offset_bytes: int,
    right_col_begin_bytes: int,
    right_col_end_bytes: int,
) -> bool:
    """Prove two 2-D row-major column slices sharing an outer byte row stride
    touch disjoint column byte intervals modulo ``row_stride_bytes``.

    Both slices must stay within a single row (no wraparound past
    ``row_stride_bytes``), so disjoint residue intervals guarantee no common
    byte across any pair of rows.
    """
    if (
        left_row_stride_bytes <= 0
        or left_row_stride_bytes != right_row_stride_bytes
        or left_offset_bytes < 0
        or right_offset_bytes < 0
        or not (0 <= left_col_begin_bytes <= left_col_end_bytes)
        or not (0 <= right_col_begin_bytes <= right_col_end_bytes)
    ):
        return False
    row_bytes = left_row_stride_bytes
    l_base = left_offset_bytes % row_bytes
    r_base = right_offset_bytes % row_bytes
    l_start = l_base + left_col_begin_bytes
    l_end = l_base + left_col_end_bytes
    r_start = r_base + right_col_begin_bytes
    r_end = r_base + right_col_end_bytes
    return (
        l_end <= row_bytes
        and r_end <= row_bytes
        and (l_end <= r_start or r_end <= l_start)
    )


def _comparable_intervals(
    left: AllocationRegion,
    right: AllocationRegion,
) -> tuple[tuple[int, int], tuple[int, int], int | None] | None:
    """Return ``(left_interval, right_interval, unit_bytes)`` in common units.

    Regions with equal ``element_size`` (including synthetic untyped regions
    where both are ``None``) stay in their shared element units; regions with
    distinct positive element sizes are scaled to byte intervals
    (``unit_bytes=1``); comparing a typed region against an untyped one
    declines (``None``).
    """
    left_interval = left.address_interval
    right_interval = right.address_interval
    if left_interval is None or right_interval is None:
        return None
    l_es = left.element_size
    r_es = right.element_size
    if l_es is None and r_es is None:
        return left_interval, right_interval, None
    if l_es is None or r_es is None or l_es <= 0 or r_es <= 0:
        return None
    if l_es == r_es:
        return left_interval, right_interval, l_es
    return (
        (left_interval[0] * l_es, left_interval[1] * l_es),
        (right_interval[0] * r_es, right_interval[1] * r_es),
        1,
    )


def allocation_regions_may_overlap(
    left: AllocationRegion,
    right: AllocationRegion,
) -> bool:
    comparable = _comparable_intervals(left, right)
    if comparable is not None:
        left_interval, right_interval, _unit = comparable
        if (
            left_interval[1] <= right_interval[0]
            or right_interval[1] <= left_interval[0]
        ):
            return False
    if (
        left.layout is not None
        and right.layout is not None
        and left.element_size is not None
        and right.element_size is not None
        and left.element_size > 0
        and right.element_size > 0
        and len(left.coordinate_bounds) == 2
        and len(right.coordinate_bounds) == 2
    ):
        _ls, left_strides, left_offset = left.layout
        _rs, right_strides, right_offset = right.layout
        if (
            len(left_strides) == 2
            and len(right_strides) == 2
            and left_strides[1] == 1
            and right_strides[1] == 1
        ):
            l_es = left.element_size
            r_es = right.element_size
            l_col_begin, l_col_end = left.coordinate_bounds[1]
            r_col_begin, r_col_end = right.coordinate_bounds[1]
            if disjoint_2d_row_major_column_slices(
                left_row_stride_bytes=left_strides[0] * l_es,
                left_offset_bytes=left_offset * l_es,
                left_col_begin_bytes=l_col_begin * l_es,
                left_col_end_bytes=l_col_end * l_es,
                right_row_stride_bytes=right_strides[0] * r_es,
                right_offset_bytes=right_offset * r_es,
                right_col_begin_bytes=r_col_begin * r_es,
                right_col_end_bytes=r_col_end * r_es,
            ):
                return False
    return not (
        left.layout is not None
        and left.layout == right.layout
        and left.element_size == right.element_size
        and left.injective
        and right.injective
        and left.coordinate_bounds
        and len(left.coordinate_bounds) == len(right.coordinate_bounds)
        and any(
            left_end <= right_begin or right_end <= left_begin
            for (left_begin, left_end), (right_begin, right_end) in zip(
                left.coordinate_bounds,
                right.coordinate_bounds,
                strict=True,
            )
        )
    )


def _region_must_cover(cover: AllocationRegion, target: AllocationRegion) -> bool:
    comparable = _comparable_intervals(cover, target)
    if cover.is_exact_contiguous and comparable is not None:
        cover_interval, target_interval, _unit = comparable
        if (
            cover_interval[0] <= target_interval[0]
            and target_interval[1] <= cover_interval[1]
        ):
            return True
    return (
        cover.coordinates_are_exact
        and cover.layout is not None
        and cover.layout == target.layout
        and cover.element_size == target.element_size
        and len(cover.coordinate_bounds) == len(target.coordinate_bounds)
        and all(
            cover_begin <= target_begin and target_end <= cover_end
            for (cover_begin, cover_end), (target_begin, target_end) in zip(
                cover.coordinate_bounds,
                target.coordinate_bounds,
                strict=True,
            )
        )
    )


def _linear_region(
    begin: int, end: int, *, element_size: int | None = None
) -> AllocationRegion:
    return AllocationRegion((begin, end), True, element_size=element_size)


def _intersect_regions(
    left: AllocationRegion,
    right: AllocationRegion,
) -> AllocationRegion:
    comparable = _comparable_intervals(left, right)
    if comparable is None:
        return AllocationRegion(None, False)
    left_interval, right_interval, unit = comparable
    begin = max(left_interval[0], right_interval[0])
    end = min(left_interval[1], right_interval[1])
    if left.is_exact_contiguous and right.is_exact_contiguous:
        return _linear_region(begin, end, element_size=unit)
    return AllocationRegion((begin, end), False, element_size=unit)


def _subtract_regions(
    target: AllocationRegion,
    covers: tuple[AllocationRegion, ...],
) -> tuple[AllocationRegion, ...]:
    """Return the definitely-uncovered portion of ``target``."""
    pieces = (target,)
    for cover in covers:
        next_pieces: list[AllocationRegion] = []
        for piece in pieces:
            if _region_must_cover(cover, piece):
                continue
            comparable = _comparable_intervals(piece, cover)
            if (
                piece.is_exact_contiguous
                and cover.is_exact_contiguous
                and comparable is not None
            ):
                piece_interval, cover_interval, unit = comparable
                overlap_begin = max(piece_interval[0], cover_interval[0])
                overlap_end = min(piece_interval[1], cover_interval[1])
                if overlap_begin < overlap_end:
                    if piece_interval[0] < overlap_begin:
                        next_pieces.append(
                            _linear_region(
                                piece_interval[0], overlap_begin, element_size=unit
                            )
                        )
                    if overlap_end < piece_interval[1]:
                        next_pieces.append(
                            _linear_region(
                                overlap_end, piece_interval[1], element_size=unit
                            )
                        )
                    continue
            next_pieces.append(piece)
        pieces = tuple(next_pieces)
    return pieces


def _crosses_ranks(first: TileAccess, second: TileAccess) -> bool:
    """Whether another rank can run one of two aliasing accesses."""
    return first.owner_rank is not None or second.owner_rank is not None


def _subtract_reaching_accesses(
    reaching: list[_ReachingAccess],
    writes: tuple[_ReachingAccess, ...],
) -> list[_ReachingAccess]:
    cover_regions = tuple(write.region for write in writes)
    return [
        _ReachingAccess(entry.root, entry.access, residual)
        for entry in reaching
        for residual in _subtract_regions(entry.region, cover_regions)
    ]


def _reject_same_root_cross_rank_hazards(root_accesses: list[TileAccess]) -> None:
    """No transport orders a store and a load of two ranks inside one root.

    Tasks of one root are unordered on every rank, so overlapping stores are the
    program's race; pushes to peers order against later roots like local stores.
    """
    for first, second in itertools.combinations_with_replacement(root_accesses, 2):
        if (
            first.allocation_id == second.allocation_id
            and _crosses_ranks(first, second)
            and {first.kind, second.kind} == {"store", "load"}
            and not (first.is_atomic and second.is_atomic)
        ):
            raise exc.CrossLoopSchedulingError(
                f"because root {first.root} may race with another rank on a "
                f"symmetric allocation ({first.kind}/{second.kind}); load peer "
                "data only in a later root than the one that stores it"
            )


def _warn_remote_reads_without_producer(
    graph: TileDependencyGraph, device_ir: DeviceIR
) -> None:
    """No transport orders a peer load of an allocation no root stores.

    Remote reads wait only for producers in the kernel (in-band epochs, peer
    counters), not for an earlier kernel's writes; host synchronization the
    compiler cannot see may order them, so this warns. A hint load only
    steers prefetches.
    """
    from .compile_environment import warning
    from .cross_loop_report import RootNames

    stored = {
        access.allocation_id for access in graph.accesses if access.kind == "store"
    }
    loads = {
        (access.root, access.allocation_id): access
        for access in reversed(graph.accesses)
        if access.kind == "load"
        and access.owner_rank is not None
        and not access.hint
        and access.allocation_id not in stored
    }
    names = RootNames(device_ir, graph)
    for (root, _), load in sorted(loads.items()):
        warning(
            exc.RemoteReadWithoutProducer(
                names.root(root), names.access(load.access_id)
            )
        )


def _scatter_position(store: TileAccess) -> int | None:
    """The one dimension a row scatter store indexes with data, else None."""
    data = sorted(store.data_dims)
    return data[0] if len(data) == 1 else None


def _entry_position(index: Sequence[object], dim: int) -> int:
    """The position in a subscript ``index`` of tensor dimension ``dim``'s
    entry (a new axis takes none)."""
    return [p for p, entry in enumerate(index) if entry is not None][dim]


def scatter_operands(
    device_ir: DeviceIR, store: TileAccess
) -> tuple[list[object], object]:
    """The subscript and the mask of a row scatter ``store``'s ``hl.store``."""
    node = next(
        node
        for node in device_ir.graphs[store.graph_id].graph.nodes
        if store.access_id in node.meta.get(TILE_ACCESS_META, ())
    )
    return cast("list[object]", node.args[1]), node.args[3]


def _scatter_rows_fit(store: TileAccess, index: list[object], mask: object) -> bool:
    """Whether a row scatter keys and masks its tile by row alone: its row index
    is a vector (or one row) and its mask, broadcast against the tile from the
    right, varies along the rows' axis only."""
    from .compile_environment import CompileEnvironment
    from .indexing_strategy import index_axes

    position = _scatter_position(store)
    assert position is not None
    position = _entry_position(index, position)
    rows = index[position]
    assert isinstance(rows, torch.fx.Node)
    if rows.meta["val"].ndim > 1:
        return False
    if not isinstance(mask, torch.fx.Node):
        return True
    rank, axes = index_axes(index)
    shape = mask.meta["val"].shape
    env = CompileEnvironment.current()
    return all(
        dim + rank - len(shape) in axes[position] or env.known_equal(size, 1)
        for dim, size in enumerate(shape)
    )


def _inband_failure(
    accesses: list[TileAccess],
    task_families: tuple[TaskFamily, ...],
    runs_at_root: Callable[[TileAccess], bool],
    runs_in_root_branch: Callable[[TileAccess], bool],
    scatter_rows_fit: Callable[[TileAccess], bool],
    world_size: int,
) -> str | None:
    """The first rule a symmetric allocation breaks for inband transport."""
    # The push and the poll take the axes of an access's value for the
    # tensor's dims: they pack lanes along the last one, which behind a
    # trailing new axis (``symm[row, cols, None]``) is the unit axis.  The
    # rule stands ahead of every other, so no form of the push (a gated
    # store, Lamport words) takes such an access.
    if any(access.new_axes for access in accesses):
        return "R12: no access with a new axis in its subscript"
    stores = [access for access in accesses if access.kind == "store"]
    store = stores[0]
    # A store gated by a launch-uniform mask writes its whole tile or nothing
    # in a launch: its words travel when the gate is on, and R9 makes every
    # peer load carry the gate, so no rank polls words a gated-off launch
    # never pushes. Ranks must agree on the gate's value, as on any launch
    # input deciding whether a peer's words exist this launch: a rank gated on
    # while a peer is gated off waits for pushes that never come. The rank
    # digest checks only that they gate on the same predicate. A word a gate
    # keeps off for 2**32 launches could alias its epoch tag.
    gated = (
        store.has_explicit_mask
        and store.mask_is_uniform
        and _scatter_position(store) is None
    )
    if gated:
        store = dataclasses.replace(store, has_explicit_mask=False)
    root_axes = task_families[store.root].logical_axis_order
    # Every index but a whole dimension or one constant element (None: a
    # constant run of more, an unknown index).
    tile_axes = [
        None if span is None else span.axis
        for span, size in zip(store.spans, store.tensor_shape, strict=True)
        if not (
            span is not None
            and span.axis is None
            and (span.whole(size) or span.size == 1)
        )
    ]
    # One task writes each tile once: full slices, static indices and distinct
    # root axes. R2 checks that the tiles still fill the whole buffer.
    position = _scatter_position(store)
    scatter = position is not None
    if not (
        len(stores) == 1
        and store.owner_rank is None
        and not store.is_atomic
        and (
            _scatter_tile(store, task_families[store.root], runs_in_root_branch)
            if scatter
            else (
                not store.has_explicit_mask
                and runs_at_root(store)
                and len(set(root_axes)) == len(root_axes) == len(tile_axes)
                and set(tile_axes) == set(root_axes)
            )
        )
    ):
        return "R1: one unmasked store through the local view, one tile per task"
    if scatter and not scatter_rows_fit(store):
        return "R10: a scatter keys and masks its tile by row alone"
    region = _inband_store_region(store, task_families[store.root])
    numel = math.prod(region.layout[0]) if region.layout is not None else 0
    row_major = True
    if scatter:
        # Rows land anywhere: the consumer keys row-major offsets back to rows.
        assert region.address_interval is not None
        numel = region.address_interval[1]
        row_major = store.storage_offset == 0 and all(
            stride == math.prod(store.tensor_shape[dim + 1 :])
            for dim, stride in enumerate(store.tensor_strides)
        )
    peer_loads = [access for access in accesses if access.owner_rank is not None]
    layout = (store.tensor_shape, store.tensor_strides, store.storage_offset)
    # The tiles fill the buffer exactly, so every element is written once.
    if not (
        row_major
        and region.is_exact_contiguous
        and region.address_interval == (0, numel)
        and numel > 0
        and store.dtype is not None
        and store.dtype.itemsize <= 4
        and store.dtype is not torch.bool
        and not store.dtype.is_complex
        # Places in the buffer compare only for known ones (a scatter's region
        # is the whole buffer whatever its store's layout).
        and all(access.layout_is_symbolically_exact for access in accesses)
        and all(
            (
                (load.tensor_shape, load.tensor_strides, load.storage_offset) == layout
                or (not scatter and _same_dense_storage(load, numel))
            )
            and load.dtype == store.dtype
            for load in peer_loads
        )
    ):
        return "R2: the store fills a dense buffer of at most 4-byte elements"
    if any(load.root <= store.root for load in peer_loads):
        return "R3: peer loads run in a later root than the store"
    if gated and not all(
        load.mask_uniform_terms >= stores[0].mask_uniform_terms for load in peer_loads
    ):
        return "R9: every peer load of a gated store carries its gate"
    # Every rank receives the whole buffer, so no polled rank's reads may surely miss
    # part of it. A read may touch its whole interval, or all of an unknown one.
    if _misses_a_polled_rank(region, peer_loads, task_families, exact=False):
        return "R6: peer loads read the whole buffer of each polled rank"
    if 8 * world_size * numel > _INBAND_PUSH_BYTES:
        return f"R7: each rank pushes at most {_INBAND_PUSH_BYTES >> 20} MiB of tagged words"
    # Every rank then reads each scatter row it may have to fetch from the owner.
    if scatter and not all(
        runs_at_root(load) and not load.has_explicit_mask for load in peer_loads
    ):
        return "R8: a scatter's peer loads run unmasked at root"
    return None


def _inband_store_region(store: TileAccess, family: TaskFamily) -> AllocationRegion:
    """The buffer region an inband store fills: its tiles' region, or the whole
    buffer for a scatter, whose rows land anywhere."""
    if _scatter_position(store) is None:
        return _access_region(store, family)
    shape = [
        _concrete_integer(extent, description="inband shape")
        for extent in store.tensor_shape
    ]
    return _linear_region(
        0,
        math.prod(shape),
        element_size=_element_size(store),
    )


def _surely_read_in_full(
    accesses: list[TileAccess],
    task_families: tuple[TaskFamily, ...],
) -> bool:
    """Whether the peer loads of an inband allocation surely read each polled
    rank's whole buffer: R6 with exact regions in place of bounding intervals.
    A region bounds each dimension apart, so a load whose subscripts share a
    tile axis (a diagonal) does not count."""
    store = next(access for access in accesses if access.kind == "store")
    peer_loads = [access for access in accesses if access.owner_rank is not None]
    region = _inband_store_region(store, task_families[store.root])
    return not _misses_a_polled_rank(region, peer_loads, task_families, exact=True)


def _misses_a_polled_rank(
    region: AllocationRegion,
    peer_loads: list[TileAccess],
    task_families: tuple[TaskFamily, ...],
    *,
    exact: bool,
) -> bool:
    """Whether the peer loads of some polled rank leave part of ``region``
    unread: may (``exact``: only the regions they surely read cover), or surely
    (each load covering its whole bounding interval, or all of an unknown
    one)."""
    for rank in {load.owner_rank for load in peer_loads}:
        reads = [
            _access_region(load, task_families[load.root])
            for load in peer_loads
            if load.owner_rank == rank
        ]
        if not exact:
            whole = region.address_interval
            assert whole is not None
            reads = [
                _linear_region(*read.address_interval, element_size=read.element_size)
                if read.address_interval is not None
                else _linear_region(*whole, element_size=region.element_size)
                for read in reads
            ]
        if _subtract_regions(region, tuple(reads)):
            return True
    return False


def _same_dense_storage(load: TileAccess, numel: int) -> bool:
    """Whether ``load`` views the whole buffer an inband store fills, densely
    from its start (the test R2 puts to the store's own tiles), in any shape or
    dimension order.

    Pushes and polls both address a word by the element's offset from the
    tensor's start, so such a view reads exactly the words the store pushed.
    Density also keeps the strides above a stride-1 last dimension multiples of
    its extent, so of a word's lanes, which `_word_poll` assumes.
    """
    try:
        bounds = tuple(
            (0, _concrete_integer(extent, description="inband shape"))
            for extent in load.tensor_shape
        )
        for stride in load.tensor_strides:
            _concrete_integer(stride, description="inband stride")
    except ValueError:
        return False
    region = _allocation_region_from_bounds(load, bounds, (True,) * len(bounds))
    return region.is_exact_contiguous and region.address_interval == (0, numel)


def _scatter_tile(
    store: TileAccess,
    family: TaskFamily,
    runs_in_root_branch: Callable[[TileAccess], bool],
) -> bool:
    """Whether each task of a row scatter writes whole aligned blocks of its rows.

    The store runs once per task, at root or in a root-level branch, and every
    other dimension is whole, one constant element, or runs of a root axis
    from 0 (whole tiles, or dense spans of them).
    """
    position = _scatter_position(store)
    return (
        position is not None
        and runs_in_root_branch(store)
        and all(
            axis.canonical_origin and isinstance(axis.extent, int | sympy.Integer)
            for axis in family.axes
        )
        and all(
            span is not None
            and (
                span.whole(size)
                or (span.axis is None and span.size == 1)
                or (
                    span.axis in family.logical_axis_order
                    and span.offset == 0
                    and span.scale() is not None
                )
            )
            for dim, (span, size) in enumerate(
                zip(store.spans, store.tensor_shape, strict=True)
            )
            if dim != position
        )
    )


# Per element type, the bits a Lamport lane reserves for "unwritten": a negative
# NaN (payload 1 where the type has payload bits to spare; float8_e4m3fn's only
# negative NaN, 0xFF, which a cast of a negative NaN does produce). A lane stores
# enc(x) = bits(x) ^ key, zero only while unwritten; the key's own NaN travels as
# key ^ sign, the same NaN made positive, so every other value, -0 included,
# arrives bit for bit. Types with one NaN encoding (fnuz float8, e8m0) have none
# to spare.
LAMPORT_KEYS: dict[torch.dtype, int] = {
    torch.float32: 0xFF800001,
    torch.float16: 0xFC01,
    torch.bfloat16: 0xFF81,
    torch.float8_e5m2: 0xFD,
    torch.float8_e4m3fn: 0xFF,
}


def _inband_extent(
    store: TileAccess,
    dim: int,
    block_size: Callable[[int], int],
) -> int | None:
    """``TileDependencyGraph.inband_extent``: the span's elements under
    ``block_size``, if every task's starts at a multiple of them."""
    extent = _concrete_integer(store.tensor_shape[dim], description="inband shape")
    span = store.spans[dim]
    if span is None:
        return None
    if span.whole(extent):
        return extent
    elements = span.elements(block_size)
    offset = sympy.sympify(span.offset)
    if elements == 1:
        return 1
    if not elements or not offset.is_Integer:
        return None
    return None if int(offset) % elements else elements


def _inband_row(
    store: TileAccess,
    block_size: Callable[[int], int],
) -> int:
    """``TileDependencyGraph.inband_row``: one element unless the value's last
    axis takes the last dimension's indices lane after lane.  A tile that does
    not divide the dimension (its last one masked short, or past its end)
    still covers aligned runs of the elements both counts divide."""
    dim = len(store.tensor_shape) - 1
    if store.lane_axes[dim:] != (-1,):
        return 1
    row = _concrete_integer(store.tensor_shape[dim], description="inband shape")
    extent = _inband_extent(store, dim, block_size) or 1
    stride = _concrete_integer(store.tensor_strides[dim], description="inband stride")
    return math.gcd(extent, row) if stride == 1 else 1


def _lamport_failure(
    accesses: list[TileAccess],
    read_in_full: bool,
    fixed_block_size: Callable[[int], int | None],
) -> str | None:
    """Why an inband allocation's words cannot travel as Lamport words, else None.

    A reader zeroes the Lamport words it read in the previous launch's slot,
    and a source writes a slot again three launches on, after reading this
    rank's pushes of the launch in between: every rank must surely poll every
    word, every launch.  A Lamport word holds 8 bytes of one tile row
    (``_inband_row``): codegen refuses a config whose rows do not fill words,
    so rows no config fills (``fixed_block_size``: the block size of an axis
    no config moves, else None) make no candidate the search would propose.
    """
    store = next(access for access in accesses if access.kind == "store")
    if _scatter_position(store) is not None:
        return "a scatter (its fallback words carry the epoch)"
    if store.has_explicit_mask:
        # A slot the gate skipped keeps an older launch's words, unread and
        # never re-armed.
        return "a gated store"
    if store.dtype not in LAMPORT_KEYS:
        return f"{store.dtype}: no spare NaN encoding to mean unwritten"
    if not read_in_full:
        return "a rank may not poll every word"
    lanes = 8 // store.dtype.itemsize
    moved = False

    def block_size(block_id: int) -> int:
        nonlocal moved
        size = fixed_block_size(block_id)
        moved |= size is None
        return lanes if size is None else size

    dim = len(store.tensor_shape) - 1
    if _inband_row(store, block_size) % lanes and (
        # A config moves some axis to tiles of whole words, unless the
        # tensor's last dim is strided or no multiple of a word.
        not moved
        or _concrete_integer(store.tensor_strides[dim], description="inband stride")
        != 1
        or _concrete_integer(store.tensor_shape[dim], description="inband shape")
        % lanes
    ):
        return "its tiles' rows fill no 8-byte word under any config"
    return None


def configured_transports(config: Config) -> dict[int, str]:
    """A normalized config's transport by allocation (``cross_loop_transport``,
    one value per ``ConfigSpec.cross_loop_transport_entries``; without the key
    the compiler's picks, ``ConfigSpec.transport_picks``)."""
    env = CompileEnvironment.current()
    spec = env.config_spec
    values = cast(
        "list[str]",
        config.config.get("cross_loop_transport")
        or spec.transport_picks(config.config, refused=env.tagged_mirrors_refused),
    )
    return {
        entry.allocation_id: value
        for entry, value in zip(spec.cross_loop_transport_entries, values, strict=True)
    }


def _polled_ranks(
    accesses: tuple[TileAccess, ...],
    inband_allocation_ids: Collection[int],
    task_families: tuple[TaskFamily, ...],
    runs_at_root: Callable[[TileAccess], bool],
) -> set[int]:
    """The ranks each launch surely polls at least once (the parity credit
    needs every rank)."""
    return {
        access.owner_rank
        for access in accesses
        if access.allocation_id in inband_allocation_ids
        and access.owner_rank is not None
        and not access.has_explicit_mask
        and runs_at_root(access)
        and all(
            isinstance(axis.extent, int | sympy.Integer) and axis.extent >= 1
            for axis in task_families[access.root].axes
        )
    }


def inband_rules(
    polled: Collection[int], ranks: Collection[int], mirrored: bool, credit: bool
) -> str | None:
    """The in-band rule the mailboxes left in band break (None: none), polling
    ``polled`` of the ``ranks`` each launch: R4, every rank; T5, a mirror on
    tagged words (``mirrored``), reused two launches later, needs words every
    rank polls in full each launch (``credit``) to order its readers first."""
    if not set(polled) >= set(ranks):
        return "R4: each launch polls every rank at least once"
    if mirrored and not credit:
        return "T5: every launch polls every rank in full (the parity credit)"
    return None


def build_tile_dependency_graph(
    accesses: tuple[TileAccess, ...],
    grid_block_ids: list[list[int]] | None = None,
    *,
    device_ir: DeviceIR | None = None,
    task_families: tuple[TaskFamily, ...] | None = None,
    root_phases: tuple[int, ...] | None = None,
    noncanonical_task_origin_block_ids: frozenset[int] | None = None,
    world_size: int = 1,
) -> TileDependencyGraph:
    """Build the minimal source-ordered allocation hazard graph, with the tagged
    candidates among its keyed peer counters."""
    if device_ir is not None:
        if task_families is None:
            task_families = tuple(device_ir.task_families)
        if noncanonical_task_origin_block_ids is None:
            noncanonical_task_origin_block_ids = frozenset(
                device_ir.noncanonical_task_origin_block_ids
            )
    if noncanonical_task_origin_block_ids is None:
        noncanonical_task_origin_block_ids = frozenset()
    if task_families is None:
        if grid_block_ids is None:
            raise TypeError(
                "device_ir, grid_block_ids, or task_families must be provided"
            )
        task_families = tuple(
            TaskFamily(
                axes=tuple(
                    TaskAxis(
                        block_id=block_id,
                        extent=None,
                        canonical_origin=(
                            block_id not in noncanonical_task_origin_block_ids
                        ),
                    )
                    for block_id in block_ids
                ),
            )
            for block_ids in grid_block_ids
        )
    elif grid_block_ids is not None and tuple(
        tuple(block_ids) for block_ids in grid_block_ids
    ) != tuple(family.logical_axis_order for family in task_families):
        raise ValueError("grid_block_ids disagree with task_families")

    root_count = len(task_families)
    if root_phases is None:
        root_phases = (0,) * root_count
    elif len(root_phases) != root_count:
        raise ValueError("root_phases must have one entry per task family")
    grid_block_ids = [list(family.logical_axis_order) for family in task_families]
    roots_per_phase = {phase: root_phases.count(phase) for phase in set(root_phases)}
    if root_count > 1 and any(
        0 <= access.root < root_count
        and access.allocation_id < 0
        and roots_per_phase[root_phases[access.root]] > 1
        for access in accesses
    ):
        raise exc.CrossLoopSchedulingError(
            "because a memory operation's allocation identity is unavailable"
        )
    accesses_by_root: list[list[TileAccess]] = [[] for _ in range(root_count)]
    accesses_by_allocation: dict[int, list[TileAccess]] = {}
    for access in accesses:
        if 0 <= access.root < root_count and access.allocation_id >= 0:
            accesses_by_root[access.root].append(access)
            accesses_by_allocation.setdefault(access.allocation_id, []).append(access)

    # Views can carry different source names at different roots while still
    # naming the same storage.  Keep one diagnostic alias set per allocation so
    # diagnostics can describe the DeviceIR edge without manufacturing one
    # duplicate edge per source spelling.
    tensor_names_by_allocation: dict[int, set[str]] = {}
    for access in accesses:
        if access.allocation_id >= 0 and access.tensor_name is not None:
            tensor_names_by_allocation.setdefault(access.allocation_id, set()).add(
                access.tensor_name
            )

    reads_by_root = [
        _accesses_by_allocation(root_accesses, "load")
        for root_accesses in accesses_by_root
    ]
    writes_by_root = [
        _accesses_by_allocation(root_accesses, "store")
        for root_accesses in accesses_by_root
    ]

    symmetric_allocation_ids = {
        access.allocation_id for access in accesses if access.owner_rank is not None
    }
    # Regions count elements of each view's own dtype, so views of one buffer
    # with different element sizes cannot be compared region by region.
    element_sizes: dict[int, set[int | None]] = {}
    for access in accesses:
        element_sizes.setdefault(access.allocation_id, set()).add(_element_size(access))
    # Other ranks may run other programs (e.g. a RANK constexpr), so a
    # symmetric access may touch any element; an access of a buffer viewed with
    # several element sizes may touch any byte of it: both always overlap,
    # never kill.
    unknown_region_ids = symmetric_allocation_ids | {
        allocation_id
        for allocation_id, sizes in element_sizes.items()
        if len(sizes) > 1
    }
    region_by_access_id = {
        access.access_id: AllocationRegion(None, False)
        if access.allocation_id in unknown_region_ids
        else _access_region(access, task_families[access.root])
        for access in accesses
        if 0 <= access.root < root_count and access.allocation_id >= 0
    }
    for root_accesses in accesses_by_root:
        _reject_same_root_cross_rank_hazards(root_accesses)
    dependencies_by_edge: dict[tuple[int, int, int], set[AccessDependency]] = {}
    reaching_writes: dict[int, list[_ReachingAccess]] = {}
    reaching_reads: dict[int, list[_ReachingAccess]] = {}
    hint_reads: dict[int, list[_ReachingAccess]] = {}
    unordered_hint_reads: set[tuple[int, int]] = set()

    def record(
        producer: _ReachingAccess,
        consumer: _ReachingAccess,
        kind: TileDependencyKind,
    ) -> None:
        if root_phases[producer.root] != root_phases[consumer.root] and not (
            _crosses_ranks(producer.access, consumer.access)
        ):
            return
        dependencies_by_edge.setdefault(
            (producer.root, consumer.root, consumer.access.allocation_id), set()
        ).add(
            AccessDependency(
                kind=kind,
                producer_access_id=producer.access.access_id,
                consumer_access_id=consumer.access.access_id,
                region=_intersect_regions(producer.region, consumer.region),
            )
        )

    current_phase: int | None = None
    for consumer_root in range(root_count):
        phase = root_phases[consumer_root]
        if phase != current_phase:
            # A phase barrier orders this rank's roots, not other ranks'.
            for reaching in (reaching_writes, reaching_reads, hint_reads):
                for allocation_id in reaching.keys() - symmetric_allocation_ids:
                    del reaching[allocation_id]
            current_phase = phase
        reads = {
            allocation_id: tuple(
                _ReachingAccess(
                    consumer_root,
                    access,
                    region_by_access_id[access.access_id],
                )
                for access in allocation_accesses
            )
            for allocation_id, allocation_accesses in reads_by_root[
                consumer_root
            ].items()
        }
        writes = {
            allocation_id: tuple(
                _ReachingAccess(
                    consumer_root,
                    access,
                    region_by_access_id[access.access_id],
                )
                for access in allocation_accesses
            )
            for allocation_id, allocation_accesses in writes_by_root[
                consumer_root
            ].items()
        }

        for allocation_id, consumer_reads in reads.items():
            for consumer in consumer_reads:
                for producer in reaching_writes.get(allocation_id, ()):
                    if allocation_regions_may_overlap(producer.region, consumer.region):
                        record(
                            producer,
                            consumer,
                            TileDependencyKind.READ_AFTER_WRITE,
                        )
        for allocation_id, consumer_writes in writes.items():
            for consumer in consumer_writes:
                for producer in reaching_writes.get(allocation_id, ()):
                    if allocation_regions_may_overlap(producer.region, consumer.region):
                        record(
                            producer,
                            consumer,
                            TileDependencyKind.WRITE_AFTER_WRITE,
                        )
                for producer in reaching_reads.get(allocation_id, ()):
                    if allocation_regions_may_overlap(producer.region, consumer.region):
                        record(
                            producer,
                            consumer,
                            TileDependencyKind.WRITE_AFTER_READ,
                        )
                unordered_hint_reads.update(
                    (hint.root, allocation_id)
                    for hint in hint_reads.get(allocation_id, ())
                    if allocation_regions_may_overlap(hint.region, consumer.region)
                )

        for allocation_id in reads.keys() | writes.keys():
            consumer_writes = writes.get(allocation_id, ())
            if consumer_writes:
                reaching_writes[allocation_id] = [
                    *_subtract_reaching_accesses(
                        reaching_writes.get(allocation_id, []), consumer_writes
                    ),
                    *consumer_writes,
                ]
                reaching_reads[allocation_id] = _subtract_reaching_accesses(
                    reaching_reads.get(allocation_id, []), consumer_writes
                )
            consumer_reads = [
                c for c in reads.get(allocation_id, ()) if not c.access.hint
            ]
            if hints := [c for c in reads.get(allocation_id, ()) if c.access.hint]:
                hint_reads.setdefault(allocation_id, []).extend(hints)
            if consumer_reads:
                reaching_reads.setdefault(allocation_id, []).extend(
                    _ReachingAccess(consumer.root, consumer.access, residual)
                    for consumer in consumer_reads
                    for residual in _subtract_regions(
                        consumer.region,
                        tuple(write.region for write in consumer_writes),
                    )
                )

    edges: list[TileDependency] = []
    next_dependency_id = 0
    for (producer_root, consumer_root, allocation_id), dependency_set in sorted(
        dependencies_by_edge.items()
    ):
        ordered_dependencies = sorted(
            dependency_set,
            key=lambda dependency: (
                dependency.kind.value,
                dependency.producer_access_id,
                dependency.consumer_access_id,
                dependency.region.address_interval or (-1, -1),
            ),
        )
        access_dependencies = tuple(
            dataclasses.replace(
                dependency,
                dependency_id=next_dependency_id + index,
            )
            for index, dependency in enumerate(ordered_dependencies)
        )
        next_dependency_id += len(access_dependencies)
        edges.append(
            TileDependency(
                producer_root=producer_root,
                consumer_root=consumer_root,
                allocation_id=allocation_id,
                tensor_names=frozenset(
                    tensor_names_by_allocation.get(allocation_id, ())
                ),
                access_dependencies=access_dependencies,
            )
        )

    execution_sites = build_execution_sites(device_ir) if device_ir is not None else ()
    site_ids_by_graph: dict[int, list[int]] = {}
    for site in execution_sites:
        site_ids_by_graph.setdefault(site.graph_id, []).append(site.site_id)
    site_ids_by_access: list[tuple[int, ...]] = [
        ()
        for _ in range(max((access.access_id for access in accesses), default=-1) + 1)
    ]
    for access in accesses:
        site_ids_by_access[access.access_id] = tuple(
            site_id
            for site_id in site_ids_by_graph.get(access.graph_id, ())
            if execution_sites[site_id].root == access.root
        )

    def runs_at_root(access: TileAccess) -> bool:
        return _runs_at_root(site_ids_by_access[access.access_id], execution_sites)

    def runs_in_root_branch(access: TileAccess) -> bool:
        """At root, or in one branch directly under it."""
        sites = [execution_sites[i] for i in site_ids_by_access[access.access_id]]
        return bool(sites) and all(
            site.is_root
            or (
                site.kind == "branch"
                and (parent := site.parent_site_id) is not None
                and execution_sites[parent].is_root
            )
            for site in sites
        )

    crossing_allocation_ids = {
        edge.allocation_id
        for edge in edges
        for dependency in edge.access_dependencies
        if _crosses_ranks(
            accesses[dependency.producer_access_id],
            accesses[dependency.consumer_access_id],
        )
    }

    def scatter_rows_fit(store: TileAccess) -> bool:
        # Without the device IR there is no codegen to key the rows either.
        return device_ir is None or _scatter_rows_fit(
            store, *scatter_operands(device_ir, store)
        )

    failures = {
        allocation_id: _inband_failure(
            accesses_by_allocation[allocation_id],
            task_families,
            runs_at_root,
            runs_in_root_branch,
            scatter_rows_fit,
            world_size,
        )
        for allocation_id in crossing_allocation_ids
    }
    # A root marks its tasks' scatter rows done after its last scatter store,
    # so the scatter stores of a root share one block.
    scatter_stores: dict[int, TileAccess] = {}
    for allocation_id, failure in failures.items():
        store = next(
            a for a in accesses_by_allocation[allocation_id] if a.kind == "store"
        )
        if not failure and _scatter_position(store) is not None:
            scatter_stores[allocation_id] = store
    for allocation_id, store in scatter_stores.items():
        blocks = {s.graph_id for s in scatter_stores.values() if s.root == store.root}
        if len(blocks) > 1:
            failures[allocation_id] = "R11: a root's scatter stores share one block"
    inband_allocation_ids = {key for key, failure in failures.items() if not failure}
    polled = _polled_ranks(accesses, inband_allocation_ids, task_families, runs_at_root)
    if r4 := inband_rules(polled, range(world_size), False, True):
        failures.update(dict.fromkeys(inband_allocation_ids, r4))
        inband_allocation_ids = set()
    # R6 covers each polled rank; polls at root on every rank read every task,
    # and with exact regions every word.
    inband_read_ids = {
        allocation_id
        for allocation_id in inband_allocation_ids
        if _polled_ranks(
            tuple(accesses_by_allocation[allocation_id]),
            {allocation_id},
            task_families,
            runs_at_root,
        )
        >= set(range(world_size))
        and all(
            runs_at_root(access) and not access.has_explicit_mask
            for access in accesses_by_allocation[allocation_id]
            if access.owner_rank is not None
        )
    }
    read_in_full_ids = {
        allocation_id
        for allocation_id in inband_read_ids
        if _surely_read_in_full(accesses_by_allocation[allocation_id], task_families)
    }

    def fixed_block_size(block_id: int) -> int | None:
        if device_ir is None:
            return None
        from .compile_environment import CompileEnvironment
        from .device_ir_analysis import _immovable_extent

        env = CompileEnvironment.current()
        return _immovable_extent(env, env.config_spec, block_id)

    lamport_failures = {
        allocation_id: _lamport_failure(
            accesses_by_allocation[allocation_id],
            allocation_id in read_in_full_ids,
            fixed_block_size,
        )
        for allocation_id in inband_allocation_ids
    }
    # Tagged candidates among the keyed peer counters.
    tagged_failures = {
        allocation_id: _tagged_failure(
            accesses_by_allocation[allocation_id],
            task_families,
            runs_at_root,
            runs_in_root_branch,
            world_size,
            bool(inband_read_ids),
        )
        for allocation_id, failure in failures.items()
        if failure
    }
    for allocation_id, failure in sorted(failures.items()):
        tagged = tagged_failures.get(allocation_id, "")
        lamport = lamport_failures.get(allocation_id)
        log.info(
            "Cross-rank dependencies on %s use %s",
            "/".join(sorted(tensor_names_by_allocation.get(allocation_id, ()))),
            (
                "inband (Lamport candidate)"
                if lamport is None
                else f"inband (epoch words: {lamport})"
            )
            if not failure
            else f"peer_counter ({failure}); tagged candidate"
            if tagged is None
            else f"peer_counter ({failure}{tagged and f'; {tagged}'})",
        )
    graph = TileDependencyGraph(
        task_families=task_families,
        accesses=accesses,
        edges=tuple(edges),
        execution_sites=execution_sites,
        site_ids_by_access=tuple(site_ids_by_access),
        noncanonical_axes=noncanonical_task_origin_block_ids,
        inband_allocation_ids=frozenset(inband_allocation_ids),
        inband_read_ids=frozenset(inband_read_ids),
        read_in_full_ids=frozenset(read_in_full_ids),
        crossing_allocation_ids=frozenset(crossing_allocation_ids),
        lamport_candidate_ids=frozenset(
            allocation_id
            for allocation_id, failure in lamport_failures.items()
            if failure is None
        ),
        tagged_candidate_ids=frozenset(
            allocation_id
            for allocation_id, failure in tagged_failures.items()
            if failure is None
        ),
        unordered_hint_reads=frozenset(unordered_hint_reads),
    )
    if device_ir is not None:
        _warn_remote_reads_without_producer(graph, device_ir)
    return graph


def _tagged_failure(
    accesses: list[TileAccess],
    task_families: tuple[TaskFamily, ...],
    runs_at_root: Callable[[TileAccess], bool],
    runs_in_root_branch: Callable[[TileAccess], bool],
    world_size: int,
    polled_in_full: bool,
) -> str | None:
    """The first rule a push-form allocation breaks for tagged transport.

    Tagged transport replaces a keyed peer counter: each producer push becomes
    8-byte words ``epoch << 32 | payload`` in every destination rank's mirror of
    the allocation (epoch parity selects one of two mirrors), and the consumer
    polls its mirror's words instead of a release-published counter. Codegen also
    requires each rank to push one share of the tensor (T7), a push in a branch
    to be in its root's guard, whose skipped tasks mark their tiles (T4), and
    consumer loads a ring producer polls in whole tiles (T6); see
    ``cross_loop_codegen``.
    """
    stores = [access for access in accesses if access.kind == "store"]
    loads = [access for access in accesses if access.kind == "load"]
    if not stores or not loads:
        return "T1: a pushed allocation with consumer loads"
    # The push takes the axes of the value and of its mask for the tensor's
    # dims, as the inband one does (R12): the rows of a masked push are the
    # mask's dim before the last (``_push_presence``), which a new axis
    # between the rows and the columns makes the unit axis.
    if any(access.new_axes for access in accesses):
        return "T8: no access with a new axis in its subscript"
    first = stores[0]

    def subscript(access: TileAccess) -> tuple[object, ...]:
        return access.spans, access.data_dims, access.lane_axes

    # T1: one producer root pushes the same tile to every rank's copy, once per
    # task, through the peer views, directly in the root or in one branch under
    # it (T4 makes that branch the root's guard). A masked push also pushes which
    # of its rows it wrote (row presence, see cross_loop_codegen).
    if not (
        len(stores) == world_size
        and sorted(
            cast("int", s.owner_rank) for s in stores if s.owner_rank is not None
        )
        == list(range(world_size))
        and len({s.root for s in stores}) == 1
        and all(
            not s.is_atomic
            and s.has_explicit_mask == first.has_explicit_mask
            and subscript(s) == subscript(first)
            and runs_in_root_branch(s)
            for s in stores
        )
    ):
        return "T1: one push of the same tile to every rank per task"
    # A push a guard may skip (in the branch) or a masked push has one tile per
    # task: its row presence words say which rows the task wrote (a skipped task
    # marks none, T4), so no two tasks may share them. Each root axis places one
    # subscript.
    axes = sorted(span.axis for span in first.spans if span and span.axis is not None)
    if (not runs_at_root(first) or first.has_explicit_mask) and axes != sorted(
        task_families[first.root].logical_axis_order
    ):
        return "T1: a masked or guard-skipped push writes one tile per task"
    # T2: payloads of at most 4 bytes in a dense row-major tensor (the mirror is
    # the tensor's elements in order) that every load reads through the same view.
    try:
        shape = [
            _concrete_integer(extent, description="tagged shape")
            for extent in first.tensor_shape
        ]
        strides = [
            _concrete_integer(stride, description="tagged stride")
            for stride in first.tensor_strides
        ]
        offset = _concrete_integer(first.storage_offset, description="tagged offset")
    except ValueError:
        return "T2: a tensor of concrete shape and strides"
    dtype = first.dtype
    layout = (first.tensor_shape, first.tensor_strides, first.storage_offset)
    if not (
        dtype is not None
        and dtype.itemsize <= 4
        and dtype is not torch.bool
        and not dtype.is_complex
        and offset == 0
        and strides == [math.prod(shape[dim + 1 :]) for dim in range(len(shape))]
        and all(
            (load.tensor_shape, load.tensor_strides, load.storage_offset) == layout
            and load.dtype == dtype
            and load.layout_is_symbolically_exact
            for load in [*loads, *stores]
        )
    ):
        return "T2: payloads of at most 4 bytes in a dense tensor all accesses share"
    # T3: one later root reads its own copy inside a loop, never the peer views.
    if not (
        len({load.root for load in loads}) == 1
        and loads[0].root > first.root
        and all(
            load.owner_rank is None and not load.is_atomic and not runs_at_root(load)
            for load in loads
        )
    ):
        return "T3: one later root reads its own copy inside a loop"
    return inband_rules((), (), True, polled_in_full)  # (T5)


def _runs_at_root(site_ids: tuple[int, ...], sites: tuple[ExecutionSite, ...]) -> bool:
    return bool(site_ids) and all(sites[i].is_root for i in site_ids)


def _accesses_by_allocation(
    accesses: list[TileAccess],
    kind: Literal["load", "store"],
) -> dict[int, tuple[TileAccess, ...]]:
    result: dict[int, list[TileAccess]] = {}
    for access in accesses:
        if access.kind == kind:
            result.setdefault(access.allocation_id, []).append(access)
    return {
        allocation_id: tuple(allocation_accesses)
        for allocation_id, allocation_accesses in result.items()
    }
