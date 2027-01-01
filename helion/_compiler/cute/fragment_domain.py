"""Coordinate provenance for computed-fragment ownership predicates.

Rendered predicates can be equal after broadcasting while referring to different
axes. Keep those identities separate until a contraction projects its free axes.
The expressions remain ordinary scalar predicates at the code-generation edge.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
import functools
from typing import TYPE_CHECKING
from typing import cast

from ... import exc
from .proven_loop_bounds import _Context
from .proven_loop_bounds import _Proof
from .proven_loop_bounds import _Value

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Mapping


@dataclass(frozen=True)
class BroadcastAxis:
    name: str


CoordinateOrigin = str | BroadcastAxis


@dataclass(frozen=True)
class OwnershipTerm:
    expression: str
    coordinates: frozenset[CoordinateOrigin]


OwnershipMask = str | OwnershipTerm


def coordinate_names(expression: str) -> frozenset[CoordinateOrigin]:
    names: set[CoordinateOrigin] = set()

    class Collect(ast.NodeVisitor):
        def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
            # Proof-only broadcast aliases are distinct from every ordinary
            # variable, even a caller variable with the exact same spelling.
            assert isinstance(node.target, ast.Name)
            names.add(BroadcastAxis(node.target.id))

        def visit_Name(self, node: ast.Name) -> None:
            names.add(node.id)

    Collect().visit(ast.parse(expression, mode="eval"))
    return frozenset(names)


def ownership_terms(masks: Iterable[OwnershipMask]) -> tuple[OwnershipTerm, ...]:
    result = []
    for mask in masks:
        if isinstance(mask, OwnershipTerm):
            result.append(mask)
            continue
        pending = [ast.parse(mask, mode="eval").body]
        while pending:
            node = pending.pop()
            if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
                pending.extend(reversed(node.values))
            else:
                expression = ast.unparse(node)
                result.append(OwnershipTerm(expression, coordinate_names(expression)))
    return tuple(dict.fromkeys(result))


def render_ownership(mask: OwnershipMask) -> str:
    return mask.expression if isinstance(mask, OwnershipTerm) else mask


def selected_ownership(
    mask: Iterable[OwnershipMask],
    when_true: tuple[OwnershipTerm, ...],
    when_false: tuple[OwnershipTerm, ...],
) -> tuple[OwnershipTerm, ...]:
    """Describe the selected arm without emitting code at probe coordinates.

    Broadcasting visits this recipe with symbolic coordinate aliases. Keep
    their provenance until the caller supplies its actual lane indices.
    """
    condition = ownership_terms(mask)
    if not condition:
        return when_true
    shared = tuple(term for term in when_true if term in when_false)
    left = tuple(term for term in when_true if term not in shared)
    right = tuple(term for term in when_false if term not in shared)
    if not left and not right:
        return shared

    def conjunction(terms: tuple[OwnershipTerm, ...]) -> str:
        return " and ".join(f"({term.expression})" for term in terms) or "True"

    return (
        *shared,
        OwnershipTerm(
            f"(({conjunction(left)}) if ({conjunction(condition)}) else ({conjunction(right)}))",
            frozenset().union(
                *(term.coordinates for term in (*condition, *left, *right))
            ),
        ),
    )


def rewrite_ownership(
    term: OwnershipTerm,
    values: Mapping[CoordinateOrigin, str],
    coordinates: Mapping[CoordinateOrigin, str] | None = None,
) -> OwnershipTerm:
    """Rewrite rendered coordinates and, separately, their ownership origins."""
    return _rewritten(
        term,
        tuple(values.items()),
        tuple((values if coordinates is None else coordinates).items()),
    )


# (A chain of values asks for the same few rewrites again for every element that is read.)
@functools.lru_cache(maxsize=8192)
def _rewritten(
    term: OwnershipTerm,
    value_items: tuple[tuple[CoordinateOrigin, str], ...],
    coordinate_items: tuple[tuple[CoordinateOrigin, str], ...],
) -> OwnershipTerm:
    values, coordinates = dict(value_items), dict(coordinate_items)
    replacements = {
        name: ast.parse(value, mode="eval").body for name, value in values.items()
    }

    class Rewrite(ast.NodeTransformer):
        def visit_NamedExpr(self, node: ast.NamedExpr) -> ast.expr:
            assert isinstance(node.target, ast.Name)
            origin = BroadcastAxis(node.target.id)
            return copy.deepcopy(replacements.get(origin, node))

        def visit_Name(self, node: ast.Name) -> ast.expr:
            return copy.deepcopy(replacements.get(node.id, node))

    expression = Rewrite().visit(ast.parse(term.expression, mode="eval").body)
    dependencies: set[CoordinateOrigin] = set()
    for name in term.coordinates:
        dependencies.update(
            coordinate_names(coordinates[name]) if name in coordinates else (name,)
        )
    return OwnershipTerm(ast.unparse(expression), frozenset(dependencies))


def ownership_by_axis(
    domain: Callable[[tuple[str, ...]], tuple[OwnershipTerm, ...]],
    rank: int,
    number: int,
) -> tuple[tuple[BroadcastAxis, ...], tuple[OwnershipTerm, ...]]:
    """``domain`` of tokens that stand for its axes, and the tokens, whose names hold
    ``number``: another one for each domain that the same question asks for."""
    # A synthetic named-expression node keeps an axis token distinct from a
    # real variable of the same spelling. These nodes are never evaluated:
    # every token is substituted out of both fields before returning.
    aliases = tuple(
        BroadcastAxis(f"__helion_ownership_axis_{number}_{axis}")
        for axis in range(rank)
    )
    return aliases, domain(tuple(f"({alias.name} := 0)" for alias in aliases))


def broadcast_ownership(
    by_axis: tuple[tuple[BroadcastAxis, ...], tuple[OwnershipTerm, ...]],
    shape: tuple[int, ...],
    indices: tuple[str, ...],
) -> tuple[OwnershipTerm, ...]:
    """Fold singleton values without erasing which caller axis they came from."""
    aliases, terms = by_axis
    indices = indices[-len(shape) :] if shape else ()
    values: dict[CoordinateOrigin, str] = {
        name: "0" if size == 1 else index
        for name, size, index in zip(aliases, shape, indices, strict=True)
    }
    coordinates: dict[CoordinateOrigin, str] = dict(zip(aliases, indices, strict=True))
    return tuple(rewrite_ownership(term, values, coordinates) for term in terms)


def _coordinate_bounds(
    sizes: Mapping[str, int],
) -> tuple[_Proof, _Context, dict[str, int]]:
    # Ownership supplies coordinate extents, not a CUDA launch shape.
    proof = _Proof(None)
    context = _Context()
    symbols: dict[str, int] = {}
    for name, size in sizes.items():
        high = max(size - 1, 0)
        form = proof.symbol(("ownership", name), 0, high)
        context.values[name] = _Value(0, high, form)
        symbols[name] = form.terms[0][0]
    return proof, context, symbols


def project_contracted_ownership(
    terms: tuple[OwnershipTerm, ...],
    sizes: Mapping[str, int],
    contracted: str,
) -> tuple[OwnershipTerm, ...]:
    """Project a rectangular K domain using one common monotone endpoint.

    A reshape can combine free and contracted coordinates in one predicate.
    Keep that predicate's existential meaning rather than discarding it. The
    bounded integer proof rejects opaque arithmetic, wrapping and predicates
    needing different K witnesses. An empty contraction still owns its output.
    """
    free = set(sizes) - {contracted}
    retained = tuple(
        term
        for term in terms
        if contracted not in term.coordinates and term.coordinates & free
    )
    mixed = tuple(
        term
        for term in terms
        if contracted in term.coordinates and term.coordinates & free
    )
    if not mixed or sizes[contracted] == 0:
        return retained
    if any(size > (1 << 31) - 1 for size in sizes.values()):
        raise exc.InvalidConfig("mixed fragment ownership exceeds bounded coordinates")

    proof, context, symbols = _coordinate_bounds(sizes)
    base_symbols = set(symbols.values())

    class Simplify(ast.NodeTransformer):
        def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
            node = cast("ast.BinOp", self.generic_visit(node))
            if isinstance(node.right, ast.Constant) and type(node.right.value) is int:
                divisor = node.right.value
                if isinstance(node.op, ast.FloorDiv) and divisor == 1:
                    return node.left
                if isinstance(node.op, ast.Mod) and divisor > 0:
                    value = proof.value(node.left, context)
                    if value is not None and 0 <= value.low <= value.high < divisor:
                        return node.left
            return node

    opposites: dict[type[ast.cmpop], type[ast.cmpop]] = {
        ast.Lt: ast.GtE,
        ast.LtE: ast.Gt,
        ast.Gt: ast.LtE,
        ast.GtE: ast.Lt,
        ast.Eq: ast.NotEq,
        ast.NotEq: ast.Eq,
    }

    def truth(node: ast.expr) -> bool | None:
        if isinstance(node, ast.Constant) and type(node.value) is bool:
            return node.value
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            return None
        if proof.true_comparison(node, context):
            return True
        opposite = opposites.get(type(node.ops[0]))
        if opposite is not None and proof.true_comparison(
            ast.Compare(node.left, [opposite()], node.comparators), context
        ):
            return False
        return None

    predicates = [
        (term, Simplify().visit(ast.parse(term.expression, mode="eval").body))
        for term in mixed
    ]
    predicates = [(term, node) for term, node in predicates if truth(node) is not True]
    if not predicates:
        return retained

    # K-only conditions must describe either this whole physical interval or
    # no K at all. A partial/unknown interval needs a different projection.
    contraction = [
        truth(Simplify().visit(ast.parse(term.expression, mode="eval").body))
        for term in terms
        if contracted in term.coordinates and not term.coordinates & free
    ]
    if False in contraction:
        return retained
    if None in contraction:
        raise exc.InvalidConfig("mixed fragment ownership needs a proved K interval")

    endpoint: int | None = None
    projected = []
    for term, node in predicates:
        if truth(node) is False:
            projected.append(OwnershipTerm("False", term.coordinates - {contracted}))
            continue
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            raise exc.InvalidConfig("mixed fragment ownership is not affine")
        left = proof.value(node.left, context)
        right = proof.value(node.comparators[0], context)
        difference = left.form.add(right.form, -1) if left and right else None
        if difference is None or any(
            symbol not in base_symbols for symbol, _ in difference.terms
        ):
            raise exc.InvalidConfig("mixed fragment ownership is not bounded affine")
        coefficient = dict(difference.terms).get(symbols[contracted], 0)
        if coefficient:
            if isinstance(node.ops[0], (ast.Gt, ast.GtE)):
                coefficient = -coefficient
            elif not isinstance(node.ops[0], (ast.Lt, ast.LtE)):
                raise exc.InvalidConfig("mixed fragment ownership is not monotone")
            candidate = 0 if coefficient > 0 else sizes[contracted] - 1
            if endpoint is not None and endpoint != candidate:
                raise exc.InvalidConfig(
                    "mixed fragment ownership has no common K endpoint"
                )
            endpoint = candidate
        projected.append(OwnershipTerm(ast.unparse(node), term.coordinates))
    return (
        *retained,
        *(
            rewrite_ownership(term, {contracted: str(endpoint or 0)})
            for term in projected
        ),
    )


def unproved_ownership(
    terms: Iterable[OwnershipTerm], sizes: Mapping[str, int]
) -> tuple[OwnershipTerm, ...]:
    """The predicates that can still restrict an in-bounds coordinate."""
    proof, context, _symbols = _coordinate_bounds(sizes)

    def implied(term: OwnershipTerm) -> bool:
        expr = ast.parse(term.expression, mode="eval").body
        return (isinstance(expr, ast.Constant) and expr.value is True) or (
            isinstance(expr, ast.Compare)
            and len(expr.ops) == 1
            and proof.true_comparison(expr, context)
        )

    return tuple(term for term in terms if not implied(term))


def rectangular_shape(
    terms: tuple[OwnershipTerm, ...], sizes: Mapping[str, int]
) -> tuple[int | str, ...] | None:
    """Accept only independent upper bounds on the fragment's own coordinates."""
    proof, context, _symbols = _coordinate_bounds(sizes)
    axes = {value.form: name for name, value in context.values.items()}
    lengths: dict[str, int | str] = dict(sizes)
    for term in unproved_ownership(terms, sizes):
        node = ast.parse(term.expression, mode="eval").body
        if (
            not isinstance(node, ast.Compare)
            or len(node.ops) != 1
            or not isinstance(node.ops[0], ast.Lt)
        ):
            return None
        left, bound = node.left, node.comparators[0]
        if coordinate_names(ast.unparse(bound)) & sizes.keys():
            return None
        # Full slices spell a coordinate as 0 + lane * 1. A tile index
        # adds its offset to that coordinate.
        offset = None
        match left:
            case ast.BinOp(left=ast.Name(id=base), op=ast.Add(), right=lane) if (
                base not in sizes
            ):
                offset, left = base, lane
        value = proof.value(left, context)
        if value is None or (name := axes.get(value.form)) is None:
            return None
        if offset is not None:
            bound = ast.parse(
                f"min({sizes[name]}, ({ast.unparse(bound)}) - {offset})",
                mode="eval",
            ).body
        current = lengths[name]
        if isinstance(bound, ast.Constant) and type(bound.value) is int:
            if not isinstance(current, int) or bound.value <= 0:
                return None
            lengths[name] = min(current, bound.value)
        elif (
            isinstance(bound, ast.Call)
            and isinstance(bound.func, ast.Name)
            and bound.func.id == "min"
            and len(bound.args) == 2
            and isinstance(bound.args[0], ast.Constant)
            and bound.args[0].value == sizes[name]
            and current in (sizes[name], ast.unparse(bound))
        ):
            lengths[name] = ast.unparse(bound)
        else:
            return None
    return tuple(lengths.values())


def project_or_search(
    terms: tuple[OwnershipTerm, ...], sizes: Mapping[str, int], contracted: str
) -> tuple[OwnershipTerm, ...]:
    """Use the existing endpoint proof, or test the same coordinate for all
    the mixed bounds. A reduction used to need no projection at all, so an
    inconclusive proof here must never reject an existing kernel.
    """
    try:
        return project_contracted_ownership(terms, sizes, contracted)
    except exc.InvalidConfig:
        pass
    free = set(sizes) - {contracted}
    retained = []
    contraction = []
    mixed = []
    for term in unproved_ownership(terms, sizes):
        if contracted in term.coordinates:
            (mixed if term.coordinates & free else contraction).append(term)
        elif term.coordinates & free:
            retained.append(term)
    if not mixed:
        return tuple(retained)

    # Keep the search symbolic until a consumer supplies its actual indices.
    # FragmentContext.predicate emits a scalar loop, not an unrolled expression.
    def exists(clauses: list[OwnershipTerm]) -> str:
        test = " and ".join(f"({term.expression})" for term in clauses)
        return f"any(({test}) for {contracted} in range({sizes[contracted]}))"

    together = contraction + mixed
    valid = exists(together)
    if contraction:
        # An empty contraction still owns the output.
        valid = f"(not {exists(contraction)}) or {valid}"
    origins = frozenset().union(*(term.coordinates for term in together))
    return (*retained, OwnershipTerm(valid, origins - {contracted}))


def reduction_output_domain(
    domain: Callable[[tuple[str, ...]], tuple[OwnershipTerm, ...]],
    shape: tuple[int, ...],
    dims: Iterable[int],
    *,
    axes: tuple[str, ...],
    keepdim: bool,
) -> Callable[[tuple[str, ...]], tuple[OwnershipTerm, ...]] | None:
    """The elements that a reduction of a value over ``dims`` gives: those that
    the value has for some coordinate along them, or None for all lanes.
    ``domain`` and ``shape`` are the value's. Without it a second reduction
    counts the lanes that pad a row as rows."""
    reduced = frozenset(dims)
    kept = [axis for dim, axis in enumerate(axes) if dim not in reduced]

    sizes = dict(zip(axes, shape, strict=True))
    terms = domain(axes)
    for dim in sorted(reduced):
        terms = project_or_search(terms, sizes, axes[dim])
        del sizes[axes[dim]]
    projected = unproved_ownership(terms, sizes)

    def result(coordinates: tuple[str, ...]) -> tuple[OwnershipTerm, ...]:
        # A kept singleton has no free coordinate. Its axis name can still
        # bind the loop variable of an existential test.
        if keepdim:
            coordinates = tuple(
                coord for dim, coord in enumerate(coordinates) if dim not in reduced
            )
        mapping: dict[CoordinateOrigin, str] = dict(zip(kept, coordinates, strict=True))
        return tuple(rewrite_ownership(term, mapping) for term in projected)

    return result if projected else None
