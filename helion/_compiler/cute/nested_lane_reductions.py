from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from typing import NoReturn
from typing import cast

from ... import exc
from ..ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
from ..ast_read_writes import ReadWrites
from ..ast_read_writes import binding_names
from ..ast_read_writes import target_names
from ..tile_strategy import _clone_lane_loop_with_body
from ._ast_pass_utils import _PURE_RELOCATABLE_NAMES
from ._ast_pass_utils import _is_proven_relocatable_assignment
from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import assigned_name
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import names_read
from ._ast_pass_utils import nontrivial_rename_names
from .lane_loops.markers import _dtype_ctor_from_identity
from .lane_loops.markers import _find_lane_reduce_call
from .lane_loops.markers import _grouped_warp_reduce_expr
from .lane_loops.markers import _is_lane_reduce_marker_assign
from .lane_loops.markers import _static_lane_loop_extent
from .lane_loops.markers import set_marker_owner
from .lane_loops.owner_guards import _SCALAR_CASTS
from .lane_loops.owner_guards import _bound_names
from .lane_loops.owner_guards import _guard_stmt_with_owner
from .lane_loops.owner_guards import _is_block_uniform_scalar
from .lane_loops.owner_guards import _lane_reduction_owner_exprs_for_statement
from .lane_loops.owner_guards import _memory_write_calls
from .lane_loops.owner_guards import _scalar_uniform_names
from .lane_loops.owner_guards import _statement_provenance_before
from .lane_loops.owner_guards import _uniform_loop_target
from .lane_loops.owner_guards import _uniform_names_within
from .lane_loops.owner_guards import _update_proven_uniform_names
from .lane_loops.owner_guards import _update_scalar_definitions
from .lane_loops.owner_guards import _update_thread_axis_names
from .lane_loops.split import _forward_live_names
from .lane_loops.split import _guard_read_roots
from .lane_loops.split import _is_isolated_plain_store
from .lane_loops.split import _lane_varying_names
from .lane_loops.split import _split_one_lane_loop
from .lane_loops.split import _validate_owned_lane_carry_schedule
from .lane_loops.split import _validate_renamed_lane_carries

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Sequence

    from .lane_loops.markers import _LaneReduceMarker

_PROTECTED_GLOBALS = {
    "cutlass",
    "cute",
    "math",
    "operator",
    "range",
    "_helion_lane_reduce",
    *(name.partition(".")[0] for name in _PURE_RELOCATABLE_NAMES),
}


def resolve_pruned_lane_owners(
    body: list[ast.AST],
    fallbacks: dict[str, tuple[str, int, int, str]],
    *,
    physical_fallbacks: dict[str, tuple[int, int, str]] | None = None,
    uniform_names: set[str] | None = None,
    rename_groups: Mapping[str, str] | None = None,
) -> None:
    """Use a concrete reshape lane only after its synthetic loop was pruned.

    Extent symbols alone cannot establish the distribution of a value. The
    complete post-wrap body must contain neither that synthetic lane loop nor
    a reference to its coordinate. The marker's exact emitted physical group
    must match its recorded proof and the actual innermost enclosing lane.
    Other markers retain their original owner and all strict validation.
    """
    if not any(_find_lane_reduce_call(top) for top in body):
        # Only a marker's owner is ever rewritten here (or finished by the
        # physical fallback); a body without one is left untouched. (The
        # codegen skips the whole lane-reduction pass group without markers;
        # this check keeps direct callers cheap too.)
        return
    live_names = {
        node.id for top in body for node in ast.walk(top) if isinstance(node, ast.Name)
    }
    live_names.update(
        lane
        for top in body
        for node in ast.walk(top)
        if (lane := getattr(node, HELION_LANE_LOOP_VAR_ATTR, None)) is not None
    )

    def visit(node: ast.AST, owners: tuple[str, ...]) -> None:
        lane = getattr(node, HELION_LANE_LOOP_VAR_ATTR, None)
        if isinstance(node, ast.For) and lane is not None:
            if not isinstance(node.target, ast.Name) or node.target.id != lane:
                return
            owners = (*owners, lane)
        marker = _is_lane_reduce_marker_assign(node)
        if marker is not None and marker.owner_lane in fallbacks:
            original = marker.owner_lane
            assert original is not None
            owner, pre, span, lane_expr = fallbacks[original]
            if (
                original not in live_names
                and owners
                and owners[-1] == owner
                and (marker.group_pre, marker.group_span, marker.group_lane_expr)
                == (pre, span, lane_expr)
                and marker.group_count == marker.group_cluster_n == 1
                and not marker.matmul_contribution
            ):
                call = _find_lane_reduce_call(node)
                assert call is not None
                set_marker_owner(call, owner)
        for child in ast.iter_child_nodes(node):
            visit(child, owners)

    for statement in body:
        visit(statement, ())
    if physical_fallbacks:
        _resolve_physical_reductions(
            body,
            physical_fallbacks,
            live_names,
            uniform_names or set(),
            rename_groups or {},
        )


def _resolve_physical_reductions(
    body: list[ast.AST],
    proofs: dict[str, tuple[int, int, str]],
    live_names: set[str],
    uniform_names: set[str],
    rename_groups: Mapping[str, str],
) -> None:
    """Finish a hardware-only reduction at its original, uniformly reached site.

    Nothing is hoisted from a branch or moved across a loop. Unknown control
    flow, nonuniform predicates/bounds, and live synthetic coordinates retain
    the marker for the existing strict owner validator to reject.

    A name is one spelling of its variable (``rename_groups``): a statement
    that leaves a name unproven leaves every spelling of it unproven.
    """
    if any(
        isinstance(node, (ast.Return, ast.Break, ast.Continue, ast.Try, ast.While))
        for top in body
        for node in ast.walk(top)
    ):
        return

    def visit(statements: Sequence[ast.AST], names: set[str], complete: bool) -> None:
        for stmt in statements:
            marker = _is_lane_reduce_marker_assign(stmt)
            if marker is not None and marker.owner_lane in proofs:
                assert marker.owner_lane is not None
                pre, span, lane_expr = proofs[marker.owner_lane]
                if (
                    complete
                    and marker.owner_lane not in live_names
                    and (marker.group_pre, marker.group_span, marker.group_lane_expr)
                    == (pre, span, lane_expr)
                    and marker.group_count == marker.group_cluster_n == 1
                    and not marker.matmul_contribution
                    and 1 <= pre <= span <= 32
                    and span % pre == 0
                    and not span & (span - 1)
                    and not pre & (pre - 1)
                ):
                    dtype = _dtype_ctor_from_identity(marker.identity_expr)
                    if dtype is not None:
                        value = f"{dtype}({marker.input_name})"
                        reduced = (
                            _grouped_warp_reduce_expr(
                                marker.reduction_type,
                                value,
                                marker.identity_expr,
                                lane_expr,
                                pre=pre,
                                group_span=span,
                            )
                            if span > pre
                            else value
                        )
                        assert isinstance(stmt, ast.Assign)
                        stmt.value = ast.parse(
                            marker.finalize_expr(reduced), mode="eval"
                        ).body
            rw = ReadWrites.from_ast(stmt)
            writes = set(rw.writes)
            written = {rename_groups.get(name, name) for name in _bound_names(stmt, rw)}
            unwritten = {
                name for name in names if rename_groups.get(name, name) not in written
            }
            if isinstance(stmt, ast.For):
                loop_uniform = _uniform_loop_target(stmt, names) is not None
                visit(
                    stmt.body,
                    _uniform_names_within(stmt, "body", names, rename_groups),
                    complete and loop_uniform,
                )
                visit(stmt.orelse, set(unwritten), False)
            elif isinstance(stmt, ast.If):
                branch_uniform = _is_block_uniform_scalar(stmt.test, names)
                visit(stmt.body, set(unwritten), complete and branch_uniform)
                visit(stmt.orelse, set(unwritten), complete and branch_uniform)
            elif (
                isinstance(stmt, ast.Assign)
                and all(isinstance(target, ast.Name) for target in stmt.targets)
                and _is_block_uniform_scalar(stmt.value, names)
            ):
                names.update(writes)
                continue
            names.intersection_update(unwritten)

    visit(body, set(uniform_names), True)


def normalize_nested_lane_reductions(
    body: list[ast.AST],
    *,
    uniform_names: set[str],
    proven_disjoint_tensor_pairs: set[frozenset[str]],
    proven_tensor_stride_values: dict[tuple[str, int], int],
    rename_groups: dict[str, str],
    scalar_definitions: Mapping[str, ast.AST] | None = None,
) -> list[ast.AST]:
    """Finish an inner lane reduction before an enclosing lane consumes it.

    A nested pair of reductions initially shares the innermost scalar body.
    Only a suffix that computes with the completed inner reduction, and stores
    what it computes, may move to the directly enclosing lane. The ordinary
    splitter proves and lowers the inner reduction, and its carry checks still
    apply to the complete body. Every other ownership mismatch is left for the
    strict owner validator.
    """
    # Without a marker there is no reduction to move. Avoid building scalar
    # dependency state for ordinary generated loops; their owner validation
    # and subsequent lowering still run unchanged.
    if not any(_find_lane_reduce_call(statement) for statement in body):
        return body

    shadowed_globals = {
        node.id
        for top in body
        for node in ast.walk(top)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    } & _PROTECTED_GLOBALS
    renamed = _names_that_depend_on(nontrivial_rename_names(rename_groups), body)

    def visit(
        statements: list[ast.AST],
        parent_lane: str | None,
        uniform: set[str],
        scalar: set[str],
        thread_axes: dict[str, frozenset[int]],
        definitions: dict[str, ast.AST],
    ) -> list[ast.AST]:
        result: list[ast.AST] = []
        for statement in statements:
            statement = _inside_tile_lanes(statement, rename_groups)
            lane = getattr(statement, HELION_LANE_LOOP_VAR_ATTR, None)
            is_lane = (
                isinstance(statement, ast.For)
                and isinstance(statement.target, ast.Name)
                and statement.target.id == lane
            )
            for field in ("body", "orelse", "finalbody"):
                children = getattr(statement, field, None)
                if isinstance(children, list) and all(
                    isinstance(child, ast.stmt) for child in children
                ):
                    setattr(
                        statement,
                        field,
                        visit(
                            children,
                            lane if is_lane and field == "body" else None,
                            _uniform_names_within(
                                statement, field, uniform, rename_groups, scalar
                            ),
                            _uniform_names_within(
                                statement, field, scalar, rename_groups
                            ),
                            dict(thread_axes),
                            dict(definitions),
                        ),
                    )
            if is_lane:
                result.extend(
                    _normalize_one(
                        cast("ast.For", statement),
                        cast("str", lane),
                        parent_lane,
                        uniform,
                        proven_disjoint_tensor_pairs,
                        proven_tensor_stride_values,
                        thread_axes,
                        definitions,
                        rename_groups,
                        shadowed_globals,
                        renamed,
                    )
                )
            else:
                result.append(statement)
            _update_proven_uniform_names(statement, uniform, rename_groups)
            scalar = _scalar_uniform_names([statement], scalar, rename_groups)
            _update_thread_axis_names(statement, thread_axes)
            _update_scalar_definitions(statement, definitions)
        return result

    # ``uniform_names`` (the kernel arguments, the preamble's scalars) also
    # seed the scalar rule that alone proves a loop's iterator.
    return visit(
        body,
        None,
        set(uniform_names),
        set(uniform_names),
        {},
        dict(scalar_definitions or {}),
    )


def _inside_tile_lanes(statement: ast.AST, renames: Mapping[str, str]) -> ast.AST:
    """The loops of a tile's lanes, where ``statement`` is a lane loop around them whose
    reductions stand in the loop that they hold::

        for lane_1 in range(8):  # the rows of a slice
            indices_1 = ...
            for lane_0 in range(4):  # the elements of the tile
                indices_0 = ...
                for lane_2 in range(9):  # the elements of a row
                    ...
                    sum_1 = _helion_lane_reduce(amax, ..., owner_lane="lane_1")

    Each element of the tile has results of its own for both reductions, so the loop of
    the rows may as well run inside those of the tile, next to the loop of the elements:
    ``_normalize_one`` takes such a pair.  Any other statement stays as it is.
    """
    lane = getattr(statement, HELION_LANE_LOOP_VAR_ATTR, None)
    if lane is None or not isinstance(statement, ast.For):
        return statement
    loops = [statement]
    while True:
        *ahead, last = loops[-1].body
        if (
            not isinstance(last, ast.For)
            or last.orelse
            or not isinstance(last.target, ast.Name)
            or not all(
                _is_proven_relocatable_assignment(one, allow_load=False)
                for one in ahead
            )
        ):
            return statement
        if any(
            (marker := _is_lane_reduce_marker_assign(one)) is not None
            and marker.owner_lane == lane
            for one in last.body
        ):
            break
        loops.append(last)
    _, *tile = loops
    if statement.orelse or not tile:
        return statement

    def names(nodes: Sequence[ast.AST], *, written: bool) -> set[str]:
        found: set[str] = set()
        for node in nodes:
            effects = ReadWrites.from_ast(node)
            found.update(effects.writes if written else effects.reads)
        return {renames.get(name, name) for name in found}

    *own, _ = statement.body
    heads = [part for loop in tile for part in (loop.target, loop.iter)]
    between = [one for loop in tile for one in loop.body[:-1]]
    bound = names([*between, *heads], written=True)
    if (names(own, written=True) | {lane}) & (
        names([*between, *heads], written=False) | bound
    ) or names([*own, statement.iter], written=False) & bound:
        return statement
    tile[-1].body[-1] = _clone_lane_loop_with_body(statement, [*own, last])
    return tile[0]


class RowInsideLanes(exc.BackendUnsupported):
    """Refuses a reduction of a row that the threads hold whole, in a layout that has no
    schedule inside the lane loop of another slice.  A loop over chunks of the row stands
    beside those lanes (``Backend.refuses_a_row_inside_lanes``)."""

    def __init__(self) -> None:
        super().__init__(
            "cute", "nested reduction has no complete enclosing-lane schedule"
        )


def _reject_schedule() -> NoReturn:
    raise RowInsideLanes


def _normalize_one(
    loop: ast.For,
    lane: str,
    parent_lane: str | None,
    uniform: set[str],
    disjoint_pairs: set[frozenset[str]],
    tensor_strides: dict[tuple[str, int], int],
    thread_axes: dict[str, frozenset[int]],
    definitions: dict[str, ast.AST],
    renames: dict[str, str],
    shadowed_globals: set[str],
    renamed: set[str],
) -> list[ast.AST]:
    markers = {
        index: marker
        for index, statement in enumerate(loop.body)
        if (marker := _is_lane_reduce_marker_assign(statement)) is not None
    }
    foreign = {
        index: marker
        for index, marker in markers.items()
        if marker.owner_lane is not None and marker.owner_lane != lane
    }
    if not foreign:
        return [loop]

    own = {
        index: marker for index, marker in markers.items() if marker.owner_lane == lane
    }
    if (
        parent_lane is None
        or bool(shadowed_globals)
        or not own
        or loop.orelse
        or _static_lane_loop_extent(loop) is None
        or any(marker.owner_lane != parent_lane for marker in foreign.values())
        or any(
            marker.owner_lane is None or marker.matmul_contribution
            for marker in markers.values()
        )
    ):
        # This is not the supported pair. Keep the original ownership
        # mismatch for the unchanged strict validator to reject.
        return [loop]
    cut = max(own) + 1
    if min(foreign) < cut:
        _reject_schedule()

    # This path has no conditional definitions, repeated bindings, or mutable
    # local state. Each marker has a simple scalar input; only known pure casts
    # may wrap it. Reads of tensor data stay in the complete inner reduction
    # slice and are never moved into the suffix. The suffix may store what it
    # computes, also under masks:
    #
    #     sum_2 = _helion_lane_reduce(sum_1, ..., owner_lane="lane_2")
    #     if mask_1:
    #         (out.iterator + ...).store(sum_2)
    writes: set[str] = set()
    stores = {
        index
        for index, statement in enumerate(loop.body)
        if index >= cut and _is_relocatable_store(statement)
    }
    for index, statement in enumerate(loop.body):
        if index in stores:
            # Which thread stores goes by the names as they are spelled here, and
            # a name that the final rename merges with another may hold what the
            # other was given.
            if renamed & {*ReadWrites.from_ast(statement).reads}:
                _reject_schedule()
            continue
        name = assigned_name(statement)
        if name is None or name in writes or name == lane:
            _reject_schedule()
        writes.add(name)
        marker = markers.get(index)
        if marker is None:
            if not _is_proven_relocatable_assignment(statement, allow_load=index < cut):
                _reject_schedule()
            if stores and index >= cut:
                assert isinstance(statement, ast.Assign)
                if _guard_read_roots([], statement.value) != frozenset():
                    _reject_schedule()
        else:
            marker_call = _find_lane_reduce_call(statement)
            if not isinstance(ast.parse(marker.input_name, mode="eval").body, ast.Name):
                _reject_schedule()
            assert isinstance(statement, ast.Assign)
            wrapper = statement.value
            while wrapper is not marker_call:
                if (
                    not isinstance(wrapper, ast.Call)
                    or call_path_str(wrapper.func) not in _SCALAR_CASTS
                    or len(wrapper.args) != 1
                    or wrapper.keywords
                ):
                    _reject_schedule()
                wrapper = wrapper.args[0]
            for node in ast.walk(statement):
                if (
                    isinstance(node, ast.Call)
                    and node is not marker_call
                    and not _is_proven_relocatable_call(node, allow_load=False)
                ):
                    _reject_schedule()

    original: list[ast.AST] = list(loop.body)
    phase2 = [statement for index, statement in enumerate(original) if index not in own]
    varying = {lane, *_lane_varying_names(phase2, lane, renames)}
    suffix = original[cut:]
    if any(
        renames.get(name, name) in varying
        for statement in suffix
        for name in ReadWrites.from_ast(statement)
    ):
        _reject_schedule()

    dependent = {marker.result_var for marker in own.values()}
    for index, statement in enumerate(original[cut:], start=cut):
        reads = set(ReadWrites.from_ast(statement).reads)
        if index in foreign and foreign[index].input_name not in dependent:
            _reject_schedule()
        if reads & dependent:
            dependent.update(ReadWrites.from_ast(statement).writes)

    _validate_renamed_lane_carries(original, lane, set(own), renames)
    prefix_loop = _clone_lane_loop_with_body(loop, original[:cut])
    lowered = _split_one_lane_loop(
        prefix_loop,
        lane,
        uniform,
        disjoint_pairs,
        tensor_strides,
        thread_axes,
        definitions,
        renames,
    )
    result = [
        *lowered,
        *_with_one_writer(original, cut, own, thread_axes, definitions, renames),
    ]
    _validate_owned_lane_carry_schedule(original, result, lane, set(own), renames)
    return result


def _is_relocatable_store(statement: ast.AST) -> bool:
    """Whether ``statement`` is one plain store, possibly under masks, whose
    masks, address and value are computed without a load, ``x.iterator[0]``
    included."""
    if not _is_isolated_plain_store(statement):
        return False
    (store,) = _memory_write_calls(statement)
    parts = [node.test for node in ast.walk(statement) if isinstance(node, ast.If)]
    parts += store.args
    if isinstance(store.func, ast.Attribute):
        parts.append(store.func.value)
    return not store.keywords and all(
        _guard_read_roots([], part) == frozenset() for part in parts
    )


def _names_that_depend_on(roots: Collection[str], body: list[ast.AST]) -> set[str]:
    """``roots`` and the names whose value depends on one of them, wherever in
    ``body``: through assignments, and through the tests and the iterators of the
    statements around them."""
    found = {*roots}
    if not found:
        return found
    read_by: dict[str, set[str]] = {}

    def collect(statements: Sequence[ast.AST], around: set[str]) -> None:
        for statement in statements:
            if isinstance(statement, (ast.For, ast.If, ast.While)):
                is_loop = isinstance(statement, ast.For)
                head = statement.iter if is_loop else statement.test
                reads = around | names_read(head)
                bound = target_names(statement.target) if is_loop else set()
                collect([*statement.body, *statement.orelse], reads)
            else:
                effects = ReadWrites.from_ast(statement)
                reads = around | {*effects.reads}
                bound = {*effects.writes} | binding_names(statement)
            for name in reads:
                read_by.setdefault(name, set()).update(bound)

    collect(body, set())
    left = [*found]
    while left:
        new = read_by.get(left.pop(), set()) - found
        found |= new
        left.extend(new)
    return found


def _with_one_writer(
    body: list[ast.AST],
    cut: int,
    markers: Mapping[int, _LaneReduceMarker],
    thread_axes: dict[str, frozenset[int]],
    definitions: dict[str, ast.AST],
    renames: dict[str, str],
) -> list[ast.AST]:
    """The statements of ``body`` from ``cut`` on, where one of the threads that
    hold the result of a reduction of ``markers`` stores it, as for a store that
    stays in the loop of the reduction."""
    owned = [*markers.items()]
    dependencies = [
        (marker, _forward_live_names(body, {marker.result_var})) for _, marker in owned
    ]
    axes_before, definitions_before = _statement_provenance_before(
        body, thread_axes, definitions, renames
    )
    return [
        _guard_stmt_with_owner(
            statement,
            _lane_reduction_owner_exprs_for_statement(
                statement,
                owned,
                dependencies,
                axes_before[id(statement)],
                definitions_before[id(statement)],
            ),
        )
        if _is_isolated_plain_store(statement)
        else statement
        for statement in body[cut:]
    ]
