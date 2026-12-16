"""Reuse a completed sequence tile in later identical, read-only loads.

The producer retains only its last tile. A runtime origin/initialized guard
therefore keeps zero-trip and multi-tile loops correct without specializing
their bounds. Exact normalized expression equality includes casts and masks.
"""

from __future__ import annotations

import ast
import dataclasses
from typing import TYPE_CHECKING
from typing import cast

from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
from ..ast_read_writes import ReadWrites
from .one_trip_packets import MAX_UNROLLED_LANES
from .persistent_branch_vec import _freeze_definition
from .resident_sequence import _VECTOR_LOADS
from .resident_sequence import _assignment
from .resident_sequence import _canonical
from .resident_sequence import _clone
from .resident_sequence import _literal_loop_extent
from .resident_sequence import _pure_expression
from .resident_sequence import _qualified
from .resident_sequence import _reads
from .resident_sequence import _valid_scalar_arch_load
from .resident_sequence import _valid_vector_load
from .resident_sequence import _vector_loads

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .resident_sequence import SequenceRegion


@dataclasses.dataclass(frozen=True)
class SequenceCache:
    key: str
    buffer: str
    initialized: str
    origin: str
    lane_extent: int
    vector_width: int
    orig_lane_extent: int | None = None
    one_trip_extent: int | None = None

    @property
    def source_lane_extent(self) -> int:
        return (
            self.orig_lane_extent
            if self.orig_lane_extent is not None
            else self.lane_extent
        )


@dataclasses.dataclass(frozen=True)
class ConsumerLoopKeys:
    """Normalized expression keys and read sets of a sibling consumer lane loop."""

    lane_extent: int
    vector_width: int
    # Per inner assignment: (lhs_name, memory_key, direct_read_names)
    entries: tuple[tuple[str, str | None, frozenset[str]], ...]
    # Names read by non-assignment statements (stores, guards, side effects)
    external_reads: frozenset[str]


def _const_int(expr: ast.expr, constexpr_values: Mapping[str, int]) -> int | None:
    if isinstance(expr, ast.Constant) and type(expr.value) is int:
        return expr.value
    if isinstance(expr, ast.Name) and expr.id in constexpr_values:
        return constexpr_values[expr.id]
    if (
        isinstance(expr, ast.Call)
        and _qualified(expr.func) == "cutlass.Int32"
        and len(expr.args) == 1
        and not expr.keywords
    ):
        return _const_int(expr.args[0], constexpr_values)
    return None


def one_trip_extent(loop: ast.For, constexpr_values: Mapping[str, int]) -> int | None:
    """Return ``E`` when ``loop`` is ``range(0, E, B)`` with ``0 < E <= B``."""
    if (
        not isinstance(loop.target, ast.Name)
        or not isinstance(loop.iter, ast.Call)
        or _qualified(loop.iter.func) != "range"
        or loop.iter.keywords
        or len(loop.iter.args) != 3
    ):
        return None
    start = _const_int(loop.iter.args[0], constexpr_values)
    stop = _const_int(loop.iter.args[1], constexpr_values)
    step = _const_int(loop.iter.args[2], constexpr_values)
    if start == 0 and stop is not None and step is not None and 0 < stop <= step:
        return stop
    return None


def _is_nonneg_thread_idx(expr: ast.expr) -> bool:
    """True when ``expr`` is ``cute.arch.thread_idx()[axis]`` (optionally Int32-wrapped)."""
    if (
        isinstance(expr, ast.Call)
        and _qualified(expr.func) == "cutlass.Int32"
        and len(expr.args) == 1
        and not expr.keywords
    ):
        return _is_nonneg_thread_idx(expr.args[0])
    return (
        isinstance(expr, ast.Subscript)
        and isinstance(expr.value, ast.Call)
        and _qualified(expr.value.func) == "cute.arch.thread_idx"
        and isinstance(expr.slice, ast.Constant)
        and type(expr.slice.value) is int
    )


def _unwrap_int32(expr: ast.expr) -> ast.expr:
    if (
        isinstance(expr, ast.Call)
        and _qualified(expr.func) == "cutlass.Int32"
        and len(expr.args) == 1
        and not expr.keywords
    ):
        return _unwrap_int32(expr.args[0])
    return expr


def match_strided_lane_base(
    stmt: ast.stmt,
    *,
    origin_var: str | None,
    lane_var: str,
) -> tuple[str, int, int] | None:
    """Match ``base = [origin +] (lane * T + tid) * V`` (strided layout).

    Returns ``(base_name, threads_T, stride_V)`` so lane ``j`` starts at
    ``j * T * V`` for every non-negative thread index ``tid``.
    """
    base_name = _assignment(stmt)
    if base_name is None or not isinstance(stmt, ast.Assign):
        return None
    rhs = _unwrap_int32(stmt.value)
    # Strip leading ``origin_var + ...`` (or ``... + origin_var``) when present.
    if (
        origin_var is not None
        and isinstance(rhs, ast.BinOp)
        and isinstance(rhs.op, ast.Add)
    ):
        left, right = _unwrap_int32(rhs.left), _unwrap_int32(rhs.right)
        if isinstance(left, ast.Name) and left.id == origin_var:
            rhs = right
        elif isinstance(right, ast.Name) and right.id == origin_var:
            rhs = left
        else:
            return None
    elif origin_var is not None:
        return None
    # Match optional outer ``* V`` scaling (vector width V >= 1).
    stride_v = 1
    if isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.Mult):
        r_const = _const_int(rhs.right, {})
        l_const = _const_int(rhs.left, {})
        if r_const is not None and r_const > 0:
            stride_v = r_const
            rhs = _unwrap_int32(rhs.left)
        elif l_const is not None and l_const > 0:
            stride_v = l_const
            rhs = _unwrap_int32(rhs.right)
    # Match ``lane * T + tid`` (either operand order).
    if not isinstance(rhs, ast.BinOp) or not isinstance(rhs.op, ast.Add):
        return None
    a, b = _unwrap_int32(rhs.left), _unwrap_int32(rhs.right)
    if _is_nonneg_thread_idx(b):
        lane_term = a
    elif _is_nonneg_thread_idx(a):
        lane_term = b
    else:
        return None
    if not isinstance(lane_term, ast.BinOp) or not isinstance(lane_term.op, ast.Mult):
        return None
    ml, mr = _unwrap_int32(lane_term.left), _unwrap_int32(lane_term.right)
    if (
        isinstance(ml, ast.Name)
        and ml.id == lane_var
        and (threads := _const_int(mr, {})) is not None
        and threads > 0
    ):
        return base_name, threads, stride_v
    if (
        isinstance(mr, ast.Name)
        and mr.id == lane_var
        and (threads := _const_int(ml, {})) is not None
        and threads > 0
    ):
        return base_name, threads, stride_v
    return None


def _cond_enforces_lt(
    cond: ast.expr,
    *,
    bound_names: set[str],
    extent: int,
    defs: Mapping[str, ast.expr],
    depth: int = 0,
) -> bool:
    """True when ``cond`` being true implies some ``name in bound_names < extent``."""
    if depth > 6:
        return False
    if isinstance(cond, ast.Name) and cond.id in defs:
        return _cond_enforces_lt(
            defs[cond.id],
            bound_names=bound_names,
            extent=extent,
            defs=defs,
            depth=depth + 1,
        )
    if isinstance(cond, ast.BoolOp) and isinstance(cond.op, ast.And):
        return any(
            _cond_enforces_lt(
                v,
                bound_names=bound_names,
                extent=extent,
                defs=defs,
                depth=depth + 1,
            )
            for v in cond.values
        )
    if (
        isinstance(cond, ast.Compare)
        and len(cond.ops) == 1
        and len(cond.comparators) == 1
        and isinstance(cond.ops[0], ast.Lt)
    ):
        lhs = _unwrap_int32(cond.left)
        rhs = _const_int(cond.comparators[0], {})
        if (
            isinstance(lhs, ast.Name)
            and lhs.id in bound_names
            and rhs is not None
            and rhs <= extent
        ):
            return True
    return False


def _count_name_writes(root: ast.AST) -> dict[str, int]:
    counts: dict[str, int] = {}
    for node in ast.walk(root):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        counts[sub.id] = counts.get(sub.id, 0) + 1
        elif (
            isinstance(node, ast.AugAssign)
            and isinstance(node.target, ast.Name)
            or isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
        ):
            counts[node.target.id] = counts.get(node.target.id, 0) + 1
    return counts


def _is_nonneg_offset(expr: ast.expr, vector_var: str | None) -> bool:
    un = _unwrap_int32(expr)
    if vector_var is not None and isinstance(un, ast.Name) and un.id == vector_var:
        return True
    const = _const_int(un, {})
    return const is not None and const >= 0


def _record_straight_line_def(
    st: ast.stmt,
    *,
    counts: Mapping[str, int],
    base_name: str,
    vector_var: str | None,
    bound_names: set[str],
    defs: dict[str, ast.expr],
) -> None:
    if not (
        isinstance(st, ast.Assign)
        and len(st.targets) == 1
        and isinstance(st.targets[0], ast.Name)
    ):
        return
    lhs = st.targets[0].id
    if counts.get(lhs, 0) != 1:
        return
    # Do not record a definition that reads a name assigned later in the lane
    # loop before it has been defined here (it reads a prior-iteration or outer
    # binding, not the later bound value).
    if any(
        counts.get(name, 0) > 0
        and name not in defs
        and name != base_name
        and name != vector_var
        for name in _reads(st.value)
    ):
        return
    defs[lhs] = st.value
    un = _unwrap_int32(st.value)
    if isinstance(un, ast.BinOp) and isinstance(un.op, ast.Add):
        lu, ru = _unwrap_int32(un.left), _unwrap_int32(un.right)
        if (
            isinstance(lu, ast.Name)
            and lu.id in bound_names
            and _is_nonneg_offset(ru, vector_var)
        ) or (
            isinstance(ru, ast.Name)
            and ru.id in bound_names
            and _is_nonneg_offset(lu, vector_var)
        ):
            bound_names.add(lhs)


def collect_strided_bounds_and_defs(
    lane_loop: ast.For,
    *,
    base_name: str,
    vector_var: str | None,
) -> tuple[set[str], dict[str, ast.expr]]:
    """Collect dominating straight-line single-assigned definitions and index
    names provably ``>= base_name`` for a pure straight-line lane loop.

    Requires ``base_name`` to be assigned exactly once and ``vector_var`` (when
    present) to be assigned only by its ``for`` target. Only straight-line
    assignments (outside any branch) enter ``defs``, and ``lhs`` enters
    ``bound_names`` only when ``lhs = a + b`` adds a proven non-negative offset
    (``vector_var`` or an integer constant ``>= 0``) to an existing bound name.
    """
    counts = _count_name_writes(lane_loop)
    if counts.get(base_name, 0) != 1:
        return set(), {}
    if vector_var is not None and counts.get(vector_var, 0) != 1:
        return set(), {}
    bound_names = {base_name}
    defs: dict[str, ast.expr] = {}
    for st in lane_loop.body:
        _record_straight_line_def(
            st,
            counts=counts,
            base_name=base_name,
            vector_var=vector_var,
            bound_names=bound_names,
            defs=defs,
        )
        if (
            vector_var is not None
            and isinstance(st, ast.For)
            and isinstance(st.target, ast.Name)
            and st.target.id == vector_var
        ):
            for inner_st in st.body:
                _record_straight_line_def(
                    inner_st,
                    counts=counts,
                    base_name=base_name,
                    vector_var=vector_var,
                    bound_names=bound_names,
                    defs=defs,
                )
    return bound_names, defs


def strided_live_lanes_for_consumer(
    lane_loop: ast.For,
    *,
    origin_var: str | None,
    extent: int,
    lane_extent: int,
    live_out: set[str],
    rename_groups: Mapping[str, str],
) -> int | None:
    """Live strided lanes ``ceil(extent / (T * V)) < lane_extent`` when every
    side effect in ``lane_loop`` is guarded by ``< extent`` on the strided
    index and no per-thread assignment outlives or carries across lanes."""
    if not lane_loop.body or not isinstance(lane_loop.target, ast.Name):
        return None
    matched = match_strided_lane_base(
        lane_loop.body[0], origin_var=origin_var, lane_var=lane_loop.target.id
    )
    if matched is None:
        return None
    base_name, threads, stride_v = matched
    live = (extent + threads * stride_v - 1) // (threads * stride_v)
    if not (1 <= live < lane_extent):
        return None
    counts = _count_name_writes(lane_loop)
    if counts.get(base_name, 0) != 1:
        return None
    vec_loops = [
        item
        for item in lane_loop.body
        if isinstance(item, ast.For)
        and isinstance(item.target, ast.Name)
        and isinstance(item.iter, ast.Call)
        and _qualified(item.iter.func) == "cutlass.range_constexpr"
        and _literal_loop_extent(item) is not None
    ]
    vector_var = (
        cast("ast.Name", vec_loops[0].target).id if len(vec_loops) == 1 else None
    )
    if vector_var is not None and counts.get(vector_var, 0) != 1:
        return None

    def _canon(name: str) -> str:
        return rename_groups.get(name, name)

    canon_live_out = {_canon(name) for name in live_out}
    lane_writes = {
        _canon(name) for st in lane_loop.body for name in ReadWrites.from_ast(st).writes
    }
    if lane_writes & canon_live_out:
        return None

    def _has_upward_exposed_write(stmts: list[ast.stmt], defined: set[str]) -> bool:
        local_def = set(defined)
        for st in stmts:
            if isinstance(st, ast.Assign):
                if any(
                    _canon(n) in lane_writes and _canon(n) not in local_def
                    for n in _reads(st.value)
                ):
                    return True
                local_def.update(_canon(w) for w in ReadWrites.from_ast(st).writes)
            elif isinstance(st, ast.For):
                if any(
                    _canon(n) in lane_writes and _canon(n) not in local_def
                    for n in _reads(st.iter)
                ):
                    return True
                inner_def = set(local_def)
                if isinstance(st.target, ast.Name):
                    inner_def.add(_canon(st.target.id))
                if _has_upward_exposed_write(st.body, inner_def):
                    return True
                if (
                    vector_var is not None
                    and isinstance(st.target, ast.Name)
                    and st.target.id == vector_var
                ):
                    for inner_st in st.body:
                        if isinstance(inner_st, ast.Assign):
                            local_def.update(
                                _canon(w) for w in ReadWrites.from_ast(inner_st).writes
                            )
            elif isinstance(st, ast.If):
                if any(
                    _canon(n) in lane_writes and _canon(n) not in local_def
                    for n in _reads(st.test)
                ):
                    return True
                if _has_upward_exposed_write(st.body, local_def):
                    return True
                if _has_upward_exposed_write(st.orelse, local_def):
                    return True
            else:
                if any(
                    _canon(n) in lane_writes and _canon(n) not in local_def
                    for n in _reads(st)
                ):
                    return True
                local_def.update(_canon(w) for w in ReadWrites.from_ast(st).writes)
        return False

    if _has_upward_exposed_write(lane_loop.body, {_canon(lane_loop.target.id)}):
        return None

    def _side_effects_guarded(
        stmts: list[ast.stmt],
        guarded: bool,
        bound_names: set[str],
        defs: dict[str, ast.expr],
    ) -> bool:
        # Track only dominating straight-line single-assigned definitions
        # encountered strictly before each statement in this block (never
        # leaking conditional definitions from inside an ``if`` branch).
        local_bounds = set(bound_names)
        local_defs = dict(defs)
        for st in stmts:
            if isinstance(st, ast.Pass):
                continue
            if isinstance(st, ast.Assign):
                # Pure assignments (loads, math, list init) have no global writes.
                if any(
                    isinstance(n, ast.Call)
                    and (
                        (
                            isinstance(n.func, ast.Attribute)
                            and n.func.attr
                            in {
                                "store",
                                "atomic_add",
                                "atomic_max",
                                "atomic_min",
                                "atomic_cas",
                            }
                        )
                        or (_qualified(n.func) or "").startswith("_cute_store_")
                    )
                    for n in ast.walk(st.value)
                ):
                    if not guarded:
                        return False
                _record_straight_line_def(
                    st,
                    counts=counts,
                    base_name=base_name,
                    vector_var=vector_var,
                    bound_names=local_bounds,
                    defs=local_defs,
                )
                continue
            if isinstance(st, ast.For):
                if st.orelse:
                    return False
                # A positive-extent constexpr vector loop always runs at least
                # once, so its straight-line single-assigned mask definitions
                # dominate statements after the loop in ``lane_loop.body`` (e.g.
                # ``if mask_2: _cute_store_u16_vec(...)``).
                is_const_vec = (
                    vector_var is not None
                    and isinstance(st.target, ast.Name)
                    and st.target.id == vector_var
                )
                if not _side_effects_guarded(
                    st.body, guarded, local_bounds, local_defs
                ):
                    return False
                if is_const_vec:
                    for inner_st in st.body:
                        _record_straight_line_def(
                            inner_st,
                            counts=counts,
                            base_name=base_name,
                            vector_var=vector_var,
                            bound_names=local_bounds,
                            defs=local_defs,
                        )
                continue
            if isinstance(st, ast.If):
                enforces = _cond_enforces_lt(
                    st.test,
                    bound_names=local_bounds,
                    extent=extent,
                    defs=local_defs,
                )
                if not _side_effects_guarded(
                    st.body, guarded or enforces, local_bounds, local_defs
                ):
                    return False
                if not _side_effects_guarded(
                    st.orelse, guarded, local_bounds, local_defs
                ):
                    return False
                continue
            if isinstance(st, ast.Expr):
                if isinstance(st.value, ast.Call):
                    # ``list.append(...)`` on local packet builder is local-only.
                    if (
                        isinstance(st.value.func, ast.Attribute)
                        and st.value.func.attr == "append"
                    ):
                        continue
                if not guarded:
                    return False
                continue
            if not guarded:
                return False
        return True

    if not _side_effects_guarded(
        lane_loop.body[1:], guarded=False, bound_names={base_name}, defs={}
    ):
        return None
    return live


def memory_key(
    expression: ast.expr,
    statements: list[ast.stmt],
    *,
    origin: str,
    lane: str,
    vector: str | None,
    rename_groups: Mapping[str, str],
    tensor_dtypes: Mapping[str, str],
) -> str | None:
    # These names exist only inside the proof. Reserve every source/alias name
    # before expanding definitions, including bindings that occur later.
    used = (
        {
            node.id
            for statement in [*statements, expression]
            for node in ast.walk(statement)
            if isinstance(node, ast.Name)
        }
        | set(rename_groups)
        | set(rename_groups.values())
    )
    used.update(name for name in (origin, lane, vector) if name is not None)

    def fresh(role: str) -> str:
        name = f"__sequence_{role}"
        while name in used:
            name += "_"
        used.add(name)
        return name

    coordinates = {origin: fresh("origin"), lane: fresh("lane")}
    coordinate_roles = {coordinates[origin]: "origin", coordinates[lane]: "lane"}
    if vector is not None:
        coordinates[vector] = fresh("vector")
        coordinate_roles[coordinates[vector]] = "vector"
    definitions: dict[str, ast.expr] = {
        name: cast("ast.expr", expr_from_string(replacement))
        for name, replacement in coordinates.items()
    }
    mutable = set(rename_groups) | set(rename_groups.values())
    unknown: set[str] = set()
    for ordinal, original in enumerate(statements):
        statement = _canonical(original, rename_groups)
        name = _assignment(statement)
        if name is not None:
            if name in coordinates:
                continue
            if name in mutable:
                definitions[name] = cast("ast.expr", expr_from_string(name))
                continue
            assert isinstance(statement, ast.Assign)
            value = _freeze_definition(statement.value, definitions)
            if value is None:
                return None
            definitions[name] = value
        else:
            for written in ReadWrites.from_ast(statement).writes:
                name = fresh(f"unknown_{ordinal}_{written}")
                unknown.add(name)
                definitions[written] = cast("ast.expr", expr_from_string(name))
    value = _freeze_definition(
        cast("ast.expr", _canonical(expression, rename_groups)), definitions
    )
    if value is None or _reads(value) & (mutable | unknown):
        return None
    if not any(
        isinstance(node, ast.Call)
        and (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "load"
            or _qualified(node.func) in _VECTOR_LOADS
        )
        for node in ast.walk(value)
    ):
        return None
    # Cache policies do not change a read's value. The exact pointer, type,
    # element index, and surrounding masks remain part of the key. A validated
    # scalar ``cute.arch.load(ptr, T, ...)`` (whose carrier matches the
    # tensor's dtype) reads the same value as ``ptr.load()``, so a hinted
    # producer sweep still hits in an unhinted consumer sweep (and vice versa).
    for node in ast.walk(value):
        if isinstance(node, ast.Call):
            scalar = _valid_scalar_arch_load(node, tensor_dtypes)
            if scalar is not None:
                node.func = ast.Attribute(
                    value=scalar.pointer, attr="load", ctx=ast.Load()
                )
                node.args = []
                node.keywords = []
            elif _valid_vector_load(node):
                node.func = cast("ast.expr", expr_from_string("cute.arch.load"))
                node.keywords = []
    # Normalize hinted loads first, then tag coordinate names in the final
    # non-executable comparison AST.
    for node in ast.walk(value):
        if isinstance(node, ast.Name) and node.id in coordinate_roles:
            # An invalid Python identifier cannot alias any source name, and
            # the role stays stable across independently named sweeps.
            node.id = f"<sequence-coordinate:{coordinate_roles[node.id]}>"
    return ast.dump(value, include_attributes=False)


def cache_for_value(
    expression: ast.expr,
    statements: list[ast.stmt],
    region: SequenceRegion,
    buffer: str,
    initialized: str,
    origin: str,
    rename_groups: Mapping[str, str],
    tensor_dtypes: Mapping[str, str],
    *,
    effective_lane_extent: int | None = None,
    one_trip_bound: int | None = None,
) -> SequenceCache | None:
    assert isinstance(region.loop.target, ast.Name)
    key = memory_key(
        expression,
        statements,
        origin=region.loop.target.id,
        lane=region.lane_var,
        vector=region.vector_var,
        rename_groups=rename_groups,
        tensor_dtypes=tensor_dtypes,
    )
    if key is None:
        return None
    lanes = (
        effective_lane_extent
        if effective_lane_extent is not None
        else region.lane_extent
    )
    return SequenceCache(
        key,
        buffer,
        initialized,
        origin,
        lanes,
        region.vector_width,
        orig_lane_extent=region.lane_extent,
        one_trip_extent=one_trip_bound,
    )


def _extract_consumer_lane_loop(
    statement: ast.For,
) -> tuple[ast.For, int, ast.For | None, int] | None:
    if not isinstance(statement.target, ast.Name) or len(statement.body) != 1:
        return None
    lane_loop = statement.body[0]
    if (
        not isinstance(lane_loop, ast.For)
        or not isinstance(lane_loop.target, ast.Name)
        or getattr(lane_loop, HELION_LANE_LOOP_VAR_ATTR, None) != lane_loop.target.id
    ):
        return None
    extent = _literal_loop_extent(lane_loop)
    if extent is None:
        return None
    loops = [item for item in lane_loop.body if isinstance(item, ast.For)]
    vector = loops[0] if len(loops) == 1 else None
    if (
        len(loops) > 1
        or vector is not None
        and (
            not isinstance(vector.target, ast.Name)
            or not isinstance(vector.iter, ast.Call)
            or _qualified(vector.iter.func) != "cutlass.range_constexpr"
        )
    ):
        return None
    width = _literal_loop_extent(vector) if vector is not None else 1
    if width is None:
        return None
    return lane_loop, extent, vector, width


def collect_consumer_loops(
    statements: list[ast.AST],
    *,
    prefix: list[ast.stmt],
    region_ids: set[int],
    rename_groups: Mapping[str, str],
    tensor_dtypes: Mapping[str, str],
) -> list[ConsumerLoopKeys]:
    """Collect normalized inner-assignment keys for later sibling consumer loops."""
    collected: list[ConsumerLoopKeys] = []
    seen_prefix = list(prefix)
    for stmt in statements:
        if isinstance(stmt, ast.For) and not any(
            id(node) in region_ids for node in ast.walk(stmt)
        ):
            parsed = _extract_consumer_lane_loop(stmt)
            if parsed is not None:
                lane_loop, extent, vector, width = parsed
                assert isinstance(stmt.target, ast.Name)
                assert isinstance(lane_loop.target, ast.Name)
                vector_name = (
                    cast("ast.Name", vector.target).id if vector is not None else None
                )
                vector_index = lane_loop.body.index(vector) if vector is not None else 0
                outer = lane_loop.body[:vector_index] if vector is not None else []
                after = lane_loop.body[vector_index + 1 :] if vector is not None else []
                scalar = vector.body if vector is not None else lane_loop.body
                entries: list[tuple[str, str | None, frozenset[str]]] = []
                ext_reads: set[str] = set()
                for st in after:
                    ext_reads.update(_reads(st))
                for index, item in enumerate(scalar):
                    lhs = _assignment(item) if isinstance(item, ast.Assign) else None
                    if lhs is None:
                        ext_reads.update(_reads(item))
                        continue
                    assert isinstance(item, ast.Assign)
                    key = memory_key(
                        item.value,
                        [*seen_prefix, *outer, *scalar[:index]],
                        origin=stmt.target.id,
                        lane=lane_loop.target.id,
                        vector=vector_name,
                        rename_groups=rename_groups,
                        tensor_dtypes=tensor_dtypes,
                    )
                    entries.append((lhs, key, frozenset(_reads(item.value))))
                collected.append(
                    ConsumerLoopKeys(
                        lane_extent=extent,
                        vector_width=width,
                        entries=tuple(entries),
                        external_reads=frozenset(ext_reads),
                    )
                )
        if isinstance(stmt, ast.stmt):
            seen_prefix.append(stmt)
    return collected


def _prune_dead_pure_scalar_assigns(
    copied_lane: ast.For,
    *,
    vector_index: int | None,
    tensor_dtypes: Mapping[str, str],
    live_out: set[str],
    rename_groups: Mapping[str, str],
) -> None:
    """Drop pure inner assignments made dead after cache-hit value replacement."""
    if vector_index is not None:
        outer = copied_lane.body[:vector_index]
        after = copied_lane.body[vector_index + 1 :]
        vector = copied_lane.body[vector_index]
        assert isinstance(vector, ast.For)
        scalar = vector.body
        vectors = _vector_loads(outer)
    else:
        outer = []
        after = []
        scalar = copied_lane.body
        vectors = _vector_loads(scalar)
    # Run liveness on canonical names throughout so merged variable renames
    # (``rename_groups``) are respected for live_out, pre-/post-vector-loop
    # reads, loop-carried updates, and same-lane defs/uses.

    def _canon(name: str) -> str:
        return rename_groups.get(name, name)

    live: set[str] = {_canon(name) for name in live_out}
    for st in outer:
        live.update(_canon(name) for name in _reads(st))
    for st in after:
        live.update(_canon(name) for name in _reads(st))
    defined_before: set[str] = set()
    for st in scalar:
        for read_name in _reads(st):
            canon_read = _canon(read_name)
            if canon_read not in defined_before:
                live.add(canon_read)
        lhs = _assignment(st) if isinstance(st, ast.Assign) else None
        if lhs is not None:
            defined_before.add(_canon(lhs))
        else:
            defined_before.update(_canon(w) for w in ReadWrites.from_ast(st).writes)
    kept_rev: list[ast.stmt] = []
    live_seed = set(live)
    for st in reversed(scalar):
        lhs = _assignment(st) if isinstance(st, ast.Assign) else None
        canon_lhs = _canon(lhs) if lhs is not None else None
        if canon_lhs is not None and canon_lhs not in live:
            assert isinstance(st, ast.Assign)
            # Only drop provably pure assignments (no stores/atomics/mutations).
            if _pure_expression(st.value, vectors, tensor_dtypes):
                continue
        kept_rev.append(st)
        # Standard backward liveness: kill ``canon_lhs`` (unless live-out /
        # loop-carried) BEFORE adding reads so self-reads and rebinding chains
        # stay live.
        if canon_lhs is not None and canon_lhs not in live_seed:
            live.discard(canon_lhs)
        live.update(_canon(name) for name in _reads(st))
    kept_rev.reverse()
    if vector_index is not None:
        vector = copied_lane.body[vector_index]
        assert isinstance(vector, ast.For)
        vector.body = kept_rev
    else:
        copied_lane.body = kept_rev


def reuse_sequence_cache(
    statement: ast.For,
    caches: list[SequenceCache],
    prefix: list[ast.stmt],
    rename_groups: Mapping[str, str],
    tensor_dtypes: Mapping[str, str],
    *,
    constexpr_values: Mapping[str, int],
    live_out: set[str],
) -> ast.For | None:
    """Clone a later lane loop into cache-hit/original branches if proven."""
    if not caches:
        return None
    parsed = _extract_consumer_lane_loop(statement)
    if parsed is None:
        return None
    lane_loop, extent, vector, width = parsed
    assert isinstance(statement.target, ast.Name)
    assert isinstance(lane_loop.target, ast.Name)
    cons_one_trip = one_trip_extent(statement, constexpr_values)
    cons_live = (
        strided_live_lanes_for_consumer(
            lane_loop,
            origin_var=statement.target.id,
            extent=cons_one_trip,
            lane_extent=extent,
            live_out=live_out,
            rename_groups=rename_groups,
        )
        if cons_one_trip is not None
        else None
    )
    applicable: list[SequenceCache] = []
    for cache in caches:
        if cache.vector_width != width or cache.source_lane_extent != extent:
            continue
        if cache.lane_extent < extent:
            # Trimmed producer cache requires a matching trimmed one-trip consumer.
            if (
                cache.one_trip_extent is None
                or cons_one_trip != cache.one_trip_extent
                or cons_live != cache.lane_extent
            ):
                continue
        applicable.append(cache)
    if not applicable:
        return None
    vector_name = cast("ast.Name", vector.target).id if vector is not None else None
    vector_index = lane_loop.body.index(vector) if vector is not None else 0
    outer = lane_loop.body[:vector_index] if vector is not None else []
    scalar = vector.body if vector is not None else lane_loop.body
    replacement_values: dict[int, ast.expr] = {}
    selected: list[SequenceCache] = []
    for index, item in enumerate(scalar):
        if not isinstance(item, ast.Assign) or _assignment(item) is None:
            continue
        key = memory_key(
            item.value,
            [*prefix, *outer, *scalar[:index]],
            origin=statement.target.id,
            lane=lane_loop.target.id,
            vector=vector_name,
            rename_groups=rename_groups,
            tensor_dtypes=tensor_dtypes,
        )
        matches = [cache for cache in applicable if cache.key == key]
        if not matches:
            continue
        cache = matches[0]
        if selected and (cache.initialized, cache.origin) != (
            selected[0].initialized,
            selected[0].origin,
        ):
            continue
        element = (
            lane_loop.target.id
            if vector_name is None
            else f"{lane_loop.target.id} * {width} + {vector_name}"
        )
        replacement_values[id(item)] = cast(
            "ast.expr", expr_from_string(f"{cache.buffer}[{element}]")
        )
        selected.append(cache)
    if not selected:
        return None
    copied_lane = _clone(lane_loop)
    assert isinstance(copied_lane, ast.For)
    paired_nodes = list(zip(ast.walk(lane_loop), ast.walk(copied_lane), strict=True))
    for original, copied in paired_nodes:
        if id(original) in replacement_values:
            assert isinstance(copied, ast.Assign)
            copied.value = replacement_values[id(original)]
    _prune_dead_pure_scalar_assigns(
        copied_lane,
        vector_index=(vector_index if vector is not None else None),
        tensor_dtypes=tensor_dtypes,
        live_out=live_out,
        rename_groups=rename_groups,
    )
    if vector is not None:
        # Drop only original native vector loads whose packet became dead.
        # All other setup, loads, predicates, and stores retain their order.
        reads = _reads(copied_lane)
        copied_lane.body = [
            item
            for item in copied_lane.body
            if not (
                isinstance(item, ast.Assign)
                and isinstance(item.value, ast.Call)
                and _qualified(item.value.func) in _VECTOR_LOADS
                and _assignment(item) not in reads
            )
        ]
    cache = selected[0]
    if cache.lane_extent < extent:
        copied_lane.iter = cast(
            "ast.expr",
            expr_from_string(f"cutlass.range_constexpr({cache.lane_extent})"),
        )
    replacement = _clone(statement)
    assert isinstance(replacement, ast.For)
    if (
        cache.one_trip_extent is not None
        and cons_one_trip == cache.one_trip_extent
        and (cache.lane_extent <= MAX_UNROLLED_LANES or cache.lane_extent < extent)
    ):
        # Both producer and consumer are proven single-trip over [0, E) at
        # origin == 0 and within the one-trip unroll budget (or lane-trimmed):
        # skip the dead runtime origin/initialized branch so one_trip_packets
        # can still prefetch sibling operands (e.g. g, b).
        replacement.body = [copied_lane]
        return replacement
    branch = statement_from_string(
        f"if {cache.initialized} and {statement.target.id} == {cache.origin}:\n    pass\nelse:\n    pass"
    )
    assert isinstance(branch, ast.If)
    branch.body = [copied_lane]
    branch.orelse = [_clone(lane_loop)]
    replacement.body = [branch]
    return replacement
