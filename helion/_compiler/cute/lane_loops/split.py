"""The lane-split passes over a rendered CuTe root body.

Role: device-body pass.  ``split_lane_loop_reductions`` rewrites single-pass
lane loops that contain ``_helion_lane_reduce`` markers into the two-pass
accumulate / finalize / consume structure (register stash, register tile,
lane-invariant tail, running sums, restored per-lane markers; the stores a
row needs complete ahead of its tail in the accumulate pass);
``interchange_lane_outside_serial_reductions`` turns a ``for LANE: for MB``
nest whose serial loop carries markers into the accumulator / reduction nest
pair; ``sink_lane_loops_into_uniform_branches`` and ``_lift_lane_invariant_if``
move lane loops across block-uniform branches.  ``GenerateAST`` reaches them
through ``Backend.lower_owned_lane_loop`` (``root_passes.py``).
"""

from __future__ import annotations

import ast
import collections
import dataclasses
import itertools
import operator
import re
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import NoReturn
from typing import cast
import weakref

import torch

from .... import exc
from ...ast_extension import create
from ...ast_extension import expr_from_string
from ...ast_extension import iter_statements
from ...ast_extension import statement_from_string
from ...ast_read_writes import HELION_ACCESS_REGIONS_ATTR
from ...ast_read_writes import HELION_BLOCK_UNIFORM_ATTR
from ...ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
from ...ast_read_writes import HELION_VEC_LANE_OF_ATTR
from ...ast_read_writes import ReadWrites
from ...compile_environment import CompileEnvironment
from ...device_function import DeviceFunction
from ...device_function import TensorArg
from ...host_function import HostFunction
from ...host_function import NoCurrentFunction
from ...tile_strategy import _clone_lane_loop_with_body
from ...tile_strategy import _current_uniform_comparison
from .._ast_pass_utils import _CHUNK_REDUCTION_HELPERS
from .._ast_pass_utils import _FOLD_DOT_HELPER
from .._ast_pass_utils import HELION_BARRIER_CONTROL_ATTR
from .._ast_pass_utils import HELION_ROW_COPY_ATTR
from .._ast_pass_utils import _backward_slice
from .._ast_pass_utils import _canonical_name
from .._ast_pass_utils import _is_proven_relocatable_assignment
from .._ast_pass_utils import _is_proven_relocatable_call
from .._ast_pass_utils import _self_addend
from .._ast_pass_utils import assigned_name
from .._ast_pass_utils import call_path
from .._ast_pass_utils import call_path_str
from .._ast_pass_utils import cutlass_scalar_type
from .._ast_pass_utils import deep_clone
from .._ast_pass_utils import exposed_reads
from .._ast_pass_utils import is_name_assign
from .._ast_pass_utils import is_reduction_chunk_loop
from .._ast_pass_utils import names_written
from .._ast_pass_utils import resolve_alias
from .._ast_pass_utils import tensor_roots_may_alias
from ..packet_access import PERSISTENT_BRANCH_VEC_LOAD
from ..packet_access import is_store_call
from ..packet_access import match_packet_access
from ..packet_access import store_pointer
from ..passes.pipeline import _reload_modes
from ..persistent_branch_vec import _binding_write_roots
from ..register_tile_admission import RegisterTileOptions
from ..register_tile_admission import RegisterTileUnsupported
from ..scalar_integer import _pointer_root_name
from .barriers import take_back_outer_barriers
from .markers import _CUTE_THREAD_VARYING_INTRINSICS
from .markers import _CUTE_UNIFORM_GLOBAL_NAMES
from .markers import _HELION_LANE_REDUCE_MARKER
from .markers import HELION_FINALIZED
from .markers import HELION_LANE_CARRY_ATTR
from .markers import HELION_LANE_KEPT_ATTR
from .markers import HELION_LANE_SPLIT_ATTR
from .markers import HELION_REDUCTION_VLOOP_ATTR
from .markers import HELION_SNAPSHOT_LANES_ATTR
from .markers import HELION_VECTOR_REDUCTION_OWNER_ATTR
from .markers import NESTED_OWNER_REFUSAL
from .markers import LaneSplitRecord
from .markers import _create_lane_loop
from .markers import _dtype_ctor_from_identity
from .markers import _finalize_lane_reduce_marker
from .markers import _find_lane_reduce_call
from .markers import _int_literal
from .markers import _is_constexpr_lane_iter
from .markers import _is_lane_reduce_marker_assign
from .markers import _LaneReduceMarker
from .markers import _literal_lane_loop_extent
from .markers import _static_lane_loop_extent
from .markers import is_outer_barrier
from .owner_guards import _atomic_pointer_and_value
from .owner_guards import _bound_names
from .owner_guards import _guard_loop_stores
from .owner_guards import _guard_stmt_with_owner
from .owner_guards import _has_impure_inline_asm
from .owner_guards import _has_observable_memory_write
from .owner_guards import _has_side_effect
from .owner_guards import _is_atomic_call
from .owner_guards import _is_isolated_store_statement
from .owner_guards import _is_persistent_branch_vec_store
from .owner_guards import _is_proven_uniform_name
from .owner_guards import _lane_reduction_owner_exprs_for_statement
from .owner_guards import _loop_body_scalar_definitions
from .owner_guards import _loop_invariant_scalar_definitions
from .owner_guards import _memory_write_calls
from .owner_guards import _scalar_uniform_names
from .owner_guards import _statement_provenance_before
from .owner_guards import _uniform_loop_target
from .owner_guards import _uniform_names_within
from .owner_guards import _update_proven_uniform_names
from .owner_guards import _update_scalar_definitions
from .owner_guards import _update_thread_axis_names
from .owner_guards import _validated_idempotent_store
from .placement import ATOMIC_SWEEP_LANES
from .placement import pin_atomics_left_in_lane_loops
from .statements import _address_base
from .statements import _analyze
from .statements import _depends
from .statements import _held_pointer_tensors
from .statements import _is_device_loop
from .statements import _plain_accesses
from .statements import _tensor_accesses
from .statements import is_barrier
from .statements import runs_once_outside_lane
from .tile_trips import HELION_TILE_TRIP_NEST_ATTR
from .tile_trips import TileTripNest

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Container
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ...device_ir import DeviceIR
    from ..tile_bounds import SerialRangeFacts


def split_lane_loop_reductions(
    body: list[ast.AST],
    *,
    uniform_names: set[str] | None = None,
    proven_disjoint_tensor_pairs: set[frozenset[str]] | None = None,
    proven_tensor_stride_values: dict[tuple[str, int], int] | None = None,
    thread_axis_names: dict[str, frozenset[int]] | None = None,
    scalar_definitions: dict[str, ast.AST] | None = None,
    rename_groups: dict[str, str] | None = None,
    running_sums: set[str] | None = None,
    register_tile_options: RegisterTileOptions | None = None,
    cta_uniform: bool = True,
    every_thread_names: set[str] | None = None,
) -> list[ast.AST]:
    """Rewrite single-pass lane loops that contain ``_helion_lane_reduce``
    markers into the two-pass accumulate / finalize / consume structure.

    Operates bottom-up so nested lane loops are handled before their parents.
    Lane loops without markers are returned unchanged (their inner statements
    are still recursed into so nested markers are processed).  The split
    hoists the statements that read no lane out of its per-lane passes; an
    atomic left inside a lane loop it is uniform along is then issued at the
    loop's first lane (``pin_atomics_left_in_lane_loops``), as the lane-loop
    distribution, which leaves a body with markers to this pass, did not.
    ``every_thread_names`` seeds the proof that every thread of the block
    reaches a barrier (``_every_thread_names_within``) when it is to start
    from fewer names than ``uniform_names``.  ``uniform_names`` (the kernel
    arguments, the preamble's scalars) also seed the scalar rule that alone
    proves a loop's iterator (``_uniform_names_within``).

    Without ``cta_uniform`` the caller places the result under a condition of
    its own, so some threads may not come to a barrier in ``body``.  Those of
    the last round of the barrier pass go then, from a body without markers,
    too (``take_back_outer_barriers``).
    """
    if not cta_uniform:
        take_back_outer_barriers(body)
    if not any(_find_lane_reduce_call(stmt) is not None for stmt in body):
        return body
    if every_thread_names is None:
        every_thread_names = uniform_names
    result = _split_lane_loop_reductions(
        body,
        uniform_names=uniform_names,
        proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
        proven_tensor_stride_values=proven_tensor_stride_values,
        thread_axis_names=thread_axis_names,
        scalar_definitions=scalar_definitions,
        rename_groups=rename_groups,
        running_sums=running_sums,
        register_tile_options=register_tile_options,
        cta_uniform=cta_uniform,
        # Every thread of the block runs the body, unless the caller places
        # the result under a condition of its own.
        every_thread_names=set(every_thread_names or ()) if cta_uniform else None,
    )
    pin_atomics_left_in_lane_loops(result)
    return result


def _split_lane_loop_reductions(
    body: list[ast.AST],
    *,
    uniform_names: set[str] | None = None,
    proven_disjoint_tensor_pairs: set[frozenset[str]] | None = None,
    proven_tensor_stride_values: dict[tuple[str, int], int] | None = None,
    thread_axis_names: dict[str, frozenset[int]] | None = None,
    scalar_definitions: dict[str, ast.AST] | None = None,
    rename_groups: dict[str, str] | None = None,
    running_sums: set[str] | None = None,
    register_tile_options: RegisterTileOptions | None = None,
    cta_uniform: bool = True,
    every_thread_names: set[str] | None = None,
    scalar_names: set[str] | None = None,
) -> list[ast.AST]:
    """``split_lane_loop_reductions`` for one statement list.

    ``every_thread_names`` is None unless every thread of the block is
    proven to run ``body``, each statement the same number of times
    (:func:`_every_thread_names_within`); it then holds the names proven
    uniform on every such run.  ``scalar_names`` are the names the scalar
    rule (``_scalar_uniform_names``) proves ahead of ``body``, which alone
    prove a loop's iterator; None starts them from ``uniform_names``, which
    then hold only such names.
    """
    if not any(_find_lane_reduce_call(stmt) is not None for stmt in body):
        return body

    # A preceding conditional exit can remove CTA participants even when the
    # snapshot itself is not nested under that condition.
    exits = any(
        isinstance(node, (ast.Break, ast.Continue, ast.Return))
        for stmt in body
        for node in ast.walk(stmt)
    )
    cta_uniform = cta_uniform and not exits
    proven_every_thread: set[str] | None = None
    if every_thread_names is not None and not exits:
        proven_every_thread = {*_CUTE_UNIFORM_GLOBAL_NAMES, *every_thread_names}

    proven_uniform = set(_CUTE_UNIFORM_GLOBAL_NAMES)
    if uniform_names is not None:
        proven_uniform.update(uniform_names)
    proven_scalar = set((uniform_names or ()) if scalar_names is None else scalar_names)
    proven_thread_axes = dict(thread_axis_names or {})
    proven_scalar_definitions = dict(scalar_definitions or {})
    new_body: list[ast.AST] = []
    for stmt in body:
        new_body.extend(
            _split_stmt_lane_reductions(
                stmt,
                proven_uniform,
                proven_disjoint_tensor_pairs or set(),
                proven_tensor_stride_values or {},
                proven_thread_axes,
                proven_scalar_definitions,
                rename_groups or {},
                running_sums or set(),
                register_tile_options,
                cta_uniform,
                proven_every_thread,
                scalar_names=proven_scalar,
            )
        )
        _update_proven_uniform_names(stmt, proven_uniform, rename_groups)
        proven_scalar = _scalar_uniform_names([stmt], proven_scalar, rename_groups)
        if proven_every_thread is not None:
            _update_proven_uniform_names(stmt, proven_every_thread, rename_groups)
        _update_thread_axis_names(stmt, proven_thread_axes, proven_scalar_definitions)
        _update_scalar_definitions(stmt, proven_scalar_definitions, rename_groups)
    return new_body


def _split_stmt_lane_reductions(
    stmt: ast.AST,
    uniform_names: set[str],
    proven_disjoint_tensor_pairs: set[frozenset[str]],
    proven_tensor_stride_values: dict[tuple[str, int], int],
    thread_axis_names: dict[str, frozenset[int]],
    scalar_definitions: dict[str, ast.AST],
    rename_groups: dict[str, str],
    running_sums: set[str] | None = None,
    register_tile_options: RegisterTileOptions | None = None,
    cta_uniform: bool = True,
    every_thread_names: set[str] | None = None,
    *,
    scalar_names: set[str] | None = None,
) -> list[ast.AST]:
    """``_split_lane_loop_reductions`` for one statement ``stmt``, whose
    statement lists are split first.  ``scalar_names`` are the names the
    scalar rule (``_scalar_uniform_names``) proves ahead of ``stmt``, which
    alone prove a loop's iterator; None starts them from ``uniform_names``,
    which then hold only such names, as in ``_split_lane_loop_reductions``.
    """
    if scalar_names is None:
        scalar_names = uniform_names
    lane_var = getattr(stmt, HELION_LANE_LOOP_VAR_ATTR, None)
    wraps_reduction = (
        isinstance(stmt, ast.For)
        and (
            lane_var is not None
            or getattr(stmt, HELION_VEC_LANE_OF_ATTR, None) is not None
            or getattr(stmt, HELION_REDUCTION_VLOOP_ATTR, False)
        )
        and _find_lane_reduce_call(stmt) is not None
    )
    # Recurse into any statement-list-bearing fields first so nested lane
    # loops are rewritten before the enclosing one.
    body_definitions = _loop_body_scalar_definitions(
        stmt, scalar_definitions, thread_axis_names, rename_groups
    )
    exit_definitions = _loop_invariant_scalar_definitions(
        stmt, scalar_definitions, rename_groups
    )
    child_uniform = cta_uniform and _uniform_lane_scope(stmt, uniform_names)
    child_every_thread = _every_thread_names_within(
        stmt, every_thread_names, rename_groups
    )
    for field in ("body", "orelse", "finalbody"):
        old = getattr(stmt, field, None)
        if isinstance(old, list) and all(isinstance(s, ast.stmt) for s in old):
            setattr(
                stmt,
                field,
                _split_lane_loop_reductions(
                    old,
                    uniform_names=_uniform_names_within(
                        stmt, field, uniform_names, rename_groups, scalar_names
                    ),
                    proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
                    proven_tensor_stride_values=proven_tensor_stride_values,
                    thread_axis_names=dict(thread_axis_names),
                    scalar_definitions=dict(
                        body_definitions if field == "body" else exit_definitions
                    ),
                    rename_groups=rename_groups,
                    running_sums=running_sums,
                    register_tile_options=register_tile_options,
                    cta_uniform=child_uniform,
                    every_thread_names=child_every_thread,
                    scalar_names=_uniform_names_within(
                        stmt, field, scalar_names, rename_groups
                    ),
                ),
            )
    if wraps_reduction and _find_lane_reduce_call(stmt) is None:
        # The children lowered every marker. This loop still repeats the
        # whole body, but owns none of the reductions. Check it after the
        # split, including both loops of a vectorized tile.
        setattr(stmt, HELION_LANE_KEPT_ATTR, frozenset())
        return [stmt]
    if (
        lane_var is None
        or not isinstance(stmt, ast.For)
        or not isinstance(stmt.target, ast.Name)
        or stmt.target.id != lane_var
    ):
        return [stmt]
    return _split_one_lane_loop(
        stmt,
        lane_var,
        uniform_names,
        proven_disjoint_tensor_pairs,
        proven_tensor_stride_values,
        thread_axis_names,
        body_definitions,
        rename_groups,
        running_sums,
        register_tile_options,
        cta_uniform,
        every_thread_names,
    )


@dataclasses.dataclass(frozen=True)
class _LaneRunningSum:
    """One compiler-created scalar self-add kept in the full first pass."""

    name: str
    update_index: int
    input_name: str
    phase1_indices: tuple[int, ...]
    iterator: str


def _certify_lane_running_sum(
    loop: ast.For,
    lane_var: str,
    markers: list[tuple[int, _LaneReduceMarker]],
    rename_groups: dict[str, str],
    running_sums: set[str] | None,
) -> _LaneRunningSum | None:
    """Prove the narrow mixed-matmul/owned-reduction composition.

    A name spelling is not provenance. Only the scalar accumulators recorded
    by matmul fallback may enter this path, and that provenance is necessary
    but insufficient: one unconditional self-add must have a complete, pure
    input slice independent of every marker and all other carried bindings.
    The marker inputs must also be independent of this running sum. Multiple
    definitions, forward/conditional definitions, collectives and unknown
    effects require another schedule and remain unsupported here.
    """
    from ...ast_read_writes import ReadWrites
    from ...ast_read_writes import ast_rename

    if not running_sums or any(marker.owner_lane is None for _, marker in markers):
        return None
    body = [deep_clone(statement) for statement in loop.body]
    for statement in body:
        ast_rename(statement, rename_groups)
    writes = [
        {
            node.id
            for node in ast.walk(statement)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }
        for statement in body
    ]
    all_writes = set().union(*writes)
    effects = _ordered_block_reads_writes(cast("list[ast.stmt]", body))
    candidates = (
        {_canonical_name(name, rename_groups) for name in running_sums}
        & effects.reads_before_write
        & all_writes
    )
    if not candidates:
        return None
    if _static_lane_loop_extent(loop) is None or loop.orelse:
        raise exc.BackendUnsupported(
            "cute", "certified lane running sum requires a complete static lane loop"
        )
    if len(candidates) != 1:
        raise exc.BackendUnsupported(
            "cute", "certified lane running sum requires one scalar accumulator"
        )
    name = next(iter(candidates))
    positions = [index for index, names in enumerate(writes) if name in names]
    if len(positions) != 1:
        raise exc.BackendUnsupported(
            "cute", "certified lane running sum requires one unconditional self-add"
        )
    update_index = positions[0]
    update = body[update_index]
    addend = _self_addend(update, name)
    raw_update = loop.body[update_index]
    raw_addend = _self_addend(raw_update, name)
    if (
        assigned_name(update) != name
        or writes[update_index] != {name}
        or assigned_name(raw_update) != name
        or not isinstance(addend, ast.Name)
        or not isinstance(raw_addend, ast.Name)
        or addend.id not in all_writes
        or any(name in ReadWrites.from_ast(stmt).reads for stmt in body[:update_index])
    ):
        raise exc.BackendUnsupported(
            "cute", "certified lane running sum requires one unconditional self-add"
        )

    marker_indices = {index for index, _ in markers}
    marker_results = {
        _canonical_name(marker.result_var, rename_groups) for _, marker in markers
    }
    for index, statement in enumerate(body):
        if index in marker_indices:
            continue
        if _is_proven_relocatable_assignment(statement, allow_load=True):
            continue
        if _validated_idempotent_store(statement) is None:
            raise exc.BackendUnsupported(
                "cute", "certified lane running sum has an unproved body effect"
            )

    selected: set[int] = {update_index}

    def require_input_slice(root: str, before: int) -> None:
        if root == name or root in marker_results:
            raise exc.BackendUnsupported(
                "cute", "certified lane running sum input depends on a carry or marker"
            )
        if root == lane_var or root not in all_writes:
            return
        producers = [index for index, names in enumerate(writes) if root in names]
        if len(producers) != 1:
            raise exc.BackendUnsupported(
                "cute", "certified lane running sum has no complete input slice"
            )
        index = producers[0]
        statement = body[index]
        if (
            index >= before
            or index in marker_indices
            or writes[index] != {root}
            or assigned_name(statement) != root
            or sum(
                isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
                for node in ast.walk(statement)
            )
            != 1
            or not _is_proven_relocatable_assignment(statement, allow_load=True)
            or _contains_unduplicatable_op(statement)
        ):
            raise exc.BackendUnsupported(
                "cute", "certified lane running sum has no complete input slice"
            )
        if index in selected:
            return
        selected.add(index)
        for dependency in ReadWrites.from_ast(statement).reads:
            require_input_slice(dependency, index)

    require_input_slice(addend.id, update_index)
    for index, marker in markers:
        require_input_slice(_canonical_name(marker.input_name, rename_groups), index)
    return _LaneRunningSum(
        name=name,
        update_index=update_index,
        input_name=raw_addend.id,
        phase1_indices=tuple(sorted(selected)),
        iterator=ast.dump(loop.iter),
    )


def _lane_invariant_tail_after_consume(
    statements: list[ast.AST],
    *,
    invariant: set[int],
    accumulated: set[int],
    consumed: set[int],
    rename_groups: dict[str, str],
) -> set[int]:
    """The lane-invariant tail statements that must follow the consume pass.

    A lane split runs the lane-varying statements of ``statements`` inside
    its passes (``accumulated`` in an accumulate pass, ``consumed`` in the
    final consume pass) and each ``invariant`` statement once, between the
    passes.  That keeps the body's order only where the passes' accesses are
    independent of the invariant statement.  One that must stay after a
    consumed statement (a store into the tensor a per-lane store fills, a
    load or an atomic of that tensor) is emitted after the consume pass
    instead, together with every later invariant statement ordered after
    it; one that must also stay before a consumed statement, or before an
    accumulated one, has no position and the split is rejected.  The order
    is the lane-loop distribution's (``cute/lane_loops/statements.py``):
    register and tensor dependencies, with unknown effects and non-relaxed
    atomics ordered against every memory access.

    This is the dependent-reduction split's call
    (``_split_dependent_lane_reductions``), which rejects every such
    statement.  The single-level split (``_split_one_lane_loop``) reads the
    same order through :func:`_lane_invariant_tail_order` and first tries to
    run the stores the statement follows in its accumulate pass
    (:func:`_stores_for_accumulate_pass`).
    """
    after, conflict = _lane_invariant_tail_order(
        statements,
        invariant=invariant,
        accumulated=accumulated,
        consumed=consumed,
        rename_groups=rename_groups,
    )
    if conflict is not None:
        raise exc.BackendUnsupported("cute", conflict.reason)
    return after


@dataclasses.dataclass(frozen=True)
class _TailConflict:
    """A lane-invariant statement the body orders after some statements of
    the consume pass and before others: beside a consume pass that holds
    them all it has no position.  ``followed`` are the positions of the
    consume-pass statements it must follow, directly or through the
    lane-invariant statements between them and it."""

    reason: str
    followed: frozenset[int]


def _lane_invariant_tail_order(
    statements: list[ast.AST],
    *,
    invariant: set[int],
    accumulated: set[int],
    consumed: set[int],
    rename_groups: dict[str, str],
) -> tuple[set[int], _TailConflict | None]:
    """:func:`_lane_invariant_tail_after_consume`, with the first statement
    ordered between two statements of the consume pass returned
    (``_TailConflict``) instead of raised: the single-level split may still
    give it a position (:func:`_stores_for_accumulate_pass`)."""
    analyzed = {
        index: _analyze(index, statements[index], rename_groups)
        for index in invariant | accumulated | consumed
    }
    # A statement with unknown effects may mutate in place any local name it
    # reads or writes; a register statement sharing such a name with it keeps
    # its side of it (``_prepare`` of the distribution does the same).
    defined = {
        rename_groups.get(name, name)
        for statement in statements
        for name in ReadWrites.from_ast(statement).writes
    }
    for statement in analyzed.values():
        if statement.pinned:
            statement.touched = (statement.reads | statement.writes) & defined
    # A second name for a tensor (``alias = counts``) may stand for any, and so may a
    # pointer that a name holds, where ``held`` cannot tell.
    tensors = _tensors_by_name(statements, rename_groups)
    second = _canonical_names(
        (name for name, of in tensors.items() if of is None), rename_groups
    )
    held = _held_pointer_tensors(statements, renames=rename_groups)
    for index, statement in analyzed.items():
        for call, address in _plain_accesses(statements[index]):
            base = _address_base(address)
            if isinstance(base, ast.Name):
                pointer = _canonical_names([base.id], rename_groups) & second
                reached = _canonical_names(held.get(id(call), pointer), rename_groups)
                statement.tensors |= reached
                if is_store_call(call):
                    statement.tensors_written |= reached
    every = frozenset().union(*(each.tensors for each in analyzed.values()))
    for statement in analyzed.values():
        if statement.tensors & second:
            statement.tensors = every
        if statement.tensors_written & second:
            statement.tensors_written = every
    # Per statement that follows the consume pass, the consume-pass statements
    # that put it there.
    after: dict[int, frozenset[int]] = {}
    for index in sorted(invariant):
        statement = analyzed[index]
        source = ast.unparse(statements[index]).partition("\n")[0]
        # A statement the accumulate pass re-runs is ordered inside that pass;
        # only its tail copy is placed here.
        if index not in accumulated and any(
            _depends(statement, analyzed[later])
            for later in accumulated
            if later > index
        ):
            raise exc.BackendUnsupported(
                "cute",
                "a lane-invariant statement is ordered before the accumulate pass "
                f"of a lane reduction: {source}",
            )
        followed = frozenset(
            earlier
            for earlier in consumed
            if earlier < index and _depends(analyzed[earlier], statement)
        ).union(
            *(
                blamed
                for earlier, blamed in after.items()
                if earlier < index and _depends(analyzed[earlier], statement)
            )
        )
        precedes = any(
            _depends(statement, analyzed[later]) for later in consumed if later > index
        )
        if followed and precedes:
            return set(after), _TailConflict(
                "a lane-invariant statement is ordered between per-lane statements "
                f"of a lane reduction's consume pass: {source}",
                followed,
            )
        if followed:
            after[index] = followed
    return set(after), None


def _canonical_names(
    names: Iterable[str], rename_groups: Mapping[str, str]
) -> set[str]:
    """``names`` under the spelling their rename groups share."""
    return {rename_groups.get(name, name) for name in names}


def _is_isolated_plain_store(stmt: ast.AST) -> bool:
    """Whether ``stmt`` is one plain store and nothing else: ``PTR.store(V)``
    or the vector marker of one, possibly under masks (``if``s without
    another statement).  It binds no name, and an atomic is none."""
    writes = _memory_write_calls(stmt)
    if len(writes) != 1:
        return False
    (store,) = writes
    plain = (
        isinstance(store.func, ast.Attribute)
        and store.func.attr == "store"
        and len(store.args) == 1
    ) or _is_persistent_branch_vec_store(store)
    return plain and _is_isolated_store_statement(stmt, store)


def _stores_for_accumulate_pass(
    body: list[ast.AST],
    followed: Collection[int],
    *,
    accumulate: Collection[int],
    marker_indices: Collection[int],
    rename_groups: Mapping[str, str],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
) -> tuple[set[int], set[int]] | None:
    """The per-lane stores among ``followed`` that the accumulate pass may
    issue and the producers of their operands, as indices into ``body``;
    None when one of those stores has to stay in the consume pass, or when
    ``followed`` holds none.

    A lane split runs every per-lane statement with a side effect in its
    consume pass, behind the reductions.  A lane-invariant statement that the
    body orders after such a store and before a later per-lane statement
    (the barrier ahead of a load of what was stored, a store into the stored
    row) then has no position (``_TailConflict``).  A store that reads no
    reduction of the loop does not need the consume pass: issued by the
    accumulate pass, beside the producers of its operands (which that pass
    can run: no reduction among them, no side effect, nothing that cannot
    run twice), it is complete for every lane ahead of the statements
    between the passes, where the body orders it.

    The move puts the store ahead of every statement the accumulate pass
    runs (lane by lane, the pass interleaves the store with them) and of
    every statement that precedes it in the body and stays behind.  So a
    store moves only when none of those can see it: none touches a tensor
    that may alias one the store names (two names alias unless proven
    disjoint), none has effects the pass cannot see, and none is a
    non-relaxed atomic, which fences every memory access.  The statements
    that follow the store in the body and run behind the accumulate pass
    keep their order to it, and stores that move together keep the order the
    consume pass gave them.  A producer the pass did not run before moves
    with its store, ahead of the statements that precede it and stay behind:
    none of those may write a tensor it reads.  The comparison of an
    ``hl.rand`` draw is a register computation of its operands here, as for
    the lane-loop distribution (``read_placeholders``); the loop's own
    reductions are not looked at, since the split replaces them.
    """
    comparison = _current_uniform_comparison()
    comparisons = frozenset(
        id(node)
        for statement in body
        for node in ast.walk(statement)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == comparison
    )
    analyzed = {
        index: _analyze(index, statement, rename_groups, reduces=comparisons)
        for index, statement in enumerate(body)
        if index not in marker_indices
    }
    stores: set[int] = set()
    producers: set[int] = set()
    for index in sorted(followed):
        if not analyzed[index].tensors_written:
            # A load or a register statement: it leaves the consume pass with
            # the stores that read it, or stays and keeps the order it has.
            continue
        if analyzed[index].pinned or not _is_isolated_plain_store(body[index]):
            return None
        operands, _written = _backward_slice(
            body[:index], set(ReadWrites.from_ast(body[index]).reads), rename_groups
        )
        if any(
            producer in marker_indices
            or _contains_unduplicatable_op(body[producer])
            or _has_side_effect(body[producer])
            for producer in operands
        ):
            return None
        stores.add(index)
        producers.update(operands)
    if not stores:
        return None
    ahead_of = {*accumulate, *producers}
    for index in stores:
        store = analyzed[index]
        for other, statement in analyzed.items():
            if other in stores or not (other < index or other in ahead_of):
                continue
            if (
                statement.pinned
                or statement.fence
                or tensor_roots_may_alias(
                    frozenset(statement.tensors),
                    frozenset(store.tensors),
                    proven_disjoint_tensor_pairs,
                )
            ):
                return None
    # A producer that joins the pass with its store moves ahead of the
    # statements that precede it and stay behind, the loop's reductions
    # among them (the pass adds them up behind its other statements): none
    # may write a tensor it reads, and none may read or bind a name it binds
    # (``twice = twice + 1`` between the reduction of ``twice`` and the
    # store).  Nor may a store the pass already issues (one an earlier
    # conflict moved) write a tensor it reads: the producer runs beside it
    # lane by lane, or once ahead of the whole pass.
    effects = [ReadWrites.from_ast(statement) for statement in body]
    for index in producers.difference(accumulate):
        producer = analyzed[index]
        bound = _canonical_names(effects[index].writes, rename_groups)
        if any(
            bound
            & _canonical_names(
                {*effects[other].reads, *effects[other].writes}, rename_groups
            )
            for other in range(index)
            if other not in ahead_of and other not in stores
        ):
            return None
        if any(
            tensor_roots_may_alias(
                frozenset(statement.tensors_written),
                frozenset(producer.tensors),
                proven_disjoint_tensor_pairs,
            )
            for other, statement in analyzed.items()
            if other not in stores
            and (other in accumulate or (other < index and other not in producers))
        ):
            return None
    return stores, producers


def _uniform_lane_scope(stmt: ast.AST, uniform_names: set[str]) -> bool:
    """Whether a nested snapshot barrier is reached by the entire CTA."""
    from ...ast_read_writes import ReadWrites

    if isinstance(stmt, ast.If):
        return bool(getattr(stmt, HELION_BLOCK_UNIFORM_ATTR, False)) or (
            not any(isinstance(node, ast.Call) for node in ast.walk(stmt.test))
            and all(
                _is_proven_uniform_name(name, uniform_names)
                for name in ReadWrites.from_ast(stmt.test).reads
            )
        )
    # An enclosing lane has unsnapshotted elements; a device loop needs a
    # separate backedge memory-order proof. Neither enters this bounded path.
    return False


# What the iterator of a loop every thread runs alike may call.
_UNIFORM_ITERATOR_CALLS = frozenset(
    {"range", "cutlass.range", "cutlass.range_constexpr", "cutlass.Int32", "int"}
)


def _every_thread_scope(stmt: ast.AST, uniform_names: set[str]) -> bool:
    """Whether every thread of the block that reaches ``stmt`` is proven to
    run the statements of its body, each the same number of times, so that a
    barrier among them is reached by all of them together.

    True for a branch whose test is proven the same on every thread
    (:func:`_uniform_lane_scope`) and for a ``for`` over a range of values
    proven the same on every thread: a lane loop, or a device loop whose
    bounds are plain uniform values.  A ``while``, a loop whose bounds a
    thread loads (the rows of a jagged tile) and a branch on a per-thread
    value are not, and neither is a loop whose uniform bounds this proof
    does not follow (the grid loops of the persistent pid types: a bound
    clamped in a branch, an iterator that reads the block's index).
    """
    if isinstance(stmt, ast.If):
        return _uniform_lane_scope(stmt, uniform_names)
    if isinstance(stmt, ast.For) and not stmt.orelse:
        return all(
            call_path_str(node.func) in _UNIFORM_ITERATOR_CALLS
            for node in ast.walk(stmt.iter)
            if isinstance(node, ast.Call)
        ) and all(
            _is_proven_uniform_name(name, uniform_names)
            for name in ReadWrites.from_ast(stmt.iter).reads
        )
    return False


def _every_thread_names_within(
    stmt: ast.AST,
    every_thread_names: set[str] | None,
    rename_groups: Mapping[str, str],
) -> set[str] | None:
    """The names proven uniform at the top of the statement lists of
    ``stmt``, for the proof that every thread runs them alike; None when
    that is not proven for ``stmt`` itself (``every_thread_names`` is None)
    or for its lists (:func:`_every_thread_scope`).

    A name a loop assigns holds, at the top of a later iteration, what the
    iteration before bound, which may differ between the threads although
    the name was uniform when the loop began (``flag = True`` ahead of a
    loop that ends in ``flag = thread < 32``).  Such names, under any
    spelling of their rename group, are not uniform at the top of the
    loop's body: the walk through the body proves them again where the
    iteration assigns them.
    """
    if every_thread_names is None or not _every_thread_scope(stmt, every_thread_names):
        return None
    if not isinstance(stmt, ast.For):
        return set(every_thread_names)
    assigned = _canonical_names(_bound_names(stmt), rename_groups)
    return {
        name
        for name in every_thread_names
        if rename_groups.get(name, name) not in assigned
    }


def _fresh_names(
    loop: ast.For, rename_groups: Mapping[str, str]
) -> Callable[[str], str]:
    """A function that turns a hint into a name which nothing in ``loop`` has."""
    occupied = {node.id for node in ast.walk(loop) if isinstance(node, ast.Name)}
    occupied.update(rename_groups)
    occupied.update(rename_groups.values())
    try:
        function = DeviceFunction.current()
    except NoCurrentFunction:
        function = None

    def fresh(hint: str) -> str:
        while True:
            name = (
                function.new_var(hint)
                if function is not None
                else f"{hint}_{_next_lane_stash_uid()}"
            )
            if name not in occupied:
                occupied.add(name)
                return name

    return fresh


def _split_impure_producer(
    loop: ast.For,
    lane_var: str,
    markers: list[tuple[int, _LaneReduceMarker]],
    impure_indices: set[int],
    rename_groups: dict[str, str],
    thread_axis_names: dict[str, frozenset[int]],
    scalar_definitions: dict[str, ast.AST],
    *,
    cta_uniform: bool,
) -> list[ast.AST] | None:
    """Snapshot a pure input prefix before a single opaque reduction producer.

    All CTA threads finish their loads before any opaque call can overwrite a
    later lane's input. Each call then runs once, followed by a second CTA join
    before the tail may store. Typed constexpr lists retain inputs and live-outs
    without guessing a scalar or packet dtype. No opaque epilogue,
    dependent reduction, loop carry, or post-effect memory read is admitted.
    """
    from ...ast_read_writes import ReadWrites

    extent = _static_lane_loop_extent(loop)
    # Computed rows carry a constexpr count checked against this same
    # register limit by the host wrapper.
    snapshot_lanes = getattr(loop, HELION_SNAPSHOT_LANES_ATTR, None)
    if (
        not cta_uniform
        or (snapshot_lanes is None and (extent is None or not 1 <= extent <= 256))
        or loop.orelse
        or len(markers) != 1
        or len(impure_indices) != 1
    ):
        return None
    marker_index, marker = markers[0]
    effect_index = next(iter(impure_indices))
    if effect_index >= marker_index or marker.owner_lane != lane_var:
        return None
    body: list[ast.AST] = list(loop.body)
    effect = body[effect_index]
    if (
        assigned_name(effect) is None
        or not isinstance(effect, ast.Assign)
        or not isinstance(effect.value, ast.Call)
        or call_path_str(effect.value.func) != "_cute_inline_asm_elementwise"
        # The generated operands are materialized scalar values. A nested load
        # here would bypass the prefix snapshot and run after the CTA join.
        or len(effect.value.args) != 1
        or not isinstance(effect.value.args[0], ast.Tuple)
        or not all(
            isinstance(operand, (ast.Name, ast.Constant))
            for operand in effect.value.args[0].elts
        )
        or sum(
            _has_impure_inline_asm(node)
            for node in ast.walk(effect.value)
            if isinstance(node, ast.Call)
        )
        != 1
    ):
        return None
    prefix = body[:effect_index]
    middle = body[effect_index + 1 : marker_index]
    tail = body[marker_index + 1 :]
    dtype = next(kw.value for kw in effect.value.keywords if kw.arg == "dtype")
    for stmt in (*middle, *tail):
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Subscript):
                continue
            # Tuple extraction from this assembly result and immutable tensor
            # layout metadata are known register/host facts. An arbitrary
            # tensor subscript could instead load shared memory after the write.
            path = call_path_str(node.value)
            tuple_result = (
                isinstance(node.value, ast.Name)
                and node.value.id == assigned_name(effect)
                and isinstance(dtype, ast.Tuple)
                and isinstance(node.slice, ast.Constant)
                and type(node.slice.value) is int
                and 0 <= node.slice.value < len(dtype.elts)
            )
            metadata = path is not None and path.endswith(
                (".layout.stride", ".layout.shape")
            )
            thread_index = isinstance(node.value, ast.Call) and call_path_str(
                node.value.func
            ) in {"cute.arch.thread_idx", "cute.arch.block_idx"}
            if not (tuple_result or metadata or thread_index):
                return None
    if not all(
        _is_proven_relocatable_assignment(stmt, allow_load=True) for stmt in prefix
    ):
        return None
    if not all(
        _is_proven_relocatable_assignment(stmt, allow_load=False) for stmt in middle
    ):
        return None

    # Single definitions, including the final rename groups, exclude loop
    # carries and source values replaced by a later spelling of the same name.
    defined: set[str] = set()
    read_before_write: set[str] = set()
    for stmt in body[:marker_index]:
        name = assigned_name(stmt)
        assert name is not None
        canonical = rename_groups.get(name, name)
        read_before_write.update(
            {rename_groups.get(read, read) for read in ReadWrites.from_ast(stmt).reads}
            - defined
        )
        if canonical in defined:
            return None
        defined.add(canonical)
    if defined & read_before_write:
        return None
    if marker.result_var in defined:
        return None
    # This bounded path preserves the actual scalar names in its lists. Phi
    # aliases need an explicit carried-value schedule, not a list-name guess.
    if any(
        rename_groups.get(node.id, node.id) != node.id
        for stmt in body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name)
    ):
        return None
    varying = {lane_var} | _lane_varying_names(
        body[:marker_index], lane_var, rename_groups
    )
    if not (
        {
            rename_groups.get(name, name)
            for arg in effect.value.args
            for name in ReadWrites.from_ast(arg).reads
        }
        & varying
    ):
        return None
    stores = []
    for stmt in tail:
        if not (
            _is_proven_relocatable_assignment(stmt, allow_load=False)
            or _validated_idempotent_store(stmt) is not None
        ):
            return None
        if _validated_idempotent_store(stmt) is not None:
            stores.append(stmt)
        if (name := assigned_name(stmt)) is not None:
            if name in defined or name == marker.result_var:
                return None
            defined.add(name)
            if set(ReadWrites.from_ast(stmt).reads) & varying:
                varying.add(name)
    if len(stores) != 1:
        return None
    tail_reads = set().union(*(ReadWrites.from_ast(stmt).reads for stmt in tail))
    per_lane_tail = bool(tail_reads & varying)
    if per_lane_tail:
        store_reads = _store_value_and_addr_reads(stores[0])
        if store_reads is None or not store_reads[1] & varying:
            return None
    input_slice, _ = _backward_slice(
        body[:marker_index], {marker.input_name}, rename_groups
    )
    if effect_index not in input_slice:
        return None

    fresh = _fresh_names(loop, rename_groups)
    later_reads = set().union(
        *(ReadWrites.from_ast(stmt).reads for stmt in body[effect_index:])
    )
    stashes = {
        name: fresh("opaque_input_stash")
        for stmt in prefix
        if (name := assigned_name(stmt)) in later_reads
    }
    produced_stashes = {
        name: fresh("opaque_result_stash")
        for stmt in body[effect_index:marker_index]
        if (name := assigned_name(stmt)) in tail_reads
    }
    result: list[ast.AST] = [
        statement_from_string(f"{stash} = []")
        for stash in (*stashes.values(), *produced_stashes.values())
    ]

    def unrolled(statements: list[ast.AST]) -> ast.For:
        clone = _clone_lane_loop_with_body(loop, statements)
        clone.iter = cast(
            "ast.expr",
            expr_from_string(f"cutlass.range_constexpr({snapshot_lanes or extent})"),
        )
        return clone

    snapshot = [deep_clone(stmt) for stmt in prefix]
    snapshot.extend(
        statement_from_string(f"{stash}.append({name})")
        for name, stash in stashes.items()
    )
    result.extend(
        [unrolled(snapshot), statement_from_string("cute.arch.sync_threads()")]
    )
    acc = fresh("opaque_lane_acc")
    result.append(statement_from_string(f"{acc} = {marker.identity_expr}"))
    produce: list[ast.AST] = [
        statement_from_string(f"{name} = {stash}[{lane_var}]")
        for name, stash in stashes.items()
    ]
    produce.extend(deep_clone(stmt) for stmt in body[effect_index:marker_index])
    produce.extend(
        statement_from_string(f"{stash}.append({name})")
        for name, stash in produced_stashes.items()
    )
    produce.append(statement_from_string(f"{acc} = {marker.accumulate_expr(acc)}"))
    result.extend(
        [unrolled(produce), statement_from_string("cute.arch.sync_threads()")]
    )
    result.extend(_finalize_lane_reduce_marker(marker, acc))
    marker_dependencies = [(marker, _forward_live_names(body, {marker.result_var}))]
    axes_before, definitions_before = _statement_provenance_before(
        body, thread_axis_names, scalar_definitions, rename_groups
    )
    consume: list[ast.AST] = (
        [
            statement_from_string(f"{name} = {stash}[{lane_var}]")
            for name, stash in (stashes | produced_stashes).items()
            if name in tail_reads
        ]
        if per_lane_tail
        else []
    )
    for stmt in tail:
        owners = _lane_reduction_owner_exprs_for_statement(
            stmt,
            markers,
            marker_dependencies,
            axes_before[id(stmt)],
            definitions_before[id(stmt)],
        )
        consume.append(
            _guard_stmt_with_owner(stmt, owners) if owners else deep_clone(stmt)
        )
    if per_lane_tail:
        result.append(unrolled(consume))
    else:
        result.extend(consume)
    return result


def _with_totals_apart(
    loop: ast.For, rename_groups: Mapping[str, str]
) -> list[ast.AST]:
    """The body of ``loop``, where a reduction whose result another statement rebinds
    leaves it under a name of its own, for each lane to copy.

    A reduction runs once for all lanes.  What updates its result runs for each of
    them, and in place where the final rename pass folds the two names into one:
    ``total = total * 0.5 + row`` in a device loop or a branch.  Without the copy
    a lane went on from what the lane before it had left.
    """
    body = loop.body
    result: list[ast.AST] = []
    for statement in body:
        marker = _is_lane_reduce_marker_assign(statement)
        if marker is not None:
            others = (other for other in body if other is not statement)
            rebound = {name for other in others for name in names_written(other)}
            group = rename_groups.get(marker.result_var, marker.result_var)
            if group in _canonical_names(rebound, rename_groups):
                fresh = _fresh_names(loop, rename_groups)
                total = fresh(f"{marker.result_var}_lane_total")
                statement = cast("ast.Assign", deep_clone(statement))
                statement.targets = [ast.Name(total, ast.Store())]
                result.append(statement)
                statement = statement_from_string(f"{marker.result_var} = {total}")
        result.append(statement)
    return result


def _with_inputs_apart(
    loop: ast.For, rename_groups: Mapping[str, str]
) -> list[ast.AST]:
    """The body of ``loop``, where a reduction reads a copy of its input if a producer
    of a later reduction rebinds the input.

    The accumulate pass folds every reduction behind the last of their producers.
    For ``a = state.sum(-1)``, a device loop that updates ``state`` and ``b =
    state.sum(-1)``, both read the updated ``state`` there.
    """
    body: list[ast.AST] = list(loop.body)
    markers = {
        index: marker
        for index, statement in enumerate(body)
        if (marker := _is_lane_reduce_marker_assign(statement)) is not None
    }
    producers: set[int] = set()
    for index, marker in markers.items():
        producers.update(
            _backward_slice(body[:index], {marker.input_name}, rename_groups)[0]
        )
    result: list[ast.AST] = []
    for index, statement in enumerate(body):
        marker = markers.get(index)
        if marker is not None:
            behind = (body[i] for i in producers if i > index)
            rebound = {name for other in behind for name in names_written(other)}
            group = rename_groups.get(marker.input_name, marker.input_name)
            if group in _canonical_names(rebound, rename_groups):
                fresh = _fresh_names(loop, rename_groups)
                value = fresh(f"{marker.result_var}_lane_input")
                result.append(statement_from_string(f"{value} = {marker.input_name}"))
                statement = deep_clone(statement)
                call = _find_lane_reduce_call(statement)
                assert call is not None
                call.args[0] = ast.Name(value, ast.Load())
        result.append(statement)
    return result


def _split_one_lane_loop(
    loop: ast.For,
    lane_var: str,
    uniform_names: set[str],
    proven_disjoint_tensor_pairs: set[frozenset[str]],
    proven_tensor_stride_values: dict[tuple[str, int], int],
    thread_axis_names: dict[str, frozenset[int]],
    scalar_definitions: dict[str, ast.AST],
    rename_groups: dict[str, str],
    running_sums: set[str] | None = None,
    register_tile_options: RegisterTileOptions | None = None,
    cta_uniform: bool = True,
    every_thread_names: set[str] | None = None,
) -> list[ast.AST]:
    body: list[ast.AST] = _with_totals_apart(loop, rename_groups)
    if len(body) != len(loop.body):
        loop = _clone_lane_loop_with_body(loop, body)
        body = list(loop.body)
    markers: list[tuple[int, _LaneReduceMarker]] = []
    for idx, stmt in enumerate(body):
        parsed = _is_lane_reduce_marker_assign(stmt)
        if parsed is not None:
            markers.append((idx, parsed))
    impure_indices = {i for i, stmt in enumerate(body) if _has_impure_inline_asm(stmt)}
    if impure_indices and _find_lane_reduce_call(loop) is not None:
        producer = _split_impure_producer(
            loop,
            lane_var,
            markers,
            impure_indices,
            rename_groups,
            thread_axis_names,
            scalar_definitions,
            cta_uniform=cta_uniform,
        )
        if producer is not None:
            return producer
        raise exc.BackendUnsupported(
            "cute", "impure inline assembly has no proved snapshot/order schedule"
        )
    if not markers:
        nested_owners = {
            marker.owner_lane
            for stmt in body
            for node in ast.walk(stmt)
            if (marker := _is_lane_reduce_marker_assign(node)) is not None
        }
        register_tile_failure: exc.BackendUnsupported | None = None
        if nested_owners and _is_constexpr_lane_iter(loop):
            if nested_owners == {lane_var}:
                # Markers nested in trace-time tile element loops under this
                # constexpr owner: the register-tile lowering schedules every
                # lane's loads before the first store and reduces each tile
                # element once.  A body outside its shape may still be a
                # lane-invariant guard around one (lifted below).
                from ..register_tile_reductions import lower_register_tile_lane_loop

                try:
                    return lower_register_tile_lane_loop(
                        loop,
                        lane_var,
                        proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
                        proven_tensor_stride_values=proven_tensor_stride_values,
                        thread_axis_names=thread_axis_names,
                        scalar_definitions=scalar_definitions,
                        rename_groups=rename_groups,
                        options=register_tile_options,
                    )
                except RegisterTileUnsupported as failure:
                    register_tile_failure = failure
            elif lane_var not in nested_owners:
                # A trace-time tile lane loop below a register-tile owner: the
                # enclosing owner lowers these markers together.
                return [loop]
        # A dynamic guard that does not depend on the synthetic lane may hide
        # reduction markers in one of its branches.  Move that guard outside
        # the lane loop so each branch owns an ordinary lane loop that can be
        # split below.  This occurs in packed recurrent kernels which guard a
        # state slot before performing several reductions over a free arange.
        lifted = _lift_lane_invariant_if(
            loop,
            lane_var,
            uniform_names,
            rename_groups,
            proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
        )
        if lifted is not None:
            return _split_lane_loop_reductions(
                lifted,
                uniform_names=set(uniform_names),
                proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
                proven_tensor_stride_values=proven_tensor_stride_values,
                thread_axis_names=dict(thread_axis_names),
                scalar_definitions=dict(scalar_definitions),
                rename_groups=rename_groups,
                running_sums=running_sums,
                register_tile_options=register_tile_options,
                cta_uniform=cta_uniform,
                every_thread_names=every_thread_names,
                # ``uniform_names`` may hold names of the looser assignment
                # rule, which prove no loop's iterator.  The lifted guard
                # holds lane loops, whose targets nothing proves, and the
                # lane loops nested in them were split first (bottom-up).
                scalar_names=set(),
            )
        if register_tile_failure is not None:
            # ``generate_ast`` regenerates the kernel with the rolled lane
            # nesting; the reason stays in its debug log.
            raise register_tile_failure
        if any(_find_lane_reduce_call(node) is not None for node in ast.walk(loop)):
            folded = _split_lane_loop_around_vector_lane(
                loop,
                lane_var,
                uniform_names,
                proven_disjoint_tensor_pairs,
                proven_tensor_stride_values,
                thread_axis_names,
                scalar_definitions,
                rename_groups,
                running_sums,
            )
            if folded is not None:
                return folded
            if any(
                isinstance(node, ast.For)
                and not _is_serial_for(node)
                and getattr(node, HELION_LANE_LOOP_VAR_ATTR, None) is None
                and any(_find_lane_reduce_call(s) is not None for s in node.body)
                for node in ast.walk(loop)
            ):
                # A ``cutlass.range_constexpr`` vector lane (``cute_vector_widths``
                # > 1) holds the marker and the body is outside the shape the
                # fold above proves (a collective or a matmul contribution in
                # the vector lane, a marker input independent of the vector
                # element, statements after the vector lane, a memory write
                # anywhere in the loop, a constexpr loop that is not this
                # lane's own vector lane): its complete reduction would need
                # the vector unroll folded together with this lane loop.
                raise exc.BackendUnsupported(
                    "cute",
                    "lane reduction nested in a constexpr vector lane "
                    "(cute_vector_widths > 1) has no proved lowering",
                )
            raise exc.BackendUnsupported(
                "cute",
                "lane reduction under a guard whose thread uniformity cannot be proven",
            )
        return [loop]

    marker_indices = {i for i, _ in markers}
    if any(
        marker.owner_lane is not None and marker.owner_lane != lane_var
        for _, marker in markers
    ):
        raise exc.BackendUnsupported("cute", NESTED_OWNER_REFUSAL)
    running_sum = _certify_lane_running_sum(
        loop, lane_var, markers, rename_groups, running_sums
    )
    if running_sum is None:
        apart = _with_inputs_apart(loop, rename_groups)
        if len(apart) != len(body):
            loop = _clone_lane_loop_with_body(loop, apart)
            body = list(loop.body)
            markers = [
                (index, marker)
                for index, statement in enumerate(body)
                if (marker := _is_lane_reduce_marker_assign(statement)) is not None
            ]
            marker_indices = {index for index, _ in markers}
    # A certified matmul self-add stays in the complete accumulation pass.
    # Only its completed value is available to the remaining carry updates;
    # keep the existing independent-carry check for every other binding.
    tail_indices = [
        index
        for index in range(len(body))
        if running_sum is None or index != running_sum.update_index
    ]
    carry_body = [body[index] for index in tail_indices]
    carry_markers = {
        index
        for index, original in enumerate(tail_indices)
        if original in marker_indices
    }
    _validate_renamed_lane_carries(carry_body, lane_var, carry_markers, rename_groups)

    if _lane_split_reorders_aliasing_memory(
        body,
        markers,
        proven_disjoint_tensor_pairs,
        lane_var,
        _static_lane_loop_extent(loop),
        proven_tensor_stride_values,
        additional_inputs=(
            [(running_sum.update_index, running_sum.input_name)]
            if running_sum is not None
            else None
        ),
        rename_groups=rename_groups,
    ):
        raise exc.BackendUnsupported(
            "cute",
            "synthetic-lane reduction would reorder a potentially aliasing write",
        )

    def check_stored_elements() -> None:
        if _reduces_a_stored_element(
            body,
            markers,
            _tensors_by_name(body, rename_groups),
            proven_disjoint_tensor_pairs,
            rename_groups,
        ):
            raise exc.BackendUnsupported(
                "cute",
                "synthetic-lane reduction would read an element ahead of its store",
            )

    if any(marker.matmul_contribution for _, marker in markers):
        check_stored_elements()
        staged = _split_staged_matmul_lane_reductions(
            loop,
            lane_var,
            markers,
            thread_axis_names=thread_axis_names,
            scalar_definitions=scalar_definitions,
            rename_groups=rename_groups,
        )
        if staged is None:
            raise exc.BackendUnsupported(
                "cute", "matmul contribution has no complete staged lane schedule"
            )
        _validate_owned_lane_carry_schedule(
            body, staged, lane_var, marker_indices, rename_groups
        )
        return staged

    # A matmul whose *output* is reduced over a lane-distributed axis (e.g.
    # matmul_layernorm's ``acc.sum(-1)`` over the synthetic-lane N output) cannot
    # be handled by the per-lane / two-pass paths below: each lane owns a
    # distinct output column, so the reduction must combine DIFFERENT lanes, and
    # the matmul (an unduplicatable cross-thread shared-memory reduction) cannot
    # be re-run in a second lane pass.  The register-stash lowering runs the
    # matmul once, stashes each lane's output in a per-thread fragment, and
    # re-derives every downstream reduction / consumer from the stash.
    #
    # This is gated narrowly so it does NOT disturb kernels the existing paths
    # already handle correctly:
    #   * an unduplicatable op must feed the reduction, and
    #   * the marker results must NOT be consumed by a cross-lane loop-carried
    #     accumulator. A phi copy only rules out this stash path; it does not
    #     prove that an owned full-lane reduction can restore its raw input.
    if (
        running_sum is None
        and any(_contains_unduplicatable_op(stmt) for stmt in body)
        and not _markers_feed_cross_lane_carry(body, lane_var, markers)
    ):
        stashed = _split_lane_loop_with_register_stash(
            loop, lane_var, markers, rename_groups, proven_disjoint_tensor_pairs
        )
        if stashed is not None:
            _validate_owned_lane_carry_schedule(
                body, stashed, lane_var, marker_indices, rename_groups
            )
            return stashed
    check_stored_elements()

    # Safety: the two-pass split is only valid when the reduction marker is the
    # ONLY unproved cross-lane carried value in this lane loop. Another
    # loop-carried accumulator across the lanes (e.g. an uncertified matmul sum or a
    # plain ``extra += per_lane`` sum that already accumulates over the lanes),
    # splitting would drop or double-count it. Only legacy unowned markers can
    # use the original raw-input fallback; owned markers require a complete
    # reduction and are rejected before selecting a split subpath.
    if _has_extra_cross_lane_carry(carry_body, lane_var, carry_markers):
        return _restore_lane_markers(
            loop,
            lane_var,
            markers,
            rename_groups,
            thread_axis_names,
            scalar_definitions,
        )

    # Phase 1: the backward slices that produce the reduction inputs, read
    # through the rename groups: a device loop of the body that accumulates
    # an input writes it under its loop-output name, which only the final
    # rename pass folds into the accumulator, and the loop belongs to the
    # accumulate pass beside the initializer (the dynamic-shape nested-row
    # seeds of jagged_layer_norm reduced the fresh zero in a pass ahead of
    # the loop otherwise, and normalized by a zero mean and variance).  Each
    # input is sliced over the statements before its own marker: a later
    # statement that rewrites the input's group (a loop that keeps
    # accumulating the reduced value, an if-join) consumes the reduction's
    # input rather than producing it, and a slice over the whole body took
    # it for a producer, so the fold read the value behind it.
    if running_sum is not None:
        phase1_indices = list(running_sum.phase1_indices)
    else:
        phase1_index_union: set[int] = set()
        for marker_index, marker in markers:
            indices, _written = _backward_slice(
                body[:marker_index], {marker.input_name}, rename_groups
            )
            # ``pointer.store(x)`` counts as a write to ``x``.
            phase1_index_union.update(i for i in indices if not _only_stores(body[i]))
        phase1_indices = sorted(phase1_index_union)

    # A loop-output name the rename groups do not map (a body split on its
    # own, a carried value the device function has not registered) still
    # hides the update from the slice, which then selects the initializer
    # alone.  A serial loop before the marker that is not in the slice and
    # reads the marker input, or snapshots a name the slice defines in a phi
    # copy (``row_sums_copy = row_sums``: the loop carries that name and
    # rewrites it under its output name), is the sign of it: splitting that
    # shape would reduce the initializer (often zero) instead of the
    # completed accumulator.  Decline an owned reduction without a proved
    # slice; retain the legacy unowned per-lane behavior.
    phase1_index_set = set(phase1_indices)
    phase1_written = {
        name
        for index in phase1_indices
        for name in ReadWrites.from_ast(body[index]).writes
    }
    for marker_index, marker in markers:
        if any(
            index not in phase1_index_set
            and isinstance(stmt, (ast.For, ast.While))
            and (
                marker.input_name in ReadWrites.from_ast(stmt).reads
                or _carries_a_name(stmt, phase1_written)
            )
            for index, stmt in enumerate(body[:marker_index])
        ):
            return _restore_lane_markers(
                loop,
                lane_var,
                markers,
                rename_groups,
                thread_axis_names,
                scalar_definitions,
            )

    # Sequentially-dependent reductions (one marker's input depends on another
    # marker's result) require one accumulate/finalize pass per dependency
    # level.  The common single-pass path below remains preferable when all
    # markers are independent because it walks the lane extent only once.
    if set(phase1_indices) & marker_indices:
        dependent = _split_dependent_lane_reductions(
            loop,
            lane_var,
            markers,
            thread_axis_names=thread_axis_names,
            scalar_definitions=scalar_definitions,
            rename_groups=rename_groups,
        )
        if dependent is not None:
            _validate_owned_lane_carry_schedule(
                body, dependent, lane_var, marker_indices, rename_groups
            )
            return dependent
        return _restore_lane_markers(
            loop,
            lane_var,
            markers,
            rename_groups,
            thread_axis_names,
            scalar_definitions,
        )

    # The phase-1 (accumulate) and phase-2 (consume) passes both re-run the
    # reduction-input producers. That is only safe for side-effect-free
    # producers. A matmul / collective in the slice (cross-thread shared-memory
    # reductions, ``cute.gemm``, ``dot``) cannot be duplicated without racing on
    # shared memory. If the stash path did not prove a complete reduction,
    # decline owned markers rather than restoring an incomplete raw input.
    if any(_contains_unduplicatable_op(body[i]) for i in phase1_indices):
        return _restore_lane_markers(
            loop,
            lane_var,
            markers,
            rename_groups,
            thread_axis_names,
            scalar_definitions,
        )

    # ``_lane_carry_nest`` tags the hand-backs (``next.append(v)``) of values
    # this lane carries through an enclosing serial loop with
    # ``HELION_LANE_CARRY_ATTR``.  Each hand-back whose backward slice reads no
    # lane reduction — and contains no side effect, unduplicatable op, or
    # post-marker rebind of a marker input (``product = product * 2.0`` ahead
    # of ``dot = dot + product``, or the update of a carried value that is
    # itself reduced) — joins the accumulate pass so every load runs once ahead
    # of the reduction combine and nothing beyond the consumers' own inputs
    # stays live across them.  A hand-back whose backward slice reads a lane
    # reduction (e.g. RMSNorm backward updating a weight-gradient carry from
    # ``rsqrt(sum(x**2, -1))``) — and has no other phase-1 disqualifier — stays
    # in the consume pass without an owner guard, where it appends one element
    # per lane to the thread-private carry list after the reductions finalize.
    # Any other ineligible hand-back (such as a post-marker input rebind or a
    # reduced carry) stays unexempted with the consumers, where the owner
    # guards refuse a statement that is no store.
    all_carry_indices = {
        index
        for index in tail_indices
        if getattr(body[index], HELION_LANE_CARRY_ATTR, False)
    }
    carry_indices: set[int] = set()
    consume_carry_indices: set[int] = set()
    if all_carry_indices and running_sum is None:
        for index in sorted(all_carry_indices):
            single_slice = _lane_carry_slice(body, index, markers, rename_groups)
            if single_slice is None:
                # Rebinding a reduction's input behind its marker, or an
                # unduplicatable / side-effecting carry producer, cannot run in
                # either pass: leave it unexempted so owner guards refuse it.
                continue
            if single_slice & marker_indices:
                consume_carry_indices.add(index)
                continue
            carry_indices.add(index)
            phase1_index_set |= single_slice
        if carry_indices:
            phase1_indices = sorted(phase1_index_set)

    marker_dependencies = [
        (marker, _forward_live_names(body, {marker.result_var}))
        for _, marker in markers
    ]
    thread_axes_before, scalar_defs_before = _statement_provenance_before(
        body,
        thread_axis_names,
        scalar_definitions,
        rename_groups,
    )
    # The stores that read no reduction result join the accumulate pass, with
    # their producers, instead of the consume pass that would run the
    # producers a second time (_accumulate_pass_stores()).
    early_stores = (
        _accumulate_pass_stores(
            body,
            lane_var,
            markers,
            [
                index
                for index in tail_indices
                if index not in marker_indices
                and index not in carry_indices
                and index not in phase1_index_set
            ],
            phase1_index_set,
            lambda stmt: (
                not _lane_reduction_owner_exprs_for_statement(
                    stmt,
                    markers,
                    marker_dependencies,
                    thread_axes_before.get(id(stmt), thread_axis_names),
                    scalar_defs_before.get(id(stmt), {}),
                )
            ),
            proven_disjoint_tensor_pairs,
            proven_tensor_stride_values,
            _static_lane_loop_extent(loop),
            rename_groups,
        )
        if running_sum is None and _accumulate_stores_enabled()
        else {}
    )
    if early_stores:
        # The knob takes effect only behind sunk packets (it asks for
        # cute_vloop_sink): marked as shaping the code, a sink that then
        # fires nowhere regenerates the kernel without either
        # (VloopSinkNotApplied, vloop_sink_off_config()), instead of keeping
        # the stores between one scalar lane's loads and the next one's.
        DeviceFunction.current().cute_state.lanes.vloop_sink_shaped_code = True
    for index, producers in early_stores.items():
        phase1_index_set.update(producers)
        phase1_index_set.add(index)
    phase1_indices = sorted(phase1_index_set)

    prefix: list[ast.AST] = []  # acc init statements (outside the lane loops)
    # Under register reloads (cute_reduction_reloads "register"), the
    # producers of the reductions' inputs that read no lane run once, ahead
    # of the accumulate pass, rather than once per lane inside it: a softmax
    # backward's per-row max and sum and its row's label gather,
    #     tmp30 = cute.arch.load(in5.iterator + ... indices_2 ..., cop='cs')
    #     tmp15 = (in3.iterator + ... v_11 ...).load() if ... else ...
    # were loaded for each of a thread's 4 lanes of the row (the unrolled
    # lanes keep the cache-hinted loads apart); 30.3 -> 28.7 us on a
    # [32, 16, 128, 128] attention-mask softmax backward (GB300).  Only
    # loads and pure computations move, and no access of the loop can change
    # what they read: the accumulate pass stores only into tensors that no
    # other access of the loop touches (_accumulate_pass_stores()), or, where
    # the split issues stores in it further down, into no tensor a statement
    # of the pass touches (``_stores_for_accumulate_pass``).  A float value
    # moved out of the loop can let LLVM contract the loop's multiply-adds
    # differently (hoist_lane_invariant_loads moves integers only, to keep
    # every result bit for bit), so the move is the register mode's, which
    # the autotuner checks against the baseline as it does every config,
    # beside its stash of the consume pass's inputs (_stash_lane_frontier()).
    registers = running_sum is None and _reloads_in_registers(lane_var)
    hoisted_indices = (
        _lane_invariant_producers(body, phase1_indices, lane_var, rename_groups)
        if registers
        else set()
    )
    accumulate_body: list[ast.AST] = [
        body[i] for i in phase1_indices if i not in hoisted_indices
    ]
    marker_updates: dict[int, ast.AST] = {}
    accumulators: list[str] = []
    finalize: list[ast.AST] = []
    for marker_index, m in markers:
        acc_var = f"{m.result_var}_lane_acc"
        accumulators.append(acc_var)
        prefix.append(statement_from_string(f"{acc_var} = {m.identity_expr}"))
        update = statement_from_string(f"{acc_var} = {m.accumulate_expr(acc_var)}")
        accumulate_body.append(update)
        marker_updates[marker_index] = update
        finalize.extend(_finalize_lane_reduce_marker(m, acc_var))
    if running_sum is not None:
        # Keep the original producer/self-add order, interleaving each marker's
        # accumulation at its original position. Never regroup the matmul sum
        # or initialize it again at a synthetic-lane boundary.
        accumulate_body = [
            marker_updates[index] if index in marker_updates else body[index]
            for index in sorted(phase1_index_set | marker_indices)
        ]

    # Phase 2: everything except the marker assignments themselves; the
    # reduced scalar is already finalized so consumers read it directly.
    phase2_indices = [
        index
        for index in tail_indices
        if index not in marker_indices
        and index not in carry_indices
        and index not in early_stores
    ]
    phase2_body = [body[index] for index in phase2_indices]

    # A statement is lane-varying if it (transitively) reads the lane var, or
    # writes a name a lane-varying statement writes under any spelling of its
    # rename group (the initializer of an accumulator a lane-varying device
    # loop rewrites under its loop-output name: hoisted once between the
    # passes, every lane after the first would continue from the previous
    # lane's final value).  Statements that only depend on the finalized
    # scalar(s) are lane-invariant and run once after the lane loops;
    # lane-varying consumers run in a second lane loop, but only those that
    # contribute to a side effect (a store, an if-with-store, an in-place
    # write). Pure lane-varying producers that fed only the (now-removed)
    # reduction markers are dropped.  A lane-invariant statement runs between
    # the two loops unless the consume loop's accesses order it after them
    # (``_lane_invariant_tail_order``).  A store that reads no reduction
    # runs in the first loop instead when a lane-invariant statement has to
    # stand between it and a later lane-varying one
    # (``_stores_for_accumulate_pass``).
    lane_varying_names = _lane_varying_names(
        phase2_body, lane_var, rename_groups, beside=True
    )

    def is_lane_varying(stmt: ast.AST) -> bool:
        return _is_lane_varying_statement(
            stmt, lane_var, lane_varying_names, rename_groups
        )

    if running_sum is not None:
        # Compiler provenance identifies a completed matmul result, not a
        # prefix-sum API. An observable per-lane/conditional use of that value
        # needs a different proof; admit only pure lane-invariant finalizers.
        derived = _forward_live_names(phase2_body, {running_sum.name})
        if any(
            set(ReadWrites.from_ast(stmt).reads) & derived
            and (
                is_lane_varying(stmt)
                or not _is_proven_relocatable_assignment(stmt, allow_load=False)
            )
            for stmt in phase2_body
        ):
            raise exc.BackendUnsupported(
                "cute", "certified lane running sum has a non-invariant consumer"
            )

    # A lane-invariant statement ordered between two statements of the
    # consume pass has no position beside it.  The per-lane stores it follows
    # leave that pass for the accumulate pass where they may
    # (``_stores_for_accumulate_pass``), and the rest is classified again:
    # every round moves a store, and the order that remains unresolved
    # declines the split as before.  The two other layouts of the accumulate
    # pass (a certified running sum, the hand-backs of lane carries) keep
    # their statements as they are.
    accumulate_stores: set[int] = set()
    while True:
        keep_indices = _live_phase2_indices(phase2_body)
        varying_indices = {
            i
            for i, s in enumerate(phase2_body)
            if is_lane_varying(s) or phase2_indices[i] in consume_carry_indices
        }
        after_consume, conflict = _lane_invariant_tail_order(
            phase2_body,
            invariant=set(range(len(phase2_body))) - varying_indices,
            accumulated={
                i for i, index in enumerate(phase2_indices) if index in phase1_index_set
            },
            consumed=varying_indices & keep_indices,
            rename_groups=rename_groups,
        )
        if conflict is None:
            break
        moved = (
            _stores_for_accumulate_pass(
                body,
                {phase2_indices[position] for position in conflict.followed},
                accumulate=phase1_index_set,
                marker_indices=marker_indices,
                rename_groups=rename_groups,
                proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
            )
            if running_sum is None and not carry_indices
            else None
        )
        if moved is None:
            raise exc.BackendUnsupported("cute", conflict.reason)
        stores, producers = moved
        accumulate_stores |= stores
        phase1_index_set |= stores | producers
        phase2_indices = [
            index for index in phase2_indices if index not in accumulate_stores
        ]
        phase2_body = [body[index] for index in phase2_indices]

    # The producers of an accumulate pass that issues stores run once ahead
    # of it where they read no lane, whatever the reload mode
    # (``_lane_invariant_producers``, asked again for the pass as it stands
    # now, with the producers that joined it beside a store): beside the
    # stores LLVM keeps their loads in the loop, and with the loads
    # everything computed from them (a second draw of the row's first
    # element, once per lane).  They read nothing the pass writes
    # (``_stores_for_accumulate_pass``), so every lane computed the value
    # they compute there, and the copy between the passes is dropped.  (The
    # split of such a loop was declined before: it has no earlier code whose
    # float contractions the move could change.)  A pass without stores
    # keeps its producers per lane unless the config reloads in registers.
    if accumulate_stores:
        hoisted_indices = _lane_invariant_producers(
            body, sorted(phase1_index_set - accumulate_stores), lane_var, rename_groups
        )
        issued: dict[int, ast.AST] = {}
        for index in accumulate_stores:
            store = body[index]
            owner_exprs = _lane_reduction_owner_exprs_for_statement(
                store,
                markers,
                marker_dependencies,
                thread_axes_before.get(id(store), thread_axis_names),
                scalar_defs_before.get(id(store), {}),
            )
            issued[index] = (
                _guard_stmt_with_owner(store, owner_exprs) if owner_exprs else store
            )
        accumulate_body = [
            *(
                issued.get(index, body[index])
                for index in sorted(phase1_index_set - hoisted_indices)
            ),
            *(marker_updates[marker_index] for marker_index, _ in markers),
        ]

    lane_invariant_tail: list[ast.AST] = []
    lane_invariant_after_consume: list[ast.AST] = []
    lane_varying_tail: list[ast.AST] = []
    # The phase-2 index of each lane-varying statement, and whether it holds
    # an owner guard, for _stash_lane_frontier().
    varying_tail_indices: list[int] = []
    guarded = False
    unrolled_row = _walks_an_unrolled_masked_row(lane_var)
    for i, s in enumerate(phase2_body):
        if i in varying_indices and i not in keep_indices:
            continue
        if i not in varying_indices and is_barrier(s) and not unrolled_row:
            # The barrier between a store of one pass and a load of the
            # next: it runs once, between the passes, and every thread of
            # the block has to reach it, so it takes no owner guard.  (Not
            # in an unrolled masked row: there the barrier is guarded and
            # refused, and the row rolls into chunks,
            # ``_walks_an_unrolled_masked_row``.)
            if every_thread_names is None:
                raise exc.BackendUnsupported(
                    "cute",
                    "a barrier between the passes of a lane reduction is not "
                    "proven to be reached by every thread of the block",
                )
            if i in after_consume:
                lane_invariant_after_consume.append(s)
            else:
                lane_invariant_tail.append(s)
            continue
        # A consumer that is a loop with stores of its own, the sweep of a row
        # rolled into chunks, guards each of them (``_guard_loop_stores``).
        nest = _guard_loop_stores(
            s,
            markers,
            marker_dependencies,
            thread_axes_before.get(id(s), thread_axis_names),
            scalar_defs_before.get(id(s), {}),
            lane_varying=i in varying_indices,
        )
        # Thread-private carry hand-backs (``next.append(v)``) from
        # ``_lane_carry_nest`` that read a lane reduction stay in the consume
        # pass; they touch no shared memory and run once per lane without an
        # owner guard.
        owner_exprs = (
            []
            if nest is not None or phase2_indices[i] in consume_carry_indices
            else _lane_reduction_owner_exprs_for_statement(
                s,
                markers,
                marker_dependencies,
                thread_axes_before.get(id(s), thread_axis_names),
                scalar_defs_before.get(id(s), {}),
            )
        )
        s = s if nest is None else nest
        if (
            phase2_indices[i] in hoisted_indices
            and i not in varying_indices
            and i not in after_consume
        ):
            # Hoisted ahead of the accumulate pass, whose value nothing
            # between the passes can change: the hoisted statement serves
            # the consume pass too.
            continue
        if phase2_indices[i] in phase1_index_set:
            # The accumulate loop holds this producer already.  Each position
            # gets its own node: later passes key facts by node identity and
            # rewrite in place (the cross-sweep load fusion, for one, saw the
            # two copies at one position and kept the consume loop's reload).
            s = _rerun_copy(s)
        if i in varying_indices:
            varying_tail_indices.append(i)
            guarded |= bool(owner_exprs)
            lane_varying_tail.append(
                _guard_stmt_with_owner(s, owner_exprs) if owner_exprs else s
            )
        else:
            if owner_exprs:
                predicate = " and ".join(
                    f"({owner_expr})" for owner_expr in owner_exprs
                )
                s = _guard_stmt_with_owner(s, [predicate])
            if i in after_consume:
                lane_invariant_after_consume.append(s)
            else:
                lane_invariant_tail.append(s)

    if registers and not guarded:
        stashed = _stash_lane_frontier(
            loop,
            lane_var,
            phase2_body,
            [phase2_indices[i] in phase1_index_set for i in varying_tail_indices],
            varying_tail_indices,
            lane_varying_tail,
            accumulate_body,
            rename_groups,
        )
        if stashed is not None:
            stash_prefix, accumulate_body, lane_varying_tail = stashed
            prefix = [*prefix, *stash_prefix]
    result: list[ast.AST] = []
    result.extend(prefix)
    result.extend(body[i] for i in sorted(hoisted_indices))
    accumulate_loop = _clone_lane_loop_with_body(loop, accumulate_body)
    if running_sum is None:
        # What ``defer_tile_reductions`` moves out of an enclosing device
        # loop (``cute_defer_tile_reduce``).
        setattr(
            accumulate_loop,
            HELION_LANE_SPLIT_ATTR,
            LaneSplitRecord(
                markers=tuple(marker for _, marker in markers),
                accumulators=tuple(accumulators),
                resets=tuple(prefix),
                finalize=tuple(finalize),
            ),
        )
    result.append(accumulate_loop)
    result.extend(finalize)
    result.extend(lane_invariant_tail)
    if lane_varying_tail:
        consume = _clone_lane_loop_with_body(loop, lane_varying_tail)
        # Two reductions over the same axis can reuse their local index
        # names. The whole-loop closure above then puts both in the
        # consume pass even if only one depends on this lane.
        if sum(isinstance(s, ast.For) for s in lane_varying_tail) > 1:
            setattr(consume, HELION_LANE_KEPT_ATTR, frozenset())
        result.append(consume)
    result.extend(lane_invariant_after_consume)
    _validate_owned_lane_carry_schedule(
        body,
        result,
        lane_var,
        marker_indices,
        rename_groups,
        running_sum=running_sum,
    )
    return result


def accumulate_store_sites(device_ir: DeviceIR) -> bool:
    """Whether the body of some ``hl.tile`` device loop of ``device_ir``
    reduces and stores a value that reads none of its reductions
    (``out[tile_r, tile_x] = y`` beside ``acc = acc + y.sum(0)``): where
    ``cute_accumulate_stores`` can move a store (``register_search_surface``
    offers it to kernels without a matmul).  Structure only: whether the
    config splits the loop in two passes, and whether the stored tensor is
    the loop's alone, are the config's and the code's, and where they fail
    the knob leaves the code as it is.

    A reduction over a whole rdim (a persistent or rolled reduction, outside
    such a loop) has a stash of its own for the consume pass's values
    (``cute_reduction_reloads`` "register", ``_stash_lane_frontier()``), and
    its kernels keep their search space: the knob is not offered there."""
    from ....language.memory_ops import store
    from ...device_ir import ForLoopGraphInfo
    from ...inductor_lowering import ReductionLowering

    for info in device_ir.graphs:
        # A rolled reduction's loop is a ReductionLoopGraphInfo, a subclass.
        if type(info) is not ForLoopGraphInfo:
            continue
        reduced: set[torch.fx.Node] = set()
        for node in info.graph.nodes:
            if isinstance(node.meta.get("lowering"), ReductionLowering) or any(
                arg in reduced for arg in node.all_input_nodes
            ):
                reduced.add(node)
        if reduced and any(
            node not in reduced
            for node in info.graph.find_nodes(op="call_function", target=store)
        ):
            return True
    return False


def _walks_an_unrolled_masked_row(lane_var: str) -> bool:
    """Whether ``lane_var`` walks the lanes of an unrolled masked row
    (``CutePersistentReductionEmitter._plan_unrolled_masked_row``).

    A barrier between the passes of such a row keeps its owner guard, which
    cannot predicate it: the config is refused and normalization's chunked
    row is rendered instead
    (``ConfigSpec.warn_wide_persistent_rows_refused``).  The unrolled form
    with the barrier between the passes has not been run on a device.

    Only a barrier that the last round of the barrier pass has put into a loop
    of its own stays (``_guard_loop_stores``).  That form has run on a device."""
    try:
        lanes = DeviceFunction.current().cute_state.lanes
    except NoCurrentFunction:
        return False
    return lane_var in lanes.unrolled_masked_row_lanes


def _accumulate_stores_enabled() -> bool:
    """Whether the config moves the stores that read no reduction result
    into the accumulate pass (``cute_accumulate_stores``)."""
    try:
        config = DeviceFunction.current().config
    except NoCurrentFunction:
        return False
    return config.config.get("cute_accumulate_stores") is True


def _accumulate_pass_stores(
    body: list[ast.AST],
    lane_var: str,
    markers: list[tuple[int, _LaneReduceMarker]],
    candidates: Sequence[int],
    phase1_index_set: set[int],
    unguarded: Callable[[ast.AST], bool],
    proven_disjoint_tensor_pairs: set[frozenset[str]],
    proven_tensor_stride_values: dict[tuple[str, int], int],
    lane_extent: int | None,
    rename_groups: Mapping[str, str],
) -> dict[int, list[int]]:
    """The stores among ``candidates`` (indices into the lane loop ``body``)
    that the two-pass split runs in its accumulate pass, each with the
    indices of the producers it adds to that pass.

    A store of a value the loop also reduces, such as a pointwise output and
    the sum over tile_r of it,

        for tile_r in hl.tile(rows):
            y = f(x[tile_y, tile_r, tile_x])
            out0[tile_y, tile_r, tile_x] = y.to(torch.bfloat16)
            acc = acc + torch.sum(y, -2)

    reads no reduction result, yet the split put it in the consume pass,
    which ran its producers a second time: ``f`` twice per element, the loads
    once (fuse_two_pass_loads keeps them in a register table),

        for lane_2 in range(16):            # accumulate
            load = (in0.iterator + ...).load(); _fuse_cache_0[lane_2] = load
            v_19 = f(load)
            sum_1_lane_acc = sum_1_lane_acc + v_19
        for lane_2 in range(16):            # consume
            v_19 = f(_fuse_cache_0[lane_2])
            (out0.iterator + ...).store(cutlass.BFloat16(v_19))

    so a GELU backward's erf and exp ran twice: 34.4 us for the fused
    store and channel sum of a [128, 256, 24, 24] channels-last bf16 tensor,
    where the pointwise kernel alone took 23.1 us (GB300).  In the
    accumulate pass the store runs once per element, in the order the loop
    had, and the consume pass keeps only what reads a reduction result (here
    nothing, so it goes):

        for lane_2 in range(16):
            load = (in0.iterator + ...).load()
            v_19 = f(load)
            (out0.iterator + ...).store(cutlass.BFloat16(v_19))
            sum_1_lane_acc = sum_1_lane_acc + v_19

    A store moves when

    - it is one plain ``.store(value)``, bare or under ``if`` guards, that
      runs once per lane (it reads the lane) and needs no owner guard;
    - neither it nor any producer reads a reduction result;
    - the producers it adds to the accumulate pass are plain assignments that
      load or compute, and those loads would not be reordered against an
      aliasing write (``_lane_split_reorders_aliasing_memory``, the check the
      split makes for the reductions' own producers);
    - no other access of the loop may touch the stored tensor
      (``proven_disjoint_tensor_pairs``).  The store then moves ahead of the
      consume pass's statements of every lane, and no access there can see
      the difference; within the accumulate pass it keeps its place among
      the loads and computations of its lane.

    The split asks only under ``cute_accumulate_stores``, off by default: in
    a rolled scalar lane loop the store then sits between one lane's loads
    and the next one's, which the compiler cannot hoist above it (it cannot
    prove they read other memory), and one load per lane is in flight where
    the accumulate pass of the knob-off code issued them all at once: the
    scalar config the search had found for the kernel above, 34.3 -> 55.4 us.
    The sunk vector packets of an unrolled lane loop (``cute_vloop_sink``)
    are loaded ahead of their lanes' stores, and the search tries the knob on
    the compiler seeds that sink such packets
    (``register_accumulate_stores_coverage``).
    """
    from ..fuse_two_pass_loads import _is_store_call
    from ..fuse_two_pass_loads import _store_tensor_roots
    from ..fuse_two_pass_loads import _tensor_arg_roots
    from ..persistent_branch_vec import _memory_load_calls

    marker_indices = {index for index, _ in markers}
    reduced = _forward_live_names(
        body, {marker.result_var for _, marker in markers}, rename_groups
    )
    varying = _lane_varying_names(body, lane_var, rename_groups)
    tensor_names = {
        node.value.id
        for stmt in body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Attribute)
        and node.attr == "iterator"
        and isinstance(node.value, ast.Name)
    }
    # The tensors each statement that loads or writes memory may touch (None:
    # an address no tensor name resolves).
    touched = {
        index: _tensor_arg_roots(stmt, tensor_names)
        for index, stmt in enumerate(body)
        if _memory_load_calls(stmt) or _has_side_effect(stmt)
    }

    def plain_store(stmt: ast.AST) -> ast.Call | None:
        while isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) == 1:
            stmt = stmt.body[0]
        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
            return None
        call = stmt.value
        # One ``ptr.store(value)``: ``cute.arch.store(ptr, v)`` stays put.
        if not (
            _is_store_call(call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "store"
            and len(call.args) == 1
            and not call.keywords
        ):
            return None
        return call

    result: dict[int, list[int]] = {}
    for index in candidates:
        stmt = body[index]
        store = plain_store(stmt)
        if store is None or any(
            isinstance(node, ast.Call)
            and node is not store
            and not _is_proven_relocatable_call(node, allow_load=False)
            for node in ast.walk(stmt)
        ):
            continue
        names = set(ReadWrites.from_ast(stmt).reads)
        reads = {rename_groups.get(name, name) for name in names}
        # A reduction's result, or one value for every lane
        # (``(out0.iterator + 0).store(c)``), is the consume pass's to store.
        if reads & reduced or not (lane_var in reads or reads & varying):
            continue
        roots = _store_tensor_roots(store, tensor_names)
        # A tensor another access may touch (``out0`` not proven apart from
        # ``in0``) could change what the accumulate pass reads.
        if roots is None or any(
            other != index
            and tensor_roots_may_alias(roots, other_roots, proven_disjoint_tensor_pairs)
            for other, other_roots in touched.items()
        ):
            continue
        producers, _ = _backward_slice(body[:index], names, rename_groups)
        added = [i for i in producers if i not in phase1_index_set]
        # A marker or a producer the accumulate pass may not run
        # (``w = side_effect(v)``) keeps the store.
        if any(
            i in marker_indices
            or not _is_proven_relocatable_assignment(body[i], allow_load=True)
            for i in added
        ):
            continue
        # The reductions' accumulations follow the accumulate pass's other
        # statements, so a producer behind a marker that binds the marker's
        # input again (``v = v * 2.0`` behind ``s = reduce(v)``, for the
        # store of ``v``) would hand them its binding: on [1, 2, 3, 4] the
        # sum read 20 instead of 10.  The store stays in the consume pass, as
        # the lane carries' hand-backs do in the same case.
        if any(
            i > marker_index
            and rename_groups.get(marker.input_name, marker.input_name)
            in {
                rename_groups.get(name, name)
                for name in ReadWrites.from_ast(body[i]).writes
            }
            for marker_index, marker in markers
            for i in added
        ):
            continue
        # A producer's load moved ahead of the loop's write of its tensor
        # (``in1`` stored, then loaded for the store) would read it early.
        if any(_memory_load_calls(body[i]) for i in added) and (
            _lane_split_reorders_aliasing_memory(
                body,
                [],
                proven_disjoint_tensor_pairs,
                lane_var,
                lane_extent,
                proven_tensor_stride_values,
                additional_inputs=[(index, name) for name in sorted(names)],
                rename_groups=rename_groups,
            )
        ):
            continue
        # A store an owner guard keeps (``if thread_idx % 32 < 1:``) stays
        # under its guard.
        if not unguarded(stmt):
            continue
        result[index] = added
    return result


def _vector_lane_fold_shape(
    loop: ast.For, lane_var: str
) -> tuple[list[ast.AST], ast.For] | None:
    """``(prefix, vector lane)`` when every reduction marker of ``loop`` sits
    at the top level of one trailing constexpr vector lane that
    :func:`_split_lane_loop_around_vector_lane` can fold.

    The shape is the per-element body of a lane-looped tile axis with
    ``cute_vector_widths > 1``: ``prefix`` holds the lane base and the vector
    loads hoisted above the ``cutlass.range_constexpr(V)`` loop (plain
    assignments without a store, a collective or a marker), and the vector
    lane walks the elements of each packet.  The vector lane must be the
    wrapper loop the strategies build for ``lane_var`` (``vec_lane_{N}`` for
    ``lane_{N}``, see ``VecLaneWrapper``); any other constexpr loop is a
    serial unroll whose iterations the fold may not treat as lane
    coordinates.  Every marker must be a plain reduction owned by
    ``lane_var`` (no matmul contribution, no strided restore); the loop may
    not hold a collective, a nested loop or a marker anywhere else, and
    nothing may follow the vector lane.

    Nothing in the loop may write memory.  The split proves its passes
    reorder no aliasing access on the flat body, where the ``vec = lane``
    sentinel is a definition of ``vec``: the alias expansion would rewrite a
    packet-shifted address such as ``base + vec`` to ``lane * V + lane`` and
    reason in the wrong iteration space, so a store in the vector lane could
    be hoisted past a load of another lane's packet that the rolled loop
    orders after it.  With no write, the passes only re-run loads and the
    proof is trivially sound.
    """
    body: list[ast.AST] = list(loop.body)
    if not body:
        return None
    vloop = body[-1]
    if not (
        isinstance(vloop, ast.For)
        and _is_constexpr_lane_iter(vloop)
        and getattr(vloop, HELION_LANE_LOOP_VAR_ATTR, None) is None
        and isinstance(vloop.target, ast.Name)
        and getattr(vloop, HELION_VEC_LANE_OF_ATTR, None) == lane_var
        and not vloop.orelse
    ):
        return None
    prefix = body[:-1]
    if any(
        not isinstance(stmt, ast.Assign)
        or _has_side_effect(stmt)
        or _find_lane_reduce_call(stmt) is not None
        for stmt in prefix
    ):
        return None
    if any(_has_observable_memory_write(stmt) for stmt in body):
        return None
    if _contains_unduplicatable_op(loop):
        return None
    markers = [
        marker
        for stmt in vloop.body
        if (marker := _is_lane_reduce_marker_assign(stmt)) is not None
    ]
    if not markers or any(
        marker.owner_lane != lane_var
        or marker.matmul_contribution
        or marker.strided_restore
        for marker in markers
    ):
        return None
    nested_markers = sum(
        _is_lane_reduce_marker_assign(node) is not None for node in ast.walk(loop)
    )
    if nested_markers != len(markers):
        return None
    if any(
        isinstance(node, (ast.For, ast.While))
        for stmt in vloop.body
        for node in ast.walk(stmt)
    ):
        return None
    return prefix, vloop


def _split_lane_loop_around_vector_lane(
    loop: ast.For,
    lane_var: str,
    uniform_names: set[str],
    proven_disjoint_tensor_pairs: set[frozenset[str]],
    proven_tensor_stride_values: dict[tuple[str, int], int],
    thread_axis_names: dict[str, frozenset[int]],
    scalar_definitions: dict[str, ast.AST],
    rename_groups: dict[str, str],
    running_sums: set[str] | None,
) -> list[ast.AST] | None:
    """Split a lane loop whose reduction markers sit in its constexpr vector lane.

    ``cute_vector_widths > 1`` nests the per-element body of a lane-looped
    tile axis in ``for vec in cutlass.range_constexpr(V)`` below the vector
    load of each lane step, so a reduction over that axis reduces over the
    lane steps AND the vector elements.  The vector lane is a second lane
    coordinate rather than a serial loop: the two-pass / dependent split of
    :func:`_split_one_lane_loop` applies unchanged to the flat body
    ``prefix + [vec = lane] + elements``.  The sentinel assignment makes every
    element-level value lane-varying and marks where the vector lane begins;
    every marker input must depend on it, so each accumulate pass of the
    split keeps the vector lane and folds all ``lanes x V`` elements.  Each
    lane loop the split emits is re-nested at the sentinel: the prefix stays
    per lane step and the element statements (with the accumulator updates
    that follow them) go back under the constexpr loop, while the split's
    lane-invariant tail already runs once outside both.  Returns ``None``
    when the loop is outside the shape; a split decline propagates.
    """
    shape = _vector_lane_fold_shape(loop, lane_var)
    if shape is None:
        return None
    prefix, vloop = shape
    vec_var = cast("ast.Name", vloop.target).id
    sentinel_index = len(prefix)
    flat: list[ast.AST] = [
        *prefix,
        statement_from_string(f"{vec_var} = {lane_var}"),
        *vloop.body,
    ]
    for index, stmt in enumerate(flat):
        marker = _is_lane_reduce_marker_assign(stmt)
        if marker is None:
            continue
        indices, _ = _backward_slice(flat[:index], {marker.input_name}, rename_groups)
        if sentinel_index not in indices:
            return None
    lowered = _split_one_lane_loop(
        _clone_lane_loop_with_body(loop, flat),
        lane_var,
        uniform_names,
        proven_disjoint_tensor_pairs,
        proven_tensor_stride_values,
        thread_axis_names,
        scalar_definitions,
        rename_groups,
        running_sums,
    )
    return _renest_vector_lane(lowered, lane_var, vloop, vec_var)


def _renest_vector_lane(
    statements: list[ast.AST], lane_var: str, vloop: ast.For, vec_var: str
) -> list[ast.AST]:
    """Move the statements after the ``vec = lane`` sentinel of every emitted
    ``lane_var`` loop back under a copy of the constexpr vector lane."""

    def is_sentinel(stmt: ast.AST) -> bool:
        return (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == vec_var
            and isinstance(stmt.value, ast.Name)
            and stmt.value.id == lane_var
        )

    def renest(stmt: ast.AST) -> ast.AST:
        for field in ("body", "orelse", "finalbody"):
            old = getattr(stmt, field, None)
            if isinstance(old, list) and all(isinstance(s, ast.stmt) for s in old):
                setattr(stmt, field, [renest(s) for s in old])
        if (
            isinstance(stmt, ast.For)
            and getattr(stmt, HELION_LANE_LOOP_VAR_ATTR, None) == lane_var
        ):
            positions = [i for i, s in enumerate(stmt.body) if is_sentinel(s)]
            if len(positions) == 1:
                split_at = positions[0]
                elements = stmt.body[split_at + 1 :]
                nested: list[ast.stmt] = []
                if elements:
                    nested.append(
                        create(
                            ast.For,
                            target=create(ast.Name, id=vec_var, ctx=ast.Store()),
                            iter=ast.parse(ast.unparse(vloop.iter), mode="eval").body,
                            body=elements,
                            orelse=[],
                            type_comment=None,
                        )
                    )
                stmt.body = [*stmt.body[:split_at], *nested]
        return stmt

    result = [renest(stmt) for stmt in statements]
    if any(is_sentinel(node) for stmt in result for node in ast.walk(stmt)):
        raise exc.BackendUnsupported(
            "cute",
            "lane reduction nested in a constexpr vector lane left the vector "
            "lane outside its lane loop",
        )
    return result


def _validate_owned_lane_carry_schedule(
    body: list[ast.AST],
    lowered: list[ast.AST],
    lane_var: str,
    marker_indices: set[int],
    rename_groups: dict[str, str],
    *,
    running_sum: _LaneRunningSum | None = None,
) -> None:
    """Require each allowed carry update once after the full-lane reductions.

    The early variation check proves that a carry can be uniform after marker
    finalization; it does not prove that every split subpath preserves it.
    In particular, the register stash drops outside-only updates and repeats
    inside-observed updates in its consume loop. Admit a carry only when the
    selected schedule retains its exact normalized assignment once, outside
    every loop and after all marker results. The explicit matmul running-sum
    certificate is the sole exception: its original self-add and full input
    slice must remain once per lane, in order, inside the original iterator.
    Compound or multiple updates remain conservatively declined.
    """
    from ...ast_read_writes import ast_rename

    if not any(
        marker.owner_lane is not None
        for index in marker_indices
        if (marker := _is_lane_reduce_marker_assign(body[index])) is not None
    ):
        return

    def normalize(statements: list[ast.AST]) -> list[ast.AST]:
        result = [deep_clone(statement) for statement in statements]
        for statement in result:
            ast_rename(statement, rename_groups)
        return result

    original = normalize(body)
    effects = _ordered_block_reads_writes(cast("list[ast.stmt]", original))
    # ReadWrites also models store(value) as an in-place memory write.
    # This proof counts assignments to scalar bindings, not stored values.
    original_writes = [names_written(statement) for statement in original]
    carried = (effects.reads_before_write & set().union(*original_writes)) - {lane_var}
    if not carried:
        return
    selected = normalize(lowered)
    marker_results = {
        marker.result_var
        for index in marker_indices
        if (marker := _is_lane_reduce_marker_assign(original[index])) is not None
    }
    selected_writes = [names_written(statement) for statement in selected]
    if running_sum is not None:
        positions = [
            index
            for index, writes in enumerate(selected_writes)
            if running_sum.name in writes
        ]
        if len(positions) != 1 or running_sum.name not in carried:
            raise exc.BackendUnsupported(
                "cute", "lane reduction cannot prove the certified per-lane update"
            )
        boundary = positions[0]
        phase1 = selected[boundary]
        expected: list[ast.AST] = []
        for index in sorted(set(running_sum.phase1_indices) | marker_indices):
            if index not in marker_indices:
                expected.append(body[index])
                continue
            marker = _is_lane_reduce_marker_assign(body[index])
            assert marker is not None
            accumulator = f"{marker.result_var}_lane_acc"
            expected.append(
                statement_from_string(
                    f"{accumulator} = {marker.accumulate_expr(accumulator)}"
                )
            )
        if not (
            isinstance(phase1, ast.For)
            and isinstance(phase1.target, ast.Name)
            and phase1.target.id == lane_var
            and ast.dump(phase1.iter) == running_sum.iterator
            and not phase1.orelse
            and [ast.dump(stmt) for stmt in phase1.body]
            == [ast.dump(stmt) for stmt in normalize(expected)]
        ):
            raise exc.BackendUnsupported(
                "cute", "lane reduction cannot prove the certified per-lane update"
            )
        # Every reduction must finalize after that complete lane sweep, before
        # a tail can observe the completed matmul accumulator.
        finalized_at: set[int] = set()
        for marker_result in marker_results:
            definitions = [
                index
                for index, writes in enumerate(selected_writes)
                if marker_result in writes
            ]
            if (
                len(definitions) != 1
                or definitions[0] <= boundary
                or assigned_name(selected[definitions[0]]) != marker_result
            ):
                raise exc.BackendUnsupported(
                    "cute", "certified lane update precedes no complete finalization"
                )
            finalized_at.add(definitions[0])
        from ...ast_read_writes import ReadWrites

        if any(
            index != boundary
            and index <= max(finalized_at)
            and running_sum.name in ReadWrites.from_ast(statement).reads
            for index, statement in enumerate(selected)
        ):
            raise exc.BackendUnsupported(
                "cute", "certified lane running sum is consumed before finalization"
            )
    for name in carried:
        if running_sum is not None and name == running_sum.name:
            continue
        updates = [
            statement
            for statement, writes in zip(original, original_writes, strict=True)
            if name in writes
        ]
        positions = [
            index for index, writes in enumerate(selected_writes) if name in writes
        ]
        if (
            len(updates) == 1
            and isinstance(update := updates[0], ast.Assign)
            and len(update.targets) == 1
            and isinstance(update.targets[0], ast.Name)
            and update.targets[0].id == name
            and len(positions) == 1
            and ast.dump(selected[positions[0]]) == ast.dump(update)
        ):
            boundary = positions[0]
            finalized = set().union(*selected_writes[:boundary])
            if marker_results <= finalized and not any(
                writes & marker_results for writes in selected_writes[boundary:]
            ):
                continue
        raise exc.BackendUnsupported(
            "cute", "lane reduction cannot prove a once-per-tile carried update"
        )


def _validate_renamed_lane_carries(
    body: list[ast.AST],
    lane_var: str,
    marker_indices: set[int],
    rename_groups: dict[str, str],
) -> None:
    """Check every independent carry before any stash or split can discard it.

    Always normalize production names, even when a raw-name carry already
    exists. That carry neither protects a second renamed update from the
    earlier stash path nor proves a complete per-lane reduction. An owned
    marker needs a full reduction over its lane; no subpath below proves that
    reduction together with an independent lane-varying carry. Decline the
    composition rather than losing either observable update or the reduction.

    Unowned standalone AST markers retain their legacy raw-carry behavior;
    all production emitters attach an owner.
    """
    from ...ast_read_writes import ast_rename

    owned = any(
        marker.owner_lane is not None
        for index in marker_indices
        if (marker := _is_lane_reduce_marker_assign(body[index])) is not None
    )
    if not owned and (
        not rename_groups or _has_extra_cross_lane_carry(body, lane_var, marker_indices)
    ):
        return
    normalized = [deep_clone(statement) for statement in body]
    for statement in normalized:
        ast_rename(statement, rename_groups)
    if _has_extra_cross_lane_carry(
        normalized, lane_var, marker_indices, finalized_markers=owned
    ):
        raise exc.BackendUnsupported(
            "cute", "lane reduction cannot preserve an independent loop-carried value"
        )


# The members of a tensor handle that are values of the handle itself, not
# its elements: its pointer, layout and element type, which no write through
# the handle changes.  The shape and stride are tuples, read by index.
_HANDLE_VALUES = frozenset({"element_type", "iterator", "layout", "shape", "stride"})
_HANDLE_TUPLES = frozenset({"shape", "stride"})
# The names generated code reaches modules and builtins by (``ir`` is the
# MLIR module of a packet's vector type); their members are constants.
_MODULE_NAMES = frozenset({*_CUTE_UNIFORM_GLOBAL_NAMES, "ir"})
# The iterators of generated loops: a loop is no write.
_LOOP_ITERATORS = frozenset({"range", "cutlass.range", "cutlass.range_constexpr"})


def _is_module_member(expr: ast.AST) -> bool:
    path = call_path(expr)
    return path is not None and len(path) > 1 and path[0] in _MODULE_NAMES


def _is_handle_value(expr: ast.AST) -> bool:
    """``x.iterator``, ``x.layout``, ``x.layout.stride``: a value of the
    handle ``x`` (``_HANDLE_VALUES``)."""
    if not isinstance(expr, ast.Attribute):
        return False
    while isinstance(expr, ast.Attribute):
        if expr.attr not in _HANDLE_VALUES:
            return False
        expr = expr.value
    return isinstance(expr, ast.Name)


def _is_handle_tuple(expr: ast.AST) -> bool:
    """``x.shape``, ``x.layout.stride``, ``x.layout.shape[0]``: a tuple of
    the handle ``x``, or an element of one; not ``x.iterator``, whose
    elements are the tensor's."""
    while isinstance(expr, ast.Subscript):
        expr = expr.value
    return (
        isinstance(expr, ast.Attribute)
        and expr.attr in _HANDLE_TUPLES
        and _is_handle_value(expr)
    )


def _address_roots(address: ast.AST) -> frozenset[str] | None:
    """The names whose storage the address of a generated access reaches
    (the roots of ``tensor_roots_may_alias``): its base, the ``x`` of an
    ``x.iterator`` or a name, through the offsets that pointer arithmetic
    adds (``+``, ``-``, ``operator.add``, ``operator.sub``, a conditional).
    Where one operand of an addition holds an ``x.iterator``, that is the
    base and the other operand is an offset, an integer that adds no name:
    a constant, a name (generated code binds offsets to names, never
    pointers), integer arithmetic, a cast or a loaded value.  Where neither
    operand holds one, a name in either may be the base (``ptr +
    offset``).  None when a place that may hold the base holds anything
    else (another call, the ``iterator`` of an expression), when a pointer
    sits in an offset (a sum or a difference of two pointers, which may
    carry the address to either one, a pointer in integer arithmetic or in
    a cast), when one value of a conditional that may hold the base names
    a base and the other none (in an offset, a conditional is an integer
    like the rest), or when the address reaches no name."""

    def arithmetic(node: ast.AST) -> tuple[bool, ast.AST, ast.AST] | None:
        """``(subtracts, left, right)`` of an addition or a subtraction.
        Generated operators are ``ExtendedAST`` subclasses of ``ast.Add``
        and ``ast.Sub``, so the test is ``isinstance``."""
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            return isinstance(node.op, ast.Sub), node.left, node.right
        if (
            isinstance(node, ast.Call)
            and call_path_str(node.func) in ("operator.add", "operator.sub")
            and len(node.args) == 2
            and not node.keywords
        ):
            subtracts = call_path_str(node.func) == "operator.sub"
            return subtracts, node.args[0], node.args[1]
        return None

    def is_offset(node: ast.AST) -> bool:
        """Whether ``node`` is an integer offset in which no pointer sits:
        constants, names, values (a subscript, a loaded value), module
        constants, and arithmetic, comparisons, conditionals and pure casts
        over them."""
        if isinstance(node, (ast.Name, ast.Constant, ast.Subscript)):
            return True
        if isinstance(node, ast.Attribute):
            return _is_module_member(node)
        if (parts := arithmetic(node)) is not None:
            return is_offset(parts[1]) and is_offset(parts[2])
        if isinstance(node, ast.BinOp):
            return is_offset(node.left) and is_offset(node.right)
        if isinstance(node, ast.UnaryOp):
            return is_offset(node.operand)
        if isinstance(node, ast.Compare):
            return all(map(is_offset, [node.left, *node.comparators]))
        if isinstance(node, ast.BoolOp):
            return all(map(is_offset, node.values))
        if isinstance(node, ast.IfExp):
            return is_offset(node.body) and is_offset(node.orelse)
        if isinstance(node, ast.Call):
            access = match_packet_access(node)
            if access is not None and access.is_load:
                return True
            return (
                _is_proven_relocatable_call(node, allow_load=False)
                and (isinstance(node.func, ast.Name) or _is_module_member(node.func))
                and all(
                    map(is_offset, [*node.args, *(kw.value for kw in node.keywords)])
                )
            )
        return False

    def base(node: ast.AST) -> tuple[frozenset[str], bool] | None:
        """The names that may be the base of ``node``, and whether one is
        definite (an ``x.iterator``); empty for an offset."""
        if (parts := arithmetic(node)) is not None:
            subtracts, left, right = parts
            left_base, right_base = base(left), base(right)
            if left_base is not None and left_base[1]:
                # The base and an offset, added or subtracted.
                return left_base if is_offset(right) else None
            if right_base is not None and right_base[1]:
                # An offset minus a pointer is no address.
                return None if subtracts or not is_offset(left) else right_base
            if left_base is None or right_base is None:
                return None
            if subtracts:
                return left_base if is_offset(right) else None
            return left_base[0] | right_base[0], False
        if isinstance(node, ast.Name):
            return frozenset({node.id}), False
        if isinstance(node, ast.Attribute):
            if node.attr != "iterator":
                return (frozenset(), False) if _is_module_member(node) else None
            if not isinstance(node.value, ast.Name):
                return None
            return frozenset({node.value.id}), True
        if isinstance(node, ast.IfExp):
            body, orelse = base(node.body), base(node.orelse)
            if body is None or orelse is None or bool(body[0]) != bool(orelse[0]):
                # Where it may hold the base, a value that names a base
                # beside one that names none (a subscript, a call) may hide
                # the other's pointer.
                return None
            return body[0] | orelse[0], body[1] and orelse[1]
        return (frozenset(), False) if is_offset(node) else None

    found = base(address)
    if found is None:
        return None
    return found[0] or None


def _is_index_value(call: ast.AST) -> bool:
    """A call whose value is indexed as a tuple or a vector, not a pointer:
    a generated load (a loaded vector) or a coordinate of ``cute.arch``
    (``cute.arch.block_idx()``)."""
    if not isinstance(call, ast.Call):
        return False
    access = match_packet_access(call)
    if access is not None:
        return access.is_load
    path = call_path(call.func)
    return (
        path is not None
        and path[:2] == ("cute", "arch")
        and _is_proven_relocatable_call(call, allow_load=False)
    )


def _guard_read_roots(
    statements: Sequence[ast.AST], test: ast.expr
) -> frozenset[str] | None:
    """The storage that a guard's slice ``statements`` and its ``test``
    read, as the names their addresses reach (``_address_roots``); None when
    one of them does more than the lift sees through.

    The lift sees through an assignment to one name, and through values and
    tests built of constants, names, operators (arithmetic, comparisons,
    boolean and conditional expressions), tuples, calls of the functions the
    relocation proofs hold pure (``_is_proven_relocatable_call`` without
    loads), an element of a tuple, of a loaded vector or of a coordinate of
    ``cute.arch`` (``cute.arch.block_idx()[0]``, ``_is_index_value``), a
    module's member (``cutlass.Float32``), a value of a handle
    (``_is_handle_value``) and an element of a handle's shape or stride.
    Storage is read through a generated load (``match_packet_access``) and
    through a subscript, ``operator.getitem`` included: of a name
    (``frag[0]``, a tensor's element through its handle), and of anything
    else as a pointer (``x.iterator[i]``, ``(x.iterator + k)[i]``,
    ``operator.add(x.iterator, k)[i]``: a load at the address).  Any other
    call (an atomic, an allocation, ``elect_one``, an unknown helper) or
    attribute is more than the lift sees through.
    """
    roots: set[str] = set()

    def element(base: ast.AST, index: ast.AST) -> bool:
        if not visit(index):
            return False
        if isinstance(base, ast.Name):
            roots.add(base.id)
            return True
        if (
            isinstance(base, ast.Tuple)
            or _is_handle_tuple(base)
            or _is_index_value(base)
        ):
            # An element of a value: a tuple, a handle's shape or stride, a
            # loaded vector, a block index.
            return visit(base)
        address = _address_roots(base)
        if address is None:
            return False
        roots.update(address)
        return visit(base)

    def visit(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Constant):
            return True
        if isinstance(expr, ast.Name):
            return isinstance(expr.ctx, ast.Load)
        if isinstance(
            expr,
            (
                ast.BinOp,
                ast.UnaryOp,
                ast.BoolOp,
                ast.Compare,
                ast.IfExp,
                ast.Tuple,
                ast.List,
            ),
        ):
            return all(
                visit(child)
                for child in ast.iter_child_nodes(expr)
                if isinstance(child, ast.expr)
            )
        if isinstance(expr, ast.Attribute):
            return _is_module_member(expr) or _is_handle_value(expr)
        if isinstance(expr, ast.Subscript):
            return element(expr.value, expr.slice)
        if not isinstance(expr, ast.Call) or any(
            keyword.arg is None for keyword in expr.keywords
        ):
            return False
        if (
            call_path_str(expr.func) == "operator.getitem"
            and len(expr.args) == 2
            and not expr.keywords
        ):
            return element(*expr.args)
        operands: list[ast.AST] = [
            *expr.args,
            *(keyword.value for keyword in expr.keywords),
        ]
        if isinstance(expr.func, ast.Attribute) and not _is_module_member(expr.func):
            # A method of a value reads its receiver (``v.bitcast(T)``, the
            # address of ``ptr.load()``).
            operands.append(expr.func.value)
        access = match_packet_access(expr)
        if access is not None and access.is_load:
            address = _address_roots(access.pointer)
            if address is None:
                return False
            roots.update(address)
        elif not _is_proven_relocatable_call(expr, allow_load=False):
            return False
        return all(visit(operand) for operand in operands)

    if not all(
        is_name_assign(stmt) and visit(stmt.value) for stmt in statements
    ) or not visit(test):
        return None
    return frozenset(roots)


def _lane_write_roots(
    statements: Iterable[ast.AST], *, in_branch: bool
) -> frozenset[str] | None:
    """The storage that ``statements``, left in the lane loop, may write, as
    the names their addresses reach (``_address_roots``); None when one of
    them may write storage it does not name, or order before a later read
    what another thread writes.

    Named writes are generated stores (``is_store_call``) and stores into a
    subscript (of a name, or of a pointer, ``x.iterator[i] = v``), whose
    address reaches names.  Every other call must be one the relocation
    proofs hold pure (loads included), the persistent branch vectorizer's
    load marker, ``_helion_persistent_branch_vec_load(block, width, dtype,
    eviction, PTR, scalar_load)``, a load at ``PTR`` that writes nothing
    (the vectorizer lowers it into its branch's packet load at ``PTR`` or
    back into ``scalar_load``), or the iterator of a loop
    (``_LOOP_ITERATORS``).  An atomic, a barrier, ``fill``, ``cute.copy`` or
    an unknown helper is none of them.  In a branch of the guard
    (``in_branch``), a reduction (a marker, a CTA reduce) is accepted too:
    its combine exchanges values through storage of its own, and its
    barrier, which follows the guard's read in each lane, orders before a
    later lane's read only a write that a statement left in the lane loop
    makes, whose storage it names, or one that would race with the first
    lane's read.

    A barrier that only the last round of the barrier pass asks for
    (``is_outer_barrier``) is accepted anywhere.  Without that round the
    guard is lifted to the same place, so the lift gives the code that it
    gives without the barrier, and the barrier.
    """
    roots: set[str] = set()
    iterators: set[int] = set()
    barriers: set[int] = set()
    for node in (node for statement in statements for node in ast.walk(statement)):
        if (
            isinstance(node, ast.For)
            and isinstance(node.iter, ast.Call)
            and call_path_str(node.iter.func) in _LOOP_ITERATORS
        ):
            iterators.add(id(node.iter))
        if is_outer_barrier(node):
            barriers.add(id(cast("ast.Expr", node).value))
        if isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(
            node.ctx, (ast.Store, ast.Del)
        ):
            target = (
                _address_roots(node.value) if isinstance(node, ast.Subscript) else None
            )
            if target is None:
                return None
            roots.update(target)
        if not isinstance(node, ast.Call) or id(node) in iterators | barriers:
            continue
        if in_branch and (
            call_path_str(node.func) == _HELION_LANE_REDUCE_MARKER
            or _is_proven_relocatable_call(node, allow_load=True, allow_reduction=True)
        ):
            continue
        if (
            _is_proven_relocatable_call(node, allow_load=True)
            or call_path_str(node.func) == PERSISTENT_BRANCH_VEC_LOAD
        ):
            continue
        if (
            not is_store_call(node)
            or _is_atomic_call(node)
            or (call_path_str(node.func) or "").startswith(("_cute_atom", "_cute_red_"))
        ):
            return None
        address = store_pointer(node)
        address_roots = None if address is None else _address_roots(address)
        if address_roots is None:
            return None
        roots.update(address_roots)
    return frozenset(roots)


def _contains_split_marker(stmt: ast.AST, *, sweep: bool) -> bool:
    if not sweep:
        return _find_lane_reduce_call(stmt) is not None
    return any(
        getattr(child, ATOMIC_SWEEP_LANES, None) and is_barrier(child)
        for child in ast.walk(stmt)
    )


def _branch_lane_loop(loop: ast.For, body: list[ast.AST]) -> ast.For:
    # A nested guard or a following statement can still need the vector
    # loop's owner after the outer guard has been lifted.
    clone = _clone_lane_loop_with_body(loop, body)
    if (owner := getattr(loop, HELION_VEC_LANE_OF_ATTR, None)) is not None:
        setattr(clone, HELION_VEC_LANE_OF_ATTR, owner)
    return clone


def _lift_lane_invariant_if(
    loop: ast.For,
    lane_var: str,
    uniform_names: set[str],
    rename_groups: Mapping[str, str] | None = None,
    *,
    sweep: bool = False,
    unlooped: Collection[str] = (),
    lane_setup: Collection[int] = (),
    proven_disjoint_tensor_pairs: Collection[frozenset[str]] = (),
) -> list[ast.AST] | None:
    """Lift one lane-invariant guard that hides a lane split.

    Synthetic reduction lanes wrap the complete grid body.  Consequently a
    uniform runtime guard such as ``if state_index < 0`` can sit between the
    lane loop and its reduction markers, while :func:`_split_one_lane_loop`
    intentionally only rewrites direct marker assignments.  Lift the guard
    when its complete condition slice is independent of both the sequential
    lane and CUDA thread coordinates.  Each branch then owns a lane loop and
    can be processed by the normal reduction splitter.

    This is deliberately narrow: exactly one top-level guarded tail, no
    statements after it, and a condition slice the lift sees through.  The
    slice is read through ``rename_groups``, so a loop updating a value of
    the condition under its loop-output name is in it; as a statement other
    than an assignment it declines the lift, and the caller then rejects the
    markers under the guard ("lane reduction under a guard whose thread
    uniformity cannot be proven") or re-raises the register-tile failure,
    rather than restoring them.

    What the lifted slice and test read is closed: names proven uniform
    ahead of the lane loop that the loop does not bind, the names the slice
    binds, which nothing left in the loop binds again or reads before the
    slice, and storage read through a load or a subscript
    (``_guard_read_roots``).  Read storage, nothing left in the loop may
    write under a name that may alias it (``tensor_roots_may_alias`` over
    ``proven_disjoint_tensor_pairs``), write storage it does not name or
    order another thread's write before the read (``_lane_write_roots``), but
    for a barrier that only the last round of the barrier pass asks for.

    The branches named in ``unlooped`` (``"body"``, ``"orelse"``) run without
    the lane loop and without the statements of the loop body at the
    ``lane_setup`` indices (``_sink_lane_loop_into_branches``).
    """
    from ...ast_read_writes import ReadWrites

    body: list[ast.AST] = [*loop.body]
    candidates = [
        (idx, stmt)
        for idx, stmt in enumerate(body)
        if isinstance(stmt, ast.If) and _contains_split_marker(stmt, sweep=sweep)
    ]
    if len(candidates) != 1:
        return None
    if_index, branch = candidates[0]
    if if_index != len(body) - 1:
        return None

    prefix: list[ast.AST] = body[:if_index]
    condition_reads = set(ReadWrites.from_ast(branch.test).reads)
    condition_indices, _ = _backward_slice(prefix, condition_reads, rename_groups)
    condition_nodes = [prefix[idx] for idx in condition_indices]
    # The names the slice and the test read before the slice binds them, in
    # statement order: a slice statement that reads a name and then rebinds
    # it (``count = count + 1``) reads what the lane before bound.
    external_reads = exposed_reads(
        [*condition_nodes, ast.Expr(value=branch.test)], defines="writes"
    )
    # Every dependency from outside the condition slice must be a kernel
    # argument, generated constexpr, module global, the target of an
    # enclosing loop every thread steps through alike, or an enclosing
    # assignment already proven independent of CUDA thread coordinates, and
    # not one the lane loop rebinds: a lane would read what the lane before
    # it bound.
    loop_uniform = _uniform_names_within(loop, "body", uniform_names, rename_groups)
    if not all(_is_proven_uniform_name(name, loop_uniform) for name in external_reads):
        return None
    condition_source = "\n".join(
        [ast.unparse(branch.test), *(ast.unparse(stmt) for stmt in condition_nodes)]
    )
    if lane_var in condition_source:
        return None
    if any(name in condition_source for name in _CUTE_THREAD_VARYING_INTRINSICS):
        return None
    # The slice and the test only compute and read: lifted, they run once
    # instead of once per lane, so neither may have an effect or call for a
    # thread's own value (an atomic, a register tensor).
    read_roots = _guard_read_roots(condition_nodes, branch.test)
    if read_roots is None:
        return None

    condition_index_set = set(condition_indices)
    lane_prefix = [idx for idx in range(len(prefix)) if idx not in condition_index_set]
    lane_rest = [prefix[idx] for idx in lane_prefix]
    # Nothing left in the lane loop may change what the lifted slice and test
    # read: rebind a name they read or bind, read a name of the slice before
    # the slice binds it (it would find the lifted value in the first lane),
    # or write storage that they read, under any name that may alias it.
    groups = rename_groups or {}

    def canonical(names: Iterable[str]) -> set[str]:
        return {groups.get(name, name) for name in names}

    slice_names = canonical(
        name for stmt in condition_nodes for name in _bound_names(stmt)
    )
    left_bound = canonical(
        name
        for stmt in (*lane_rest, *branch.body, *branch.orelse)
        for name in _bound_names(stmt)
    )
    if left_bound & (slice_names | canonical(external_reads)):
        return None
    if slice_names & exposed_reads(body, renames=groups, defines="writes"):
        return None
    if read_roots:
        write_roots = [
            _lane_write_roots(lane_rest, in_branch=False),
            _lane_write_roots([*branch.body, *branch.orelse], in_branch=True),
        ]
        if any(
            roots is None
            or tensor_roots_may_alias(roots, read_roots, proven_disjoint_tensor_pairs)
            for roots in write_roots
        ):
            return None

    def branch_loop(field: str) -> list[ast.stmt]:
        statements = [deep_clone(stmt) for stmt in getattr(branch, field)]
        if field in unlooped:
            unlooped_body = [
                *(
                    deep_clone(prefix[idx])
                    for idx in lane_prefix
                    if idx not in lane_setup
                ),
                *statements,
            ]
            if unlooped_body:
                return cast("list[ast.stmt]", unlooped_body)
            return [ast.Pass()] if field == "body" else []
        branch_body = [
            *(deep_clone(prefix[idx]) for idx in lane_prefix),
            *statements,
        ]
        if not branch_body:
            return [ast.Pass()]
        return [_branch_lane_loop(loop, branch_body)]

    lifted_if = create(
        ast.If,
        test=deep_clone(branch.test),
        body=branch_loop("body"),
        orelse=branch_loop("orelse"),
    )
    if getattr(branch, HELION_BLOCK_UNIFORM_ATTR, False):
        setattr(lifted_if, HELION_BLOCK_UNIFORM_ATTR, True)
    if call := getattr(branch, HELION_BARRIER_CONTROL_ATTR, None):
        setattr(lifted_if, HELION_BARRIER_CONTROL_ATTR, call)
    return [*(deep_clone(stmt) for stmt in condition_nodes), lifted_if]


def sink_lane_loops_into_uniform_branches(
    body: list[ast.AST],
    *,
    uniform_names: set[str],
    rename_groups: Mapping[str, str],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]] = (),
    sweep: bool = False,
) -> list[ast.AST]:
    """Move each synthetic lane loop into the uniform branches it encloses.

    With ``sweep``, look for a wait before a gather index. Otherwise
    look for reduction markers. In either case the guarded split must
    see the loop inside the guard.

    Synthetic reduction lanes wrap the complete grid body, so a reduction
    under a thread-uniform guard (``if pid == 0:`` in an ``hl.grid``) sits
    below the guard inside its lane loop, out of reach of the serial-loop
    interchange that runs before the splitter lifts the guard
    (``_lift_lane_invariant_if``).  The reductions of mutually exclusive
    branches also each sit in the other branch's lane loop, whose lane they
    never read: the owner check rejects such a marker, and the full nest
    would repeat its branch once per foreign lane.  Lift such a guard ahead
    of both, and run a branch that reads none of the loop's coordinates
    outside the loop.  Bottom-up, so in a nest every loop ends up around only
    the branches that read it.  Inside a grid loop of a persistent pid type,
    a guard on the tile coordinates is uniform through the loop's target
    (``_uniform_names_within``), whose iterator the scalar rule proves from
    ``uniform_names``, the kernel arguments and the preamble's scalars.
    ``proven_disjoint_tensor_pairs`` are the tensor arguments the guard may
    read while a branch writes the other (``_lift_lane_invariant_if``).
    """
    if not any(_contains_split_marker(stmt, sweep=sweep) for stmt in body):
        return body

    def visit(
        statements: list[ast.AST], uniform: set[str], scalar: set[str]
    ) -> list[ast.AST]:
        result: list[ast.AST] = []
        for stmt in statements:
            for field in ("body", "orelse", "finalbody"):
                children = getattr(stmt, field, None)
                if isinstance(children, list) and all(
                    isinstance(child, ast.stmt) for child in children
                ):
                    setattr(
                        stmt,
                        field,
                        visit(
                            children,
                            _uniform_names_within(
                                stmt, field, uniform, rename_groups, scalar
                            ),
                            _uniform_names_within(stmt, field, scalar, rename_groups),
                        ),
                    )
            lane_var = getattr(stmt, HELION_LANE_LOOP_VAR_ATTR, None)
            emitted: list[ast.AST] = [stmt]
            if (
                isinstance(stmt, ast.For)
                and isinstance(stmt.target, ast.Name)
                and (
                    stmt.target.id == lane_var
                    or (
                        sweep
                        and getattr(stmt, HELION_VEC_LANE_OF_ATTR, None) is not None
                    )
                )
            ):
                sunk = _separate_sweep_tail(stmt, rename_groups) if sweep else None
                if sunk is None:
                    sunk = _sink_lane_loop_into_branches(
                        stmt,
                        stmt.target.id,
                        uniform,
                        rename_groups,
                        proven_disjoint_tensor_pairs,
                        sweep=sweep,
                    )
                if sweep and sunk is None:
                    sunk = _sweep_inside_tiles(stmt, scalar, rename_groups)
                if sunk is not None:
                    # A loop kept around a branch may end in that branch's
                    # own guard (an ``elif`` chain).
                    emitted = visit(sunk, set(uniform), set(scalar))
            for statement in emitted:
                _update_proven_uniform_names(statement, uniform, rename_groups)
                scalar = _scalar_uniform_names([statement], scalar, rename_groups)
            result.extend(emitted)
        return result

    return visit(
        body, {*_CUTE_UNIFORM_GLOBAL_NAMES, *uniform_names}, set(uniform_names)
    )


def _copied_rows(body: Sequence[ast.AST]) -> set[str]:
    return {
        name
        for stmt in iter_statements(body)
        if getattr(stmt, HELION_ROW_COPY_ATTR, False)
        for name in _tensor_accesses(stmt)[1]
    }


def _can_repeat_sweep_setup(
    loop: ast.For, setup: Sequence[ast.stmt], renames: Mapping[str, str]
) -> bool:
    """Only recompute pure setup with no inputs carried by the loop."""
    if not all(
        _is_proven_relocatable_assignment(stmt, allow_load=False)
        and not _tensor_accesses(stmt)[0]
        for stmt in setup
    ):
        return False
    inputs = exposed_reads(setup, defined=_bound_names(loop.target), renames=renames)
    return inputs.isdisjoint(_canonical_names(_bound_names(loop), renames))


def _separate_sweep_tail(
    loop: ast.For, renames: Mapping[str, str]
) -> list[ast.AST] | None:
    """Expose a guarded sweep or serial tile for the same lift as a final one.

    Run an independent tail in its own lane loop, repeating only pure
    coordinate setup. If the tail consumes a branch result, keep it with
    the producing lane in each arm instead. The ordinary lift still has
    to prove the condition uniform and stable across the whole loop.
    """
    for i, stmt in enumerate(loop.body[:-1]):
        if not (isinstance(stmt, ast.If) or _is_device_loop(stmt)):
            continue
        if not _contains_split_marker(stmt, sweep=True):
            continue
        prefix, tail = loop.body[:i], loop.body[i + 1 :]
        live = exposed_reads(tail, renames=renames)
        selected, _ = _backward_slice([*prefix], set(live), renames)
        setup = [prefix[j] for j in selected]
        # No branch output may escape to a different lane, and the tail
        # must not supply an input of the next iteration.
        inputs = exposed_reads([*prefix, stmt], renames=renames)
        if (
            live.isdisjoint(_canonical_names(_bound_names(stmt), renames))
            and inputs.isdisjoint(
                _canonical_names(ReadWrites.from_list(tail).writes, renames)
            )
            and _can_repeat_sweep_setup(loop, setup, renames)
        ):
            loop.body = [*prefix, stmt]
            return [
                loop,
                _branch_lane_loop(loop, [*(deep_clone(node) for node in setup), *tail]),
            ]
        if isinstance(stmt, ast.If):
            stmt.body.extend(tail)
            stmt.orelse.extend(deep_clone(node) for node in tail)
            loop.body = [*prefix, stmt]
            return [loop]
        return None
    return None


def _sweep_inside_tiles(
    loop: ast.For, scalar_names: set[str], renames: Mapping[str, str]
) -> list[ast.AST] | None:
    """Give each serial tile its own sweeps over the enclosing row lanes.

    A lane loop around a device loop would otherwise sweep every column
    tile before any read. Only move the lane setup inside a common trip
    count when it is pure and no lane carries a value between tiles.
    """
    from ..interchanged_store_dce import carried_lane_updates

    if (
        not loop.body
        or not isinstance(tiles := loop.body[-1], ast.For)
        or tiles.orelse
        or not _is_device_loop(tiles)
        or not _contains_split_marker(tiles, sweep=True)
        or _uniform_loop_target(
            tiles, _uniform_names_within(loop, "body", scalar_names, renames)
        )
        is None
    ):
        return None
    setup = loop.body[:-1]
    if not _can_repeat_sweep_setup(loop, setup, renames):
        return None
    # Each marked copy fills its entire private row on every trip.
    rows = _copied_rows(tiles.body)
    carried = carried_lane_updates(loop, [*tiles.body], renames)
    if any(carried(stmt) - rows for stmt in tiles.body):
        return None
    loop.body = [*setup, *tiles.body]
    tiles.body = [loop]
    return [tiles]


def _sink_lane_loop_into_branches(
    loop: ast.For,
    lane_var: str,
    uniform_names: set[str],
    rename_groups: Mapping[str, str],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]] = (),
    *,
    sweep: bool = False,
) -> list[ast.AST] | None:
    """``loop`` moved into the branches of its final guard, or None.

    The guard must hold a split marker.  A branch runs outside the loop,
    without the lane setup the loop body computes before the guard, when
    that setup is pure and the branch and the rest of the loop body read
    none of the loop's coordinates (its lane and the names computed from it,
    across iterations too) and keep their effect run once instead of once
    per lane (``runs_once_outside_lane``).
    """
    # A conditional reduction may feed arithmetic and one final store
    # of the joined value. Put that tail at the end of each path, so
    # the same uniformity, memory and lane-dependence proofs below see
    # the entire path. Only the taken path executes the store.
    store_paths: list[str] = []
    if len(loop.body) >= 2 and _is_isolated_plain_store(loop.body[-1]):
        for i in reversed(range(len(loop.body) - 1)):
            stmt = loop.body[i]
            if isinstance(stmt, ast.If) and _find_lane_reduce_call(stmt) is not None:
                branch = deep_clone(stmt)
                for field in ("body", "orelse"):
                    arm = getattr(branch, field)
                    if not any(_find_lane_reduce_call(s) for s in arm):
                        store_paths.append(field)
                    arm.extend(deep_clone(s) for s in loop.body[i + 1 :])
                loop = _clone_lane_loop_with_body(loop, [*loop.body[:i], branch])
                break
            if (
                not isinstance(stmt, ast.Assign)
                or not all(isinstance(t, ast.Name) for t in stmt.targets)
                or any(isinstance(n, (ast.Call, ast.Subscript)) for n in ast.walk(stmt))
            ):
                break
    if not loop.body or not isinstance(guard := loop.body[-1], ast.If):
        return None
    if not _contains_split_marker(guard, sweep=sweep):
        return None
    if (
        sweep
        and isinstance(guard.test, ast.Name)
        and getattr(guard, HELION_BLOCK_UNIFORM_ATTR, False)
    ):
        # The FX proof also covers a condition computed by a helper
        # outside the lane loop (such as the modulo of a tile origin).
        # _uniform_names_within still removes names the loop rebinds.
        uniform_names = uniform_names | {guard.test.id}
    prefix = loop.body[:-1]
    # Every iteration runs the same branch. The store in a path without a
    # reduction reads the initial value, even if the other path reduces
    # into a name that will merge with it.
    paths = store_paths or ["body", "orelse"]
    coordinates = _forward_live_names(
        [*prefix, *(stmt for field in paths for stmt in getattr(guard, field))],
        {lane_var},
        rename_groups,
    )

    def reads_lane(stmt: ast.AST) -> bool:
        return any(
            rename_groups.get(name, name) in coordinates
            for name in ReadWrites.from_ast(stmt).reads
        )

    def runs_outside(statements: Iterable[ast.AST]) -> bool:
        return all(
            not reads_lane(stmt) and runs_once_outside_lane(stmt, lane_var)
            for stmt in statements
        )

    lane_setup = {idx for idx, stmt in enumerate(prefix) if reads_lane(stmt)}
    unlooped: list[str] = []
    if not any(_has_side_effect(prefix[idx]) for idx in lane_setup) and runs_outside(
        stmt for idx, stmt in enumerate(prefix) if idx not in lane_setup
    ):
        unlooped = [field for field in paths if runs_outside(getattr(guard, field))]
    if store_paths and not unlooped:
        return None
    return _lift_lane_invariant_if(
        loop,
        lane_var,
        uniform_names,
        rename_groups,
        unlooped=unlooped,
        sweep=sweep,
        lane_setup=lane_setup,
        proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
    )


def _split_staged_matmul_lane_reductions(
    loop: ast.For,
    lane_var: str,
    markers: list[tuple[int, _LaneReduceMarker]],
    *,
    thread_axis_names: dict[str, frozenset[int]],
    scalar_definitions: dict[str, ast.AST],
    rename_groups: dict[str, str],
) -> list[ast.AST] | None:
    """Stash a collective prefix, then finalize proved product reductions.

    This path accepts only owned markers and straight-line scalar assignments.
    Each FP32 collective in the prefix executes once per lane; later passes
    read its register fragment. The existing dependent-reduction scheduler
    keeps final, lane-invariant recurrence updates outside every lane sweep.
    Both carry validators still apply to the original body and final schedule.
    """
    if any(marker.owner_lane != lane_var for _, marker in markers):
        return None
    extent = _static_lane_loop_extent(loop)
    if extent is None or not 1 < extent <= 256:
        return None
    body = list(loop.body)
    marker_indices = {index for index, _ in markers}
    names = [assigned_name(statement) for statement in body]
    if None in names or len(set(names)) != len(names):
        return None
    for index, statement in enumerate(body):
        if index not in marker_indices and not _is_proven_relocatable_assignment(
            statement, allow_load=True, allow_reduction=True
        ):
            return None
    first_marker = min(marker_indices)
    collective_indices = [
        index
        for index, statement in enumerate(body)
        if _contains_unduplicatable_op(statement)
        # A matmul fold ahead of the reductions is computed once per lane
        # and read back from its stash, never re-run per pass.
        or (index < first_marker and _is_fold_dot_assignment(statement))
    ]
    if collective_indices and first_marker <= max(collective_indices):
        return None
    transformed: list[ast.AST] = [deep_clone(statement) for statement in body]
    prefix: list[ast.AST] = []
    if collective_indices:
        uid = _next_lane_stash_uid()
        compute: list[ast.AST] = [
            deep_clone(statement) for statement in body[: max(collective_indices) + 1]
        ]
        for index in collective_indices:
            statement = body[index]
            assert isinstance(statement, ast.Assign)
            if (
                _stashed_collective_dtype(statement.value, body[:index])
                != "cutlass.Float32"
            ):
                return None
            name = names[index]
            fragment = f"_lane_stash_{uid}_{name}"
            prefix.append(
                statement_from_string(
                    f"{fragment} = cute.make_rmem_tensor({extent}, cutlass.Float32)"
                )
            )
            compute.append(statement_from_string(f"{fragment}[{lane_var}] = {name}"))
            transformed[index] = statement_from_string(
                f"{name} = {fragment}[{lane_var}]"
            )
        prefix.append(_clone_lane_loop_with_body(loop, compute))
    staged_loop = _clone_lane_loop_with_body(loop, transformed)
    assert isinstance(staged_loop, ast.For)
    scheduled = _split_dependent_lane_reductions(
        staged_loop,
        lane_var,
        markers,
        thread_axis_names=thread_axis_names,
        scalar_definitions=scalar_definitions,
        rename_groups=rename_groups,
    )
    return [*prefix, *scheduled] if scheduled is not None else None


def _appends_to_own_list(stmt: ast.AST, definitions: Mapping[str, ast.AST]) -> bool:
    """Whether ``stmt`` appends to a Python list that the thread made empty
    ahead of its lanes, by the names' ``definitions`` there."""
    match stmt:
        case ast.Expr(
            value=ast.Call(func=ast.Attribute(value=ast.Name(id=name), attr="append"))
        ):
            made = definitions.get(name)
            return isinstance(made, ast.List) and not made.elts
    return False


def _has_unproven_static_index() -> bool:
    """Keep lane splitting conservative on static index dims without a mask.

    A row of a tile at an explicit range takes the mask of its reduction
    block. A load of a replicated address instead keeps the reduction's
    own mask. Neither proof applies to an entirely static shape, which may
    already have lost its logical size to power-of-two padding.
    """
    from ....language.atomic_ops import ATOMIC_OPS
    from ....language.memory_ops import load
    from ....language.memory_ops import store
    from ..aten_lowering import _cute_ranges_along
    from ..memory_ops import _cute_constant_along

    try:
        graphs = HostFunction.current().device_ir.graphs
    except NoCurrentFunction:
        return True
    env = CompileEnvironment.current()

    def proven(node: torch.fx.Node, index: torch.fx.Node, value: torch.Tensor) -> bool:
        for dim, size in enumerate(value.shape):
            if env.get_block_id(size) is not None or env.known_equal(size, 1):
                continue
            if not (
                isinstance(size, int)
                and env.resolve_block_id(size) is not None
                and any(env.get_block_id(n) is not None for n in value.shape)
            ):
                return False
            if node.target is load and _cute_constant_along(index, dim):
                continue
            if not any(
                isinstance(source.args[0], int) and source.args[0] == size
                for source in _cute_ranges_along(index, dim)
            ):
                return False
        return True

    return any(
        not proven(node, index, value)
        for info in graphs
        for node in info.graph.nodes
        if node.target in (load, store) or node.target in ATOMIC_OPS
        for index in cast("Sequence[object]", node.args[1])
        if isinstance(index, torch.fx.Node)
        and isinstance(value := index.meta["val"], torch.Tensor)
    )


def _lane_carry_slice(
    body: list[ast.AST],
    index: int,
    markers: list[tuple[int, _LaneReduceMarker]],
    rename_groups: dict[str, str],
) -> set[int] | None:
    """The statements computing a private hand-back, if safe in a lane pass."""
    indices, _written = _backward_slice(
        body[:index], set(ReadWrites.from_ast(body[index]).reads), rename_groups
    )
    single_slice = {index, *indices}
    if any(
        _contains_unduplicatable_op(body[i])
        or (i != index and _has_side_effect(body[i]))
        for i in single_slice
    ) or any(
        i > marker_index
        and rename_groups.get(marker.input_name, marker.input_name)
        in {
            rename_groups.get(name, name)
            for name in ReadWrites.from_ast(body[i]).writes
        }
        for marker_index, marker in markers
        for i in single_slice
    ):
        return None
    return single_slice


def _split_dependent_lane_reductions(
    loop: ast.For,
    lane_var: str,
    markers: list[tuple[int, _LaneReduceMarker]],
    *,
    thread_axis_names: dict[str, frozenset[int]],
    scalar_definitions: dict[str, ast.AST],
    rename_groups: dict[str, str],
) -> list[ast.AST] | None:
    """Split an ordered chain of lane reductions into multiple passes.

    Each marker is accumulated and finalized before the next marker's input is
    recomputed.  This handles normalization/update/project chains such as
    ``sum(k*k) -> normalized_k -> sum(state*k) -> ...`` while keeping the
    existing one-pass rewrite for independent reductions.
    """
    from ...ast_read_writes import ReadWrites

    body: list[ast.AST] = [*loop.body]
    marker_indices = {idx for idx, _ in markers}
    marker_results = {marker.result_var for _, marker in markers}
    finalized: set[str] = set()
    result: list[ast.AST] = []
    marker_dependencies = [
        (marker, _forward_live_names(body, {marker.result_var}))
        for _, marker in markers
    ]
    thread_axes_before, scalar_defs_before = _statement_provenance_before(
        body,
        thread_axis_names,
        scalar_definitions,
        rename_groups,
    )

    # Every stage indexes a prefix of the marker-free body below.
    accumulated: set[int] = set()
    # The statements run once between two levels (``_between_levels``), by
    # identity: no later pass runs them again.
    between: set[int] = set()
    # What runs once, and what for each lane (True), in the order of ``result``.
    sweeps: list[tuple[list[ast.AST], bool]] = []
    marker_free_varying = _lane_varying_names(
        [stmt for idx, stmt in enumerate(body) if idx not in marker_indices],
        lane_var,
        rename_groups,
        beside=True,
    )

    def is_lane_varying(stmt: ast.AST) -> bool:
        return _is_lane_varying_statement(
            stmt, lane_var, marker_free_varying, rename_groups
        )

    def may_move(stmt: ast.AST) -> bool:
        """Whether ``stmt`` only computes a value, from values that are the same for
        every lane."""
        return (
            _is_proven_relocatable_assignment(stmt, allow_load=False)
            and not any(isinstance(node, ast.Subscript) for node in ast.walk(stmt))
            and not is_lane_varying(stmt)
        )

    for marker_index, marker in markers:
        available_body: list[ast.AST] = [
            stmt
            for idx, stmt in enumerate(body[:marker_index])
            if idx not in marker_indices
        ]
        stage_indices, _ = _backward_slice(
            available_body, {marker.input_name}, rename_groups
        )
        stage_indices = [
            idx for idx in stage_indices if id(available_body[idx]) not in between
        ]
        stage = [available_body[idx] for idx in stage_indices]
        stage_reads = {
            name for stmt in stage for name in ReadWrites.from_ast(stmt).reads
        }
        if stage_reads & (marker_results - finalized):
            return None
        once = _between_levels(stage, lane_var, marker_free_varying, rename_groups)
        if once is None:
            return None
        if once:
            # The level's lane-invariant statements, a collective among them,
            # run once ahead of its accumulate pass.
            once = _with_readers_in_time(
                [stmt for stmt in available_body if id(stmt) not in between],
                once,
                may_move,
                rename_groups,
            )
            sweeps.append((once, False))
            between.update(id(stmt) for stmt in once)
            result.extend(_rerun_copy(stmt) for stmt in once)
            stage_indices = [
                idx for idx in stage_indices if id(available_body[idx]) not in between
            ]
            stage = [available_body[idx] for idx in stage_indices]
        accumulated.update(stage_indices)
        sweeps += [
            ([*stage, body[marker_index]], True),
            ([body[marker_index]], False),
        ]
        if any(_contains_unduplicatable_op(stmt) for stmt in stage):
            return None
        if any(_has_side_effect(stmt) for stmt in stage):
            return None

        acc_var = f"{marker.result_var}_lane_acc"
        result.append(statement_from_string(f"{acc_var} = {marker.identity_expr}"))
        acc_body = [_rerun_copy(stmt) for stmt in stage]
        acc_body.append(
            statement_from_string(f"{acc_var} = {marker.accumulate_expr(acc_var)}")
        )
        result.append(_clone_lane_loop_with_body(loop, acc_body))
        result.extend(_finalize_lane_reduce_marker(marker, acc_var))
        finalized.add(marker.result_var)

    # Re-run the lane-invariant tail once with every reduction finalized, and
    # only the dependency closure of observable lane-varying side effects in a
    # final lane pass.  The invariant tail must not be pruned to memory side
    # effects: generated SSA assignments can be loop-carried outputs whose
    # physical names are restored by the later rename pass (for example the
    # ``acc_cnt``/``acc_mean``/``acc_m2`` updates in Welford).
    consume_candidates: list[ast.AST] = [
        stmt for idx, stmt in enumerate(body) if idx not in marker_indices
    ]
    keep_indices = _live_phase2_indices(consume_candidates)
    # The final pass of a dependent reduction also hands back a lane's
    # values to the next trip of the enclosing loop. For example, after
    # centering each row then summing its squares, the tile may collect
    #     acc_lane_next = []
    #     for lane in ...:
    #         ...
    #         acc_lane_next.append(acc)
    # The thread has made the list, so every lane of every thread appends its
    # own value: no store with one owning thread, which is what the generic check
    # takes a call for. The value needs the same proof as for independent
    # reductions. This keeps the conservative check for a rebind even though
    # each dependent sum only sees the statements up to its own marker.
    hand_backs = {
        id(stmt)
        for index, stmt in enumerate(body)
        if _appends_to_own_list(stmt, scalar_defs_before.get(id(stmt), {}))
        and _lane_carry_slice(body, index, markers, rename_groups) is not None
    }
    if hand_backs and _has_unproven_static_index():
        # No thread owns these calls below then, and the config is refused.
        hand_backs = set()
    varying_indices = {
        idx
        for idx, stmt in enumerate(consume_candidates)
        if is_lane_varying(stmt) or id(stmt) in hand_backs
    }
    once_indices = {
        idx for idx, stmt in enumerate(consume_candidates) if id(stmt) in between
    }
    after_consume = _lane_invariant_tail_after_consume(
        consume_candidates,
        invariant=set(range(len(consume_candidates))) - varying_indices - once_indices,
        accumulated=accumulated,
        consumed=varying_indices & keep_indices,
        rename_groups=rename_groups,
    )
    invariant: list[ast.AST] = []
    invariant_after_consume: list[ast.AST] = []
    varying: list[ast.AST] = []
    last: tuple[list[ast.AST], ...] = ([], [], [])
    for idx, stmt in enumerate(consume_candidates):
        lane_varying_stmt = idx in varying_indices
        if (lane_varying_stmt and idx not in keep_indices) or idx in once_indices:
            continue
        hand_back = id(stmt) in hand_backs
        facts = (
            markers,
            marker_dependencies,
            thread_axes_before.get(id(stmt), thread_axis_names),
            scalar_defs_before.get(id(stmt), {}),
        )
        nest = _guard_loop_stores(stmt, *facts, lane_varying=lane_varying_stmt)
        cloned = (
            deep_clone(nest)
            if nest is not None
            else _guard_stmt_with_owner(
                stmt,
                []
                if hand_back
                else _lane_reduction_owner_exprs_for_statement(stmt, *facts),
            )
        )
        if lane_varying_stmt:
            varying.append(cloned)
            last[1].append(stmt)
        elif idx in after_consume:
            invariant_after_consume.append(cloned)
            last[2].append(stmt)
        else:
            invariant.append(cloned)
            last[0].append(stmt)
    sweeps += zip(last, (False, True, False), strict=True)
    if not _sweeps_keep_the_values(
        body, sweeps, marker_indices, is_lane_varying, rename_groups
    ):
        return None
    result.extend(invariant)
    if varying:
        result.append(_clone_lane_loop_with_body(loop, varying))
    result.extend(invariant_after_consume)
    return result


def _sweeps_keep_the_values(
    body: list[ast.AST],
    sweeps: list[tuple[list[ast.AST], bool]],
    reductions: Container[int],
    is_lane_varying: Callable[[ast.AST], bool],
    rename_groups: Mapping[str, str],
) -> bool:
    """Whether ``sweeps`` store, reduce and leave behind the values that ``body`` does.

    A sweep runs statements of ``body`` once, or for each lane (True).  In ``body`` every
    lane has variables of its own.  The sweeps share them: a variable may hold what a
    statement behind the reader has written, which ran once, or what the reader itself
    made of it for the lane before.  A reduction, at one of the places ``reductions``,
    reads its input in the sweep that folds it, and writes its result in the next.

    What the code behind the loop reads is not known here.  A variable that is the same
    for every lane keeps its value for it, if it is renamed, or written more than once,
    not by loops alone.  One with a single write may be dead, and is not checked.
    """
    places = {id(stmt): place for place, stmt in enumerate(body)}
    effects = [_ordered_statement_reads_writes(stmt) for stmt in body]
    writes = [_canonical_names(each.may_writes, rename_groups) for each in effects]
    # Whose value each statement reads, and what it may leave as it was (a branch not
    # taken).
    sources: list[dict[str, int]] = []
    left: list[dict[str, int]] = []
    writer: dict[str, int] = {}
    for place, each in enumerate(effects):
        reads = _canonical_names(each.reads_before_write, rename_groups)
        sources.append({name: writer.get(name, -1) for name in reads})
        skips = each.may_writes - each.definite_writes
        kept = _canonical_names(skips, rename_groups) & writer.keys()
        left.append({name: writer[name] for name in kept})
        writer |= dict.fromkeys(writes[place], place)
    # Whose value a variable holds, and of which lane if they differ; None: a wrong one.
    held: dict[str, tuple[int, int | None] | None] = {}

    def wrong(expected: dict[str, int], lane: int | None) -> set[str]:
        return {
            name
            for name, source in expected.items()
            if held.get(name, (-1, None)) not in ((source, None), (source, lane))
        }

    for stmts, over_lanes in sweeps:
        # Two lanes show what one leaves for the next.
        for lane in (0, 1) if over_lanes else (None,):
            for stmt in stmts:
                place = places[id(stmt)]
                reduces = place in reductions
                lost = wrong(left[place], lane)
                if (not reduces or over_lanes) and wrong(sources[place], lane):
                    if reduces or _has_observable_memory_write(stmt):
                        return False
                    lost = writes[place]
                if not reduces or not over_lanes:
                    of = (place, lane if is_lane_varying(stmt) else None)
                    held |= {
                        name: None if name in lost else of for name in writes[place]
                    }
    behind = _canonical_names(rename_groups, rename_groups)
    writers = collections.Counter(itertools.chain.from_iterable(writes))
    for stmt, names in zip(body, writes, strict=True):
        if isinstance(stmt, ast.Assign):
            behind |= {name for name in names if writers[name] > 1}
    return all(
        held.get(name) == (place, None)
        for name, place in writer.items()
        if name in behind and not is_lane_varying(body[place])
    )


def _with_readers_in_time(
    ahead: list[ast.AST],
    once: list[ast.AST],
    may_move: Callable[[ast.AST], bool],
    rename_groups: Mapping[str, str],
) -> list[ast.AST]:
    """``once``, which runs now, with the statements of ``ahead`` that read a value which
    one of these rewrites behind them: ``half = total * 0.5`` between two updates of
    ``total``.  A later pass would find the new value.

    Each comes with what it needs, or not at all: where one of these may not move, or
    writes a name that a statement ahead of it, which stays, reads or writes.
    """
    effects = [_ordered_statement_reads_writes(stmt) for stmt in ahead]
    reads = [
        _canonical_names(each.reads_before_write, rename_groups) for each in effects
    ]
    writes = [_canonical_names(each.may_writes, rename_groups) for each in effects]
    once_ids = {id(stmt) for stmt in once}
    chosen = {place for place, stmt in enumerate(ahead) if id(stmt) in once_ids}
    rewritten: set[str] = set()
    for place in range(len(ahead) - 1, -1, -1):
        if place not in chosen and not reads[place].isdisjoint(rewritten):
            inputs, _ = _backward_slice(
                ahead[:place], {*effects[place].reads_before_write}, rename_groups
            )
            moved = {*inputs, place} - chosen
            stay = {*range(place)} - chosen - moved
            if all(may_move(ahead[other]) for other in moved) and not any(
                before < other and writes[other] & (reads[before] | writes[before])
                for other in moved
                for before in stay
            ):
                chosen |= moved
        if place in chosen:
            rewritten |= writes[place]
    return [ahead[place] for place in sorted(chosen)]


def _between_levels(
    stage: list[ast.AST],
    lane_var: str,
    lane_varying: set[str],
    rename_groups: Mapping[str, str],
) -> list[ast.AST] | None:
    """The statements of a dependent level's slice that run once, between
    the levels, ahead of its accumulate pass; ``None`` when the level has no
    such schedule.

    A level's slice reruns in every lane of its accumulate pass, which a
    collective cannot (``_contains_unduplicatable_op``).  The combine of a
    reduction over a tile axis on threads is one: a BatchNorm over the runs
    of a tile, ``mean = sum(sum(x, -1), -1) / n`` over ``x[tile_x, tile_q,
    :]``, combines the sums over the runs' threads after the lane reduction
    over the row and before the centered sum's level reads the mean.  It
    reads no lane, so it runs once with the levels before it finalized, and
    so does every other lane-invariant statement of the slice (the lanes read
    their values): a slice whose collectives are lane-invariant and whose
    other lane-invariant statements have no side effect is scheduled so,
    with its lane-varying statements left to the pass.  A slice without a
    collective keeps its statements in the pass (empty list), as before.
    """
    if not any(_contains_unduplicatable_op(stmt) for stmt in stage):
        return []
    once: list[ast.AST] = []
    for stmt in stage:
        if _is_lane_varying_statement(stmt, lane_var, lane_varying, rename_groups):
            # ``m = cute.arch.warp_reduction_sum(v)`` over the lane's own
            # values: a collective per lane, which no schedule runs once.
            if _contains_unduplicatable_op(stmt):
                return None
            continue
        # ``(out0.iterator + 0).store(m)`` beside the combine would run once
        # where the pass ran it per lane.
        if not _contains_unduplicatable_op(stmt) and _has_side_effect(stmt):
            return None
        once.append(stmt)
    return once


_LANE_STASH_COUNTER = itertools.count()
_LANE_STASH_COUNTERS: weakref.WeakKeyDictionary[DeviceFunction, Iterator[int]] = (
    weakref.WeakKeyDictionary()
)


def _next_lane_stash_uid() -> int:
    """Allocate the id that names one lane loop's stash fragments.

    Ids count per kernel: the rendered text must not depend on how many
    kernels this process compiled before it (the autotune cache and the render
    dumps key on that text).  The unit tests run the lane passes on bare
    bodies outside any ``DeviceFunction``; those draw from a process counter.
    """
    try:
        function = DeviceFunction.current()
    except NoCurrentFunction:
        return next(_LANE_STASH_COUNTER)
    counter = _LANE_STASH_COUNTERS.get(function)
    if counter is None:
        counter = _LANE_STASH_COUNTERS[function] = itertools.count()
    return next(counter)


def _stashed_collective_dtype(value: ast.AST, before: Sequence[ast.AST]) -> str | None:
    """The dtype constructor of a collective reduction a lane stash may hold.

    A grouped helper names its accumulator dtype in its identity argument; a
    ``cute.arch.warp_reduction_*`` returns its input's type, proven when the
    input is a dtype constructor call or a name ``before`` last binds to one.
    Anything else (a matmul, an unrecognized collective) is ``None``.
    """
    if not isinstance(value, ast.Call):
        return None
    name = call_path_str(value.func)
    if name in _CHUNK_REDUCTION_HELPERS and len(value.args) >= 3:
        return _dtype_ctor_from_identity(ast.unparse(value.args[2]))
    if name == _FOLD_DOT_HELPER and len(value.args) >= 6:
        # ``fold_dot(lhs, step, rhs, step, valid, identity, ...)`` sums in
        # its identity's dtype.
        return _dtype_ctor_from_identity(ast.unparse(value.args[5]))
    if name is None or not name.startswith("cute.arch.warp_reduction_"):
        return None
    if not value.args:
        return None
    reduced = value.args[0]
    if isinstance(reduced, ast.Name):
        definitions = [
            statement.value
            for statement in before
            if isinstance(statement, ast.Assign)
            and assigned_name(statement) == reduced.id
        ]
        if not definitions:
            return None
        reduced = definitions[-1]
    if (
        isinstance(reduced, ast.Call)
        and (ctor := call_path_str(reduced.func)) is not None
        and ctor.startswith("cutlass.")
        and len(reduced.args) == 1
    ):
        return ctor
    return None


def _expression_type(value: ast.AST, known: Mapping[str, str]) -> str | None:
    """The DSL type (``cutlass.Float32``) of a scalar expression of a lane body, or
    ``None`` where the code does not tell.

    ``known`` holds the types of the names ahead of the expression, by spelling.  A
    storage counts as its elements do: ``tensor[lane]`` has the type of the buffer
    that ``tensor`` views, or of the kernel's argument.
    """

    def common(operands: Iterable[ast.AST]) -> str | None:
        """The type of the operands that tell theirs, when they agree."""
        types = {_expression_type(operand, known) for operand in operands} - {None}
        return types.pop() if len(types) == 1 else None

    if isinstance(value, ast.Name):
        return known.get(value.id)
    if isinstance(value, ast.Compare):
        return "cutlass.Boolean"
    if isinstance(value, ast.BinOp):
        return common((value.left, value.right))
    if isinstance(value, ast.BoolOp):
        return common(value.values)
    if isinstance(value, ast.IfExp):
        return common((value.body, value.orelse))
    if isinstance(value, ast.UnaryOp):
        if isinstance(value.op, ast.Not):
            return "cutlass.Boolean"
        return common((value.operand,))
    if isinstance(value, ast.Subscript):
        return common((value.value,))
    if not isinstance(value, ast.Call):
        return None
    # ``cutlass.Float32(x)``, or a call that takes the type: ``x.to(T)``,
    # ``cute.make_rmem_tensor(n, T)``, ``cute.arch.alloc_smem(T, n)``.
    for node in (value.func, *value.args):
        member = cutlass_scalar_type(node)
        if member is not None and member[:1].isupper():
            return f"cutlass.{member}"
    path = call_path_str(value.func) or ""
    method = ""
    pointer = value.args[0] if path == "_cute_element_policy_load" else None
    if isinstance(value.func, ast.Attribute):
        method = value.func.attr
        if method == "load":
            pointer = value.func.value
    if pointer is not None:
        return known.get(_pointer_root_name(pointer) or "")
    if path == "_cute_join_cast":
        return common(value.args[1:2])
    if path == PERSISTENT_BRANCH_VEC_LOAD:
        # The last argument is the scalar load that the packet's lane stands for.
        return common(value.args[-1:])
    if path == "cute.arch.atomic_cas":
        # CAS returns the old element. It has two operands so is deliberately
        # not a plain update for _atomic_pointer_and_value.
        pointer = value.args[0]
        if isinstance(pointer, ast.Attribute) and pointer.attr == "llvm_ptr":
            pointer = pointer.value
        return known.get(_pointer_root_name(pointer) or "") or common(
            kw.value for kw in value.keywords if kw.arg in ("cmp", "val")
        )
    if (atomic := _atomic_pointer_and_value(value)) is not None:
        # The value that the atomic found has the type of the one it brings.
        return common(atomic[1:])
    if (collective := _stashed_collective_dtype(value, ())) is not None:
        return collective
    if path.startswith("cute.math.is"):
        # ``isnan``, ``isinf``, ``isfinite`` and ``isnormal``.
        return "cutlass.Boolean"
    if (
        path.startswith(("cute.arch.warp_reduction_", "cute.math."))
        or path == "cute.make_tensor"
        or method.startswith(_TENSOR_METHOD_PREFIXES)
    ):
        return common(value.args)
    return None


def _argument_types() -> dict[str, str]:
    """The DSL type of the elements of each tensor that the kernel takes."""
    try:
        arguments = DeviceFunction.current().arguments
    except NoCurrentFunction:
        return {}
    backend = CompileEnvironment.current().backend
    return {
        argument.name: backend.dtype_str(argument.fake_value.dtype)
        for argument in arguments
        if isinstance(argument, TensorArg)
    }


def _tensors_by_name(
    statements: Sequence[ast.AST], rename_groups: Mapping[str, str]
) -> dict[str, frozenset[str] | None]:
    """The kernel's tensors that the names of ``statements`` may stand for.

    An argument stands for itself, and so does what has an ``iterator``.  A name that is
    assigned one of these, its ``iterator`` or an expression that may give one on
    (``alias = counts``, ``pointer = counts.iterator + lane``) may stand for any: None.
    """
    from ..interchanged_store_dce import _iterator_tensor_names

    def variable(name: str) -> str:
        return rename_groups.get(name, name)

    nodes = [node for statement in statements for node in ast.walk(statement)]
    tensors: dict[str, frozenset[str] | None] = {
        name: frozenset((name,))
        for name in (*_argument_types(), *_iterator_tensor_names(statements))
    }
    given: list[tuple[str, set[str]]] = []
    for node in nodes:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node.value:
            names = _given_on(node.value)
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            given += [
                (variable(target.id), names)
                for target in (part for t in targets for part in ast.walk(t))
                if isinstance(target, ast.Name) and isinstance(target.ctx, ast.Store)
            ]
    second: set[str] = set()
    while (
        more := {
            target
            for target, names in given
            if any(name in tensors or variable(name) in second for name in names)
        }
        - second
    ):
        second |= more
    names = {node.id for node in nodes if isinstance(node, ast.Name)}
    tensors |= dict.fromkeys(name for name in names if variable(name) in second)
    return tensors


def _given_on(value: ast.AST) -> set[str]:
    """The names whose value, or its ``iterator``, ``value`` may give on: all but those
    that it loads from or asks for another attribute."""
    from ..persistent_branch_vec import _memory_load_calls

    if isinstance(value, ast.Name):
        return {value.id}
    if isinstance(value, ast.Attribute):
        return _given_on(value.value) if value.attr == "iterator" else set()
    if isinstance(value, ast.Subscript):
        # An element, or a view: ``counts[lane, None]``.
        return _given_on(value.value)
    if value in _memory_load_calls(value):
        return set()
    parts = [*ast.iter_child_nodes(value)]
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute):
        parts.append(value.func.value)
    return {name for part in parts for name in _given_on(part)}


def _stand_for(
    names: Iterable[str] | None, tensors: Mapping[str, frozenset[str] | None]
) -> frozenset[str] | None:
    """The tensors that ``names`` may stand for; None, for any, stays so."""
    found: set[str] = set()
    for of in [None] if names is None else [tensors[name] for name in names]:
        if of is None:
            return None
        found |= of
    return frozenset(found)


def _written_tensors(
    statement: ast.AST, tensors: Mapping[str, frozenset[str] | None]
) -> list[frozenset[str] | None]:
    """The tensors that each write of ``statement`` may go to."""
    from ..fuse_two_pass_loads import _store_tensor_roots

    return [
        _stand_for(_store_tensor_roots(call, set(tensors)), tensors)
        for call in _memory_write_calls(statement)
    ]


def _subscripted_tensors(
    statement: ast.AST, tensors: Mapping[str, frozenset[str] | None]
) -> list[frozenset[str] | None]:
    """The tensors that each subscript of ``statement`` may read, as a gather does."""
    read = [
        _given_on(node.value) & tensors.keys()
        for node in ast.walk(statement)
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load)
    ]
    return [_stand_for(names, tensors) for names in read if names]


def _kept_value_types(
    kept: Sequence[_KeptValue],
    region: Sequence[ast.AST],
    markers: Sequence[tuple[int, _LaneReduceMarker]],
    body: list[ast.AST],
    rename_groups: Mapping[str, str],
) -> dict[_KeptValue, str]:
    """The DSL type of each value that ``region`` computes and a register slot holds.

    A slot holds the value itself, before anything converts it: a row of fp32
    products can be converted to int32 and summed in int64.  It is the value as
    ``region[value.index]`` left it: a universal MMA reads an fp32 product back
    under the name of an accumulator that a bf16 zero seeded.  Where the code does
    not tell (``acc = 0.0``), it is the type of a reduction that reads the value,
    then ``cutlass.Float32``.
    """
    spellings: dict[str, set[str]] = {}
    for name, group in rename_groups.items():
        spellings.setdefault(group, {group}).add(name)
    known = _argument_types()
    types: dict[_KeptValue, str] = {}
    for index, behind in enumerate(region):
        for statement in iter_statements([behind]):
            name = assigned_name(statement)
            if name is None:
                continue
            # A definition that does not tell (``acc_1 = helper(...)``) leaves the
            # type of the one ahead: a loop carries its values in one type.
            value = cast("ast.Assign", statement).value
            kind = _expression_type(value, known)
            if kind is not None:
                group = spellings.get(rename_groups.get(name, name), {name})
                known.update(dict.fromkeys(group, kind))
        for value in kept:
            if value.index == index and value.name in known:
                types[value] = known[value.name]
    for value in kept:
        for _index, marker in markers:
            if value in types:
                break
            slice_indices, _ = _backward_slice(body, {marker.input_name})
            reads = (ReadWrites.from_ast(body[i]).reads for i in slice_indices)
            if any(value.name in names for names in reads):
                ctor = _dtype_ctor_from_identity(marker.identity_expr)
                if ctor is not None:
                    types[value] = ctor
        types.setdefault(value, "cutlass.Float32")
    return types


# Calls whose result is a register fragment, a tensor or a buffer of the DSL.
_TENSOR_CONSTRUCTORS = frozenset(
    {
        "cute.make_rmem_tensor",
        "cute.make_fragment",
        "cute.make_fragment_like",
        "cute.make_tensor",
        "cute.arch.alloc_smem",
    }
)
# Methods whose result is one: ``tiled_mma.make_fragment_C(...)``,
# ``thr_mma.partition_A(...)``.
_TENSOR_METHOD_PREFIXES = ("make_fragment", "partition_")
# What a scalar of the DSL has itself (``value.to(cutlass.Float64)``).
_SCALAR_ATTRIBUTES = frozenset({"bitcast", "dtype", "ir_value", "to", "value"})
_SEQUENCE_DISPLAYS = (
    ast.Tuple,
    ast.List,
    ast.Set,
    ast.Dict,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


_TENSOR_OR_FRAGMENT = "a tensor or a register fragment"


def _makes_storage(value: ast.AST) -> bool:
    """Whether ``value`` is a call that returns a register fragment, a tensor, a
    buffer or a view of one."""
    if not isinstance(value, ast.Call):
        return False
    method = value.func.attr if isinstance(value.func, ast.Attribute) else ""
    return call_path_str(value.func) in _TENSOR_CONSTRUCTORS or method.startswith(
        _TENSOR_METHOD_PREFIXES
    )


def _non_scalar_lane_value(name: str, body: Sequence[ast.AST]) -> str | None:
    """What the lane body shows ``name`` to be when it is not one scalar.

    A lane stash is one register slot per lane (``stash[lane] = name``): it
    holds a scalar of the DSL and nothing else.  A fragment, a tensor, an
    object or a Python sequence written to the slot is the DSL's ``ValueError:
    unsupported data type`` once the kernel is compiled for a device.  The
    body gives such a value away where it binds the name (a tensor
    constructor, a display), where it uses the name as a container (a
    subscript, an iteration, an unpacking, an attribute other than a
    scalar's own conversions) and where it hands the name to a call that
    takes tensors (``cute.gemm``, ``cute.size``).  Returns ``None`` for a
    name without any of these signs: a value of another kind that the body
    only passes on whole is not seen.
    """

    def is_name(node: ast.AST) -> bool:
        return isinstance(node, ast.Name) and node.id == name

    accumulator = tensor = sequence = indexed = attribute = False
    for node in itertools.chain.from_iterable(ast.walk(stmt) for stmt in body):
        if isinstance(node, ast.Call):
            callee = call_path_str(node.func)
            if callee == "cute.gemm" and len(node.args) >= 2:
                # ``cute.gemm(mma, accumulator, a, b, accumulator)``
                accumulator |= is_name(node.args[1]) or is_name(node.args[-1])
                tensor |= any(is_name(arg) for arg in node.args[1:])
            elif callee == "cute.size":
                tensor |= any(is_name(arg) for arg in node.args)
        elif isinstance(node, ast.Assign):
            value = node.value
            if any(is_name(target) for target in node.targets):
                if isinstance(value, _SEQUENCE_DISPLAYS):
                    sequence = True
                else:
                    tensor |= _makes_storage(value)
            elif is_name(value) and any(
                isinstance(target, (ast.Tuple, ast.List)) for target in node.targets
            ):
                sequence = True
        elif isinstance(node, ast.Subscript):
            indexed |= is_name(node.value)
        elif isinstance(node, ast.Attribute):
            attribute |= is_name(node.value) and node.attr not in _SCALAR_ATTRIBUTES
        elif isinstance(node, (ast.For, ast.comprehension)):
            sequence |= is_name(node.iter)
    if accumulator:
        return "the accumulator fragment of a matrix product"
    if tensor:
        return _TENSOR_OR_FRAGMENT
    if sequence:
        return "a Python sequence"
    if indexed:
        return "a container (the loop indexes it)"
    if attribute:
        return "an object (the loop reads its attributes)"
    return None


def _strip_ssa_suffix(name: str) -> str:
    """Strip Helion's SSA / loop-carry suffixes from a variable name.

    ``acc_1`` / ``acc_copy`` / ``acc_copy_0`` all collapse to ``acc`` so a
    loop-carried accumulator can be matched to its per-iteration rewrites.
    """
    base = re.sub(r"(_copy)(_\d+)*$", "", name)
    return re.sub(r"(_\d+)+$", "", base)


def _carries_a_name(loop: ast.AST, names: set[str]) -> bool:
    """Whether ``loop`` snapshots one of ``names`` in a phi copy (``X_copy = X``).

    Helion carries a value through a device loop with such a copy at the top
    of the loop's body and rewrites the value under the loop-output name,
    which only the final rename pass folds back into ``X``: a copy of a name
    inside the loop is the loop accumulating that name.

    A loop over the chunks of a reduction (``roffset_2``) carries its
    accumulators under their own names.  There the copy is of a value that the
    loop only reads, as ``t`` in ``t[:, None].expand(-1, 12).argmax(-1)``.
    """
    if is_reduction_chunk_loop(loop):
        return False
    return any(
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Name)
        and node.value.id in names
        and node.targets[0].id != node.value.id
        and _strip_ssa_suffix(node.targets[0].id) == _strip_ssa_suffix(node.value.id)
        for node in ast.walk(loop)
    )


def _assigns_simple_name(stmt: ast.AST, names: set[str]) -> bool:
    """Return True when ``stmt`` is ``X = ...`` for some ``X`` in ``names``."""
    return (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id in names
    )


def _undup_stmt_rederives(stmt: ast.AST, name: str) -> bool:
    """Return True when ``stmt`` (an unduplicatable statement, typically the
    matmul K ``for`` loop) re-derives the loop-carried accumulator ``name``.

    The statement re-derives ``name`` when it both reads ``name`` (the live-in
    accumulator) and writes a value transitively dependent on ``name`` whose
    SSA-stripped name equals ``name`` (e.g. ``acc_1 = acc_copy_0 + ...``).  A
    plain input the matmul only reads (``indices_2``) is not re-derived.
    """
    from ...ast_read_writes import ReadWrites

    if not isinstance(stmt, ast.For):
        rw = ReadWrites.from_ast(stmt)
        return name in rw.reads and any(_strip_ssa_suffix(w) == name for w in rw.writes)
    if name not in ReadWrites.from_ast(stmt).reads:
        return False
    # Forward slice from ``name`` within the loop body; True when it reaches a
    # write whose stripped name is ``name``.
    inner = list(stmt.body)
    tainted = {name}
    changed = True
    while changed:
        changed = False
        for s in inner:
            rw = ReadWrites.from_ast(s)
            if set(rw.reads) & tainted:
                for w in rw.writes:
                    if w not in tainted:
                        tainted.add(w)
                        changed = True
    return any(_strip_ssa_suffix(w) == name for w in tainted if w != name)


def _store_value_and_addr_reads(stmt: ast.AST) -> tuple[set[str], set[str]] | None:
    """For a statement containing a single ``(ADDR).store(VALUE)`` call, return
    ``(value_reads, addr_reads)`` — the names read in the stored VALUE and the
    names read in the ADDRESS expression (plus any guarding condition).

    Returns ``None`` when the statement has no ``.store(...)`` call (or has more
    than one, which this analysis does not attempt to characterize)."""
    stores = [
        node
        for node in ast.walk(stmt)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "store"
        and len(node.args) == 1
    ]
    if len(stores) != 1:
        return None
    store = stores[0]
    value_reads = {n.id for n in ast.walk(store.args[0]) if isinstance(n, ast.Name)}
    # Everything read in the statement that is not part of the stored value
    # belongs to the address expression / guard (e.g. an enclosing ``if mask:``).
    all_reads = {n.id for n in ast.walk(stmt) if isinstance(n, ast.Name)}
    addr_reads = all_reads - value_reads
    return value_reads, addr_reads


def _lane_axis_wrongly_collapsed(
    tail: list[ast.AST],
    lane_var: str,
    lane_varying: set[str],
    stash_set: set[str],
    marker_result_names: set[str],
) -> bool:
    """Return True when the register-stash lowering would collapse the lane axis
    incorrectly.

    The stash lowering reduces each marker over the lane axis, which is only
    correct when the lane-distributed axis IS the reduced axis (matmul_layernorm:
    the reduced output free dim is broadcast back into a per-lane store whose
    VALUE still depends on the per-lane stash output).  When a side-effecting
    store writes to a lane-varying ADDRESS but its stored VALUE depends only on
    the reduced marker scalars (never on a per-lane stash output), each lane is a
    distinct, preserved output element that the lane reduction wrongly collapses
    (e.g. ``baddbmm(...).sum(-1)`` with the reduced dim folded into the matmul).

    ``lane_varying`` is the set of lane-derived names over the FULL lane-loop body
    (the per-lane output index, e.g. ``indices_2``, lives in the compute region
    rather than the tail, so it must be supplied by the caller).
    """
    # Names in the tail that (transitively) depend on a stashed per-lane value,
    # WITHOUT crossing a marker reduction.  A reduction marker collapses the lane
    # axis: its result is a cross-lane reduced scalar, no longer a per-lane value,
    # so the taint must STOP at marker results (a store of the reduced scalar is
    # exactly the collapse-bug signature, and must not count as stash-dependent).
    stash_tainted = _forward_taint_excluding_markers(
        tail, stash_set, marker_result_names
    )
    for stmt in tail:
        parsed = _store_value_and_addr_reads(stmt)
        if parsed is None:
            continue
        value_reads, addr_reads = parsed
        addr_lane_varying = lane_var in addr_reads or bool(addr_reads & lane_varying)
        value_depends_on_stash = bool(value_reads & stash_tainted)
        value_depends_on_marker = bool(value_reads & marker_result_names)
        if addr_lane_varying and value_depends_on_marker and not value_depends_on_stash:
            return True
    return False


def _forward_taint_excluding_markers(
    body: list[ast.AST], roots: set[str], marker_result_names: set[str]
) -> set[str]:
    """Forward-slice taint of ``roots`` through ``body`` that does NOT propagate
    across a lane-reduce marker.

    A marker assigns a cross-lane reduced scalar (``R = ..._helion_lane_reduce``);
    its result no longer depends on a single lane's value, so a statement that
    only writes a marker result must not inherit the taint even when its reduction
    input was tainted.
    """
    from ...ast_read_writes import ReadWrites

    tainted = set(roots)
    changed = True
    while changed:
        changed = False
        for stmt in body:
            rw = ReadWrites.from_ast(stmt)
            if not (set(rw.reads) & tainted):
                continue
            for w in rw.writes:
                # A marker result is a reduction boundary: never taint it.
                if w in marker_result_names:
                    continue
                if w not in tainted:
                    tainted.add(w)
                    changed = True
    return tainted


def _views_of_storage(region: Sequence[ast.AST]) -> dict[str, str]:
    """Each register fragment, tensor and buffer that ``region`` makes, with the one
    it was made from: itself, unless it is a view or one more name of another."""
    storage: dict[str, str] = {}
    for node in itertools.chain.from_iterable(ast.walk(s) for s in region):
        name = assigned_name(node)
        if name is None:
            continue
        value = cast("ast.Assign", node).value
        if _makes_storage(value) or (
            isinstance(value, ast.Name) and value.id in storage
        ):
            made_from = (n.id for n in ast.walk(value) if isinstance(n, ast.Name))
            storage[name] = next((n for n in made_from if n in storage), name)
    return storage


def _uses_of_filled_storage(
    region: Sequence[ast.AST],
    storage: Mapping[str, str],
    collectives: Collection[int],
    rename_groups: Mapping[str, str],
) -> set[int]:
    """The statements that make or read some ``storage`` of ``region`` which a
    collective filled.

    A universal MMA leaves its product in shared memory: behind its K loop, the
    accumulator fragment is copied through a view of a buffer, and the thread
    reads its element back.  The buffer holds the lane that filled it last, and
    a later sweep that ran its allocation again would get another buffer.
    """

    def key(name: str) -> str:
        if name in storage:
            return resolve_alias(name, storage)
        return rename_groups.get(name, name)

    fed: set[str] = set()
    found: set[int] = set()
    for index, statement in enumerate(region):
        effects = _ordered_statement_reads_writes(statement)
        if index not in collectives:
            reads = {name for name in effects.reads_before_write if key(name) in fed}
            if not reads:
                continue
            if not reads.isdisjoint(storage):
                found.add(index)
        # An element that is only read stays as it is.  Any other mention of the
        # storage may fill it: a store, or an argument of a call.
        elements = {
            id(node.value)
            for node in ast.walk(statement)
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load)
        }
        fed |= {key(name) for name in effects.may_writes}
        fed |= {
            key(node.id)
            for node in ast.walk(statement)
            if isinstance(node, ast.Name)
            and node.id in storage
            and id(node) not in elements
        }
    made = {
        index
        for index, statement in enumerate(region)
        if (name := assigned_name(statement)) in storage
        and key(cast("str", name)) in fed
    }
    return found | made


def _loads_ahead_of_a_write(
    region: Sequence[ast.AST],
    tensors: Mapping[str, frozenset[str] | None],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
) -> set[int]:
    """The statements of ``region`` that load an element which a later one may write:
    a kernel that updates its input in place.  A later sweep would find the new
    element there.  (The code loads by a call or by a subscript, and writes by a
    call.)"""
    from ..fuse_two_pass_loads import _tensor_arg_roots
    from ..persistent_branch_vec import _memory_load_calls

    result: set[int] = set()
    written: list[frozenset[str] | None] = []
    for index in reversed(range(len(region))):
        loaded = [
            _stand_for(_tensor_arg_roots(call, set(tensors)), tensors)
            for call in _memory_load_calls(region[index])
        ]
        loaded += _subscripted_tensors(region[index], tensors)
        if any(
            tensor_roots_may_alias(roots, other, proven_disjoint_tensor_pairs)
            for roots in loaded
            for other in written
        ):
            result.add(index)
        written += _written_tensors(region[index], tensors)
    return result


class _KeptValue(NamedTuple):
    """The value ``name`` has behind statement ``index`` of a compute region."""

    index: int
    name: str


def _values_to_keep(
    region: Sequence[ast.AST],
    storage: Mapping[str, str],
    collectives: Collection[int],
    needed: Iterable[str],
    rename_groups: Mapping[str, str],
    tensors: Mapping[str, frozenset[str] | None],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
) -> tuple[list[_KeptValue], list[int]]:
    """How a later sweep gets the values of ``needed`` that ``region`` computes.

    The statements at ``collectives`` run once, and so does what writes memory (an
    atomic would add again, and a store could undo a later one), what loads an element
    that a later statement may write, and what makes or reads ``storage`` that the
    collectives fill: a value one of them produces is kept in a register.  The other
    statements run again.  Returns the values to keep and the indices of the
    statements to run again, both in the order of the region.

    The region is walked backward.  A statement that computes a wanted name is
    run again and asks for its own reads; one that runs once ends the search for
    the name.  So a value computed from a product inside the region (``half =
    acc * 0.5`` ahead of a second product loop) comes from the kept product, and
    not from the ``acc = 0.0`` that seeded it.  When the second loop adds to
    ``acc`` too, the two values of ``acc`` are kept apart.
    """
    once = {
        *collectives,
        *(index for index, stmt in enumerate(region) if _memory_write_calls(stmt)),
        *_loads_ahead_of_a_write(region, tensors, proven_disjoint_tensor_pairs),
        *_uses_of_filled_storage(region, storage, collectives, rename_groups),
    }
    seeded = ReadWrites.from_list(
        [stmt for index, stmt in enumerate(region) if index not in collectives]
    ).writes
    kept: list[_KeptValue] = []
    rerun: list[int] = []
    wanted = set(needed)
    for index in range(len(region) - 1, -1, -1):
        statement = region[index]
        effects = _ordered_statement_reads_writes(statement)
        written = _canonical_names(effects.may_writes, rename_groups)
        # A K loop writes ``acc`` under its loop-output name (``acc_1``), which
        # the final rename pass folds into ``acc``: the rename groups tell.  Without
        # any, the spelling does, for a name that the region starts (``acc = 0.0``).
        produced = {
            name
            for name in wanted
            if rename_groups.get(name, name) in written
            or (
                not rename_groups
                and index in collectives
                and name in seeded
                and _undup_stmt_rederives(statement, name)
            )
        }
        if not produced:
            continue
        if index in once:
            kept.extend(_KeptValue(index, name) for name in produced)
            wanted -= produced
            continue
        rerun.append(index)
        if assigned_name(statement) is not None:
            wanted -= produced
        wanted |= effects.reads_before_write
    return sorted(kept), sorted(rerun)


def _runs_an_atomic(statement: ast.AST) -> bool:
    return any(
        isinstance(node, ast.Call) and _is_atomic_call(node)
        for node in ast.walk(statement)
    )


def _only_stores(statement: ast.AST) -> bool:
    return isinstance(statement, ast.Expr) and bool(_memory_write_calls(statement))


def _without_stores(block: Sequence[ast.AST]) -> list[ast.AST]:
    """``block`` without the stores in it, also inside a loop or a branch.  A fold needs
    the values alone, and the sweep that stores runs the statements in full: with a
    store in both, that sweep would load what the fold left."""
    values = [statement for statement in block if not _only_stores(statement)]
    for statement in values:
        if isinstance(statement, (ast.For, ast.If, ast.While)):
            body, orelse = (
                _without_stores(b) for b in (statement.body, statement.orelse)
            )
            statement.body = cast("list[ast.stmt]", body or [ast.Pass()])
            statement.orelse = cast("list[ast.stmt]", orelse)
    return values


def _stash_write(value: _KeptValue, fragment: str, lane_var: str) -> ast.AST:
    return statement_from_string(f"{fragment}[{lane_var}] = {value.name}")


def _stash_read(value: _KeptValue, fragment: str, lane_var: str) -> ast.AST:
    return statement_from_string(f"{value.name} = {fragment}[{lane_var}]")


def split_atomic_sweeps(
    body: list[ast.AST],
    renames: Mapping[str, str],
    uniform_comparison: str | None,
    *,
    uniform_names: set[str] | None = None,
) -> None:
    """Finish a tile's updates before a dependent read.

    Placement kept a lane-invariant load in the loop with the atomics
    because a nested reduction or RNG comparison still needs that nest.
    Cut the loop after each such update, including its vector lanes.
    The second sweep keeps the original wrapper, its packet flushes and
    the existing barrier before the read. For a gather whose index may
    alias a store, split at the barrier just before the index load. Keep
    both sweeps and that barrier together in the same branch or serial
    tile, with one saved row per lane that crosses the barrier.
    """

    def marked() -> dict[ast.stmt, frozenset[str]]:
        return {
            stmt: lanes
            for stmt in iter_statements(body)
            if (lanes := getattr(stmt, ATOMIC_SWEEP_LANES, None))
        }

    pending = marked()
    if not pending:
        return

    if uniform_names is not None and any(map(is_barrier, pending)):
        # A gather inside a CTA-uniform branch may have to wait for
        # stores by later rows. Give the branch its own lane loop so
        # the wait can separate the sweeps inside that same branch.
        body[:] = sink_lane_loops_into_uniform_branches(
            body,
            uniform_names=uniform_names,
            rename_groups=renames,
            sweep=True,
        )
        pending = marked()  # The lift clones the branch's statements.

    rows = {name: name for name in _copied_rows(body)}
    row_slots: dict[str, tuple[int, str]] = {}

    def divide(
        region: list[ast.AST],
        tail: list[ast.stmt],
        count: int,
        slot: str,
        fresh: Callable[[str], str],
        decls: list[ast.stmt],
    ) -> tuple[list[ast.AST], list[ast.stmt]]:
        # Register assignments such as the lane index may be recomputed.
        # Memory reads, like the seed of a random draw, must keep their
        # original values even when the update also writes their tensor.
        needed = _ordered_block_reads_writes(tail).reads_before_write
        comparisons = {
            i
            for i, stmt in enumerate(region)
            if isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id == uniform_comparison
        }
        saved, replay = _values_to_keep(
            region,
            rows,
            comparisons
            | {
                i
                for i, stmt in enumerate(region)
                if _tensor_accesses(stmt)[0]
                or _has_impure_inline_asm(stmt)
                or _contains_unduplicatable_op(stmt)
            },
            needed,
            renames,
            _tensors_by_name(region, renames),
            (),
        )
        # A row is already a register array. Give each lane its own
        # span of that array instead of saving the array in a scalar slot.
        # The outermost split is visited first and covers any later cuts.
        for value in saved:
            if value.name in rows:
                row_slots.setdefault(value.name, (count, slot))
        saved = [value for value in saved if value.name not in rows]
        types = _kept_value_types(saved, region, (), region, renames)
        before: list[ast.AST] = []
        second: list[ast.AST] = []
        for index, stmt in enumerate(region):
            before.append(stmt)
            if index in replay:
                second.append(deep_clone(stmt))
            for value in saved:
                if value.index != index:
                    continue
                dtype = "cutlass.Boolean" if index in comparisons else types[value]
                fragment = fresh(f"{value.name}_lanes")
                decls.append(
                    statement_from_string(
                        f"{fragment} = cute.make_rmem_tensor({count}, {dtype})"
                    )
                )
                before.append(_stash_write(value, fragment, slot))
                second.append(_stash_read(value, fragment, slot))
        return before, cast("list[ast.stmt]", [*second, *tail])

    def split(loop: ast.For, update: ast.stmt) -> list[ast.stmt]:
        # Follow the lane and its vector wrapper. Recompute only scalar
        # setup at the outer levels, leaving packet storage with its users.
        levels: list[tuple[ast.For, list[ast.AST], int, str]] = []
        count = 1
        slot = ""
        while True:
            extent = _literal_lane_loop_extent(loop)
            if not extent or not isinstance(loop.target, ast.Name):
                raise exc.BackendUnsupported(
                    "cute", "atomic sweep through a loop without a static lane extent"
                )
            slot = f"({slot} * {extent} + {loop.target.id})" if slot else loop.target.id
            count *= extent
            if update in loop.body:
                break
            child = next(
                (
                    stmt
                    for stmt in loop.body
                    if isinstance(stmt, ast.For)
                    and update in iter_statements(stmt.body)
                ),
                None,
            )
            if child is None:
                raise exc.BackendUnsupported(
                    "cute", "atomic sweep across conditional control flow"
                )
            levels.append((loop, [*loop.body[: loop.body.index(child)]], count, slot))
            loop = child
        at = loop.body.index(update)
        # A barrier that orders an aliased gather index belongs between
        # sweeps, where it covers the last lane of every thread.
        wait = is_barrier(update)
        region: list[ast.AST] = [*loop.body[: at if wait else at + 1]]
        tail = loop.body[at + 1 :]
        # A packet store has a list per vector and a flush outside the
        # vector loop. Collect its words in the sweep that flushes them.
        # Evaluate the word at the original site like any other live-out.
        fresh = _fresh_names(loop, renames)
        initialized = {
            name: stmt.value
            for _, prefix, _, _ in levels
            for stmt in prefix
            if isinstance(stmt, ast.Assign) and (name := assigned_name(stmt))
        }
        appends: list[ast.stmt] = []
        for i, stmt in enumerate(region):
            if _appends_to_own_list(stmt, initialized):
                assert isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                (word,) = stmt.value.args
                name = fresh("packet_word")
                region[i] = statement_from_string(f"{name} = {{word}}", word=word)
                stmt.value.args = [ast.Name(id=name, ctx=ast.Load())]
                appends.append(stmt)
        tail = [*appends, *tail]
        decls: list[ast.stmt] = []
        before, loop.body = divide(region, tail, count, slot, fresh, decls)
        first = _clone_lane_loop_with_body(loop, before)
        for parent, prefix, count, slot in reversed(levels):
            if _copied_rows(prefix):
                # Placement lifted a snapshot and its wait out of the
                # column loop. They still precede the stores of this row.
                # Only the row coordinates repeat in the second sweep.
                before, parent.body = divide(
                    prefix, parent.body[len(prefix) :], count, slot, fresh, decls
                )
            else:
                selected, _ = _backward_slice(
                    prefix, set(ReadWrites.from_ast(first).reads), renames
                )
                before = [deep_clone(prefix[i]) for i in selected]
            first = _clone_lane_loop_with_body(parent, [*before, first])
        return [*decls, first, update] if wait else [*decls, first]

    def visit(statements: list[ast.stmt]) -> None:
        for node in list(statements):
            if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
                updates = [
                    stmt
                    for stmt in iter_statements(node.body)
                    if node.target.id in pending.get(stmt, ())
                ]
                if updates:
                    # Split from the end. A read in the first sweep can
                    # itself depend on an earlier set of atomics.
                    update = updates[-1]
                    pending.pop(update)
                    delattr(update, ATOMIC_SWEEP_LANES)
                    before = split(node, update)
                    if pending:
                        visit(before)
                    at = statements.index(node)
                    statements[at:at] = before
            if isinstance(node, (ast.If, ast.For, ast.While)):
                visit(node.body)
                visit(node.orelse)

    visit(cast("list[ast.stmt]", body))
    if pending:
        raise exc.BackendUnsupported(
            "cute", "atomic sweep outside its owning lane loop"
        )
    if row_slots:
        from .row_copies import expand_swept_rows

        expand_swept_rows(body, row_slots)


def _split_lane_loop_with_register_stash(
    loop: ast.For,
    lane_var: str,
    markers: list[tuple[int, _LaneReduceMarker]],
    rename_groups: Mapping[str, str] | None = None,
    proven_disjoint_tensor_pairs: Collection[frozenset[str]] = (),
) -> list[ast.AST] | None:
    """Lower a lane loop whose reduction inputs depend on an unduplicatable op.

    The standard two-pass split re-runs the reduction-input producers in a
    second pass, which is unsafe when a matmul / cross-thread reduction is in
    the slice.  Instead, run the matmul-bearing *compute region* (the prefix of
    the body up to and including the last unduplicatable statement, or an
    atomic behind it that a reduction reads) exactly
    once, stashing each lane's unduplicatable-derived live-out values into
    per-thread register fragments.  Every downstream reduction marker and
    consumer is then re-derived from the stash (a plain register read, safely
    duplicatable), one accumulate/finalize pass per marker in dependency order,
    plus a final consume pass for the side-effecting statements.

    Returns the replacement statement list, or ``None`` when the pattern does
    not apply (caller then falls back to the per-lane single-pass behavior).
    """
    body: list[ast.AST] = list(loop.body)
    marker_indices = {i for i, _ in markers}
    extent = _literal_lane_loop_extent(loop)
    if extent is None:
        return None

    # Compute region: prefix of the body up to (and including) the last
    # unduplicatable statement, or an atomic behind it that a reduction reads.
    # Everything after it must be free of unduplicatable ops so it can be
    # re-derived from the stash.
    undup_indices = [
        i for i in range(len(body)) if _contains_unduplicatable_op(body[i])
    ]
    if not undup_indices:
        return None
    renames = rename_groups or {}
    region_end = max(undup_indices)
    for index, marker in markers:
        reduced, _ = _backward_slice(body[:index], {marker.input_name}, renames)
        atomics = [i for i in reduced if _runs_an_atomic(body[i])]
        region_end = max([region_end, *atomics])
    region = body[: region_end + 1]
    tail = body[region_end + 1 :]
    tail_offset = region_end + 1
    if any(_contains_unduplicatable_op(s) for s in tail):
        return None
    # The stores of the region run in the first sweep, those of the tail in the last.
    tensors = _tensors_by_name(body, renames)
    if _reduces_a_stored_element(
        tail,
        [(index - tail_offset, marker) for index, marker in markers],
        tensors,
        proven_disjoint_tensor_pairs,
        renames,
    ):
        return None
    # A marker inside the compute region cannot be re-derived from the stash
    # (its reduction would have to run before the matmul finishes).
    if any(i <= region_end for i in marker_indices):
        return None

    if extent <= 0 or extent > 256:
        return None

    # Every spelling of the values that depend on the lane: a loop that writes
    # ``acc_1`` leaves another ``acc`` in each of them.
    varying = _lane_varying_names(body, lane_var, renames)
    names = ReadWrites.from_list(body)
    lane_varying = {
        name
        for name in (*names.reads, *names.writes)
        if renames.get(name, name) in varying
    }

    needed = _ordered_block_reads_writes(cast("list[ast.stmt]", tail))
    storage = _views_of_storage(region)
    kept, rerun = _values_to_keep(
        region,
        storage,
        undup_indices,
        needed.reads_before_write,
        renames,
        tensors,
        proven_disjoint_tensor_pairs,
    )
    # A value whose operands are the same for every lane has nothing to reduce
    # over the lanes: when no other is kept, this is not the pattern.
    per_lane: set[str] = set()
    for index, name in kept:
        reads = {name, *ReadWrites.from_ast(region[index]).reads}
        if lane_var in reads or not lane_varying.isdisjoint(reads):
            per_lane.add(name)
    if not per_lane:
        return None

    # Correctness gate: the register-stash lowering reduces each marker OVER THE
    # LANE axis (stash per lane, then sum lanes + warp-reduce).  That is only
    # valid when the lane-distributed axis IS the reduced axis — i.e. the genuine
    # matmul_layernorm pattern, where the matmul OUTPUT free dim is split across
    # the lane and the layernorm reduces exactly that dim, then broadcasts the
    # reduced scalar back into a *per-lane* normalize+store (each lane keeps a
    # distinct, stash-derived output value).
    #
    # A different pattern — e.g. ``baddbmm(...).sum(-1)`` over a small static dim
    # — folds the reduced axis into the matmul itself, leaving each lane holding a
    # COMPLETE, distinct output element.  There the lane axis is a *preserved*
    # output dim, the spurious marker reduces over the wrong (lane) axis, and the
    # store writes the single reduced scalar to lane-varying addresses (every lane
    # storing the same collapsed value).  Detect that here and bail to the
    # correct per-lane path: a side-effecting store whose ADDRESS depends on the
    # lane var but whose stored VALUE depends only on reduced marker results (no
    # per-lane stash output) means the lane axis was wrongly collapsed.
    marker_result_names = {m.result_var for _, m in markers}
    from_stash = _forward_taint_excluding_markers(
        [region[index] for index in rerun], per_lane, marker_result_names
    )
    if _lane_axis_wrongly_collapsed(
        tail, lane_var, lane_varying, from_stash, marker_result_names
    ):
        return None

    # The stash is decided: every gate that hands the loop to another path has
    # passed.  Each stashed value takes one register slot per lane, so it has
    # to be one scalar.  The fragment of a universal MMA is not: the K loop
    # writes it and the tail copies it to shared memory, so it is a live-out
    # value of the compute region like the accumulator's scalar.
    for name in sorted({value.name for value in kept}):
        kind = _non_scalar_lane_value(name, body)
        if kind is None and name in storage:
            kind = _TENSOR_OR_FRAGMENT
        if kind is not None:
            raise exc.BackendUnsupported(
                "cute",
                "a reduction over the lanes of a tile follows an operation that "
                "runs once per lane (a matrix product or a reduction across "
                "threads), and splitting the lane loop between the two would "
                f"keep {name!r} for every lane: {name!r} is {kind}, and a "
                "per-lane register stash holds one scalar per lane. Set "
                "num_threads so that the reduced dimension has one thread per "
                "element, or store the result and reduce it in a second "
                "hl.tile loop",
            )

    # Allocate one register fragment per stashed value.  Of several values of one
    # name, the last goes by the name and each other gets a number of its own.
    uid = _next_lane_stash_uid()
    types = _kept_value_types(kept, region, markers, body, renames)
    fragments: dict[_KeptValue, str] = {}
    decls: list[ast.AST] = []
    for value in sorted(kept, key=lambda value: (value.name, -value.index)):
        if (frag := f"_lane_stash_{uid}_{value.name}") in fragments.values():
            frag = f"_lane_stash_{_next_lane_stash_uid()}_{value.name}"
        fragments[value] = frag
        decls.append(
            statement_from_string(
                f"{frag} = cute.make_rmem_tensor({extent}, {types[value]})"
            )
        )

    # Phase 0 runs the compute region once and stashes its values: ahead of a
    # later statement that rewrites the name, or else at the end.  A later sweep
    # runs the statements of ``rerun`` again, and reads a value back ahead of the
    # first of them that uses the name, or else behind them all.
    phase0_body: list[ast.AST] = []
    rerun_body: list[ast.AST] = []
    by_name = sorted(kept, key=lambda value: value.name)
    unwritten, unread = list(by_name), list(by_name)
    for index, stmt in enumerate(region):
        effects = ReadWrites.from_ast(stmt)
        writes = _canonical_names(effects.writes, renames)
        reads = _canonical_names(effects.reads, renames)
        for value in by_name:
            name = renames.get(value.name, value.name)
            if value.index >= index:
                continue
            if value in unwritten and name in writes:
                unwritten.remove(value)
                phase0_body.append(_stash_write(value, fragments[value], lane_var))
            if value in unread and index in rerun and name in reads | writes:
                unread.remove(value)
                rerun_body.append(_stash_read(value, fragments[value], lane_var))
        phase0_body.append(stmt)
        if index in rerun:
            rerun_body.append(stmt)
    phase0_body += [_stash_write(v, fragments[v], lane_var) for v in unwritten]
    rerun_body += [_stash_read(v, fragments[v], lane_var) for v in unread]

    # The marker assignments within the tail produce already-finalized scalars
    # (computed once after each reduction pass), so they must NOT be re-run as
    # per-lane passthroughs inside any later pass.  Each marker's input is
    # re-derived from the non-marker tail statements before it (a later
    # rewrite of the input's group consumes the reduction's input), with the
    # finalized marker result vars as pre-defined boundaries of the slices.
    marker_result_vars = {m.result_var for _, m in markers}

    result: list[ast.AST] = []
    result.extend(decls)
    result.append(_clone_lane_loop_with_body(loop, phase0_body))

    # Process each marker in source order (they are sequentially dependent: a
    # later marker's input may read an earlier marker's finalized scalar).
    for marker_index, m in markers:
        acc_var = f"{m.result_var}_lane_acc"
        result.append(statement_from_string(f"{acc_var} = {m.identity_expr}"))
        # Accumulate pass: recompute cheap region producers, read the stash,
        # then re-derive this marker's input and fold it into the accumulator.
        # The slice runs over the re-derivable tail before the marker only;
        # references to other markers' results stop at those finalized scalars.
        rederivable_before = [
            s
            for index, s in enumerate(tail, tail_offset)
            if index < marker_index and _is_lane_reduce_marker_assign(s) is None
        ]
        input_slice_idx, _ = _backward_slice(
            rederivable_before, {m.input_name}, rename_groups
        )
        input_stmts = [
            rederivable_before[i]
            for i in input_slice_idx
            if not _assigns_simple_name(rederivable_before[i], marker_result_vars)
        ]
        acc_body: list[ast.AST] = [_rerun_copy(s) for s in rerun_body]
        acc_body += _without_stores([_rerun_copy(s) for s in input_stmts])
        acc_body.append(
            statement_from_string(f"{acc_var} = {m.accumulate_expr(acc_var)}")
        )
        result.append(_clone_lane_loop_with_body(loop, acc_body))
        result.extend(_finalize_lane_reduce_marker(m, acc_var))

    # Final consume pass: everything in the tail except the marker assignments,
    # re-derived from the stash + finalized scalars.  Only keep statements that
    # feed a side effect (a store / in-place write).
    consume_candidates = [s for i, s in enumerate(body) if i >= tail_offset]
    consume_candidates = [
        s for s in consume_candidates if _is_lane_reduce_marker_assign(s) is None
    ]
    keep_idx = _live_phase2_indices(consume_candidates)
    consume_kept = [s for i, s in enumerate(consume_candidates) if i in keep_idx]
    if consume_kept:
        consume_body: list[ast.AST] = [_rerun_copy(s) for s in rerun_body]
        consume_body.extend(deep_clone(s) for s in consume_kept)
        result.append(_clone_lane_loop_with_body(loop, consume_body))
    return result


def _markers_feed_cross_lane_carry(
    body: list[ast.AST],
    lane_var: str,
    markers: list[tuple[int, _LaneReduceMarker]],
) -> bool:
    """Return True when the lane loop carries an accumulator across the lanes
    that a marker result feeds (online-softmax attention's ``m_i`` / ``l_i`` /
    ``acc`` recurrence).

    Helion represents a loop-carried value with a phi ``X_copy = X`` read at the
    TOP of the loop body (before the value is rewritten) and a corresponding
    output assignment renamed back to ``X`` by a later pass. Such a copy
    conservatively excludes the register-stash path, which assumes each marker
    result is consumed only by per-lane / store consumers. It does not prove
    completeness for a raw-input restore; owned markers still require a
    complete reduction lowering.

    matmul_layernorm's N-output lane loop has no such top-level ``X_copy = X``
    carry (its ``acc`` is the matmul accumulator, carried by the *inner* K loop,
    not across the lane iterations), so this returns False and the stash path is
    free to run.
    """
    from ...ast_read_writes import ReadWrites

    if not markers:
        return False

    # Live-in names of the lane body (read before written), excluding the lane
    # var.  A loop-carried accumulator phi is live-in.
    written_so_far: set[str] = set()
    live_in: set[str] = set()
    for stmt in body:
        rw = ReadWrites.from_ast(stmt)
        for name in rw.reads:
            if name != lane_var and name not in written_so_far:
                live_in.add(name)
        written_so_far |= set(rw.writes)

    # Detect top-level phi copies ``X_copy = X`` of a live-in accumulator.
    for stmt in body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Name)
        ):
            src = stmt.value.id
            dst = stmt.targets[0].id
            if src in live_in and _strip_ssa_suffix(dst) == _strip_ssa_suffix(src):
                return True
    return False


def _has_extra_cross_lane_carry(
    body: list[ast.AST],
    lane_var: str,
    marker_indices: set[int],
    *,
    finalized_markers: bool = False,
) -> bool:
    """Return True when ``body`` contains a loop-carried accumulator across the
    lanes that is INDEPENDENT of the reduction markers.

    Two-pass splitting is correct whenever every cross-lane carried value
    transitively consumes a marker result (e.g. an online-softmax
    ``mi = max(mi, local_amax)`` or ``di = di + sum``): after the split the
    carried update runs once per outer iteration on the fully-reduced scalar.
    But an *independent* carried accumulator — one that does not depend on any
    marker result, such as a matmul ``dot_acc += dot_product`` — must keep
    accumulating once per lane, so the split would drop or corrupt it. In that
    case the caller falls back to the single-pass per-lane behavior.

    For owned-marker legality, ``finalized_markers`` checks variation after
    treating every marker result as a completed, lane-invariant reduction.
    Merely depending on a marker is insufficient: ``carry + partial + reduced``
    still contains an independent lane-varying contribution. Only an update
    that becomes lane-invariant after finalization can move to the tile tail.
    The default retains the legacy unowned-marker predicate.

    A carried value is detected as a name that is *live-in* to the lane body
    (read before it is written within the body, directly or through a
    ``X_copy = X`` alias) and also written within the body.
    """
    from ...ast_read_writes import ReadWrites

    definitely_written_so_far: set[str] = set()
    aliases: dict[str, str] = {}  # copy_var -> original carried name
    live_in: set[str] = set()
    for stmt in body:
        effects = _ordered_statement_reads_writes(stmt)
        for name in effects.reads_before_write:
            if name != lane_var and name not in definitely_written_so_far:
                live_in.add(name)
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Name)
        ):
            aliases[stmt.targets[0].id] = stmt.value.id
        definitely_written_so_far.update(effects.definite_writes)

    # Names that (transitively) depend on a marker result. Carried values that
    # only depend on these are fine under the two-pass split.
    marker_results = {
        m.result_var
        for i, stmt in enumerate(body)
        if i in marker_indices
        and (m := _is_lane_reduce_marker_assign(stmt)) is not None
    }
    marker_tainted = set(marker_results)
    changed = True
    while changed:
        changed = False
        for stmt in body:
            rw = ReadWrites.from_ast(stmt)
            if set(rw.reads) & marker_tainted:
                for w in rw.writes:
                    if w not in marker_tainted:
                        marker_tainted.add(w)
                        changed = True

    # Names that (transitively) depend on the lane var. A carried accumulator
    # whose per-iteration update is lane-varying (e.g. a matmul
    # ``dot_acc += dot_product(lane)``) cannot move to the once-per-tile tail,
    # so the two-pass split would break it. A lane-invariant update (e.g.
    # welford's ``acc_cnt += block_size``) is fine in the tail.
    variation_body = (
        [
            statement
            for index, statement in enumerate(body)
            if index not in marker_indices
        ]
        if finalized_markers
        else body
    )
    lane_varying = _lane_varying_names(variation_body, lane_var)

    # Bail if some carried accumulator is independent of every marker AND its
    # update consumes a lane-varying value.
    for idx, stmt in enumerate(body):
        if idx in marker_indices:
            continue
        rw = ReadWrites.from_ast(stmt)
        reads = set(rw.reads)
        update_is_lane_varying = lane_var in reads or bool(reads & lane_varying)
        if not update_is_lane_varying:
            continue
        for w in rw.writes:
            if resolve_alias(w, aliases) in live_in and (
                finalized_markers or resolve_alias(w, aliases) not in marker_tainted
            ):
                return True
    return False


class _OrderedReadWrites(NamedTuple):
    reads_before_write: set[str]
    may_writes: set[str]
    definite_writes: set[str]


def _ordered_block_reads_writes(body: list[ast.stmt]) -> _OrderedReadWrites:
    reads_before_write: set[str] = set()
    may_writes: set[str] = set()
    definitely_written_so_far: set[str] = set()
    for stmt in body:
        effects = _ordered_statement_reads_writes(stmt)
        reads_before_write.update(
            effects.reads_before_write - definitely_written_so_far
        )
        may_writes.update(effects.may_writes)
        definitely_written_so_far.update(effects.definite_writes)
    return _OrderedReadWrites(
        reads_before_write,
        may_writes,
        definitely_written_so_far,
    )


def _for_is_provably_nonempty(stmt: ast.For) -> bool:
    if any(
        isinstance(node, (ast.Break, ast.Continue, ast.Return, ast.Raise))
        for node in ast.walk(stmt)
    ):
        return False
    iterator = stmt.iter
    if not (
        isinstance(iterator, ast.Call)
        and isinstance(iterator.func, ast.Name)
        and iterator.func.id == "range"
        and not iterator.keywords
        and 1 <= len(iterator.args) <= 3
    ):
        return False
    values = [_int_literal(arg) for arg in iterator.args]
    if any(value is None for value in values):
        return False
    integers = cast("list[int]", values)
    try:
        return len(range(*integers)) > 0
    except ValueError:
        return False


def _ordered_statement_reads_writes(stmt: ast.AST) -> _OrderedReadWrites:
    """Return ordered reads plus may-write and definitely-write sets.

    :class:`ReadWrites` intentionally summarizes a compound statement as an
    unordered set.  That is too conservative for cross-*outer*-lane carry
    detection: locals assigned near the top of a generated serial loop and
    read later in that same loop look like live-ins, causing a valid reduction
    marker to be replaced by its per-lane value.

    A conditional write, however, cannot suppress a later read unless every
    branch definitely writes the name.  Likewise, writes in a loop only become
    definite when its generated ``range`` is statically non-empty.  Keeping
    may-writes separate preserves both properties.
    """
    from ...ast_read_writes import ReadWrites

    if isinstance(stmt, ast.If):
        test_rw = ReadWrites.from_ast(stmt.test)
        body = _ordered_block_reads_writes(stmt.body)
        orelse = _ordered_block_reads_writes(stmt.orelse)
        return _OrderedReadWrites(
            set(test_rw.reads) | body.reads_before_write | orelse.reads_before_write,
            set(test_rw.writes) | body.may_writes | orelse.may_writes,
            set(test_rw.writes) | (body.definite_writes & orelse.definite_writes),
        )

    if not isinstance(stmt, ast.For):
        rw = ReadWrites.from_ast(stmt)
        writes = set(rw.writes)
        # Other compound statements (while/try/with/match) may skip or branch
        # around writes. Treat their writes as possible only; generated plain
        # assignments and expression statements execute unconditionally.
        definite_writes = (
            set()
            if any(
                isinstance(stmt, kind)
                for kind in (ast.While, ast.Try, ast.With, ast.AsyncWith, ast.Match)
            )
            else writes
        )
        return _OrderedReadWrites(set(rw.reads), writes, definite_writes)

    iter_rw = ReadWrites.from_ast(stmt.iter)
    target_rw = ReadWrites.from_ast(stmt.target)
    target_writes = set(target_rw.writes)
    body = _ordered_block_reads_writes(stmt.body)
    orelse = _ordered_block_reads_writes(stmt.orelse)
    reads_before_write = set(iter_rw.reads)
    reads_before_write.update(body.reads_before_write - target_writes)
    # A ``for ... else`` can execute its else suite without one body iteration,
    # so no body/target write is available to suppress these reads.
    reads_before_write.update(orelse.reads_before_write)
    may_writes = (
        set(iter_rw.writes) | target_writes | body.may_writes | orelse.may_writes
    )
    definite_writes = set(iter_rw.writes)
    if _for_is_provably_nonempty(stmt):
        definite_writes.update(target_writes)
        definite_writes.update(body.definite_writes)
    return _OrderedReadWrites(reads_before_write, may_writes, definite_writes)


def _identity_cast_operand(node: ast.AST, ctor: str | None) -> ast.AST:
    """``node`` below any casts to the accumulator dtype (``cutlass.Float32(x)``)."""
    while (
        ctor is not None
        and isinstance(node, ast.Call)
        and len(node.args) == 1
        and not node.keywords
        and ast.unparse(node.func) == ctor
    ):
        node = node.args[0]
    return node


def _lane_carry_combine_operands(
    value: ast.AST, reduction_type: str, ctor: str | None
) -> tuple[str, str] | None:
    """The two names ``value`` combines the way the marker's reduction does.

    ``a + b`` for a sum, ``a * b`` for a product, ``cute.math.max(a, b,
    propagate_nan=...)``, ``max(a, b)`` or the ternary ``a if a > b else b``
    for a max (``min`` likewise, and a ternary spelling the other extremum
    is not a carry of this marker), each operand under any cast to the
    accumulator dtype ``ctor``; ``None`` for any other expression.
    """
    value = _identity_cast_operand(value, ctor)

    def names(left: ast.AST, right: ast.AST) -> tuple[str, str] | None:
        left = _identity_cast_operand(left, ctor)
        right = _identity_cast_operand(right, ctor)
        if isinstance(left, ast.Name) and isinstance(right, ast.Name):
            return left.id, right.id
        return None

    if reduction_type in ("sum", "prod"):
        combine = ast.Add if reduction_type == "sum" else ast.Mult
        if isinstance(value, ast.BinOp) and isinstance(value.op, combine):
            return names(value.left, value.right)
        return None
    if reduction_type not in ("max", "min"):
        return None
    if isinstance(value, ast.Call):
        if (
            ast.unparse(value.func) in (reduction_type, f"cute.math.{reduction_type}")
            and len(value.args) == 2
            and all(keyword.arg == "propagate_nan" for keyword in value.keywords)
        ):
            return names(value.args[0], value.args[1])
        return None
    if not (
        isinstance(value, ast.IfExp)
        and isinstance(value.test, ast.Compare)
        and len(value.test.ops) == 1
    ):
        return None
    compared = names(value.test.left, value.test.comparators[0])
    selected = names(value.body, value.orelse)
    if (
        compared is None
        or selected is None
        or len(set(compared)) != 2
        or set(compared) != set(selected)
    ):
        return None
    (op,) = value.test.ops
    if isinstance(op, (ast.Gt, ast.GtE)):
        body_selected_when_larger = True
    elif isinstance(op, (ast.Lt, ast.LtE)):
        body_selected_when_larger = False
    else:
        return None
    # The body is taken when the test holds: the left operand is the larger
    # one under ``>`` and the smaller under ``<``, so the ternary computes
    # the max exactly when the body names the operand the test ranks larger.
    body_is_left = selected[0] == compared[0]
    computes_max = body_is_left == body_selected_when_larger
    return compared if computes_max == (reduction_type == "max") else None


def _lane_carry_update_shape(
    stmt: ast.AST,
) -> tuple[str, list[ast.expr], set[str]] | None:
    """``(target, assigned values, names the guard reads)`` of a carry update.

    A plain assignment, or an if-join assigning one name in both branches
    (``if c: T = C + r`` / ``else: T = C``), whose test's reads are returned
    so the caller can require the join to be the same in every lane.
    """
    from ...ast_read_writes import ReadWrites

    target = assigned_name(stmt)
    if target is not None:
        assert isinstance(stmt, ast.Assign)
        return target, [stmt.value], set()
    if not (isinstance(stmt, ast.If) and len(stmt.body) == 1 and len(stmt.orelse) == 1):
        return None
    branches = [stmt.body[0], stmt.orelse[0]]
    targets = {assigned_name(branch) for branch in branches}
    if len(targets) != 1 or None in targets:
        return None
    (target,) = targets
    assert target is not None
    values = [cast("ast.Assign", branch).value for branch in branches]
    return target, values, set(ReadWrites.from_ast(stmt.test).reads)


def _restored_marker_consumers_are_lane_carries(
    body: Sequence[ast.AST],
    marker: _LaneReduceMarker,
    lane_var: str,
    rename_groups: Mapping[str, str] | None = None,
) -> bool:
    """Whether every reader of ``marker``'s result folds it into a lane carry.

    A ``strided_restore`` marker finalized per lane yields the lane's share
    of the reduction: its thread group's elements of this lane.  That share
    is a complete lowering only through a carry across the lanes: a reader
    ``T = C + result`` (``*`` for a product, ``cute.math.max`` / ``max`` /
    the ternary for a max or min, the operands under casts to the
    accumulator dtype) whose other operand ``C`` is the phi copy ``C = X``
    of a value live into the body, where ``T`` is ``X`` under the rename
    groups, and no other statement reads or writes the carried value, its
    copy or its loop-output spelling.  The update may sit in an if-join
    whose other branch keeps the carry (``T = C``) and whose condition is
    the same in every lane (it reads no lane-varying name).  Once the loop
    ends the carry holds the shares of every lane, which is the reduction
    over the tile (jagged_layer_norm's ``mean_acc = mean_acc +
    row_sums.sum(dim=1)``; the max over the lanes of the lanes' maxes).
    Any other reader -- a store of the result, a product with the per-lane
    values, a chain into a further reduction -- would observe one lane's
    share.  A result nothing reads is complete.
    """
    from ...ast_read_writes import ReadWrites

    renames = rename_groups or {}

    def canonical(names: Iterable[str]) -> set[str]:
        return {renames.get(name, name) for name in names}

    ctor = _dtype_ctor_from_identity(marker.identity_expr)
    live_in = canonical(
        _ordered_block_reads_writes(cast("list[ast.stmt]", body)).reads_before_write
    )
    varying = _lane_varying_names(
        [stmt for stmt in body if _is_lane_reduce_marker_assign(stmt) is None],
        lane_var,
        renames,
    )
    result = marker.result_var
    for index, stmt in enumerate(body):
        rw = ReadWrites.from_ast(stmt)
        if result not in rw.reads:
            continue
        shape = _lane_carry_update_shape(stmt)
        if shape is None:
            return False
        target, values, guard_reads = shape
        if set(rw.writes) != {target} or guard_reads & ({result, lane_var} | varying):
            return False
        copy_names: set[str] = set()
        for value in values:
            operands = _lane_carry_combine_operands(value, marker.reduction_type, ctor)
            if operands is None:
                # The branch of an if-join that keeps the carry.
                kept = _identity_cast_operand(value, ctor)
                if len(values) == 1 or not isinstance(kept, ast.Name):
                    return False
                copy_names.add(kept.id)
                continue
            if result not in operands or len(set(operands)) != 2:
                return False
            (copy_name,) = set(operands) - {result}
            copy_names.add(copy_name)
        if len(copy_names) != 1:
            return False
        (copy_name,) = copy_names
        # The phi copies of the carried value (``mean_acc_copy = mean_acc``,
        # ``mean_acc_copy_0 = mean_acc_copy``) lead back to a name the body
        # does not define.
        chain: list[ast.AST] = []
        names = {copy_name}
        name = copy_name
        while True:
            definitions = [
                candidate
                for candidate in body[:index]
                if assigned_name(candidate) == name
            ]
            if not definitions:
                break
            if len(definitions) != 1:
                return False
            (copy,) = definitions
            assert isinstance(copy, ast.Assign)
            if not isinstance(copy.value, ast.Name) or copy.value.id in names:
                return False
            chain.append(copy)
            name = copy.value.id
            names.add(name)
        carried = canonical({name})
        if carried != canonical({target}) or not carried <= live_in:
            return False
        group = carried | names
        if canonical(guard_reads) & group:
            return False
        for other in body:
            if other is stmt or any(other is copy for copy in chain):
                continue
            other_rw = ReadWrites.from_ast(other)
            if (canonical(other_rw.reads) | canonical(other_rw.writes)) & group:
                return False
    return True


def _restore_lane_markers(
    loop: ast.For,
    lane_var: str,
    markers: list[tuple[int, _LaneReduceMarker]],
    rename_groups: dict[str, str],
    thread_axis_names: dict[str, frozenset[int]],
    scalar_definitions: dict[str, ast.AST],
) -> list[ast.AST]:
    """Lower a lane loop the two-pass split declined, keeping it whole.

    The per-lane restore (:func:`_restore_per_lane_markers`) is complete when
    every strided marker's result feeds a lane carry; the loop it keeps is
    marked (``HELION_LANE_KEPT_ATTR``), and what else it repeats once per
    lane is checked after the split (``placement.place_kept_lane_loops``:
    the consumers of the markers are all this proof looks at).  Otherwise the compiler
    supplies the carry itself: each lane's share is totalled across the lanes
    and the lane-invariant tail consuming the results runs once after the
    loop (:func:`_rereduce_restored_lane_markers`).  A body that needs a
    result inside the lanes (a consumer varying with the lane) has no
    whole-loop lowering and is declined.
    """
    body: list[ast.AST] = list(loop.body)
    if all(
        marker.owner_lane is None
        or (
            marker.strided_restore
            and _restored_marker_consumers_are_lane_carries(
                body, marker, lane_var, rename_groups
            )
        )
        for _, marker in markers
    ):
        kept = _restore_per_lane_markers(loop, markers, rename_groups)
        setattr(
            kept,
            HELION_LANE_KEPT_ATTR,
            frozenset(marker.result_var for _, marker in markers),
        )
        return [kept]
    rereduced = _rereduce_restored_lane_markers(
        loop,
        lane_var,
        markers,
        rename_groups,
        thread_axis_names,
        scalar_definitions,
    )
    if rereduced is not None:
        return rereduced
    raise exc.BackendUnsupported(
        "cute", "owned lane reduction has no proved complete per-lane restore"
    )


def _rereduce_restored_lane_markers(
    loop: ast.For,
    lane_var: str,
    markers: list[tuple[int, _LaneReduceMarker]],
    rename_groups: dict[str, str],
    thread_axis_names: dict[str, frozenset[int]],
    scalar_definitions: dict[str, ast.AST],
) -> list[ast.AST] | None:
    """Finalize the strided markers per lane and total the shares over the lanes.

    The loop runs whole, as the restore runs it (its carries, collectives
    and serial loops in place), but each marker's per-lane result is folded
    into a total the loop carries, and the body's tail -- every statement
    after the first marker, which must be lane-invariant once the results
    are final -- runs once after the loop on the totals, as the two-pass
    split runs its invariant tail (stores owner-guarded).  A pure assignment
    between the markers that reads only prefix values (the masked input of a
    second reduction of one accumulator under dynamic shapes, ``_mask_to_2 =
    row_sums if mask else -inf``) joins the prefix, so both reductions read
    inputs produced before the first marker.  ``None`` when the tail is not
    of that shape: a consumer varying with the lane (``out = row_sums *
    total[:, None]`` needs every lane's values after the total, which only
    the two-pass and stash lowerings provide), a carry update (its
    accumulation over the lanes would run once), a marker input produced
    after the first marker by a statement that cannot join the prefix, or a
    tail reading a prefix value no pure lane-invariant assignment re-derives
    after the loop.
    """
    from ...ast_read_writes import ReadWrites

    body: list[ast.AST] = list(loop.body)
    marker_by_index = dict(markers)
    if any(
        marker.owner_lane is None or not marker.strided_restore
        for marker in marker_by_index.values()
    ):
        return None

    def canonical(names: Iterable[str]) -> set[str]:
        return {rename_groups.get(name, name) for name in names}

    first = min(marker_by_index)
    results = {marker.result_var for marker in marker_by_index.values()}
    hoisted = _prefix_only_statements_between_markers(
        body, marker_by_index, canonical, results
    )
    for index, marker in markers:
        produced_between = {
            name
            for between in range(first, index)
            if between not in marker_by_index and between not in hoisted
            for name in ReadWrites.from_ast(body[between]).writes
        }
        if marker.input_name in results or (
            canonical({marker.input_name}) & canonical(produced_between)
        ):
            return None
    non_markers = [
        stmt for index, stmt in enumerate(body) if index not in marker_by_index
    ]
    varying = _lane_varying_names(non_markers, lane_var, rename_groups)

    def is_varying(stmt: ast.AST) -> bool:
        rw = ReadWrites.from_ast(stmt)
        reads = canonical(rw.reads)
        writes = canonical(rw.writes)
        return lane_var in reads or bool(reads & varying) or bool(writes & varying)

    effects = _ordered_block_reads_writes(cast("list[ast.stmt]", body))
    carried = (
        canonical(effects.reads_before_write) & canonical(effects.may_writes)
    ) - {lane_var}
    tail = [
        body[index]
        for index in range(first, len(body))
        if index not in marker_by_index and index not in hoisted
    ]
    tail_reads: set[str] = set()
    for stmt in tail:
        rw = ReadWrites.from_ast(stmt)
        if is_varying(stmt) or (canonical(rw.reads) | canonical(rw.writes)) & carried:
            return None
        tail_reads |= set(rw.reads)
    prefix = [*body[:first], *(body[index] for index in sorted(hoisted))]
    rederived_indices, _ = _backward_slice(prefix, tail_reads - results, rename_groups)
    rederived = [prefix[index] for index in rederived_indices]
    for stmt in rederived:
        rw = ReadWrites.from_ast(stmt)
        if (
            is_varying(stmt)
            or (canonical(rw.reads) | canonical(rw.writes)) & carried
            or not _is_proven_relocatable_assignment(stmt, allow_load=False)
        ):
            return None

    totals: list[ast.AST] = []
    loop_body: list[ast.AST] = list(prefix)
    finalized: list[ast.AST] = []
    for index in range(first, len(body)):
        marker = marker_by_index.get(index)
        if marker is None:
            continue
        share = f"{marker.result_var}_lane_share"
        total = f"{marker.result_var}_lane_total"
        totals.append(statement_from_string(f"{total} = {marker.identity_expr}"))
        # The per-lane finalize of the restore, assigned to the share instead
        # of the result (the wrap, a cast or reshape, is applied to the total).
        per_lane = dataclasses.replace(
            marker, result_var=share, wrap_template=HELION_FINALIZED
        )
        loop_body.extend(_finalize_lane_reduce_marker(per_lane, marker.input_name))
        loop_body.append(
            statement_from_string(f"{total} = {marker.accumulate_expr(total, share)}")
        )
        finalized.append(
            statement_from_string(
                f"{marker.result_var} = {marker.finalize_expr(total)}"
            )
        )
    result: list[ast.AST] = [*totals, _clone_lane_loop_with_body(loop, loop_body)]
    result.extend(finalized)
    result.extend(deep_clone(stmt) for stmt in rederived)
    marker_dependencies = [
        (marker, _forward_live_names(body, {marker.result_var}))
        for _, marker in markers
    ]
    thread_axes_before, scalar_defs_before = _statement_provenance_before(
        body, thread_axis_names, scalar_definitions, rename_groups
    )
    for stmt in tail:
        facts = (
            markers,
            marker_dependencies,
            thread_axes_before.get(id(stmt), thread_axis_names),
            scalar_defs_before.get(id(stmt), {}),
        )
        nest = _guard_loop_stores(stmt, *facts)
        if nest is not None:
            result.append(nest)
            continue
        owner_exprs = _lane_reduction_owner_exprs_for_statement(stmt, *facts)
        if owner_exprs:
            predicate = " and ".join(f"({owner_expr})" for owner_expr in owner_exprs)
            stmt = _guard_stmt_with_owner(stmt, [predicate])
        result.append(stmt)
    return result


def _prefix_only_statements_between_markers(
    body: Sequence[ast.AST],
    marker_by_index: Mapping[int, _LaneReduceMarker],
    canonical: Callable[[Iterable[str]], set[str]],
    results: set[str],
) -> set[int]:
    """Indices of the statements between the markers that may join the prefix.

    A statement moves before the first marker when it is a pure assignment
    (:func:`_is_proven_relocatable_assignment` without loads) that reads no
    marker result and nothing a statement staying between the markers
    writes, and writes nothing such a statement reads or writes; the
    statements that stay keep their order, so each decision only compares
    against the markers and the stayers before it.
    """
    from ...ast_read_writes import ReadWrites

    first, last = min(marker_by_index), max(marker_by_index)
    hoisted: set[int] = set()
    staying_reads: set[str] = set()
    staying_writes: set[str] = canonical(results)
    for index in range(first, last + 1):
        stmt = body[index]
        rw = ReadWrites.from_ast(stmt)
        reads, writes = canonical(rw.reads), canonical(rw.writes)
        if (
            index not in marker_by_index
            and _is_proven_relocatable_assignment(stmt, allow_load=False)
            and not reads & staying_writes
            and not writes & (staying_reads | staying_writes)
        ):
            hoisted.add(index)
            continue
        staying_reads |= reads
        staying_writes |= writes
    return hoisted


def _restore_per_lane_markers(
    loop: ast.For,
    markers: list[tuple[int, _LaneReduceMarker]],
    rename_groups: Mapping[str, str] | None = None,
    *,
    lane_var: str | None = None,
) -> ast.For:
    """Keep the lane loop whole when a two-pass split is unsafe.

    A carry or unduplicatable producer explains why a split is unsafe, not why
    its reduction can be omitted. A legacy marker's input is finalized in
    place. A production marker denotes a full reduction over the owning serial
    lane and physical thread group, which a raw per-lane input cannot complete
    -- except for a ``strided_restore`` marker whose loop body kept the
    per-element strided semantics and whose result feeds lane carries only
    (:func:`_restored_marker_consumers_are_lane_carries`: a sum or product
    update, a running max or min): finalizing this lane's raw input across
    the thread group (the strided form the split was going to replace)
    yields the lane's share, and the carry accumulates the shares of every
    lane into the reduction over the tile.  Any other consumer of a strided
    marker would read one lane's share (a stored total, a product with the
    per-lane values, an atomic add of the total), so such a marker is
    declined here; :func:`_restore_lane_markers` totals the shares across
    the lanes for a lane-invariant tail instead.  The interchange proof removes its
    already-materialized marker consumers separately.

    ``loop`` is the lane loop itself, or (``lane_var`` given) a serial loop
    nested in the lane loop ``lane_var`` whose body holds the markers.
    """
    body = list(loop.body)
    if lane_var is None:
        assert isinstance(loop.target, ast.Name)
        lane_var = loop.target.id
    if any(
        marker.owner_lane is not None
        and (
            not marker.strided_restore
            or not _restored_marker_consumers_are_lane_carries(
                body, marker, lane_var, rename_groups
            )
        )
        for _, marker in markers
    ):
        raise exc.BackendUnsupported(
            "cute", "owned lane reduction has no proved complete per-lane restore"
        )
    for idx, m in sorted(markers, key=operator.itemgetter(0), reverse=True):
        if m.owner_lane is None:
            body[idx] = statement_from_string(
                f"{m.result_var} = {m.finalize_expr(m.input_name)}"
            )
        else:
            body[idx : idx + 1] = cast(
                "list[ast.stmt]", _finalize_lane_reduce_marker(m, m.input_name)
            )
    loop.body = body
    return loop


_UNDUPLICATABLE_CALLS = (
    "_cute_grouped_reduce_shared_two_stage",
    "_cute_grouped_reduce_shared_tree",
    "_cute_grouped_reduce_warp",
    "cute.gemm",
    "warp_reduction",
)


def _contains_unduplicatable_op(stmt: ast.AST) -> bool:
    """Return True when ``stmt`` (or any nested statement) contains a matmul /
    collective whose shared-memory side effects make it unsafe to re-run in a
    second lane pass."""
    src = ast.unparse(stmt)
    return any(call in src for call in _UNDUPLICATABLE_CALLS)


def _is_fold_dot_assignment(stmt: ast.AST) -> bool:
    """``name = _cute_fold_dot(...)``: a stash-worthy pure per-lane value."""
    return (
        assigned_name(stmt) is not None
        and isinstance(stmt, ast.Assign)
        and isinstance(stmt.value, ast.Call)
        and call_path_str(stmt.value.func) == _FOLD_DOT_HELPER
    )


def _lane_split_reorders_aliasing_memory(
    body: list[ast.AST],
    markers: list[tuple[int, _LaneReduceMarker]],
    proven_disjoint_tensor_pairs: set[frozenset[str]],
    lane_var: str,
    lane_extent: int | None,
    proven_tensor_stride_values: dict[tuple[str, int], int],
    *,
    additional_inputs: list[tuple[int, str]] | None = None,
    rename_groups: Mapping[str, str] | None = None,
) -> bool:
    """Whether splitting the repeated lane loop can reorder an aliasing write.

    A multi-pass lane split runs a store in one pass only: the last one, or
    under ``cute_accumulate_stores`` an accumulation pass for a store that
    reads no reduction (``_accumulate_pass_stores``, which checks its own
    aliasing), so it omits the rest from the accumulation passes.  Writes
    on either side of a producer load are barriers: a lexically later write
    executes before the next iteration's load.  The narrow exception is a later
    exact load/store pair with the same injective lane mapping.  Distinct
    generated tensor names do not establish disjointness because two user
    arguments may be the same tensor or overlapping views.
    """
    from ...ast_read_writes import ReadWrites
    from ..fuse_two_pass_loads import _contains_arch_attribute
    from ..fuse_two_pass_loads import _is_store_call
    from ..fuse_two_pass_loads import _store_tensor_roots
    from ..fuse_two_pass_loads import _tensor_arg_roots
    from ..persistent_branch_vec import _definition_snapshots
    from ..persistent_branch_vec import _generated_access_pointer
    from ..persistent_branch_vec import _lane_accesses_are_iteration_independent
    from ..persistent_branch_vec import _memory_load_calls

    tensor_names = {
        node.value.id
        for stmt in body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Attribute)
        and node.attr == "iterator"
        and isinstance(node.value, ast.Name)
    }

    writes: list[tuple[int, ast.Call, frozenset[str] | None]] = []
    for write_index, stmt in enumerate(body):
        for call in (
            node
            for node in ast.walk(stmt)
            if isinstance(node, ast.Call) and _is_store_call(node)
        ):
            writes.append((write_index, call, _store_tensor_roots(call, tensor_names)))
    if not writes:
        # Without a write in the body the split has nothing to reorder, so a
        # load whose address is not visible below is no reason to refuse it.
        return False

    address_snapshots: dict[frozenset[str], list[dict[str, ast.expr]] | None] = {}
    definitely_written: set[str] = set()
    live_in: set[str] = set()
    may_writes: set[str] = set()
    for statement in body:
        effects = ReadWrites.from_ast(statement)
        live_in.update(set(effects.reads) - definitely_written - {lane_var})
        may_writes.update(effects.writes)
        if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            definitely_written.update(effects.writes)
    loop_carried_names = live_in & may_writes

    inputs = [(index, marker.input_name) for index, marker in markers]
    inputs.extend(additional_inputs or ())
    for input_index, input_name in inputs:
        stage_indices, _ = _backward_slice(
            body[:input_index], {input_name}, rename_groups
        )
        for load_index in stage_indices:
            for load_call in _memory_load_calls(body[load_index]):
                load_marker = (
                    isinstance(load_call.func, ast.Name)
                    and load_call.func.id == "_helion_persistent_branch_vec_load"
                    and len(load_call.args) == 6
                )
                if load_marker:
                    pointer = load_call.args[4]
                else:
                    load_access = _generated_access_pointer(load_call)
                    func = load_call.func
                    if load_access is not None:
                        pointer = load_access[0]
                    elif isinstance(func, ast.Attribute) and not (
                        load_call.args and _contains_arch_attribute(func.value)
                    ):
                        pointer = func.value
                    else:
                        # A byte-packed word load or an unknown helper: the
                        # element count is not visible, so no reordering.
                        return True
                load_roots = _tensor_arg_roots(pointer, tensor_names)
                for write_index, store_call, write_roots in writes:
                    if not tensor_roots_may_alias(
                        write_roots, load_roots, proven_disjoint_tensor_pairs
                    ):
                        continue
                    if _is_persistent_branch_vec_store(store_call):
                        store_pointer: ast.AST | None = store_call.args[3]
                    else:
                        store_access = _generated_access_pointer(store_call)
                        store_pointer = (
                            None if store_access is None else store_access[0]
                        )
                    if write_index <= load_index or store_pointer is None:
                        return True
                    # Freeze only the two addresses and their complete
                    # dependency closure. Large value arithmetic cannot
                    # invalidate an otherwise compact address proof.
                    address_names = frozenset(
                        ReadWrites.from_ast(pointer).reads
                        | ReadWrites.from_ast(store_pointer).reads
                    )
                    if address_names not in address_snapshots:
                        address_snapshots[address_names] = _definition_snapshots(
                            cast("list[ast.stmt]", body),
                            required_names=set(address_names),
                        )
                    definition_snapshots = address_snapshots[address_names]
                    if definition_snapshots is None:
                        return True
                    unstable_address_names = set(loop_carried_names)
                    for crossed_statement in body[load_index + 1 : write_index + 1]:
                        unstable_address_names.update(
                            ReadWrites.from_ast(crossed_statement).writes
                        )
                    # A write before this producer load is an intra-iteration
                    # dependence and cannot move. A later exact store may cross
                    # the loop backedge only when both accesses have the same
                    # injective lane mapping.
                    if _lane_accesses_are_iteration_independent(
                        load_call,
                        store_call,
                        lane_var=lane_var,
                        lane_extent=lane_extent,
                        load_definitions=definition_snapshots[load_index],
                        store_definitions=definition_snapshots[write_index],
                        proven_tensor_stride_values=proven_tensor_stride_values,
                        loop_carried_names=unstable_address_names,
                    ):
                        continue
                    return True
    return False


def _reduces_a_stored_element(
    body: Sequence[ast.AST],
    markers: Iterable[tuple[int, _LaneReduceMarker]],
    tensors: Mapping[str, frozenset[str] | None],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    rename_groups: Mapping[str, str],
) -> bool:
    """Whether a reduction of ``body`` needs an element that is read by a subscript of
    its tensor, as a gather does, behind a statement that may have stored it.

    A fold runs no store and would find the element from before.
    ``_lane_split_reorders_aliasing_memory`` answers this for ``.load()`` and the
    packet loads, whose addresses it can compare.
    """
    for marker_index, marker in markers:
        ahead = list(body[:marker_index])
        producers, _ = _backward_slice(ahead, {marker.input_name}, rename_groups)
        written: list[frozenset[str] | None] = []
        for index, statement in enumerate(ahead):
            written += _written_tensors(statement, tensors)
            if index in producers and any(
                tensor_roots_may_alias(roots, other, proven_disjoint_tensor_pairs)
                for roots in _subscripted_tensors(statement, tensors)
                for other in written
            ):
                return True
    return False


# The most values per thread a lane split's stash of its consume pass's
# inputs keeps (_stash_lane_frontier()): lanes times stashed values (a 64-bit
# value takes two registers).
_MAX_FRONTIER_STASH_VALUES = 32


def _reloads_in_registers(lane_var: str) -> bool:
    """Whether the config keeps a reduction's re-read values in registers
    (``cute_reduction_reloads`` "register" or "register_prefetch" for one of
    its reductions).  Not those of a row that is scanned in several rounds
    (``cute/packet_scans.py``): its lanes ``lane_var`` get a loop that is none at
    trace time."""
    if not CompileEnvironment.has_current():
        return False
    try:
        fn = DeviceFunction.current()
    except NoCurrentFunction:
        return False
    scanned = fn.cute_state.lanes.packet_scan_rows.get(lane_var)
    if scanned is not None and scanned.rounds > 1:
        return False
    return any(
        mode in ("register", "register_prefetch")
        for mode in _reload_modes(fn, CompileEnvironment.current()).values()
    )


def _stash_lane_frontier(
    loop: ast.For,
    lane_var: str,
    phase2_body: list[ast.AST],
    reruns: list[bool],
    varying_tail_indices: list[int],
    lane_varying_tail: list[ast.AST],
    accumulate_body: list[ast.AST],
    rename_groups: Mapping[str, str],
) -> tuple[list[ast.AST], list[ast.AST], list[ast.AST]] | None:
    """The consume pass of a trace-time unrolled lane split reading the
    accumulate pass's values instead of rerunning their producers: the
    values the pass's own statements read of those producers (its
    frontier), each kept per lane in a trace-time list that the accumulate
    pass appends to and the consume pass indexes by lane.  Returns the
    lists' initializers, the accumulate body with the appends and the
    consume body (the frontier's reads, then the pass's own statements),
    or None when the loop is not unrolled at trace time, the frontier is
    empty or not plain assignments, or it would hold more than
    _MAX_FRONTIER_STASH_VALUES values per thread.

    A softmax backward reran, for each of its 4 lanes in the consume pass,
    the row's gathers, exp and division that produce the two values the
    pass reads:
        v_24 = v_23 / tmp34                  # exp(...) / sum, both passes
        v_25 = v_1 * v_24
        ...
        v_27 = cute.math.fma(-v_24, tmp39, v_25)
    and now reads them, v_24 = v_24_lane_stash[synthetic_lane_3]: 30.4 ->
    23.6 us on a [32, 16, 128, 128] attention-mask softmax backward (GB300)."""
    extent = _static_lane_loop_extent(loop)
    if extent is None or not _is_constexpr_lane_iter(loop):
        return None
    canonical = lambda names: {rename_groups.get(n, n) for n in names}  # noqa: E731
    read_by_pass: set[str] = set()
    for rerun, statement in zip(reruns, lane_varying_tail, strict=True):
        if not rerun:
            read_by_pass |= canonical(ReadWrites.from_ast(statement).reads)
    frontier: list[tuple[int, str]] = []
    for rerun, index in zip(reruns, varying_tail_indices, strict=True):
        if not rerun:
            continue
        statement = phase2_body[index]
        writes = canonical(ReadWrites.from_ast(statement).writes)
        if not writes & read_by_pass:
            continue
        name = assigned_name(statement)
        # (a name assigned twice, ``v = exp(x); v = v * 2``, would append to
        # its stash twice per lane, and the consume pass would read another
        # lane's value)
        if name is None or any(name == kept for _, kept in frontier):
            return None
        frontier.append((index, name))
    if not frontier or extent * len(frontier) > _MAX_FRONTIER_STASH_VALUES:
        return None
    stashes = {name: f"{name}_lane_stash" for _, name in frontier}
    prefix: list[ast.AST] = [
        statement_from_string(f"{stash} = []") for stash in stashes.values()
    ]
    sources = {id(phase2_body[index]): name for index, name in frontier}
    accumulate: list[ast.AST] = []
    for statement in accumulate_body:
        accumulate.append(statement)
        if (name := sources.get(id(statement))) is not None:
            accumulate.append(statement_from_string(f"{stashes[name]}.append({name})"))
    if sum(1 for statement in accumulate_body if id(statement) in sources) != len(
        frontier
    ):
        return None
    consume: list[ast.AST] = [
        statement_from_string(f"{name} = {stashes[name]}[{lane_var}]")
        for _, name in frontier
    ]
    consume.extend(
        statement
        for rerun, statement in zip(reruns, lane_varying_tail, strict=True)
        if not rerun
    )
    return prefix, accumulate, consume


def _lane_invariant_producers(
    body: list[ast.AST],
    phase1_indices: Sequence[int],
    lane_var: str,
    rename_groups: Mapping[str, str],
) -> set[int]:
    """The indices among ``phase1_indices`` (the producers of a lane
    split's reduction inputs) of the plain assignments that read no lane,
    directly or through another producer, and only load or compute: those
    the split runs once ahead of its accumulate pass.

    A producer that reads what a producer staying in the loop writes stays
    too: of

        doc = _cute_scalar_policy_load(seeds.iterator + base, ...)  # not relocatable
        y = doc + cutlass.Int64(1)
        v = cute.arch.load(x.iterator + lane) * cutlass.Float32(y)

    ``y`` reads no lane, but hoisted ahead of the loop it would read ``doc``
    before the loop assigns it (a NameError at trace time, or an earlier
    value of ``doc``).  So does one that writes what a statement staying in
    the loop writes, or what a statement before it reads: of

        s = cutlass.Float32(0.0)
        for j in cutlass.range(k):  # stays
            s = s + cutlass.Float32((w.iterator + j).load())
        v = cute.arch.load(x.iterator + lane) * s

    the reset, hoisted, would run once and lane k would read k + 1 sums."""
    producers = [body[index] for index in phase1_indices]
    varying = _lane_varying_names(producers, lane_var, rename_groups)

    def canonical(names: Iterable[str]) -> set[str]:
        return {rename_groups.get(name, name) for name in names}

    hoisted = {
        index
        for index in phase1_indices
        if not _is_lane_varying_statement(body[index], lane_var, varying, rename_groups)
        and _is_proven_relocatable_assignment(body[index], allow_load=True)
    }
    accesses = [ReadWrites.from_ast(statement) for statement in body]
    while True:
        staying = set().union(
            *(
                canonical(access.writes)
                for index, access in enumerate(accesses)
                if index not in hoisted
            )
        )
        dropped = set()
        for index in hoisted:
            writes = canonical(accesses[index].writes)
            if (
                canonical(accesses[index].reads) & staying
                or writes & staying
                or any(writes & canonical(access.reads) for access in accesses[:index])
            ):
                dropped.add(index)
        if not dropped:
            return hoisted
        hoisted -= dropped


def _live_phase2_indices(body: list[ast.AST]) -> set[int]:
    """Indices of statements in ``body`` that contribute to a side effect
    (directly, or by feeding a later side-effecting statement)."""
    from ...ast_read_writes import ReadWrites

    needed_names: set[str] = set()
    keep: set[int] = set()
    for idx in range(len(body) - 1, -1, -1):
        stmt = body[idx]
        rw = ReadWrites.from_ast(stmt)
        writes = set(rw.writes)
        if _has_side_effect(stmt) or (writes & needed_names):
            keep.add(idx)
            needed_names |= set(rw.reads)
    return keep


def _lane_varying_names(
    body: list[ast.AST],
    lane_var: str,
    rename_groups: Mapping[str, str] | None = None,
    *,
    beside: bool = False,
) -> set[str]:
    """Names whose values (transitively) depend on the lane var within ``body``.

    Names are compared through ``rename_groups`` and returned under their
    canonical spelling: a carried value a lane-varying statement rewrites
    under its loop-output name (``v_8`` for ``acc``) is lane-varying under
    every spelling, so its initializer ``acc = 0`` is one of its lane-varying
    writes and runs in every pass of a lane split.

    ``beside`` adds the names that a statement writes beside such a name.  It
    runs once per lane for that name (``_is_lane_varying_statement``), so a
    loop that also accumulates a value that is the same for every lane has to
    start from the initializer in each.
    """
    renames = rename_groups or {}

    def canonical(names: Iterable[str]) -> set[str]:
        return {renames.get(name, name) for name in names}

    varying = {lane_var}
    changed = True
    while changed:
        changed = False
        for stmt in body:
            rw = ReadWrites.from_ast(stmt)
            if canonical((*rw.reads, *rw.writes) if beside else rw.reads) & varying:
                written = canonical(rw.writes) - varying
                if written:
                    varying |= written
                    changed = True
    varying.discard(lane_var)
    return varying


def _is_lane_varying_statement(
    stmt: ast.AST,
    lane_var: str,
    lane_varying: set[str],
    rename_groups: Mapping[str, str],
    bound: set[str] | None = None,
) -> bool:
    """Whether ``stmt`` runs once per lane: it reads the lane variable, or
    reads or binds one of the ``lane_varying`` names
    (``_lane_varying_names``), compared through ``rename_groups``.

    A statement that only binds one counts: the initializer of a value a
    loop accumulates per lane (``total = 0.0`` ahead of ``for k: total =
    total + load``) reads no lane value, and run once ahead of the lanes it
    leaves every lane after the first adding to the lane before it.
    ``bound`` narrows the names whose binding counts (all of them by
    default) to those the caller's lanes read.
    """
    effects = ReadWrites.from_ast(stmt)
    reads = {rename_groups.get(name, name) for name in effects.reads}
    writes = {rename_groups.get(name, name) for name in effects.writes}
    return (
        lane_var in reads
        or bool(reads & lane_varying)
        or bool(writes & (lane_varying if bound is None else bound))
    )


def _is_serial_for(stmt: ast.AST) -> bool:
    """Return True when ``stmt`` is an ordinary serial ``for`` loop (a device
    serial loop), NOT a per-thread lane loop.

    A ``cutlass.range_constexpr`` unroll (the constexpr vector lane of a
    ``cute_vector_widths`` partition) is a lane dimension as well, never a
    serial device loop, so markers nested in it are left to the lane split.
    """
    return (
        isinstance(stmt, ast.For)
        and getattr(stmt, HELION_LANE_LOOP_VAR_ATTR, None) is None
        and not _is_constexpr_lane_iter(stmt)
    )


def _forward_live_names(
    body: list[ast.AST],
    roots: set[str],
    rename_groups: Mapping[str, str] | None = None,
) -> set[str]:
    """Names produced by the forward slice that (transitively) consumes any
    name in ``roots`` within ``body``, compared through ``rename_groups``
    (canonical names, see ``_backward_slice``) when given."""
    from ...ast_read_writes import ReadWrites

    renames = rename_groups or {}
    tainted = {renames.get(name, name) for name in roots}
    changed = True
    while changed:
        changed = False
        for stmt in body:
            rw = ReadWrites.from_ast(stmt)
            if {renames.get(name, name) for name in rw.reads} & tainted:
                for write in rw.writes:
                    name = renames.get(write, write)
                    if name not in tainted:
                        tainted.add(name)
                        changed = True
    return tainted


def _rebound_names(stmt: ast.AST) -> set[str]:
    """The names a plain assignment binds: its ``Name`` targets, those of a
    tuple target included (``a, b = x, y``).  A subscript or attribute
    target binds none, and no other statement counts."""
    if not isinstance(stmt, ast.Assign):
        return set()
    return {name for target in stmt.targets for name in names_written(target)}


def _reductions_handed_on(
    serial_body: list[ast.AST],
    after: list[ast.AST],
    marker_results: set[str],
    rename_groups: Mapping[str, str],
) -> set[str]:
    """The names through which ``serial_body``, the body of a serial loop,
    hands a value computed from one of its lane reductions
    (``marker_results``) to its next iteration or to ``after``, the
    statements behind the loop.

    A statement that reads such a value passes it to every name of its
    ``ReadWrites.writes``: the names it binds and the thread-local storage
    it writes an element of (and whatever else that set names, such as a
    tensor written by subscript, which errs towards a refusal).  A plain
    assignment that reads none rebinds the names it binds
    (``_rebound_names``: ``mask = reduced > 0`` behind the statements that
    read ``mask`` hands nothing on when the body starts with ``mask = row <
    rows``), and a name is read from the iteration before only where no
    such assignment binds it first.  Names one pending rename merges
    (``rename_groups``) are one value.

    Thread-local storage is one value here, whose elements are not told
    apart: an element write neither rebinds it nor counts as written before
    a read, so storage that takes such a value and that the body reads
    anywhere counts as handed on, also where every iteration writes the
    element before reading it.
    """

    def canonical(names: Iterable[str]) -> set[str]:
        return {rename_groups.get(name, name) for name in names}

    results = canonical(marker_results)
    # At the end of an iteration; grows until the next iteration adds nothing.
    derived: set[str] = set()
    while True:
        live = set(derived)
        for stmt in serial_body:
            effects = ReadWrites.from_ast(stmt)
            written = canonical(effects.writes)
            if written & results or canonical(effects.reads) & live:
                live |= written
            else:
                live -= canonical(_rebound_names(stmt))
        if live == derived:
            break
        derived = live
    return derived & (
        exposed_reads(serial_body, renames=rename_groups, defines=_rebound_names)
        | exposed_reads(after, renames=rename_groups, defines=_rebound_names)
    )


def interchange_lane_outside_serial_reductions(
    body: list[ast.AST],
    *,
    proven_disjoint_tensor_pairs: set[frozenset[str]] | None = None,
    protected_names: set[str] | None = None,
    proven_tensor_stride_values: Mapping[tuple[str, int], int] | None = None,
    range_facts: SerialRangeFacts | None = None,
    rename_groups: Mapping[str, str] | None = None,
    new_var: Callable[[str], str] | None = None,
    proven_int32_names: frozenset[str] = frozenset(),
) -> list[ast.AST]:
    """Interchange a ``for LANE: ... for MB: ...`` nest whose inner serial loop
    contains ``_helion_lane_reduce`` markers.

    layer_norm_bwd / rms_norm_bwd compute, inside a serial ``mb`` loop, BOTH a
    per-feature accumulator that must keep the lane loop OUTSIDE the ``mb`` loop
    (``grad_w_acc += ...``) AND a feature reduction whose result is broadcast
    back into a per-row store (``grad_x``), which needs every lane summed *per*
    ``mb`` iteration (lane INSIDE ``mb``). A single lane loop cannot satisfy
    both nestings, so emit two specialized loop nests:

    * Nest B (grad_w): the original ``for LANE: ... for MB: ...`` loop. Remove
      reduction-consuming stores and their dead producers when exact overwrite
      coverage is proven. The nest is declined when it is not
      (``overwrites_later_first_pass_write``), or when a load of Nest B left
      behind would read what such a store wrote (an in-place update,
      ``drop_read_back_partial_stores``). A reduction-consuming atomic
      is always removed (Nest A applies the full reduction once; the lanes'
      partials must not be added on top), and the nest is declined when it
      cannot be, or when a load of Nest B after the lane prefix may read
      what it updates (``decline_stale_reads``); Nest B itself goes when that
      leaves it empty.
    * Nest A (grad_x): a ``for MB: ... for LANE: ...`` loop carrying only the
      lane reduction and its broadcast consumer. Its inner lane loop still holds
      the markers so the subsequent ``split_lane_loop_reductions`` pass produces
      the per-``mb`` accumulate -> warp-combine -> consume structure. The nest
      is declined when Nest A would need a lane-varying value its ``mb`` loop
      carries from one iteration to the next (a lane's running total the
      consumer stores), which Nest A's order would carry from lane to lane.

    Neither nest can keep a value computed from a lane reduction that the
    ``mb`` loop hands on, to its next iteration or to the statements behind
    it in the lane loop (the column sums of centered rows,
    ``_reductions_handed_on``): Nest B computes it from each lane's partial
    reduction and Nest A has no lane to carry it in, so such a nest is
    declined as well.

    Nest A runs the lane-invariant statements it keeps ahead of its lanes
    and reruns the lane prefix's per-lane statements in every ``mb``
    iteration.  A statement that binds a lane-varying name Nest A reads is
    per-lane like one that reads one (an accumulator's initializer).  The
    nest is declined when a per-lane statement binds a lane-invariant name
    as well that another statement of Nest A uses, or when a lane-invariant
    assignment would run ahead of a per-lane prefix statement that uses the
    name it binds.

    Names one pending codegen rename merges (``rename_groups``, each name's
    shared name) are one variable there: ``v_27 = scale_copy * 2.0``, which
    the loop's carry renames to ``scale``, updates ``scale``.

    A trace-time vector lane loop (``cutlass.range_constexpr``) whose two
    nests are declined becomes one nest instead when its lanes can carry
    their values through the serial loop (``_lane_carry_nest``, which names
    its carry variables with ``new_var``).

    Returns ``body`` unchanged when no such pattern is present.
    """
    from ..interchanged_store_dce import update_proven_int32_names

    new_body: list[ast.AST] = []
    int32_names = set(proven_int32_names)
    for index, stmt in enumerate(body):
        replaced = _interchange_stmt(
            stmt,
            proven_disjoint_tensor_pairs or set(),
            protected_names or set(),
            proven_tensor_stride_values or {},
            range_facts,
            rename_groups or {},
            new_var,
            frozenset(int32_names),
        )
        new_body.extend(replaced)
        if index + 1 == len(body):
            break
        for out_stmt in replaced:
            update_proven_int32_names(out_stmt, int32_names)
    return new_body


def _interchange_stmt(
    stmt: ast.AST,
    proven_disjoint_tensor_pairs: set[frozenset[str]],
    protected_names: set[str],
    proven_tensor_stride_values: Mapping[tuple[str, int], int],
    range_facts: SerialRangeFacts | None,
    rename_groups: Mapping[str, str],
    new_var: Callable[[str], str] | None,
    proven_int32_names: frozenset[str] = frozenset(),
) -> list[ast.AST]:
    from ..interchanged_store_dce import _range_iter_is_int32

    child_int32 = set(proven_int32_names)
    orelse_int32 = proven_int32_names
    if isinstance(stmt, (ast.For, ast.While)):
        # A loop body may rebind a pre-loop name to a wider type on a later
        # iteration or before entering its ``else`` clause, so drop every name
        # written inside the loop before entering ``body`` or ``orelse``; keep
        # a dynamic ``range`` loop's own target in ``body`` when not overwritten.
        body_writes = set().union(*(_binding_write_roots(s) for s in stmt.body))
        child_int32.difference_update(body_writes)
        if isinstance(stmt, ast.For):
            child_int32.difference_update(_binding_write_roots(stmt.target))
            orelse_int32 = frozenset(child_int32)
            if (
                isinstance(stmt.target, ast.Name)
                and _range_iter_is_int32(stmt.iter, proven_int32_names)
                and stmt.target.id not in body_writes
            ):
                child_int32.add(stmt.target.id)
        else:
            orelse_int32 = frozenset(child_int32)
    for field in ("body", "orelse", "finalbody"):
        old = getattr(stmt, field, None)
        if isinstance(old, list) and all(isinstance(s, ast.stmt) for s in old):
            if field == "body":
                branch_int32 = frozenset(child_int32)
            elif field == "orelse":
                branch_int32 = orelse_int32
            else:
                branch_int32 = proven_int32_names
            setattr(
                stmt,
                field,
                interchange_lane_outside_serial_reductions(
                    old,
                    proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
                    protected_names=protected_names,
                    proven_tensor_stride_values=proven_tensor_stride_values,
                    range_facts=range_facts,
                    rename_groups=rename_groups,
                    new_var=new_var,
                    proven_int32_names=branch_int32,
                ),
            )
    lane_var = getattr(stmt, HELION_LANE_LOOP_VAR_ATTR, None)
    if (
        lane_var is None
        or not isinstance(stmt, ast.For)
        or not isinstance(stmt.target, ast.Name)
        or stmt.target.id != lane_var
    ):
        return [stmt]
    trips = getattr(stmt, HELION_TILE_TRIP_NEST_ATTR, None)
    if trips is not None:
        # The reductions of this lane sit in the rows of a serial loop's
        # tile (``tile_trips.py``): the two nests have no form for it.
        delattr(stmt, HELION_TILE_TRIP_NEST_ATTR)
        nest = _lane_carry_trip_nest(
            stmt,
            lane_var,
            trips,
            proven_disjoint_tensor_pairs,
            protected_names,
            proven_tensor_stride_values,
            range_facts,
            rename_groups,
            new_var,
            proven_int32_names,
        )
        if not isinstance(nest, list):
            raise exc.BackendUnsupported(
                "cute",
                f"{NESTED_OWNER_REFUSAL}; its lanes cannot carry their values "
                "through the rows of the tile in one nest either: "
                f"{nest or 'the nest has no such values'}",
            )
        return nest
    # The two nests rebind the bodies of the lane loop and of its serial loop
    # (pruned first-pass statements, restored markers) and mutate no
    # statement: these lists are the nest as it stood, should they decline.
    bodies = [
        (node, list(node.body))
        for node in (stmt, *stmt.body)
        if isinstance(node, ast.For)
    ]
    try:
        return _interchange_one_lane_loop(
            stmt,
            lane_var,
            proven_disjoint_tensor_pairs,
            protected_names,
            proven_tensor_stride_values,
            range_facts,
            rename_groups,
        )
    except RegisterTileUnsupported:
        raise
    except exc.BackendUnsupported as refusal:
        for node, statements in bodies:
            node.body = statements
        nest = _lane_carry_nest(
            stmt,
            lane_var,
            proven_disjoint_tensor_pairs,
            protected_names,
            proven_tensor_stride_values,
            range_facts,
            rename_groups,
            new_var,
            proven_int32_names=proven_int32_names,
        )
        if nest is None:
            raise
        if isinstance(nest, str):
            detail = str(refusal)[: refusal.base_msg_len].partition(": ")[2]
            raise exc.BackendUnsupported(
                "cute",
                f"{detail}; its lanes cannot carry their values through the "
                f"serial loop in one nest either: {nest}",
            ) from refusal
        return nest


def _flatten_vector_reduction_lane(
    loop: ast.For, vector_loop: ast.For, lane_var: str
) -> ast.For:
    """Restore one complete scalar domain before the ordinary reduction split.

    The strategy records this ownership when it emits the reduction marker.
    Flattening preserves the original (outer, vector) visitation order. Only
    pure coordinate preparation and proved read-only packet loads may move from
    once per outer lane to once per element. Stores, staging, and unproved
    carries must decline. The existing splitter still checks all
    producer/consumer aliasing.
    """
    from ...ast_read_writes import ReadWrites

    def unsupported() -> NoReturn:
        raise exc.BackendUnsupported(
            "cute", "vector lane reduction has no complete scalar ownership proof"
        )

    def extent(node: ast.For) -> int:
        call = node.iter
        if not (
            isinstance(call, ast.Call)
            and ast.unparse(call.func) in ("range", "cutlass.range_constexpr")
            and len(call.args) == 1
            and not call.keywords
            and isinstance(call.args[0], ast.Constant)
            and type(call.args[0].value) is int
            and call.args[0].value > 0
            and not node.orelse
        ):
            unsupported()
        return call.args[0].value

    outer_size, vector_size = extent(loop), extent(vector_loop)
    if not isinstance(vector_loop.target, ast.Name):
        unsupported()
    vector_var = vector_loop.target.id
    if vector_var == lane_var or loop.body[-1] is not vector_loop:
        unsupported()
    prefix = loop.body[:-1]
    body_rw = ReadWrites.from_list(vector_loop.body)
    body_writes = set(body_rw.writes) | set(body_rw.inplace_writes)
    prefix_writes = set(ReadWrites.from_list(prefix).writes)
    # A packet load may be replayed at each scalar coordinate only when the
    # complete element body is read-only. No store, atomic, synchronization,
    # unknown call, or vector-address mutation may cross the repeated read.
    readonly_body = all(
        assigned_name(statement) is not None
        and not _has_observable_memory_write(statement)
        and all(
            call_path_str(node.func) == "_helion_lane_reduce"
            or _is_proven_relocatable_call(node, allow_load=True)
            for node in ast.walk(statement)
            if isinstance(node, ast.Call)
        )
        for statement in vector_loop.body
    )

    def readonly_packet(statement: ast.AST) -> bool:
        if not readonly_body or not isinstance(statement, ast.Assign):
            return False
        call = statement.value
        if not (
            isinstance(call, ast.Call)
            and call_path_str(call.func) == "cute.arch.load"
            and len(call.args) == 2
            and not call.keywords
        ):
            return False
        dtype = call.args[1]
        if not (
            isinstance(dtype, ast.Call)
            and call_path_str(dtype.func) == "ir.VectorType.get"
            and len(dtype.args) == 2
            and not dtype.keywords
            and isinstance(dtype.args[0], ast.List)
            and len(dtype.args[0].elts) == 1
            and isinstance(dtype.args[0].elts[0], ast.Constant)
            and type(dtype.args[0].elts[0].value) is int
            and dtype.args[0].elts[0].value == vector_size
            and call_path_str(dtype.args[1])
            in {"cutlass.Uint16.mlir_type", "cutlass.Uint32.mlir_type"}
        ):
            return False
        return all(
            node is call
            or node is dtype
            or _is_proven_relocatable_call(node, allow_load=False)
            for node in ast.walk(statement)
            if isinstance(node, ast.Call)
        )

    prepared: set[str] = set()
    for statement in prefix:
        name = assigned_name(statement)
        packet = readonly_packet(statement)
        if (
            name is None
            or not (
                packet or _is_proven_relocatable_assignment(statement, allow_load=False)
            )
            or name in body_writes | prepared | {lane_var, vector_var}
            or any(
                isinstance(node, ast.Subscript)
                and not (
                    isinstance(node.value, ast.Call)
                    and ast.unparse(node.value.func)
                    in ("cute.arch.thread_idx", "cute.arch.block_idx")
                    or packet
                    and isinstance(node.value, ast.Attribute)
                    and node.value.attr == "stride"
                    and isinstance(node.value.value, ast.Attribute)
                    and node.value.value.attr == "layout"
                    and isinstance(node.value.value.value, ast.Name)
                    and isinstance(node.slice, ast.Constant)
                    and type(node.slice.value) is int
                    and node.slice.value >= 0
                )
                for node in ast.walk(statement)
            )
        ):
            unsupported()
        reads = set(ReadWrites.from_ast(statement).reads)
        # A prefix value cannot depend on state changed by an element, nor on
        # its own prior-iteration value. Earlier coordinate definitions are OK.
        if reads & (body_writes | (prefix_writes - prepared) | {vector_var}):
            unsupported()
        prepared.add(name)
    if body_writes & {lane_var, vector_var} or any(
        isinstance(
            node, (ast.Break, ast.Continue, ast.Return, ast.Yield, ast.While, ast.For)
        )
        for statement in vector_loop.body
        for node in ast.walk(statement)
    ):
        unsupported()
    for statement in vector_loop.body:
        marker = _is_lane_reduce_marker_assign(statement)
        if marker is not None and marker.owner_lane != lane_var:
            unsupported()

    class Coordinates(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if isinstance(node.ctx, ast.Load):
                if node.id == lane_var:
                    return expr_from_string(f"({lane_var} // {vector_size})")
                if node.id == vector_var:
                    return expr_from_string(f"({lane_var} % {vector_size})")
            return node

    flattened = [
        Coordinates().visit(deep_clone(statement))
        for statement in [*prefix, *vector_loop.body]
    ]
    return _create_lane_loop(lane_var, outer_size * vector_size, flattened)


def _without_access_regions(statement: ast.AST) -> ast.AST:
    """``statement``, with the access regions of its accesses dropped in
    place: pass it a copy.

    A region names the tile begins of the device loops around its access by
    the loop instance (``access_regions.tile_begin_symbol``), and the
    barrier pass cancels a begin two accesses share.  A copy placed in
    another loop over the same tiles would keep the original loop's begins,
    so ``x[..., tk.begin]`` in one loop and ``x[..., tk.begin + 1]`` in the
    other would look apart, though they meet across iterations.  Without
    regions the pass compares such a pair through the address maps.
    """
    for node in ast.walk(statement):
        vars(node).pop(HELION_ACCESS_REGIONS_ATTR, None)
    return statement


def _rerun_copy(statement: ast.AST) -> ast.AST:
    """A copy of a producer that another lane loop reruns beside the one
    holding it.

    The copy is a node of its own: later passes key facts by node identity
    and rewrite in place.  The accesses in a loop nested in the producer
    drop their regions (``_without_access_regions``), since the copy's loop
    runs apart from the original's: the original's tile begins would make
    accesses that meet across iterations look apart.
    """
    copy = deep_clone(statement)
    for node in ast.walk(copy):
        if _is_device_loop(node):
            _without_access_regions(node)
    return copy


def _lane_carry_nest(
    loop: ast.For,
    lane_var: str,
    proven_disjoint_tensor_pairs: set[frozenset[str]],
    protected_names: set[str],
    proven_tensor_stride_values: Mapping[tuple[str, int], int],
    range_facts: SerialRangeFacts | None,
    rename_groups: Mapping[str, str],
    new_var: Callable[[str], str] | None,
    trips: ast.For | None = None,
    memory_proven: bool = False,
    proven_int32_names: frozenset[str] = frozenset(),
) -> list[ast.AST] | str | None:
    """One loop nest for a trace-time vector lane loop that holds a serial
    loop with this lane's reduction markers and values each lane carries
    through it (the per-column partial sums of a mix-order reduction).

    ``for LANE in constexpr(V): PREFIX; for MB: BODY; SUFFIX`` becomes

        for LANE: PREFIX; inits.append(carried)
        carried_lane<l> = inits[l]                    # V values per name
        UNIFORM PREFIX
        for MB:
            HEAD
            for LANE: LANE PREFIX; carried = slots[LANE]; BODY; next.append(carried)
            carried_lane<l> = next[l]
        for LANE: LANE PREFIX; carried = slots[LANE]; SUFFIX

    The serial loop runs once, outside the lanes, so the two-pass lane split
    finalizes each iteration's reductions between the loads of all lanes and
    their consumers, where the two nests of the interchange walk the serial
    loop a second time per lane.  ``BODY`` and ``SUFFIX`` are the nest's own
    statements, each run once per lane and serial iteration as before, but
    for ``HEAD``: the serial body's relocatable assignments of a name bound
    once that read no value a lane has of its own (``lane_values``: the
    lane variable, the carried values and whatever is computed from them or
    bound beside a side effect), which run once per serial iteration ahead
    of the lanes, so both passes of the split name one row.  The prefix
    statements other than the carried values' initializers are rerun where a
    lane needs them (``_rerun_copy``), those reading no lane value once
    before the serial loop.  The hand-backs (``next.append``) are tagged
    ``HELION_LANE_CARRY_ATTR``. For independent reductions the split runs
    hand-backs that read no lane reduction, with the producers of their
    values, in its accumulate pass, and keeps hand-backs that read a
    finalized lane reduction in its consume pass. For dependent reductions
    all proven hand-backs run in the final consume pass.

    Returns ``None`` for any other shape, and the reason when the nest has
    carried values but the single nest is not proven to compute what the
    lane-major order does.  That takes:

    * straight-line lanes: no control transfer, nested lane loop,
      collective, impure inline assembly, thread-local storage write, or
      atomic (except a relaxed void ``cute.arch.atomic_add`` in the serial
      body whose target is disjoint from all loads and other writes), and
      a prefix of relocatable assignments (plus any dead pure expression
      statements, such as a zero-valued ``cutlass.Float32(0.0)`` left behind
      by shape queries, which are omitted from the reruns), those rerun among
      the lanes
      reading no name from outside them that the serial loop or the suffix
      binds, or that a prefix statement behind them binds, and the suffix
      binding no name of the prefix statements run once that it reads first;
    * scalars private to a lane: no name a lane reads before writing it is
      written in the lane loop (a value carried from lane to lane), and the
      serial range reads nothing the lanes vary or the loops write;
    * carried values (the names the serial body writes that it, or the
      suffix, may read first; names one pending rename merges,
      ``rename_groups``, are one value) that each have one initializer in
      the prefix, read by no other prefix statement, and only plain
      top-level assignments in the serial body;
    * reductions whose input no statement behind them binds again (the
      accumulate pass reads it behind the carried values' producers);
    * memory accesses the new order leaves alone
      (``serial_loop_outside_lanes_keeps_memory``).

    With ``trips`` the reductions sit one loop further in: ``trips`` is a
    serial loop of the serial body (the rows of its tile,
    ``tile_trips.py``).  The lanes then stay around ``trips`` in each
    iteration of the serial loop, for the caller to run this once more on;
    it has proven the memory accesses of both levels (``memory_proven``,
    ``_lane_carry_trip_nest``).
    """
    from ..interchanged_store_dce import atomic_write_calls
    from ..interchanged_store_dce import is_relaxed_void_atomic_add_stmt
    from ..interchanged_store_dce import serial_loop_outside_lanes_keeps_memory

    extent = _literal_lane_loop_extent(loop)
    if (
        not _is_constexpr_lane_iter(loop)
        or loop.orelse
        or extent is None
        or new_var is None
    ):
        return None
    name_var = new_var
    body: list[ast.AST] = list(loop.body)
    serial_indices = [
        index
        for index, stmt in enumerate(body)
        if isinstance(stmt, ast.For)
        and _is_serial_for(stmt)
        and (
            any(_is_lane_reduce_marker_assign(s) is not None for s in stmt.body)
            if trips is None
            else any(s is trips for s in stmt.body)
        )
    ]
    if len(serial_indices) != 1:
        return None
    mb_loop = cast("ast.For", body[serial_indices[0]])
    prefix = body[: serial_indices[0]]
    suffix = body[serial_indices[0] + 1 :]
    mb_body: list[ast.AST] = list(mb_loop.body)
    # The statements of the serial body one by one: those of ``trips`` stand
    # for it where a value's flow from statement to statement is read.
    mb_leaves: list[ast.AST] = [
        leaf
        for stmt in mb_body
        for leaf in (cast("ast.For", stmt).body if stmt is trips else [stmt])
    ]
    markers = [
        marker
        for stmt in mb_leaves
        if (marker := _is_lane_reduce_marker_assign(stmt)) is not None
    ]
    if (
        mb_loop.orelse
        or not isinstance(mb_loop.target, ast.Name)
        or any(marker.owner_lane not in (None, lane_var) for marker in markers)
        # A marker anywhere else is another nest's.
        or len(markers)
        != sum(
            isinstance(node, ast.Call)
            and call_path_str(node.func) == _HELION_LANE_REDUCE_MARKER
            for node in ast.walk(loop)
        )
    ):
        return None

    def canonical(names: Iterable[str]) -> set[str]:
        return {rename_groups.get(name, name) for name in names}

    # As for the two nests: a side effect of the serial body consumes a
    # reduction.
    reduced = _forward_live_names(
        mb_leaves, {marker.result_var for marker in markers}, rename_groups
    )
    if not any(
        _has_side_effect(stmt) and canonical(ReadWrites.from_ast(stmt).reads) & reduced
        for stmt in mb_leaves
    ):
        return None
    carried = sorted(
        canonical(ReadWrites.from_list(mb_body).writes)
        & (
            exposed_reads(mb_body, renames=rename_groups)
            | exposed_reads(suffix, renames=rename_groups)
        )
    )
    if not carried:
        # The nest is the lowering of lanes that carry values, and only such
        # kernels were measured with it: a serial loop that carries nothing
        # (rows reduced and stored, no partials) keeps the two nests'
        # refusal, though nothing below needs a carried value.
        return None

    statements = [*prefix, *mb_body, *suffix]
    if any(
        isinstance(
            node, (ast.Break, ast.Continue, ast.Return, ast.While, ast.Try, ast.With)
        )
        or getattr(node, HELION_LANE_LOOP_VAR_ATTR, None) is not None
        for stmt in statements
        for node in ast.walk(stmt)
    ):
        return "its lanes are not straight-line code"
    if (
        _has_impure_inline_asm(loop)
        or any(_contains_unduplicatable_op(stmt) for stmt in statements)
        or any(atomic_write_calls(stmt) for stmt in (*prefix, *suffix))
        or any(
            atomic_write_calls(stmt) and not is_relaxed_void_atomic_add_stmt(stmt)
            for stmt in mb_leaves
        )
    ):
        return "it holds an atomic, a collective or impure inline assembly"
    if ReadWrites.from_ast(loop).inplace_writes:
        return "it writes thread-local storage"

    def _is_dead_pure_expr(stmt: ast.AST) -> bool:
        if not isinstance(stmt, ast.Expr):
            return False
        rw = ReadWrites.from_ast(stmt)
        if rw.writes or rw.inplace_writes:
            return False
        for node in ast.walk(stmt.value):
            if isinstance(
                node, (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await, ast.Lambda)
            ):
                return False
            if isinstance(node, ast.Call) and not _is_proven_relocatable_call(
                node, allow_load=False
            ):
                return False
        return True

    if not all(
        _is_proven_relocatable_assignment(stmt, allow_load=True)
        or _is_dead_pure_expr(stmt)
        for stmt in prefix
    ):
        return "the lane loop's prefix cannot be rerun"
    if exposed_reads(body, renames=rename_groups) & (
        canonical(ReadWrites.from_ast(loop).writes) - {lane_var}
    ):
        return "a value is carried from one lane to the next"
    # The names with a value per lane: the lane variable, the carried values,
    # a name the serial body binds twice, and every name a statement binds
    # that reads one of them or is no relocatable assignment.
    bindings = [
        name for stmt in mb_body for name in canonical(ReadWrites.from_ast(stmt).writes)
    ]
    lane_values = {
        lane_var,
        *carried,
        *(name for name in bindings if bindings.count(name) > 1),
    }
    changed = True
    while changed:
        changed = False
        for stmt in statements:
            effects = ReadWrites.from_ast(stmt)
            written = canonical(effects.writes)
            if not written <= lane_values and (
                canonical(effects.reads) & lane_values
                or written & lane_values
                or not _is_proven_relocatable_assignment(stmt, allow_load=True)
            ):
                lane_values |= written
                changed = True

    def lane_free(stmt: ast.AST) -> bool:
        effects = ReadWrites.from_ast(stmt)
        return (
            _is_proven_relocatable_assignment(stmt, allow_load=True)
            and not canonical([*effects.reads, *effects.writes]) & lane_values
        )

    if canonical(ReadWrites.from_ast(mb_loop.iter).reads) & (
        lane_values | canonical(ReadWrites.from_list([mb_loop, *suffix]).writes)
    ):
        return "the serial loop's range varies with the lane or the loop"

    inits: dict[str, str] = {}
    init_ids: set[int] = set()
    for name in carried:
        found = [stmt for stmt in prefix if canonical(names_written(stmt)) == {name}]
        if len(found) != 1:
            return f"{name} has no single initializer in the lane loop's prefix"
        inits[name] = cast("str", assigned_name(found[0]))
        init_ids.add(id(found[0]))
    reruns = [
        stmt
        for stmt in prefix
        if id(stmt) not in init_ids and not _is_dead_pure_expr(stmt)
    ]
    if canonical(ReadWrites.from_list(reruns).reads) & set(carried):
        return "the lane loop's prefix reads a carried value"
    # The prefix statements rerun among the lanes run behind the serial
    # loop's earlier iterations and the lanes before their own.  What they
    # read from outside themselves (a name no earlier one of them binds) is
    # what the prefix read only while neither the serial loop nor the
    # suffix binds it: ``factor = 2.0`` ahead of ``scale = factor * lane``,
    # with ``factor = 3.0`` among the rows, would scale by 3.
    if exposed_reads(
        [stmt for stmt in reruns if not lane_free(stmt)], renames=rename_groups
    ) & canonical(ReadWrites.from_list([mb_loop, *suffix]).writes):
        return "the lane loop's prefix reads a name the serial loop binds"
    # They also run behind the whole of the prefix that holds no lane value,
    # which runs once, ahead of the serial loop: with ``factor = 3.0`` behind
    # ``scale = factor * lane`` in the prefix itself, they would scale by 3
    # as well.
    read_per_lane: set[str] = set()
    for stmt in reruns:
        effects = ReadWrites.from_ast(stmt)
        if not lane_free(stmt):
            read_per_lane |= canonical(effects.reads)
        elif canonical(effects.writes) & read_per_lane:
            return (
                "the lane loop's prefix binds a name behind a per-lane statement "
                "that reads it"
            )
    # No lane runs that part of the prefix again, so the suffix's lanes follow
    # one another with nothing between them to bind its names: with ``factor
    # = 2.0`` in the prefix, a suffix that reads ``factor`` and then binds
    # ``factor = 3.0`` would read 3 in every lane after the first.
    if (
        canonical(
            ReadWrites.from_list([stmt for stmt in reruns if lane_free(stmt)]).writes
        )
        & exposed_reads(suffix, renames=rename_groups)
        & canonical(ReadWrites.from_list(suffix).writes)
    ):
        return "the suffix binds a name of the lane loop's prefix that it reads first"
    updates: dict[str, str] = {}
    for stmt in mb_body:
        name = assigned_name(stmt)
        group = None if name is None else rename_groups.get(name, name)
        if (canonical(ReadWrites.from_ast(stmt).writes) - {group}) & set(carried):
            return "a carried value is not updated by plain assignments"
        if name is not None and group in inits:
            updates[cast("str", group)] = name
    if set(updates) != set(carried):
        return "a carried value is not updated by plain assignments"
    # The split accumulates each reduction behind the producers of the
    # early carried values (those reading no reduction), which run in its
    # accumulate pass; carried values that read a lane reduction remain in the
    # consume pass after finalization.  The reduction's input is the value its
    # marker read only while nothing behind the marker binds it again.
    for position, stmt in enumerate(mb_leaves):
        marker = _is_lane_reduce_marker_assign(stmt)
        if marker is not None and canonical([marker.input_name]) & canonical(
            ReadWrites.from_list(mb_leaves[position + 1 :]).writes
        ):
            return "a reduction's input is bound again behind the reduction"
    refusal = (
        serial_loop_outside_lanes_keeps_memory(
            loop,
            mb_loop,
            proven_disjoint_tensor_pairs,
            protected_names,
            proven_tensor_stride_values,
            range_facts,
            proven_int32_names,
        )
        if not memory_proven
        else None
    )
    if refusal is not None:
        return refusal

    slots = {
        name: [name_var(f"{name}_lane{index}") for index in range(extent)]
        for name in carried
    }

    def fills() -> list[ast.AST]:
        return [
            statement_from_string(
                f"{inits[name]} = ({', '.join(slots[name])},)[{lane_var}]"
            )
            for name in carried
        ]

    def collect(
        suffix_name: str, spellings: Mapping[str, str], handback: bool
    ) -> tuple[list[ast.AST], list[ast.AST], list[ast.AST]]:
        lists = {name: name_var(f"{name}_lane_{suffix_name}") for name in carried}
        opens: list[ast.AST] = [
            statement_from_string(f"{lists[name]} = []") for name in carried
        ]
        appends: list[ast.AST] = [
            statement_from_string(f"{lists[name]}.append({spellings[name]})")
            for name in carried
        ]
        if handback:
            for append in appends:
                setattr(append, HELION_LANE_CARRY_ATTR, True)
        binds: list[ast.AST] = [
            statement_from_string(f"{slot} = {lists[name]}[{index}]")
            for name in carried
            for index, slot in enumerate(slots[name])
        ]
        return opens, appends, binds

    def per_lane() -> list[ast.AST]:
        return [_rerun_copy(stmt) for stmt in reruns if not lane_free(stmt)]

    init_opens, init_appends, init_binds = collect("init", inits, False)
    next_opens, next_appends, next_binds = collect("next", updates, True)
    init_loop = _clone_lane_loop_with_body(loop, [*prefix, *init_appends])
    loop.body = cast(
        "list[ast.stmt]",
        [
            *per_lane(),
            *fills(),
            *(stmt for stmt in mb_body if not lane_free(stmt)),
            *next_appends,
        ],
    )
    mb_loop.body = cast(
        "list[ast.stmt]",
        [
            *next_opens,
            *(stmt for stmt in mb_body if lane_free(stmt)),
            loop,
            *next_binds,
        ],
    )
    result: list[ast.AST] = [
        *init_opens,
        init_loop,
        *init_binds,
        *(_rerun_copy(stmt) for stmt in reruns if lane_free(stmt)),
        mb_loop,
    ]
    if suffix:
        result.append(
            _clone_lane_loop_with_body(loop, [*per_lane(), *fills(), *suffix])
        )
    return result


def _lane_carry_trip_nest(
    loop: ast.For,
    lane_var: str,
    trips: TileTripNest,
    proven_disjoint_tensor_pairs: set[frozenset[str]],
    protected_names: set[str],
    proven_tensor_stride_values: Mapping[tuple[str, int], int],
    range_facts: SerialRangeFacts | None,
    rename_groups: Mapping[str, str],
    new_var: Callable[[str], str] | None,
    proven_int32_names: frozenset[str] = frozenset(),
) -> list[ast.AST] | str | None:
    """One loop nest for a trace-time vector lane loop whose serial loop
    walks a tile of rows per trip (``tile_trips.py``): the lanes carry their
    values through the trips and, within a trip, the tile's folds through
    its rows.

        for LANE: PREFIX; for MB: HOISTED; for ROW: BODY; CONSUMERS; SUFFIX

    becomes ``_lane_carry_nest``'s nest of the serial loop ``MB``, whose
    lane loop holds ``HOISTED; for ROW: BODY; CONSUMERS`` and is itself such
    a nest of ``ROW``: every trip runs its rows one after another, each row's
    lanes accumulating before the row's reductions combine, and the
    consumers of the tile's folds once per lane after the last row.

    The order of the memory accesses is proven on the flat nest
    (``TileTripNest.flat``: one serial loop over the same rows, the same
    statements per row and lane): the single nest of that one runs the rows
    outside the lanes, as this one does within and across its trips, and
    the accesses that change their order there are the ones that change it
    here.  Whatever ``_lane_carry_nest`` needs of the nest's scalars is
    checked on the tiled nest itself, at both levels.

    Returns the reason (``None`` for a nest without carried values) when
    either level declines.
    """
    proof = _lane_carry_nest(
        trips.flat,
        lane_var,
        proven_disjoint_tensor_pairs,
        protected_names,
        proven_tensor_stride_values,
        range_facts,
        rename_groups,
        lambda name: name,
        proven_int32_names=proven_int32_names,
    )
    if not isinstance(proof, list):
        return proof
    outer = _lane_carry_nest(
        loop,
        lane_var,
        proven_disjoint_tensor_pairs,
        protected_names,
        proven_tensor_stride_values,
        range_facts,
        rename_groups,
        new_var,
        trips=trips.trip_loop,
        memory_proven=True,
    )
    if not isinstance(outer, list):
        return outer
    # ``loop`` is now the lane loop of one trip, in the serial loop's body.
    inner = _lane_carry_nest(
        loop,
        lane_var,
        proven_disjoint_tensor_pairs,
        protected_names,
        proven_tensor_stride_values,
        range_facts,
        rename_groups,
        new_var,
        memory_proven=True,
    )
    if not isinstance(inner, list):
        return inner or "a trip's rows carry no value of the tile"
    position = trips.serial_loop.body.index(cast("ast.stmt", loop))
    trips.serial_loop.body[position : position + 1] = cast("list[ast.stmt]", inner)
    return outer


def _interchange_one_lane_loop(
    loop: ast.For,
    lane_var: str,
    proven_disjoint_tensor_pairs: set[frozenset[str]],
    protected_names: set[str],
    proven_tensor_stride_values: Mapping[tuple[str, int], int],
    range_facts: SerialRangeFacts | None,
    rename_groups: Mapping[str, str],
) -> list[ast.AST]:
    body: list[ast.AST] = list(loop.body)
    # Find the single inner serial ``for`` loop that carries lane-reduce
    # markers of THIS lane (or legacy unowned markers).  A vector tile's
    # constexpr V-loop under a register-tile owner also holds markers, but
    # they belong to the enclosing reduction lane and are lowered there
    # (``cute/register_tile_reductions.py``).
    mb_index: int | None = None
    for idx, stmt in enumerate(body):
        if (
            isinstance(stmt, ast.For)
            and (
                _is_serial_for(stmt)
                or getattr(stmt, HELION_VECTOR_REDUCTION_OWNER_ATTR, None) == lane_var
            )
            and any(
                (marker := _is_lane_reduce_marker_assign(s)) is not None
                and marker.owner_lane in (None, lane_var)
                for s in stmt.body
            )
        ):
            if mb_index is not None:
                # More than one candidate serial loop: not the simple pattern.
                return [loop]
            mb_index = idx
    if mb_index is None:
        return [loop]
    mb_loop = cast("ast.For", body[mb_index])
    if getattr(mb_loop, HELION_VECTOR_REDUCTION_OWNER_ATTR, None) == lane_var:
        if _is_constexpr_lane_iter(loop):
            # Only ``nest_reduction_lane_outside_vector_tiles`` makes a tile
            # lane's one-vector wrapper a trace-time loop, so this reduction
            # over the tile's own axis sits under a register-tile owner, whose
            # schedule lowers only the markers the synthetic reduction lane
            # owns (``cute/register_tile_reductions.py``).  ``generate_ast``
            # regenerates the kernel with the rolled nesting, where the
            # wrapper is a rolled loop and the flattening below applies.
            raise RegisterTileUnsupported(
                f"a reduction over the tile axis of lane {lane_var} is owned "
                "by that tile lane, not by the register-tile owner"
            )
        # These slots partition the SAME reduced axis, unlike an independent
        # serial row loop. Reducing each slot separately overwrites the output.
        return [_flatten_vector_reduction_lane(loop, mb_loop, lane_var)]
    lane_prefix = body[:mb_index]
    lane_suffix = body[mb_index + 1 :]
    mb_body: list[ast.AST] = list(mb_loop.body)

    markers = [
        (i, m)
        for i, s in enumerate(mb_body)
        if (m := _is_lane_reduce_marker_assign(s)) is not None
    ]
    if not markers:
        return [loop]
    marker_indices = {i for i, _ in markers}
    marker_results = {m.result_var for _, m in markers}

    # The mb body's only side effect that consumes a marker result is the
    # broadcast-reduction store (e.g. ``grad_x[mb] = ...``). Everything else in
    # the mb body / suffix (the per-feature accumulators and their stores) is
    # independent of the reduction and is handled correctly by Nest B alone.
    grad_x_seed = {m.input_name for _, m in markers} | marker_results
    grad_x_live = _forward_live_names(mb_body, grad_x_seed)

    def is_reduction_store(stmt: ast.AST) -> bool:
        return _has_side_effect(stmt) and bool(
            set(ReadWrites.from_ast(stmt).reads) & grad_x_live
        )

    if not any(is_reduction_store(s) for s in mb_body):
        # The lane reduction inside the serial loop is not consumed by a
        # broadcast store, so the interchange does not apply. Markers nested in
        # a serial loop are not reachable by ``split_lane_loop_reductions`` (it
        # only rewrites top-level lane loops), so finalize them in place like
        # an unsplittable lane loop would: a legacy unowned marker restores
        # its raw per-lane input and a ``strided_restore`` marker whose
        # consumers are lane carries folds it across its thread group, while
        # any other owned marker denotes a full reduction over the lane that
        # a raw per-lane input cannot complete and declines loudly.
        _restore_per_lane_markers(mb_loop, markers, lane_var=lane_var)
        setattr(
            loop,
            HELION_LANE_KEPT_ATTR,
            frozenset(marker.result_var for _, marker in markers),
        )
        return [loop]

    # Nest B computes each marker from its own lane's input, a partial value
    # that only the consumers Nest A stores again may read.  A value the
    # serial loop hands on, to its next iteration or to the lane suffix (the
    # per-column sum of the centered rows), would keep the partial: Nest A,
    # whose lanes run inside the serial loop, has no lane to carry it in.
    if _reductions_handed_on(mb_body, lane_suffix, marker_results, rename_groups):
        raise exc.BackendUnsupported(
            "cute",
            "interchanged lane reduction would hand a lane's partial reduction "
            "on through the serial loop",
        )

    # A name is lane-varying if it (transitively) depends on the lane var across
    # the whole lane-loop body; lane-invariant names (mb bounds, masks, ...) are
    # recomputed once rather than per lane.  Names one pending rename merges
    # are one value.
    lane_varying = _lane_varying_names(
        [*lane_prefix, *mb_body, *lane_suffix], lane_var, rename_groups
    )

    # --- Nest A (grad_x): for MB: for LANE: <reduction + broadcast store> ------
    # Backward slice from the reduction-broadcast stores and the marker inputs,
    # across both the mb body and the lane prefix. The per-feature accumulators
    # feed only the suffix stores (never the reduction store), so they are
    # naturally excluded — no carry analysis is required.
    def canonical(names: Iterable[str]) -> set[str]:
        return {rename_groups.get(name, name) for name in names}

    mb_bound_names = canonical(ReadWrites.from_ast(mb_loop.iter).reads)
    seeds = canonical(m.input_name for _, m in markers) | mb_bound_names
    results = canonical(marker_results)
    # The mb loop carries values from one iteration into the next (``scale =
    # scale * 2.0`` after the statement that reads ``scale``): a name the
    # slice needs that the body may read before assigning it
    # (``exposed_reads``) is needed at the end of the body too, so the slice
    # repeats until the names needed there stop growing.
    carried_in = exposed_reads(mb_body, renames=rename_groups)
    live_at_end = set(seeds)
    while True:
        needed = set(live_at_end)
        keep_mb_a: list[ast.AST] = []
        for idx in range(len(mb_body) - 1, -1, -1):
            stmt = mb_body[idx]
            rw = ReadWrites.from_ast(stmt)
            if idx in marker_indices:
                keep_mb_a.append(stmt)
                needed |= canonical(rw.reads) - results
                continue
            if is_reduction_store(stmt) or (canonical(rw.writes) & needed):
                keep_mb_a.append(stmt)
                needed |= canonical(rw.reads)
        if seeds | (needed & carried_in) == live_at_end:
            break
        live_at_end = seeds | (needed & carried_in)
    keep_mb_a.reverse()
    keep_prefix_a: list[ast.AST] = []
    for stmt in reversed(lane_prefix):
        rw = ReadWrites.from_ast(stmt)
        if canonical(rw.writes) & needed:
            keep_prefix_a.append(stmt)
            needed |= canonical(rw.reads)
    keep_prefix_a.reverse()

    # Nest A runs the statements it keeps in another order than the lane loop:
    # those that hold no lane value once, ahead of the serial loop (the lane
    # prefix's) or ahead of the lanes in every serial iteration (the serial
    # body's), and the others in every lane of every serial iteration, the
    # prefix's again each time.  A statement runs per lane when it reads a
    # lane-varying name, or binds one that Nest A reads: the initializer of a
    # value a loop of the serial body accumulates per lane (``total = 0.0``
    # ahead of ``for k: total = total + load``), run once per serial iteration
    # instead, left every lane after the first adding to the lane before it.
    # A lane-varying name Nest A never reads decides nothing: the statement
    # that binds it beside a lane-invariant value the nest carries (``total,
    # count = 0.0, 0.0``, ``total`` summed for the lane suffix alone) stays
    # ahead of the lanes, where rerun in them it would reset ``count`` in
    # every serial iteration.
    kept_a = [*keep_prefix_a, *keep_mb_a]
    effects_a = [ReadWrites.from_ast(stmt) for stmt in kept_a]
    uses_a = [canonical([*effects.reads, *effects.writes]) for effects in effects_a]
    reads_a = seeds.union(*(canonical(effects.reads) for effects in effects_a))

    def is_lane_varying(stmt: ast.AST) -> bool:
        return _is_lane_varying_statement(
            stmt, lane_var, lane_varying, rename_groups, lane_varying & reads_a
        )

    # That order computes what the lane loop computes only while the two
    # groups keep to themselves:
    # - What a statement binds per lane, the statements ahead of the lanes
    #   must not use.  A statement that reads a lane-varying name binds only
    #   such names, and whatever reads those, or binds one Nest A reads, runs
    #   per lane.  One that runs per lane for a name it binds may bind a
    #   second, lane-invariant one (a branch whose arms bind ``total = 0.0``
    #   and a row offset ``base``): the statements that read ``base`` stay
    #   ahead of the lanes, where they read the ``base`` of the iteration
    #   before.  Declined, unless no other statement of the nest uses the
    #   name.
    # - The lane split, which lowers Nest A's lane loop, hoists what holds no
    #   lane value out of it again, by the lane values of that loop alone:
    #   the names its own statements bind from a lane value
    #   (``lane_values_a``; the reductions are complete there).  It keeps a
    #   statement that binds one of those in the lanes, so whatever else that
    #   statement binds must be one of them too: ``total, scale = 0.0, scale
    #   * 2.0`` beside a hoisted ``scale = row * 1.0`` would double ``scale``
    #   once more in every lane.  Declined on the same terms.
    # - A statement ahead of the lanes must not bind a name that a per-lane
    #   statement before it uses.  Within the serial body that is
    #   ``decline_stale_reads``'s check, below.  The lane prefix's per-lane
    #   statements run again in every serial iteration, behind the rest of
    #   the prefix and that iteration's lane-invariant statements: declined
    #   when one of those binds a name that such a prefix statement uses,
    #   whether it follows it in the prefix (``m = 2.0`` behind ``t = m +
    #   lane``) or stands in the serial body (``scale = scale * 2.0``).
    # - A per-lane update the serial loop carries has no lane to stay in:
    #   declined below (``carried_lane_updates``).
    lane_values_a = _lane_varying_names(
        [
            stmt
            for stmt in kept_a
            if is_lane_varying(stmt) and _is_lane_reduce_marker_assign(stmt) is None
        ],
        lane_var,
        rename_groups,
    )
    rerun_uses: set[str] = set()
    for index, stmt in enumerate(kept_a):
        writes = canonical(effects_a[index].writes)
        if not is_lane_varying(stmt):
            if writes & rerun_uses:
                raise exc.BackendUnsupported(
                    "cute",
                    "an interchanged lane reduction would run a lane-invariant "
                    "assignment ahead of a statement of the lane prefix that uses "
                    "the name it binds",
                )
            continue
        beside = writes - (lane_values_a if writes & lane_values_a else lane_varying)
        if any(beside & uses for other, uses in enumerate(uses_a) if other != index):
            raise exc.BackendUnsupported(
                "cute",
                "an interchanged lane reduction would bind a lane-invariant value "
                "in every lane, beside a lane's own",
            )
        if index < len(keep_prefix_a):
            rerun_uses |= uses_a[index]

    if _has_impure_inline_asm(loop):
        # Both nests can retain the original producers. The in-place restore
        # and register-tile fallback above do not clone these effects.
        raise exc.BackendUnsupported(
            "cute",
            "impure inline assembly cannot be interchanged with a lane reduction",
        )

    # Partition kept statements into lane-invariant (run once per mb iteration)
    # vs lane-varying (recomputed per lane inside the inner lane loop).
    prefix_invariant_a = [
        _rerun_copy(s) for s in keep_prefix_a if not is_lane_varying(s)
    ]
    prefix_varying_a = [_rerun_copy(s) for s in keep_prefix_a if is_lane_varying(s)]
    # Nest A's serial loop is another loop over the serial loop's tiles, at
    # another iteration than Nest B's at any moment: its copies drop the
    # access regions recorded in Nest B's loop (``_without_access_regions``).
    mb_head_a = [
        _without_access_regions(deep_clone(s))
        for s in keep_mb_a
        if not is_lane_varying(s)
    ]
    mb_varying_a = [
        _without_access_regions(deep_clone(s)) for s in keep_mb_a if is_lane_varying(s)
    ]

    inner_lane_loop_a = _clone_lane_loop_with_body(
        loop, [*prefix_varying_a, *mb_varying_a]
    )
    mb_loop_a = create(
        ast.For,
        target=deep_clone(mb_loop.target),
        iter=deep_clone(mb_loop.iter),
        body=[*mb_head_a, inner_lane_loop_a],
        orelse=[],
        type_comment=None,
    )
    if call := getattr(mb_loop, HELION_BARRIER_CONTROL_ATTR, None):
        setattr(mb_loop_a, HELION_BARRIER_CONTROL_ATTR, call)
    nest_a: list[ast.AST] = [*prefix_invariant_a, mb_loop_a]

    # --- Nest B (grad_w): the original lane loop with markers reverted to their
    # raw per-lane inputs. Its per-feature accumulators (lane-outside-mb) are
    # already correct; its reduction-broadcast store writes a partial (per-lane)
    # value that Nest A re-stores with the full reduction afterwards. That store
    # goes once it is proven unobservable and fully overwritten, and the nest is
    # declined when it cannot be proven, or when a load of Nest B still reads
    # what the store wrote (an in-place update).
    # An atomic consumer has no such overwrite: Nest A applies the full
    # reduction once, so Nest B must not apply the lanes' partials at all.
    restored_mb_body = list(mb_loop.body)
    for idx, m in markers:
        restored_mb_body[idx] = statement_from_string(
            f"{m.result_var} = {m.finalize_expr(m.input_name)}"
        )
    mb_loop.body = restored_mb_body
    nest_b = loop

    from ..interchanged_store_dce import _single_store
    from ..interchanged_store_dce import atomic_write_calls
    from ..interchanged_store_dce import carried_lane_updates
    from ..interchanged_store_dce import decline_stale_reads
    from ..interchanged_store_dce import drop_overwritten_copies
    from ..interchanged_store_dce import drop_read_back_partial_stores
    from ..interchanged_store_dce import eliminate_interchanged_atomics
    from ..interchanged_store_dce import eliminate_interchanged_stores
    from ..interchanged_store_dce import overwrites_later_first_pass_write
    from ..interchanged_store_dce import overwritten_copies

    # Nest A runs the serial loop outside the lane loop, so a value a lane
    # carries from one serial iteration to the next (``running = running +
    # value``) would run on from lane to lane instead; a lane-invariant
    # update is the same in every lane, once per iteration.
    carried_updates = carried_lane_updates(loop, mb_body, rename_groups)
    if any(
        is_lane_varying(statement) and carried_updates(statement)
        for statement in keep_mb_a
        if _is_lane_reduce_marker_assign(statement) is None
    ):
        raise exc.BackendUnsupported(
            "cute",
            "interchanged lane reduction would carry a lane's value from one "
            "serial iteration to the next through every lane",
        )
    reduction_consumers = _forward_live_names(mb_body, marker_results)
    consumer_indices = {
        index
        for index, statement in enumerate(mb_body)
        if _has_side_effect(statement)
        and set(ReadWrites.from_ast(statement).reads) & reduction_consumers
    }
    # A memory write Nest A needs that does not consume the reduction (an
    # in-place update of the marker's input, ``y[...] = row * 0.5`` beside
    # ``row.sum()``) runs in both nests, where the tile program runs it once:
    # an atomic would apply twice, and Nest A would load what Nest B's copy
    # of a store already wrote.  Nest B's copy goes or the nest is declined,
    # as it is for a write in the lane prefix Nest A reruns.
    duplicated_indices = {
        index
        for index, statement in enumerate(mb_body)
        if index not in consumer_indices
        and statement in keep_mb_a
        and _has_observable_memory_write(statement)
    }
    duplicated_stores = {
        index for index in duplicated_indices if _single_store(mb_body[index])
    }
    if any(
        _has_observable_memory_write(statement) for statement in keep_prefix_a
    ) or any(
        index not in duplicated_stores and not atomic_write_calls(mb_body[index])
        for index in duplicated_indices
    ):
        raise exc.BackendUnsupported(
            "cute",
            "interchanged lane reduction would run a memory write both nests need "
            "twice",
        )
    atomic_consumers = [
        mb_body[index]
        for index in sorted(consumer_indices | duplicated_indices)
        if atomic_write_calls(mb_body[index])
    ]
    eliminate_interchanged_stores(
        nest_b,
        mb_loop,
        nest_a,
        consumer_indices | duplicated_stores,
        proven_disjoint_tensor_pairs,
        protected_names,
    )
    drop_read_back_partial_stores(
        nest_b,
        mb_loop,
        nest_a,
        [mb_body[index] for index in sorted(consumer_indices)],
        proven_disjoint_tensor_pairs,
        protected_names,
        proven_tensor_stride_values,
        range_facts,
        duplicated=[mb_body[index] for index in sorted(duplicated_stores)],
    )
    if any(
        statement is mb_body[index]
        for statement in mb_loop.body
        for index in duplicated_stores
    ):
        raise exc.BackendUnsupported(
            "cute",
            "interchanged lane reduction cannot drop the first pass's copy of a "
            "store both nests need",
        )
    if atomic_consumers:
        dropped = eliminate_interchanged_atomics(
            nest_b, mb_loop, nest_a, atomic_consumers, protected_names
        )
        if dropped != len(atomic_consumers):
            raise exc.BackendUnsupported(
                "cute",
                "interchanged lane reduction has an atomic consumer the first "
                "pass cannot drop",
            )
    # Nest A runs after all of Nest B: its writes land after every write left
    # in Nest B, where only Nest B's copies of the consumer stores it stores
    # again over the same elements are meant to be overwritten, its atomics
    # after every load of Nest B, and it reruns the lane prefix it needs, its
    # lane-varying part in every ``mb`` iteration.
    copies = overwritten_copies(
        nest_b,
        mb_loop,
        nest_a,
        [mb_body[index] for index in consumer_indices],
        protected_names,
    )
    if overwrites_later_first_pass_write(
        nest_b, nest_a, copies.values(), proven_disjoint_tensor_pairs, protected_names
    ):
        raise exc.BackendUnsupported(
            "cute",
            "a final-pass write of an interchanged lane reduction may overwrite "
            "a later first-pass write",
        )
    drop_overwritten_copies(nest_b, mb_loop, nest_a, copies, protected_names)
    # Each statement of Nest A's serial loop head, with the lane-varying ones
    # it followed in the serial body: it now runs ahead of them in every
    # iteration.
    head_moves: list[tuple[ast.AST, list[ast.AST]]] = []
    heads, varying = iter(mb_head_a), 0
    for stmt in keep_mb_a:
        if is_lane_varying(stmt):
            varying += 1
        else:
            head_moves.append((next(heads), mb_varying_a[:varying]))
    decline_stale_reads(
        nest_b,
        mb_loop,
        nest_a,
        prefix_varying_a,
        lane_prefix,
        proven_disjoint_tensor_pairs,
        protected_names,
        head_moves,
        rename_groups,
    )
    if not nest_b.body:
        return nest_a

    return [nest_b, *nest_a]
