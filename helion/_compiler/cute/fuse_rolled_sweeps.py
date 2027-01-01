"""Fuse consecutive independent rolled reduction sweeps on the CuTe backend.

When a kernel reduces several independent quantities over the same rolled
reduction dimension (for example a multi-branch BatchNorm backward summing
``g``, ``g * (x1 - m1)`` and ``g * (x2 - m2)``), ``ReductionRoller`` emits one
``for roffset in range(start, end, step):`` loop per reduction followed by its
block reduction finalizer.  When the sweeps are read-only and independent of
each other's finalized reductions, merging them into one ``for roffset`` loop
and value-numbering identical loads and pure temporaries cuts both the global
memory sweeps (under ``gmem`` reload) and redundant recomputation (under
``register`` reload) before ``fuse_two_pass_loads`` runs.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from typing import cast

from ..ast_read_writes import ReadWrites
from ._ast_pass_utils import _is_proven_relocatable_assignment
from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import assigned_name
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import exposed_reads
from ._ast_pass_utils import is_reduction_chunk_loop
from ._ast_pass_utils import nontrivial_rename_names
from ._ast_pass_utils import substitute_names
from .packet_access import call_write_roots
from .packet_access import match_packet_access

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Sequence


# Calls that synchronize or communicate across threads: a loop holding one is
# not a pure per-thread reduction sweep.
_FORBIDDEN_LOOP_CALL_SUBSTRINGS = (
    "sync_threads",
    "cluster_",
    "mbarrier",
    "griddepcontrol",
    "_cute_grouped_reduce",
    "warp_reduction",
    "shuffle_sync",
    "vote_",
    "cute.gemm",
    "cute.copy",
)


def _names_read(node: ast.AST) -> set[str]:
    return set(ReadWrites.from_ast(node).reads)


def _names_written(node: ast.AST) -> set[str]:
    return set(ReadWrites.from_ast(node).writes)


def _is_pure_iter_expr(expr: ast.expr) -> bool:
    """Whether a loop's ``iter`` expression reads no memory and has no side
    effects."""
    for node in ast.walk(expr):
        if isinstance(
            node, (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await, ast.Lambda)
        ):
            return False
        if isinstance(node, ast.Call):
            if call_write_roots(node, lambda _ptr: None) != frozenset():
                return False
            path = call_path_str(node.func)
            if path in ("range", "cutlass.range", "cutlass.range_constexpr"):
                continue
            if not _is_proven_relocatable_call(node, allow_load=False):
                return False
    return True


def _is_pure_read_only_sweep(loop: ast.For) -> bool:
    """Whether ``loop`` is a pure read-only rolled sweep (no memory writes,
    barriers, collectives, inplace writes or unstructured control flow)."""
    if not is_reduction_chunk_loop(loop) or loop.orelse:
        return False
    if ReadWrites.from_ast(loop).inplace_writes:
        return False
    for node in ast.walk(loop):
        if isinstance(
            node,
            (
                ast.While,
                ast.Try,
                ast.With,
                ast.Break,
                ast.Continue,
                ast.Return,
                ast.Raise,
                ast.If,
            ),
        ):
            return False
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            return False
        if isinstance(node, ast.For) and node.orelse:
            return False
        if isinstance(node, ast.Call):
            path = call_path_str(node.func)
            if path is not None and any(
                tok in path for tok in _FORBIDDEN_LOOP_CALL_SUBSTRINGS
            ):
                return False
            if call_write_roots(node, lambda _ptr: None) != frozenset():
                return False
    return True


def _is_write_free_straight_line(stmt: ast.stmt) -> bool:
    """Whether an intervening statement between two sweeps writes no memory and
    has no nested control flow (e.g. scalar finalizers and ``_cute_grouped_reduce``)."""
    if not isinstance(stmt, ast.Assign) or assigned_name(stmt) is None:
        return False
    if ReadWrites.from_ast(stmt).inplace_writes:
        return False
    for node in ast.walk(stmt):
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            return False
        if isinstance(node, ast.Call):
            if call_write_roots(node, lambda _ptr: None) != frozenset():
                return False
    return True


def _is_cse_eligible_rhs(expr: ast.expr) -> bool:
    """Whether ``expr`` can be value-numbered within a pure read-only sweep:
    any pure expression or packet/scalar load (no side effects or writes)."""
    if (access := match_packet_access(expr)) is not None and not access.is_load:
        return False
    for node in ast.walk(expr):
        if isinstance(
            node, (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await, ast.Lambda)
        ):
            return False
        if isinstance(node, ast.Call):
            if call_write_roots(node, lambda _ptr: None) != frozenset():
                return False
            if match_packet_access(node) is not None:
                continue
            if call_path_str(node.func) == "ir.VectorType.get":
                continue
            if not _is_proven_relocatable_call(node, allow_load=True):
                return False
    return True


def _rename_ids(
    tree: ast.AST, renames: dict[str, str], *, loads_only: bool = True
) -> None:
    if not renames:
        return
    mapping: dict[str, ast.AST] = {
        old: ast.Name(id=new, ctx=ast.Load()) for old, new in renames.items()
    }
    substitute_names(
        tree, mapping, clone=deep_clone, loads_only=loads_only, keep_ctx=True
    )


def _cse_straight_line(
    stmts: list[ast.stmt],
    protected: set[str],
    extra_mutable: Collection[str] = (),
    *,
    split_at: int = 0,
) -> tuple[list[ast.stmt], dict[str, str], int]:
    """Value-number identical pure/load assignments in a straight-line block
    whose reads are not mutated in the block.  Returns
    ``(kept, renames, cross_loop_loads)`` where ``cross_loop_loads`` counts
    memory loads at ``idx >= split_at`` deduplicated against an identical load
    at ``idx < split_at``."""
    write_counts: dict[str, int] = {}
    for stmt in stmts:
        for name in _names_written(stmt):
            write_counts[name] = write_counts.get(name, 0) + 1
    single_def = {name for name, count in write_counts.items() if count == 1}
    # Names written more than once, read before being written in this block
    # (e.g. a prefix variable updated inside a V-loop), mutated in a nested
    # body (``extra_mutable``), or protected and written here are mutable and
    # never relied on as immutable inputs or dropped as copies.
    read_before_write = exposed_reads(cast("list[ast.AST]", stmts)) & set(write_counts)
    mutable = (
        {name for name, count in write_counts.items() if count > 1}
        | read_before_write
        | (protected & set(write_counts))
        | set(extra_mutable)
    )

    expr_to_name: dict[str, tuple[str, int]] = {}
    renames: dict[str, str] = {}
    kept: list[ast.stmt] = []
    cross_loop_loads = 0
    for idx, stmt in enumerate(stmts):
        if renames:
            _rename_ids(stmt, renames, loads_only=True)
        target = assigned_name(stmt)
        if (
            isinstance(stmt, ast.Assign)
            and target is not None
            and target in single_def
            and target not in protected
            and target not in mutable
            and not (_names_read(stmt.value) & mutable)
            and _is_cse_eligible_rhs(stmt.value)
        ):
            if isinstance(stmt.value, ast.Name) and stmt.value.id not in mutable:
                renames[target] = stmt.value.id
                continue
            key = ast.dump(stmt.value, include_attributes=False)
            prev = expr_to_name.get(key)
            if prev is not None:
                prev_name, prev_idx = prev
                renames[target] = prev_name
                if prev_idx < split_at <= idx:
                    access = match_packet_access(stmt.value)
                    if access is not None and access.is_load:
                        cross_loop_loads += 1
                continue
            expr_to_name[key] = (target, idx)
        kept.append(stmt)
    return kept, renames, cross_loop_loads


def _split_lane_vloop(
    body: list[ast.stmt],
) -> tuple[list[ast.stmt], ast.For] | None:
    """Match ``prefix_stmts + [for v in cutlass.range_constexpr(V): ...]``."""
    if not body or not isinstance(body[-1], ast.For):
        return None
    vloop = body[-1]
    if (
        not isinstance(vloop.target, ast.Name)
        or vloop.orelse
        or not isinstance(vloop.iter, ast.Call)
        or call_path_str(vloop.iter.func) != "cutlass.range_constexpr"
        or any(
            isinstance(node, ast.For) for node in ast.walk(vloop) if node is not vloop
        )
    ):
        return None
    prefix = body[:-1]
    if any(not isinstance(s, ast.Assign) or assigned_name(s) is None for s in prefix):
        return None
    return prefix, vloop


def _rename_colliding_locals(
    loop2: ast.For,
    avoid: set[str],
    protected: set[str],
    used_names: set[str],
) -> None:
    """Rename non-protected local definitions in ``loop2`` that collide with
    ``avoid`` so merging ``loop2`` into ``loop1`` never clobbers ``loop1``'s
    temporaries."""
    writes2 = _names_written(loop2)
    renames: dict[str, str] = {}
    for name in sorted((writes2 & avoid) - protected):
        suffix = 1
        candidate = f"{name}_rf{suffix}"
        while candidate in used_names:
            suffix += 1
            candidate = f"{name}_rf{suffix}"
        used_names.add(candidate)
        renames[name] = candidate
    if renames:
        _rename_ids(loop2, renames, loads_only=False)


def _merge_sweep_bodies(
    loop1: ast.For,
    loop2: ast.For,
    protected: set[str],
    used_names: set[str],
) -> bool:
    """Merge ``loop2``'s body into ``loop1``'s body in place.  Returns True on
    success."""
    if (
        len(loop1.body) != 1
        or len(loop2.body) != 1
        or not isinstance(loop1.body[0], ast.For)
        or not isinstance(loop2.body[0], ast.For)
    ):
        return False
    lane1, lane2 = loop1.body[0], loop2.body[0]
    if (
        not isinstance(lane1.target, ast.Name)
        or not isinstance(lane2.target, ast.Name)
        or lane1.target.id != lane2.target.id
        or ast.unparse(lane1.iter) != ast.unparse(lane2.iter)
    ):
        return False
    split1 = _split_lane_vloop(cast("list[ast.stmt]", lane1.body))
    split2 = _split_lane_vloop(cast("list[ast.stmt]", lane2.body))
    if split1 is None or split2 is None:
        return False
    prefix1, vloop1 = split1
    prefix2, vloop2 = split2
    if ast.unparse(vloop1.iter) != ast.unparse(vloop2.iter):
        return False

    loop2_clone = deep_clone(loop2)
    lane2_clone = cast("ast.For", loop2_clone.body[0])
    split2_clone = _split_lane_vloop(cast("list[ast.stmt]", lane2_clone.body))
    assert split2_clone is not None
    prefix2_c, vloop2_c = split2_clone

    # Unify the inner constexpr V-loop induction variable name.
    vvar1 = cast("ast.Name", vloop1.target).id
    vvar2 = cast("ast.Name", vloop2_c.target).id
    if vvar2 != vvar1:
        _rename_ids(vloop2_c, {vvar2: vvar1}, loads_only=False)

    avoid = _names_written(loop1) | _names_read(loop1)
    loop_vars = {
        cast("ast.Name", loop1.target).id,
        lane1.target.id,
        vvar1,
    }
    _rename_colliding_locals(
        loop2_clone, avoid - loop_vars, protected | loop_vars, used_names
    )

    vloop_writes = _names_written(vloop1) | _names_written(vloop2_c)
    merged_prefix, prefix_renames, prefix_shared_loads = _cse_straight_line(
        [*prefix1, *prefix2_c],
        protected | loop_vars,
        extra_mutable=vloop_writes,
        split_at=len(prefix1),
    )
    if prefix_renames:
        _rename_ids(vloop1, prefix_renames, loads_only=True)
        _rename_ids(vloop2_c, prefix_renames, loads_only=True)

    merged_vbody, _vbody_renames, vbody_shared_loads = _cse_straight_line(
        [
            *cast("list[ast.stmt]", vloop1.body),
            *cast("list[ast.stmt]", vloop2_c.body),
        ],
        protected | loop_vars,
        split_at=len(vloop1.body),
    )
    # Require at least one deduplicated memory load across the two sweeps:
    # fusing disjoint-input sweeps (e.g. ``student`` vs ``teacher`` in JSD)
    # saves zero memory traffic while doubling live register pressure.
    if prefix_shared_loads + vbody_shared_loads == 0:
        return False
    vloop1.body = merged_vbody
    lane1.body = [*merged_prefix, vloop1]
    return True


def _try_fuse_pair(
    body: list[ast.stmt],
    i1: int,
    i2: int,
    used_names: set[str],
    live_after: frozenset[str],
    aliased_names: frozenset[str],
) -> list[ast.stmt] | None:
    loop1 = body[i1]
    loop2 = body[i2]
    assert isinstance(loop1, ast.For) and isinstance(loop2, ast.For)
    if not (
        isinstance(loop1.target, ast.Name)
        and isinstance(loop2.target, ast.Name)
        and loop1.target.id == loop2.target.id
        and ast.unparse(loop1.iter) == ast.unparse(loop2.iter)
    ):
        return None
    if not _is_pure_iter_expr(loop1.iter):
        return None
    if not (_is_pure_read_only_sweep(loop1) and _is_pure_read_only_sweep(loop2)):
        return None

    between = body[i1 + 1 : i2]
    if not all(_is_write_free_straight_line(stmt) for stmt in between):
        return None

    l1_writes = _names_written(loop1)
    l1_reads = _names_read(loop1)
    l2_writes = _names_written(loop2)
    l2_reads = _names_read(loop2)
    iter_reads = _names_read(loop1.iter)
    # ``ast_rename`` runs later and collapses ``_phi`` aliases into one name.
    # Decline any pair that reads or writes a name in a nontrivial rename group
    # so pre-rename separation cannot hide a carried-variable dependency or
    # split an alias group during collision renaming / CSE.
    if aliased_names:
        between_names = (
            set().union(*(_names_read(s) | _names_written(s) for s in between))
            if between
            else set()
        )
        if aliased_names & (
            l1_reads | l1_writes | l2_reads | l2_writes | iter_reads | between_names
        ):
            return None

    # Partition ``between`` into ``pre_l2`` (the backward dependency cone of
    # ``loop2``'s reads within ``between``, e.g. ``tmp15_acc = 0``) and
    # ``post_l1`` (everything else, e.g. ``loop1``'s reduction finalizers).
    between_write_counts: dict[str, int] = {}
    for stmt in between:
        name = cast("str", assigned_name(stmt))
        between_write_counts[name] = between_write_counts.get(name, 0) + 1

    needed_for_l2 = set(l2_reads)
    pre_l2_indices: set[int] = set()
    for idx in range(len(between) - 1, -1, -1):
        stmt = between[idx]
        name = cast("str", assigned_name(stmt))
        if name in needed_for_l2:
            if (
                between_write_counts[name] != 1
                or not _is_proven_relocatable_assignment(stmt, allow_load=False)
                or name in l1_writes
                or name in l1_reads
                or name in iter_reads
            ):
                return None
            pre_l2_indices.add(idx)
            needed_for_l2.discard(name)
            needed_for_l2 |= _names_read(stmt)

    pre_l2 = [between[i] for i in range(len(between)) if i in pre_l2_indices]
    post_l1 = [between[i] for i in range(len(between)) if i not in pre_l2_indices]
    pre_l2_writes = {cast("str", assigned_name(s)) for s in pre_l2}
    pre_l2_reads = set().union(*(_names_read(s) for s in pre_l2)) if pre_l2 else set()
    post_l1_writes = {cast("str", assigned_name(s)) for s in post_l1}
    post_l1_reads = (
        set().union(*(_names_read(s) for s in post_l1)) if post_l1 else set()
    )
    if (pre_l2_reads & (l1_writes | post_l1_writes)) or (
        pre_l2_writes & (post_l1_writes | post_l1_reads)
    ):
        return None

    # Check independence between ``loop2`` and ``post_l1``, between ``loop1``
    # and ``loop2``'s exposed reads, and between their live-out / carried state.
    if (l2_reads & post_l1_writes) or (l2_writes & post_l1_reads):
        return None
    if (l1_writes | post_l1_writes) & iter_reads:
        return None
    l2_exposed = exposed_reads(cast("list[ast.AST]", loop2.body)) - pre_l2_writes
    if l1_writes & l2_exposed:
        return None

    after = body[i2 + 1 :]
    after_live = exposed_reads(cast("list[ast.AST]", after)) | live_after
    l1_live_out = l1_writes & (post_l1_reads | after_live)
    l2_live_out = l2_writes & after_live
    l1_carried = l1_writes & exposed_reads(cast("list[ast.AST]", loop1.body))
    l2_carried = l2_writes & exposed_reads(cast("list[ast.AST]", loop2.body))
    if (
        (l1_live_out & l2_writes)
        or (l2_live_out & (l1_writes | post_l1_writes))
        or (l1_carried & l2_writes)
        or (l2_carried & l1_writes)
    ):
        return None

    protected = l1_live_out | l2_live_out | l1_carried | l2_carried | pre_l2_writes
    if l2_writes & l1_reads & protected:
        return None
    merged_loop = deep_clone(loop1)
    if not _merge_sweep_bodies(merged_loop, loop2, protected, used_names):
        return None

    return [
        *body[:i1],
        *pre_l2,
        merged_loop,
        *post_l1,
        *after,
    ]


def _fuse_stmt_list(
    stmts: list[ast.stmt],
    used_names: set[str],
    live_after: frozenset[str],
    aliased_names: frozenset[str],
) -> list[ast.stmt]:
    result = list(stmts)
    blocks = [stmt for stmt in result if isinstance(stmt, (ast.For, ast.If))]
    # What is read behind each of them, before anything assigns it.
    tails: list[frozenset[str]] = []
    behind: frozenset[str] = frozenset()
    for stmt in reversed(result if blocks else []):
        if isinstance(stmt, (ast.For, ast.If)):
            tails.append(behind | live_after)
        behind = exposed_reads([stmt], after=behind)
    for stmt, tail_live in zip(blocks, reversed(tails), strict=True):
        body_live = (
            tail_live
            | exposed_reads(cast("list[ast.AST]", stmt.body))
            | exposed_reads(cast("list[ast.AST]", stmt.orelse))
            if isinstance(stmt, ast.For)
            else tail_live
        )
        stmt.body = _fuse_stmt_list(
            cast("list[ast.stmt]", stmt.body),
            used_names,
            frozenset(body_live),
            aliased_names,
        )
        if stmt.orelse:
            stmt.orelse = _fuse_stmt_list(
                cast("list[ast.stmt]", stmt.orelse),
                used_names,
                frozenset(tail_live),
                aliased_names,
            )

    changed = True
    while changed:
        changed = False
        loop_indices = [
            idx for idx, stmt in enumerate(result) if is_reduction_chunk_loop(stmt)
        ]
        for pos in range(len(loop_indices) - 1):
            i1, i2 = loop_indices[pos], loop_indices[pos + 1]
            fused = _try_fuse_pair(
                result, i1, i2, used_names, live_after, aliased_names
            )
            if fused is not None:
                result = fused
                changed = True
                break
    return result


def fuse_independent_rolled_sweeps(
    body: Sequence[ast.stmt],
    *,
    rename_groups: Mapping[str, str] | None = None,
) -> list[ast.stmt]:
    """Merge consecutive independent read-only rolled ``for roffset_*``
    reduction sweeps into one loop with CSE of identical loads and pure
    temporaries."""
    stmts = list(body)
    used_names: set[str] = set()
    for stmt in stmts:
        used_names |= _names_read(stmt) | _names_written(stmt)
    aliased_names = (
        nontrivial_rename_names(rename_groups) if rename_groups else frozenset()
    )
    return _fuse_stmt_list(stmts, used_names, frozenset(), aliased_names)
