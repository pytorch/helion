"""AST peephole that software-pipelines per-iteration vec loads in CuTe
two-pass / single-pass reduction kernels.

The CuTe softmax / online-reduction inner loop currently emits::

    for tile_offset_X in range(START, END, STEP):
        for lane_X in range(LANE_REPS):
            LANE_BASE = tile_offset_X + thread_idx*V + lane_X*V
            LOAD_VAR = cute.arch.load(<addr depending on LANE_BASE>, VEC_TY)
            # ... compute body using LOAD_VAR and LANE_BASE ...

The whole iteration is data-dependent on the load result, so each warp
sees its iteration sequentially: issue load, wait for HBM to return,
compute, repeat.  At ~150-300 cycles per HBM round-trip, this is the
single largest scheduling stall on the inner loop after vec-hoist /
LICM / warp-reduce hoisting have squeezed the per-iter compute.

This pass software-pipelines the load by one stage: it pre-issues the
first iteration's load above the loop and, inside the loop body, issues
the NEXT iteration's load BEFORE the current iteration's compute body
runs::

    # Prologue: pre-issue iter 0 load
    _pipe_lane_base = START + thread_idx*V + 0*V
    _pipe_load = cute.arch.load(<addr using _pipe_lane_base>, VEC_TY)
    for tile_offset_X in range(START, END, STEP):
        for lane_X in range(LANE_REPS):
            # Snapshot current iter's prefetched values
            LANE_BASE = _pipe_lane_base
            LOAD_VAR = _pipe_load
            # Issue NEXT iter's load
            _pipe_lane_base = (tile_offset_X + STEP) + thread_idx*V + lane_X*V
            _pipe_load = cute.arch.load(<addr using _pipe_lane_base>, VEC_TY)
            # ... compute body uses LOAD_VAR + LANE_BASE (unchanged) ...

The masked-load form (``... if lane_base < N else ... idx 0``) already
guards against the speculative next-iter load reading out of bounds on
the final iteration: the mask falls through to a safe in-bounds index
0 read.

Correctness:
  * Prologue load is identical to the iter-0 load that the original
    code would have issued first thing inside the loop body.
  * Per-iter snapshot ``LOAD_VAR = _pipe_load`` is exactly the value
    issued in the prior iter's prefetch (or the prologue for iter 0).
  * The next-iter prefetch updates ``_pipe_*`` AFTER the snapshot, so
    the body reads the CORRECT (current iter's) values.
  * For the LAST iteration, the speculative prefetch reads beyond the
    end of the bounds-checked region — the masked-load form returns a
    safe in-bounds value which we never use (the loop ends after this
    iter).
  * Not covered: what an iter stores to the packet's own tensor.  The next
    packet is loaded ahead of the store and misses it (KNOWN_GAPS.md,
    ``cute-early-packet-reads-ahead-of-a-store``).  A packet with a
    predicate rides only where the kernel never writes its tensor.

It only triggers when:

  1. A top-level ``for tile_offset in range(<int>, <int>, <int>)`` loop
     containing a single inner ``for lane in range(<int>)`` loop with
     LANE_REPS == 1.  (When LANE_REPS > 1 the prefetch update would
     corrupt the snapshot read by the next lane index in the same outer
     iter — see the in-source comment in ``_try_pipeline_one_outer_loop``.)
  2. The first two statements of the inner-lane body are a `lane_base`
     assignment (``LANE_BASE = tile_offset + ...``) followed by a
     vector load assignment (``LOAD_VAR = cute.arch.load(..., VecType)``).
  3. The load's address expression mentions LANE_BASE.
  4. The outer-loop trip count must be > 1 (otherwise there's no second
     iter to pipeline) and the loop must not be empty.
  5. No statement of the loop changes what LANE_BASE or the load reads (a
     mask, a row number): the next load runs ahead of all of them
     (``_changes``).

P19 (optional gate): an opt-in heuristic restricts pipelining to
loops whose body contains a **loop-carried scalar write** — an
assignment to a name that is defined in the OUTER scope before the
loop (a reduction accumulator like ``mi``/``di``).  This is the
structural marker that the load feeds a per-iter dependency chain
the SASS scheduler can't overlap on its own.

For pure stream-store sweeps (e.g. the consume sweep of two-pass
softmax), the SASS scheduler can already overlap consecutive iter
loads since slow ops like ``exp``/``div`` provide latency room.
In the standard microbench (5248/10240/12672/16384) pipelining
the consume sweep still measures slightly faster at the GPU level
than skipping it, so the gate is OFF by default.

The gate is provided as an opt-in for autotuner sweeps that want
to explore the "carried-only" alternative when a specific shape
shows a wall-clock regression that the default pipeline misses.

Set ``HELION_DISABLE_LOAD_PIPELINE=1`` to skip the pass entirely.
Set ``HELION_LOAD_PIPELINE_CARRIED_ONLY=1`` to enable the P19 gate
(only pipeline loops with a loop-carried scalar write).
Set ``HELION_LOAD_PIPELINE_ALL=1`` to force-disable the gate even
when the carried-only env var is set (used in test/debug scripts).
"""

from __future__ import annotations

import ast
import os
from typing import TYPE_CHECKING

import torch

from ...language._tracing_ops import _host_tensor
from ...language.memory_ops import load
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..ast_read_writes import binding_names
from ..device_ir import ReductionLoopGraphInfo
from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import assigned_name
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import names_read
from ._ast_pass_utils import tensor_roots_may_alias
from .fuse_two_pass_loads import _tensor_arg_roots
from .hoist_lane_invariant_reductions import _mutation_roots
from .packet_access import call_write_roots
from .packet_access import fragment_writes
from .packet_access import match_packet_access
from .share_row_invariant_operands import _whole_slices

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Set as AbstractSet

    from ..device_ir import DeviceIR

_PIPE_COUNTER: list[int] = [0]
# The modules a generated address names besides its tensors and names.
_MODULE_NAMES = frozenset(("cute", "cutlass", "ir"))


def _new_pipe_names() -> tuple[str, str]:
    """Allocate a fresh pair of pipeline shadow names."""
    idx = _PIPE_COUNTER[0]
    _PIPE_COUNTER[0] += 1
    return f"_pipe_lane_base_{idx}", f"_pipe_load_{idx}"


def _looks_like_outer_range_loop(
    stmt: ast.stmt,
) -> tuple[ast.For, str, ast.expr, ast.expr, ast.expr] | None:
    """If ``stmt`` is ``for X in range(START, END, STEP): ...`` with the
    target a plain Name, return ``(loop, X, START, END, STEP)``.

    Both 2-arg and 3-arg range forms are accepted.  The 2-arg form is
    treated as step=1 (a Constant(1) is synthesized).
    """
    if not isinstance(stmt, ast.For):
        return None
    if not isinstance(stmt.target, ast.Name):
        return None
    it = stmt.iter
    if not (
        isinstance(it, ast.Call)
        and isinstance(it.func, ast.Name)
        and it.func.id == "range"
    ):
        return None
    args = it.args
    if len(args) == 2:
        return stmt, stmt.target.id, args[0], args[1], ast.Constant(value=1)
    if len(args) == 3:
        return stmt, stmt.target.id, args[0], args[1], args[2]
    return None


def _looks_like_inner_lane_loop(
    stmt: ast.stmt,
) -> tuple[ast.For, str, int] | None:
    """If ``stmt`` is ``for LANE in range(<int>): ...`` with a single
    integer arg, return ``(loop, LANE, REPS)``.

    The integer arg may be a Python int Constant or a ``cutlass.Int32(N)``
    call wrapping a Constant.
    """
    if not isinstance(stmt, ast.For):
        return None
    if not isinstance(stmt.target, ast.Name):
        return None
    it = stmt.iter
    if not (
        isinstance(it, ast.Call)
        and isinstance(it.func, ast.Name)
        and it.func.id == "range"
    ):
        return None
    if len(it.args) != 1:
        return None
    reps = _const_int_value(it.args[0])
    if reps is None or reps <= 0:
        return None
    return stmt, stmt.target.id, reps


def _const_int_value(
    node: ast.expr,
    constexpr_values: dict[str, int] | None = None,
) -> int | None:
    """Extract a static integer from a Constant, ``cutlass.Int32(N)`` call,
    or a Name that's been declared as a module-level constexpr int.

    ``constexpr_values`` maps constexpr name -> static int (e.g.
    ``{"_BLOCK_SIZE_1": 128}``).
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"Int32", "Int64", "Uint32", "Uint64"}
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "cutlass"
        and len(node.args) == 1
    ):
        return _const_int_value(node.args[0], constexpr_values)
    if (
        isinstance(node, ast.Name)
        and constexpr_values is not None
        and node.id in constexpr_values
    ):
        return constexpr_values[node.id]
    return None


def _is_vec_load_call(node: ast.expr, predicated: AbstractSet[str]) -> bool:
    """True if ``node`` is ``cute.arch.load(<ptr>, ir.VectorType.get([V], ...))``
    (not a scalar ``cute.arch.load``) or, of a tensor in ``predicated``,
    ``_cute_load_v16b_if(<ptr>, <mask>, ir.VectorType.get([V], ...))``."""
    access = match_packet_access(node)
    return access is not None and (
        access.kind == "packet"
        or (
            access.kind == "masked_packet"
            and _tensor_arg_roots(access.pointer, predicated) is not None
        )
    )


def _has_memory_access(node: ast.AST) -> bool:
    """True if ``node`` contains a gmem access (``.load()``/``.store()``,
    or any ``cute.arch`` intrinsic)."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr in ("load", "store", "arch"):
            return True
    return False


def _register_sibling_names(stmt: ast.stmt) -> set[str] | None:
    """The names ``stmt`` binds when, beside an outer loop's lane loop, it is
    an assignment of names that writes no memory: its targets are names or
    tuples of names (a subscript or attribute target writes a tensor or a
    register tensor's element) and every call of it is proven free of
    observable effects, loads and the CTA reduces a V-fold ends with
    included (``_is_proven_relocatable_call``: an inline asm of declared
    purity alone, or any unknown helper, is not).  None for any other
    statement."""
    targets: list[ast.expr]
    if isinstance(stmt, ast.Assign):
        targets = list(stmt.targets)
    elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
        targets = [stmt.target]
    else:
        return None
    names: set[str] = set()
    while targets:
        target = targets.pop()
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            targets.extend(target.elts)
        else:
            return None
    if not all(
        _is_proven_relocatable_call(node, allow_load=True, allow_reduction=True)
        for node in ast.walk(stmt)
        if isinstance(node, ast.Call)
    ):
        return None
    return names


class _NameRenamer(ast.NodeTransformer):
    """Replace ``ast.Name`` references with a fresh name expression.

    The replacement values are AST subtrees; each substitution returns
    a fresh deep-copy so multiple substitutions stay independent.
    """

    def __init__(self, mapping: dict[str, ast.AST]) -> None:
        self._mapping = mapping

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if isinstance(node.ctx, ast.Load) and node.id in self._mapping:
            replacement = self._mapping[node.id]
            # Always return a fresh deep-copied node so the original
            # remains reusable for repeated lookups.
            return ast.copy_location(_deep_copy_expr(replacement), node)
        return node


def _deep_copy_expr(node: ast.AST) -> ast.expr:
    """Return a deep AST copy of an expression.

    Re-parse via ``ast.unparse`` + ``expr_from_string`` so the result
    uses plain ``ast.AST`` nodes (avoids ``ExtendedAST`` _location
    requirements) and is fully independent of the original tree.
    """
    text = ast.unparse(node)
    result = expr_from_string(text)
    assert isinstance(result, ast.expr)
    return result


class _AssignTargetCollector(ast.NodeVisitor):
    """Collect all simple ``ast.Name`` assignment LHSes in a subtree.

    Used to detect "loop-carried scalar writes": assignments inside the
    inner body whose target name is also defined in the OUTER scope before
    the loop (a reduction accumulator like ``mi``, ``di``).
    """

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.names.add(target.id)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Name):
            self.names.add(node.target.id)
        self.generic_visit(node)


def _names_assigned(node: ast.AST) -> set[str]:
    c = _AssignTargetCollector()
    c.visit(node)
    return c.names


def _has_loop_carried_scalar_write(
    inner_body: list[ast.stmt],
    outer_scope_names: set[str],
    rename_groups: dict[str, str] | None = None,
) -> bool:
    """True if any statement in ``inner_body`` writes to a name in
    ``outer_scope_names`` (after canonicalization via ``rename_groups``).

    This indicates the body is a reduction-style loop where the load
    feeds a chain that flows into the next iter via the named
    accumulator.  Pipelining hides that chain's HBM latency.

    Absent any such write (pure stream-store / read-compute-store
    loops), the SASS scheduler can already overlap consecutive iter
    loads naturally and pipelining only inflates register pressure.

    The check is recursive — it traverses the full subtree of each
    inner-body statement so writes nested inside ``range_constexpr``
    V-loops or if-bodies are correctly counted.

    ``rename_groups`` (if supplied) maps pre-rename SSA names (e.g.
    ``v_1_0``) to their post-rename canonical names (e.g. ``mi``).
    The pipeline pass runs BEFORE ``ast_rename`` collapses those
    aliases, so inner writes to ``v_1_0`` need to be matched against
    the outer-scope ``mi`` initialization.
    """
    renames = rename_groups or {}
    # Canonicalize outer_scope_names: anything that's the TARGET of a
    # rename group (i.e., the canonical name) stays as-is; pre-rename
    # aliases get their canonical name added too, so a write to either
    # form counts.
    canonical_outer = set(outer_scope_names)
    for pre, canon in renames.items():
        if pre in outer_scope_names or canon in outer_scope_names:
            canonical_outer.add(pre)
            canonical_outer.add(canon)

    for stmt in inner_body:
        for written in _names_assigned(stmt):
            # Canonicalize the written name through rename_groups.
            canon = renames.get(written, written)
            if written in canonical_outer or canon in canonical_outer:
                return True
    return False


def _dynamic_trip_hint(
    tile_var: str, dynamic_trip_counts: dict[str, tuple[int, str]] | None
) -> int | None:
    """Size-hint trip count of a rolled reduction over a symbolic extent."""
    entry = dynamic_trip_counts.get(tile_var) if dynamic_trip_counts else None
    return None if entry is None else entry[0]


def _vec_load_is_self_guarded(
    load_rhs: ast.expr,
    lane_base_name: str,
    end: int | None,
    constexpr_values: dict[str, int] | None,
) -> bool:
    """Whether the packet reads the tensor only for a chunk inside the swept
    extent: its pointer is a select, or it has a predicate, with the chunk's own
    bound among the terms (``LANE_BASE < n``, ``_bounds_chunk``).

    Such a load falls through to a safe in-bounds anchor, or reads nothing, for a
    chunk past the extent, and rebasing the lane base for the prefetch rebases that
    bound with it, so the speculative prefetch of the final iteration needs no
    clamp.  Another condition says nothing about the extent, be it an outer row
    mask or a mask of the row that holds past its end (``operator.ge(LANE_BASE,
    4096)``), and a lane-dependent anchor could itself run past it; these keep the
    clamp.
    """
    access = match_packet_access(load_rhs)
    assert access is not None
    condition = access.predicate
    if condition is None:
        if not isinstance(access.pointer, ast.IfExp) or lane_base_name in names_read(
            access.pointer.orelse
        ):
            return False
        condition = access.pointer.test
    terms = [condition]
    while terms:
        term = terms.pop()
        if isinstance(term, ast.BoolOp) and isinstance(term.op, ast.And):
            terms.extend(term.values)
        elif _bounds_chunk(term, lane_base_name, end, constexpr_values):
            return True
    return False


def _bounds_chunk(
    term: ast.expr,
    lane_base_name: str,
    end: int | None,
    constexpr_values: dict[str, int] | None,
) -> bool:
    """Whether ``term`` is ``LANE_BASE < n`` or ``LANE_BASE + k < n``, as the masks of
    tiles and rolled rows bound a chunk (``cute_chunk_in_bounds_expr``), with ``n`` at
    most the loop's ``end`` where both are known.  The kernel's own comparisons are
    calls (``operator.lt(LANE_BASE, 8192)``): of such an ``n`` both must be."""
    own = isinstance(term, ast.Call) and call_path_str(term.func) == "operator.lt"
    if isinstance(term, ast.Call) and own and len(term.args) == 2:
        first, limit = term.args
    elif (
        isinstance(term, ast.Compare)
        and len(term.ops) == 1
        and isinstance(term.ops[0], ast.Lt)
    ):
        first, limit = term.left, term.comparators[0]
    else:
        return False
    if isinstance(first, ast.BinOp) and isinstance(first.op, ast.Add):
        shift = _const_int_value(first.right, constexpr_values)
        first = first.left if shift is not None and shift >= 0 else first
    if not isinstance(first, ast.Name) or first.id != lane_base_name:
        return False
    bound = _const_int_value(limit, constexpr_values)
    if end is None or bound is None:
        return not own
    return bound <= end


def _changes(
    loop: ast.For, groups: dict[str, str]
) -> Callable[[ast.expr, Collection[str]], bool]:
    """A test of whether an expression, but for some of its names, may read another
    value in the next trip of ``loop``: a name that the loop binds, as the final rename
    spells it (``groups``: a statement's ``v_1_0`` may become the ``v_1`` that a packet
    reads), or an element that it stores into, maybe by another name of the list or the
    fragment that holds it::

        v = _cute_load_v16b_if(x.iterator + ... + lane_base_1, v_1 and ..., VT)
        ...
        v_1 = operator.not_(v_1)  # the next trip has another mask"""

    def canonical(names: Iterable[str]) -> set[str]:
        return {groups.get(name, name) for name in names}

    bound = canonical(binding_names(loop) | _mutation_roots(loop))
    stores_elements = any(
        isinstance(node, ast.Subscript)
        and isinstance(node.ctx, ast.Store)
        or isinstance(node, ast.Call)
        and bool(fragment_writes(node))
        for node in ast.walk(loop)
    )

    def changes(node: ast.expr, but: Collection[str]) -> bool:
        return not bound.isdisjoint(canonical(names_read(node).difference(but))) or (
            stores_elements
            and any(
                isinstance(part, ast.Subscript) and isinstance(part.value, ast.Name)
                for part in ast.walk(node)
            )
        )

    return changes


def _other_packets(
    outer_loop: ast.For,
    inner_loop: ast.For,
    load_idx: int,
    lane_base_name: str,
    tensor_names: set[str] | None,
    disjoint_pairs: Collection[frozenset[str]],
    constexprs: set[str],
    predicated: AbstractSet[str],
    changes: Callable[[ast.expr, Collection[str]], bool],
) -> list[ast.stmt]:
    """The packet loads of the lane loop's body after its first, at
    ``load_idx``, that the pipeline issues one stage ahead beside it: each a
    single assignment ``NAME = cute.arch.load(<address>, VEC_TY)`` whose
    address reads the lane base and otherwise only names that neither the
    outer loop's body nor its lane loop assigns, so the next iteration's
    address is known where the first packet's prefetch stands, and whose
    tensor no write of the outer loop's body may touch (``call_write_roots``
    over the kernel's tensor arguments, ``tensor_roots_may_alias``), so the
    packet read a stage early holds the values the iteration would have
    read, and whose address reads more than the lane base (a row index: a
    packet of the lane's alone is every row's, and stays in L1).  An add +
    LayerNorm's sweeps read its input and the residual a packet each per
    trip: pipelining the input alone leaves every trip waiting on the
    residual.  Their buffers cost registers, which
    ``cute_pipeline_row_packets`` can cap.  None without the kernel's tensor
    arguments (the knob off)."""
    if tensor_names is None:
        return []
    inner_body = inner_loop.body
    writes: list[frozenset[str] | None] = []
    for node in ast.walk(outer_loop):
        if isinstance(node, ast.Call):
            writes.append(
                call_write_roots(node, lambda ptr: _tensor_arg_roots(ptr, tensor_names))
            )
        elif isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Subscript) and isinstance(
                    target.value, ast.Name
                ):
                    if target.value.id in tensor_names:
                        writes.append(frozenset((target.value.id,)))
    defs: dict[str, int] = {}
    for stmt in inner_body:
        for name in _names_assigned(stmt):
            defs[name] = defs.get(name, 0) + 1
    others: list[ast.stmt] = []
    for stmt in inner_body[load_idx + 1 :]:
        name = assigned_name(stmt)
        if (
            name is None
            or not isinstance(stmt, ast.Assign)
            or not _is_vec_load_call(stmt.value, predicated)
            or defs.get(name) != 1
        ):
            continue
        access = match_packet_access(stmt.value)
        assert access is not None
        reads = names_read(access.pointer)
        if access.predicate is not None:
            reads |= names_read(access.predicate)
        if lane_base_name not in reads or changes(stmt.value, {lane_base_name}):
            continue
        if not reads - {lane_base_name} - tensor_names - _MODULE_NAMES - constexprs:
            # Its address is the lane's alone (a LayerNorm's weight or bias,
            # read alike by every row of the CTA): the row's first trip
            # leaves it in L1, and a register buffer a stage ahead costs
            # more than its hits.
            continue
        roots = _tensor_arg_roots(stmt.value, tensor_names)
        if any(
            tensor_roots_may_alias(roots, written, disjoint_pairs)
            for written in writes
            if written != frozenset()
        ):
            continue
        others.append(stmt)
    return others


def _try_pipeline_one_outer_loop(
    loop: ast.For,
    constexpr_values: dict[str, int] | None,
    outer_scope_names: set[str] | None = None,
    rename_groups: dict[str, str] | None = None,
    dynamic_trip_counts: dict[str, tuple[int, str]] | None = None,
    tensor_names: set[str] | None = None,
    disjoint_pairs: Collection[frozenset[str]] = (),
    predicated: AbstractSet[str] = frozenset(),
    issued: list[str] | None = None,
) -> list[ast.stmt] | None:
    """Try to software-pipeline a single qualifying outer loop.

    Returns a fresh list ``[prologue_stmt_1, prologue_stmt_2, rewritten_loop]``
    if the loop matches the pattern; otherwise None.

    The rewrite mutates the loop in place (so the returned list contains
    the same outer-loop object with its body modified).
    """
    outer_match = _looks_like_outer_range_loop(loop)
    if outer_match is None:
        return None
    outer_loop, tile_var, start_expr, end_expr, step_expr = outer_match

    # We need a static positive step.  We allow a non-static end_expr.
    step_val = _const_int_value(step_expr, constexpr_values)
    if step_val is None or step_val <= 0:
        return None
    start_val = _const_int_value(start_expr, constexpr_values)
    if start_val is None:
        return None
    end_val = _const_int_value(end_expr, constexpr_values)
    if end_val is None:
        # A rolled reduction over a symbolic extent: decide from the bound
        # size hint.  The final iteration's speculative prefetch stays in
        # bounds whatever the runtime trip count is, through the packet's
        # own guard or the clamp against the symbolic end (see below).
        trip_hint = _dynamic_trip_hint(tile_var, dynamic_trip_counts)
        if trip_hint is None or trip_hint < 2:
            return None
    # Need at least 2 iterations for pipelining to do anything.
    elif (end_val - start_val) // step_val < 2:
        return None

    body = outer_loop.body
    # The outer loop holds one inner lane loop.  Beside it may stand
    # register statements that write no memory, such as the accumulator a
    # V-fold starts ahead of the lane loop and the reduction it ends with
    # (hoist_warp_reduce):
    #     _helion_vfold_acc_0 = cutlass.Float32(0)
    #     for lane_2 in range(1): ...
    #     sum_1 = cutlass.Float32(_cute_grouped_reduce_warp(_helion_vfold_acc_0, ...))
    #     acc = acc + sum_1
    # The prefetch reads the next tile's addresses only, which they do
    # not write, and no store of theirs can land where it reads.
    loops = [stmt for stmt in body if isinstance(stmt, ast.For)]
    if len(loops) != 1:
        return None
    lane_loop_stmt = loops[0]
    siblings = [
        _register_sibling_names(stmt) for stmt in body if stmt is not lane_loop_stmt
    ]
    if any(names is None for names in siblings):
        return None

    # The inner loop must be ``for lane in range(<int>):`` with EXACTLY
    # one iteration.  When the inner lane loop has REPS > 1, the per-iter
    # prefetch (which advances ``_pipe_lane_base`` to ``tile_var + STEP``
    # but uses the CURRENT lane index) would corrupt the snapshot read
    # by the NEXT lane index in the same outer iter — the next lane
    # snapshot would consume the wrong-outer-iter, wrong-lane prefetch.
    # The common softmax/online-reduction shape has LANE_REPS == 1 so
    # we conservatively skip the rest.
    inner_match = _looks_like_inner_lane_loop(lane_loop_stmt)
    if inner_match is None:
        return None
    inner_loop, lane_var, lane_reps = inner_match
    if lane_reps != 1:
        return None
    inner_body = inner_loop.body
    if len(inner_body) < 2:
        return None

    # First inner statement: ``LANE_BASE = tile_var + ...``.
    lane_base_stmt = inner_body[0]
    lane_base_name = assigned_name(lane_base_stmt)
    if lane_base_name is None:
        return None
    assert isinstance(lane_base_stmt, ast.Assign)
    lane_base_rhs = lane_base_stmt.value
    if tile_var not in names_read(lane_base_rhs):
        return None

    # Next: ``LOAD_VAR = cute.arch.load(<addr using LANE_BASE>, VEC_TY)``.  A
    # masked lattice defines its chunk-level predicates (``mask_N =
    # LANE_BASE < n``) between the lane base and the packet; such pure
    # scalar assignments only read the (snapshotted) lane base and are kept
    # in place after the prefetch.
    load_idx = 1
    while load_idx < len(inner_body):
        candidate = inner_body[load_idx]
        candidate_rhs = candidate.value if isinstance(candidate, ast.Assign) else None
        if candidate_rhs is not None and _is_vec_load_call(candidate_rhs, predicated):
            break
        if (
            assigned_name(candidate) is None
            or candidate_rhs is None
            or _has_memory_access(candidate_rhs)
            or lane_base_name in _names_assigned(candidate)
        ):
            return None
        load_idx += 1
    if load_idx >= len(inner_body):
        return None
    load_stmt = inner_body[load_idx]
    load_var_name = assigned_name(load_stmt)
    if load_var_name is None:
        return None
    assert isinstance(load_stmt, ast.Assign)
    load_rhs = load_stmt.value
    if lane_base_name not in names_read(load_rhs):
        return None
    predicate_stmts = inner_body[1:load_idx]

    # The prefetch computes the next tile's lane base and loads its packet before
    # any other statement of this tile runs, the predicates included, so none may
    # change what the lane base or the packet reads.
    changes = _changes(outer_loop, rename_groups or {})
    if changes(lane_base_rhs, {tile_var, lane_var}) or changes(
        load_rhs, {lane_base_name}
    ):
        return None

    # P19 optional gate: when ``HELION_LOAD_PIPELINE_CARRIED_ONLY=1`` is
    # set, only pipeline loops whose body has a **loop-carried scalar
    # write** — an assignment to a name defined in the OUTER scope
    # before the loop (a reduction accumulator like ``mi``/``di``).
    #
    # This is the structural marker that the load feeds a per-iter
    # dependency chain, which is exactly when software pipelining
    # most clearly hides HBM latency.  For pure stream-store sweeps
    # (e.g., the consume sweep of two-pass softmax:
    # ``out[k] = exp(values - mi) / di``) there's no inter-iter dep —
    # the SASS scheduler can already overlap consecutive iter loads
    # without help from us, and pipelining only inflates register
    # pressure and instruction count.  In practice the consume-sweep
    # pipeline does sometimes help (the slow ``exp``/``div`` ops give
    # the prefetch room to hide), but on a few softmax shapes where
    # the trip count is awkward (e.g., ``(4096, 12672)`` → 99 trips),
    # NCU shows the consume-sweep pipeline can be a small wall-clock
    # regression.
    #
    # The gate is OPT-IN (default OFF) because in microbench across
    # the standard four shapes (5248/10240/12672/16384) full
    # pipelining (the P18 default) still measures faster at the GPU
    # level than carried-only.  The env var is provided so an
    # autotuner sweep or a future heuristic can flip it without
    # touching code.
    #
    # ``HELION_LOAD_PIPELINE_ALL=1`` is an alias that explicitly
    # disables the gate (pre-P19 behavior — pipeline every qualifying
    # loop).  The two env vars are inverses; the ``ALL`` form is kept
    # for explicitness in test/debug scripts.
    _carried_only = os.environ.get(
        "HELION_LOAD_PIPELINE_CARRIED_ONLY"
    ) and not os.environ.get("HELION_LOAD_PIPELINE_ALL")
    if _carried_only and outer_scope_names is not None:
        # The carried write may stand beside the lane loop: a V-fold's
        # reduction and its ``acc = acc + sum_1`` after it (hoist_warp_reduce).
        if not _has_loop_carried_scalar_write(
            list(body), outer_scope_names, rename_groups
        ):
            return None

    # The iteration's other packets that read the lane base: each is issued
    # one stage ahead too (``_other_packets``), so that an iteration waits
    # on none of its loads.
    others = _other_packets(
        outer_loop,
        inner_loop,
        load_idx,
        lane_base_name,
        tensor_names,
        disjoint_pairs,
        set(constexpr_values or ()),
        predicated,
        changes,
    )

    # Now: allocate pipeline shadow names and build the prologue.
    pipe_lane_base, pipe_load = _new_pipe_names()

    # Build a renaming map.  For the prologue (iter 0) we substitute
    # tile_var = start_expr and lane_var = 0.  In the common case the
    # inner lane loop has range(1) so lane_var=0 is correct.  For
    # lane reps > 1 we still prefetch one outer-loop step ahead; the
    # SASS scheduler can interleave the lane reps within an outer iter.
    prologue_lane_base_rhs = _NameRenamer(
        {tile_var: start_expr, lane_var: ast.Constant(value=0)}
    ).visit(_deep_copy_expr(lane_base_rhs))
    prologue_load_rhs = _NameRenamer(
        {lane_base_name: ast.Name(id=pipe_lane_base, ctx=ast.Load())}
    ).visit(_deep_copy_expr(load_rhs))

    # Emit assignment statements via ``statement_from_string`` so the
    # resulting nodes are plain ``ast.AST`` instances (avoids the
    # ``ExtendedAST`` __init__ which requires a ``_location`` kwarg).
    prologue: list[ast.stmt] = [
        statement_from_string(
            f"{pipe_lane_base} = {ast.unparse(prologue_lane_base_rhs)}"
        ),
        statement_from_string(f"{pipe_load} = {ast.unparse(prologue_load_rhs)}"),
    ]
    # One shadow a packet: (its variable, its address over the lane base, its shadow).
    other_pipes: list[tuple[str, ast.expr, str]] = []
    for other in others:
        other_name = assigned_name(other)
        assert other_name is not None and isinstance(other, ast.Assign)
        other_pipe = _new_pipe_names()[1]
        other_pipes.append((other_name, other.value, other_pipe))
        other_rhs = _NameRenamer(
            {lane_base_name: ast.Name(id=pipe_lane_base, ctx=ast.Load())}
        ).visit(_deep_copy_expr(other.value))
        prologue.append(
            statement_from_string(f"{other_pipe} = {ast.unparse(other_rhs)}")
        )

    # Build the new inner-body prefix:
    #
    #   LANE_BASE = _pipe_lane_base                   # snapshot current
    #   LOAD_VAR  = _pipe_load                        # snapshot current
    #   _pipe_lane_base = <RHS with tile_var -> tile_var + STEP>
    #   _pipe_load      = <load_rhs with lane_base_name -> _pipe_lane_base>
    next_tile_expr = expr_from_string(f"({tile_var} + ({ast.unparse(step_expr)}))")
    next_lane_base_rhs = _NameRenamer({tile_var: next_tile_expr}).visit(
        _deep_copy_expr(lane_base_rhs)
    )
    next_load_rhs = _NameRenamer(
        {lane_base_name: ast.Name(id=pipe_lane_base, ctx=ast.Load())}
    ).visit(_deep_copy_expr(load_rhs))

    snapshot_lane_base = statement_from_string(f"{lane_base_name} = {pipe_lane_base}")
    snapshot_load = statement_from_string(f"{load_var_name} = {pipe_load}")
    # The last iteration's speculative prefetch would read one STEP past
    # the end of the swept region.  A self-guarded packet (its condition
    # bounds the lane base) already falls through to a safe in-bounds
    # address once rebased; any other load clamps the prefetch base back to
    # the current (in-bounds) lane base, comparing against the range end,
    # which may be symbolic — the prefetched value is never consumed on the
    # final iteration, it just must not fault.
    if all(
        _vec_load_is_self_guarded(rhs, lane_base_name, end_val, constexpr_values)
        for rhs in (load_rhs, *(rhs for _, rhs, _ in other_pipes))
    ):
        prefetch_lane_base = statement_from_string(
            f"{pipe_lane_base} = {ast.unparse(next_lane_base_rhs)}"
        )
    else:
        prefetch_lane_base = statement_from_string(
            f"{pipe_lane_base} = ({ast.unparse(next_lane_base_rhs)}) "
            f"if ({tile_var} + ({ast.unparse(step_expr)})) < ({ast.unparse(end_expr)}) "
            f"else {lane_base_name}"
        )
    prefetch_load = statement_from_string(f"{pipe_load} = {ast.unparse(next_load_rhs)}")

    other_snapshots = [
        statement_from_string(f"{name} = {pipe}") for name, _, pipe in other_pipes
    ]
    other_prefetches = [
        statement_from_string(
            f"{pipe} = "
            + ast.unparse(
                _NameRenamer(
                    {lane_base_name: ast.Name(id=pipe_lane_base, ctx=ast.Load())}
                ).visit(_deep_copy_expr(rhs))
            )
        )
        for _, rhs, pipe in other_pipes
    ]
    new_inner_body: list[ast.stmt] = [
        snapshot_lane_base,
        snapshot_load,
        *other_snapshots,
        prefetch_lane_base,
        prefetch_load,
        *other_prefetches,
        # Chunk predicates read the snapshotted lane base, then the rest of
        # the original inner body (after the statements replaced by
        # snapshots).
        *predicate_stmts,
        *(
            stmt
            for stmt in inner_body[load_idx + 1 :]
            if not any(stmt is other for other in others)
        ),
    ]

    inner_loop.body = new_inner_body
    if issued is not None:
        issued.extend(name for name, _, _ in other_pipes)

    return [*prologue, outer_loop]


def _walk_and_pipeline(
    body: list[ast.stmt],
    constexpr_values: dict[str, int] | None,
    outer_scope_names: set[str] | None = None,
    rename_groups: dict[str, str] | None = None,
    dynamic_trip_counts: dict[str, tuple[int, str]] | None = None,
    tensor_names: set[str] | None = None,
    disjoint_pairs: Collection[frozenset[str]] = (),
    predicated: AbstractSet[str] = frozenset(),
    issued: list[str] | None = None,
) -> list[ast.stmt]:
    """Walk ``body`` recursively, attempting the pipeline transform on
    each top-level qualifying outer loop.  Returns a new body list.

    ``outer_scope_names`` tracks names already defined in scopes that
    enclose ``body``.  Names assigned within ``body`` before each
    candidate loop are unioned in as we walk, so by the time we test a
    given outer loop we know every name that's "live and visible" in
    the enclosing scope of the loop.  See ``_try_pipeline_one_outer_loop``
    for the gating rationale.

    ``rename_groups`` maps pre-rename SSA names to their post-rename
    canonical names so the gate can correctly identify loop-carried
    writes that pre-rename go to alias names (e.g. ``v_1_0 = v_1``
    that ``ast_rename`` will collapse to ``mi = v_1``).
    """
    if outer_scope_names is None:
        outer_scope_names = set()
    # The names visible to each loop body are: enclosing scope names
    # (passed in) plus assignments earlier in this scope.  We track the
    # latter as we walk so each candidate sees its own correct snapshot.
    local_visible: set[str] = set(outer_scope_names)
    new_body: list[ast.stmt] = []
    for stmt in body:
        # Recurse into nested scopes BEFORE the assignment-tracking step
        # so the recursion sees the correct visible set.
        if isinstance(stmt, ast.FunctionDef):
            # A new function scope; do not propagate enclosing names.
            stmt.body = _walk_and_pipeline(
                stmt.body,
                constexpr_values,
                rename_groups=rename_groups,
                dynamic_trip_counts=dynamic_trip_counts,
                tensor_names=tensor_names,
                disjoint_pairs=disjoint_pairs,
                predicated=predicated,
                issued=issued,
            )
            new_body.append(stmt)
            continue
        if isinstance(stmt, (ast.For, ast.If, ast.With)):
            # Recurse into the body first, passing through the current
            # visible set so nested loops can see outer-scope writes.
            stmt.body = _walk_and_pipeline(
                stmt.body,
                constexpr_values,
                local_visible,
                rename_groups,
                dynamic_trip_counts,
                tensor_names,
                disjoint_pairs,
                predicated,
                issued,
            )
            if isinstance(stmt, (ast.For, ast.If)):
                stmt.orelse = _walk_and_pipeline(
                    stmt.orelse,
                    constexpr_values,
                    local_visible,
                    rename_groups,
                    dynamic_trip_counts,
                    tensor_names,
                    disjoint_pairs,
                    predicated,
                    issued,
                )
        if isinstance(stmt, ast.For):
            pipelined = _try_pipeline_one_outer_loop(
                stmt,
                constexpr_values,
                local_visible,
                rename_groups,
                dynamic_trip_counts,
                tensor_names,
                disjoint_pairs,
                predicated,
                issued,
            )
            if pipelined is not None:
                new_body.extend(pipelined)
                # Update local_visible to include any names written by
                # the rewritten loop's outer-level prologue.
                for ps in pipelined:
                    if isinstance(ps, ast.Assign):
                        for target in ps.targets:
                            if isinstance(target, ast.Name):
                                local_visible.add(target.id)
                continue
        # Track this statement's assignments so subsequent candidate
        # loops in this scope see them as outer-scope-visible.
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    local_visible.add(target.id)
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            local_visible.add(stmt.target.id)
        elif isinstance(stmt, ast.For):
            # The for-loop body may have written to outer-visible names
            # via reduction accumulator updates; union those in too.
            local_visible |= _names_assigned(stmt)
        new_body.append(stmt)
    return new_body


def has_row_packet_pairs(device_ir: DeviceIR) -> bool:
    """Whether a looped sweep reads two or more tensors along its rows: a
    reduction loop the roller builds (``ReductionLoopGraphInfo``) loading an
    add + LayerNorm's input and residual.  An operand read by the reduction
    dimension alone (``w[:]``, a LayerNorm's weight and bias) does not count:
    its packet is every row's, which ``_other_packets`` leaves in place.
    What offers ``cute_pipeline_row_packets``; structure only, so whether a
    config rolls the sweep and its packets qualify is the pass's to find."""
    loads = [
        (info, node)
        for info in device_ir.graphs
        for node in info.graph.find_nodes(op="call_function", target=load)
        if isinstance(node.args[0], torch.fx.Node)
    ]
    invariant = {
        _loaded_tensor(node) for _, node in loads if _whole_slices(node.args[1])
    }
    sweeps: dict[int, set[object]] = {}
    for info, node in loads:
        tensor = _loaded_tensor(node)
        if isinstance(info, ReductionLoopGraphInfo) and tensor not in invariant:
            sweeps.setdefault(info.graph_id, set()).add(tensor)
    return any(len(tensors) >= 2 for tensors in sweeps.values())


def _loaded_tensor(node: torch.fx.Node) -> object:
    """The host tensor an ``hl.load`` reads, named alike in every graph."""
    tensor = node.args[0]
    assert isinstance(tensor, torch.fx.Node)
    return tensor.args[0] if tensor.target is _host_tensor else tensor.name


def pipeline_inner_loads(
    body: list[ast.stmt],
    constexpr_values: dict[str, int] | None = None,
    rename_groups: dict[str, str] | None = None,
    *,
    dynamic_trip_counts: dict[str, tuple[int, str]] | None = None,
    tensor_names: set[str] | None = None,
    disjoint_pairs: Collection[frozenset[str]] = (),
    predicated: AbstractSet[str] = frozenset(),
    issued: list[str] | None = None,
) -> list[ast.stmt]:
    """Apply the inner-load pipelining peephole to a kernel body.

    ``constexpr_values`` maps module-level constexpr names (e.g.
    ``_BLOCK_SIZE_1``) to their static int value so the range trip
    count can be resolved.

    ``dynamic_trip_counts`` maps the offset variable (loop target) of a
    rolled reduction over a symbolic extent to ``(size_hint_trips,
    constexpr_name)``; the hint stands in for the static trip count of
    ``range(0, extent, step)``.

    ``rename_groups`` (optional) maps pre-rename SSA names to their
    post-rename canonical names (e.g. ``{"v_1_0": "mi"}``).  The pass
    runs BEFORE ``ast_rename`` collapses those aliases, so the
    loop-carried-write gate uses this map to identify reduction
    accumulator writes whose pre-rename target is an alias.  Without
    this, the gate would mis-classify the softmax reduce sweep as
    having no loop-carried write and skip pipelining.

    ``tensor_names`` (the kernel's tensor arguments, under
    ``cute_pipeline_row_packets``) lets a loop's other row packets ride the
    pipeline beside its first, but those of a tensor the loop may write
    (``disjoint_pairs`` names the tensors proven apart) (``_other_packets``);
    ``issued`` collects their variables.

    ``predicated`` names the tensors whose packets with a predicate ride too:
    under ``cute_guarded_lanes`` those that the kernel never writes, of which no
    trip can store what the next one's packet reads.  Without the option such
    packets are the 32-bit words of one-byte rows, which gain nothing from it:
    over matmuls with a vector, the best of a few configs was between 0.91 and
    1.08 times as fast on a B200.

    Returns the (possibly modified) body.  Safe to call on any kernel
    body — only rewrites when the strict pattern match succeeds.

    Env vars:
      * ``HELION_DISABLE_LOAD_PIPELINE=1`` — skip the pass entirely.
      * ``HELION_LOAD_PIPELINE_CARRIED_ONLY=1`` — opt in to the P19
        loop-carried-scalar-write gate (only pipeline reduction-style
        loops); see module docstring.
      * ``HELION_LOAD_PIPELINE_ALL=1`` — explicit override that
        force-disables the gate.
    """
    if os.environ.get("HELION_DISABLE_LOAD_PIPELINE"):
        return body
    _PIPE_COUNTER[0] = 0
    return _walk_and_pipeline(
        body,
        constexpr_values,
        rename_groups=rename_groups,
        dynamic_trip_counts=dynamic_trip_counts,
        tensor_names=tensor_names,
        disjoint_pairs=disjoint_pairs,
        predicated=predicated,
        issued=issued,
    )
