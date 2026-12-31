"""AST peepholes that:

1. Hoist ``x / scalar`` divisions out of inner loops when the divisor
   is loop-invariant (transitively).
2. Inline pure SSA-style ``NAME = ANOTHER_NAME`` alias chains where
   ``NAME`` is loop-invariant — letting the downstream code reference
   the loop-external root directly and dropping the redundant alias
   assignments.  This eliminates the per-iter "copy" that Helion's
   ``ast_extension`` passes routinely insert for SSA maintenance.

The CuTe softmax two-pass kernel computes ``out[k] = exp(x[k] - mi) / di``
in its second pass.  ``di`` is a single fp32 scalar per row that doesn't
change across the inner tile loop, but each inner iteration emits a
``v_12 = v_11 / di_copy_1_0`` floating-point divide.  Divides are slow
(~22 cycles on B200 vs 2 cycles for a multiply), and softmax fp16/bf16
shapes (e.g. (4096, 12672)) end up doing ~12672 divides per row per CTA.

The divide-hoist pass detects divisions inside for-loops where the
DIVISOR is loop-invariant — even when the divisor is a chain of copy
assignments (``di_copy_1 = di; di_copy_1_0 = di_copy_1``).  After
hoisting it walks outer-in so the rewrite places the reciprocal at the
OUTERMOST legal scope, avoiding cascade aliases like
``_helion_inv_div_0 = 1.0 * _helion_inv_div_1``.

A name is considered loop-invariant if:
  - It is read but never written inside the loop body (nested loops
    included), OR
  - It is bound exactly ONCE inside the loop, by a plain ``name = expr``
    assignment reached only through nested ``for`` bodies, every read of
    the name inside the loop comes after that assignment in the
    assignment's own statement list (nested reads included), and the RHS
    is itself loop-invariant (transitively).  The write then runs before
    each read on every path of one iteration and no read can see the
    previous iteration's value, so the name is a per-iteration copy of an
    invariant.  ``d = e`` at the END of a loop that divides by ``d`` is a
    loop-carried rebinding, not an invariant: the first iteration divides
    by the value ``d`` had before the loop.  Anything else (several
    bindings, augmented or destructuring assignments, a binding inside an
    ``if``/``while``/``with``, a read before the write) is non-invariant.

The rewrite then hoists the reciprocal computation:

    INV_DIVISOR = 1.0 / DIVISOR         # hoisted above the loop
    for OFFSET in range(...):
        ...
        QUOT = NUMERATOR * INV_DIVISOR
        ...

Multiple divisions sharing the same loop-invariant divisor share a
single reciprocal computation.

3. Share one reciprocal between ``n >= 2`` divisions by the same divisor
   VALUE inside a single straight-line block, even when the divisor is
   NOT loop-invariant (so the hoist above cannot fire).  ``swiglu_bwd``
   computes, per element and inside the unrolled vector-lane loop::

       v_9 = v_7 + v_8
       v_10 = v_7 / v_9
       v_12 = v_11 / v_9
       v_13 = v_12 / v_9

   and the scalar ``truediv`` lowering emits one division per quotient:
   ``div.full.f32`` (an operand scaling, a reciprocal and a multiply), or
   under ``Settings.cute_exact_division`` the full IEEE divide sequence
   (~20 SASS instructions with a BSSY/BSYNC branch).  The block-local pass
   rewrites this to one reciprocal plus one FMUL per quotient::

       v_9 = v_7 + v_8
       _helion_inv_div_0 = 1.0 / v_9
       v_10 = v_7 * _helion_inv_div_0
       v_12 = v_11 * _helion_inv_div_0
       v_13 = v_12 * _helion_inv_div_0

   Divisions are grouped by (name, SSA version): every statement that
   may rebind the divisor (including nested bodies, conservatively)
   starts a new version, so ``a / d; d = d + 1; b / d`` is left alone.
   A lone division is never rewritten (a reciprocal costs the same as
   the division it would replace).

Numerics of the two reciprocal rewrites (2 and 3) are identical: every
quotient becomes ``fl(x * fl(1 / d))`` instead of the correctly rounded
``fl(x / d)``.  With the fp32 unit roundoff ``u = 2**-24`` the relative
error versus the exact quotient is at most ``2u + u**2`` (two roundings)
instead of ``u``, i.e. below 1.5 ulp of the exact quotient, and the
result is the correctly rounded quotient or one of its two fp32
neighbours (at most 1 ulp away from the IEEE division result).  The bound
assumes ``1 / d`` is a normal fp32 value (roughly ``2**-128 < |d| <=
2**126``); outside that range the reciprocal can overflow or lose bits
where the division would not, exactly as for the loop-invariant hoist.
(The bounds are for the IEEE ``/`` of ``Settings.cute_exact_division``;
by default ``/`` and the reciprocal are ``div.full.f32``, within 2 ulp
each.)  Both rewrites use only ``/`` and ``*``, but they still change
results, and only where they fire: inside a loop for the hoist, and where
a block repeats a divisor for the sharing.  Which loops and blocks exist
depends on the config (a lane loop when ``num_threads`` is below the block
size, a rolled reduction loop, an unrolled lane), so the rewrites run only
under the ``fast_math`` setting; configs must never change numerics.
``HELION_DISABLE_HOIST_RECIP`` turns off the whole pass.

The alias-DCE pass inlines chains like ``mi_copy_1 = mi`` /
``mi_copy_1_0 = mi_copy_1`` so the deepest inner-loop use can read
``mi`` directly.  This removes the per-iter "copy" instruction the SSA
maintenance otherwise leaves behind.

Measured impact on (4096, 12672) fp16 softmax_two_pass on B200:
  Before P16: 140us / 1486 GB/s
  After P16:  117us / 1776 GB/s   (+20% bench gain)
  After P17:  target 1800-1900 GB/s
"""

from __future__ import annotations

import ast
import bisect
import collections
import dataclasses
import operator
from typing import TYPE_CHECKING
from typing import Literal

import torch

from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ._ast_pass_utils import dealias_shared_nodes
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import is_name_assign
from ._ast_pass_utils import is_staged_loop
from ._ast_pass_utils import is_trace_time_test
from ._ast_pass_utils import name_assignment
from ._ast_pass_utils import names_read
from .dtypes import CUTLASS_DTYPE_NAME
from .scalar_recipe_rounding import _kind
from .scaled_sub_fusion import SCALED_SUBTRACTION_ATTR

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping


_HOIST_COUNTER: list[int] = [0]


# The bodies enclosing the body at hand, innermost first: each body, the
# index of the statement that holds the body at hand, whether it is a
# loop's body, and the block of that statement the body at hand is in
# (``_read_after_its_body``).
_Scopes = tuple[tuple[list[ast.stmt], int, bool, list[ast.stmt]], ...]


def _new_inv_name() -> str:
    name = f"_helion_inv_div_{_HOIST_COUNTER[0]}"
    _HOIST_COUNTER[0] += 1
    return name


def _is_placeholder_body(body: list[ast.stmt]) -> bool:
    """A body that contains an ``ast.Pass`` was intentionally emptied by
    an upstream pass (e.g. the tcgen05 role-lifecycle K-loop cleanup that
    replaces an owned slice with ``pass``).  Skip LICM/DCE inside such
    bodies so the explicit placeholder structure — including any
    snapshot aliases the test harness or downstream tooling inspects —
    survives intact.
    """
    return any(isinstance(s, ast.Pass) for s in body)


_RENAME_GROUPS: dict[str, str] = {}
# When True, the invariance analysis canonicalizes names through the
# rename group map; when False, names are used as-is.  The hoist passes
# that LIFT computation out of loops MUST canonicalize (so they don't
# treat ``mi`` and ``v_1_0`` as different vars), but the alias DCE pass
# only inlines within a single iter body — it does NOT need
# canonicalization, and using it would prevent the chain
# ``mi_copy_0 -> mi`` from resolving when ``mi`` will be re-assigned by
# a renamed alias later in the iter.
_USE_CANONICAL_INVARIANCE: list[bool] = [False]


def _canonical(name: str) -> str:
    """Map ``name`` to its post-rename canonical form, if a rename
    will collapse it AND canonical-aware mode is enabled.  Otherwise
    returns ``name`` unchanged.

    The renamer maps each name to the FIRST in its group; the canonical
    form is that target.  Two names that share a target collapse to the
    same canonical, and the invariance analysis must treat them as the
    SAME variable (for hoist-out passes).
    """
    if not _USE_CANONICAL_INVARIANCE[0]:
        return name
    return _RENAME_GROUPS.get(name, name)


def _collect_assigns_in_body(
    body: list[ast.stmt],
) -> tuple[dict[str, list[ast.expr]], set[str]]:
    """Walk the loop body ``body`` recursively and collect:
      - all_written: every (canonical) name bound anywhere in it -- plain
        and augmented assignments, destructuring, nested loop targets,
        ``with`` items, walrus targets -- nested bodies included.
      - assigns_by_target: ``name -> [rhs]`` for the names whose ONE binding
        in the body is a plain ``name = rhs`` assignment that provably runs
        before every read of the name within one iteration: the assignment
        is reached only through nested ``for`` bodies (no ``if``/``while``/
        ``with``/``orelse`` between the loop and it) and every read of the
        name in the whole body sits after it in its own statement list
        (nested reads included).  A read before the write -- in an earlier
        statement, in the write's own RHS, or anywhere outside the write's
        statement list -- is a loop-carried use: it sees the previous
        iteration's (or the pre-loop) value, so the name is left out of
        ``assigns_by_target`` and ``_is_loop_invariant`` rejects it.

    Names are canonicalized via the rename group map when canonical-aware
    invariance mode is enabled, so ``v_9 = e`` with ``v_9`` renaming to
    ``d`` counts as a binding of ``d``.

    Returns both so callers can do transitive invariance analysis.
    """
    all_written: set[str] = set()
    # canonical name -> [(statement, its statement list, index, straight)]
    bindings: dict[str, list[tuple[ast.stmt, list[ast.stmt], int, bool]]] = {}

    def _record(name: str, entry: tuple[ast.stmt, list[ast.stmt], int, bool]) -> None:
        canon = _canonical(name)
        all_written.add(canon)
        bindings.setdefault(canon, []).append(entry)

    def _walk(stmts: list[ast.stmt], straight: bool) -> None:
        for idx, stmt in enumerate(stmts):
            entry = (stmt, stmts, idx, straight)
            if isinstance(stmt, (ast.For, ast.While, ast.If, ast.With, ast.Try)):
                # The header's own bindings (loop target, ``with`` items,
                # walrus targets in a test or iterator) belong to this
                # position; the nested bodies are walked below.  Only a
                # ``for`` body keeps the straight-line property.
                for name in _names_bound_by(stmt, blocks=False):
                    _record(name, entry)
                for attr in ("body", "orelse", "finalbody"):
                    nested = getattr(stmt, attr, None) or []
                    _walk(
                        nested,
                        straight and isinstance(stmt, ast.For) and attr == "body",
                    )
                for handler in getattr(stmt, "handlers", None) or []:
                    _walk(handler.body, False)
            else:
                # A store through a name (``x[i] = v``) changes what it holds:
                # a write of it here.
                for name in _names_bound_by(stmt, through=True):
                    _record(name, entry)

    _walk(body, True)

    read_summaries: dict[int, tuple[dict[str, int], dict[str, int]]] = {}

    def _read_summary(stmts: list[ast.stmt]) -> tuple[dict[str, int], dict[str, int]]:
        """Count reads and their first statement once per lexical body.

        Testing every assignment by walking the whole body and its suffix
        costs quadratic time for large unrolled kernels. Equal body/total
        counts and a first read after the write prove the same dominance.
        """
        cached = read_summaries.get(id(stmts))
        if cached is not None:
            return cached
        counts: dict[str, int] = {}
        first: dict[str, int] = {}
        for position, statement in enumerate(stmts):
            for sub in ast.walk(statement):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    name = _canonical(sub.id)
                    counts[name] = counts.get(name, 0) + 1
                    first.setdefault(name, position)
        read_summaries[id(stmts)] = counts, first
        return counts, first

    total_reads, _ = _read_summary(body)

    assigns_by_target: dict[str, list[ast.expr]] = {}
    for canon, entries in bindings.items():
        if len(entries) != 1:
            continue
        stmt, stmts, idx, straight = entries[0]
        if not (
            straight
            and isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and _names_bound_by(stmt) == {stmt.targets[0].id}
        ):
            continue
        # Every read of the name must follow the write in its own list.
        local_reads, first_read = _read_summary(stmts)
        if (
            total_reads.get(canon, 0) != local_reads.get(canon, 0)
            or first_read.get(canon, len(stmts)) <= idx
        ):
            continue
        assigns_by_target[canon] = [stmt.value]
    return assigns_by_target, all_written


def _is_loop_invariant(
    name: str,
    assigns_by_target: dict[str, list[ast.expr]],
    all_written: set[str],
    loop_target: str | None,
    invariant_cache: dict[str, bool],
    visiting: set[str],
) -> bool:
    """Return True iff ``name`` is loop-invariant.

    Names are CANONICALIZED via the rename group map so that ``v_1_0``
    (which renames to ``mi``) is treated as the same variable as ``mi``.

    Definitions:
      - The loop's induction variable (``loop_target``) is NEVER invariant.
      - A name not written in the loop is invariant (assumed defined
        outside the loop and not mutated).
      - A name with exactly one binding in the loop, a plain assignment
        that runs before every read of the name within one iteration
        (``_collect_assigns_in_body`` admits it to ``assigns_by_target``
        only then), whose RHS is invariant, is invariant.
      - All other names (several bindings, a read before the write such as
        ``d = e`` at the end of a loop dividing by ``d``, a binding inside
        an ``if``/``while``/``with``, augassigns, tuple-destructured,
        etc.) are non-invariant.

    Uses memoization to avoid infinite recursion on cycles (cycles are
    treated as non-invariant).
    """
    canon = _canonical(name)
    canon_target = _canonical(loop_target) if loop_target is not None else None
    if canon == canon_target:
        return False
    if canon in invariant_cache:
        return invariant_cache[canon]
    if canon in visiting:
        # Cycle — conservatively non-invariant.
        invariant_cache[canon] = False
        return False
    if canon not in all_written:
        # Defined outside the loop, not mutated inside — invariant.
        invariant_cache[canon] = True
        return True
    rhs_list = assigns_by_target.get(canon)
    if rhs_list is None:
        # Was written via tuple destructure or augassign — conservatively
        # non-invariant.
        invariant_cache[canon] = False
        return False

    visiting.add(canon)
    invariant = True
    for rhs in rhs_list:
        # Loop-invariant if all Name reads in rhs are invariant AND rhs
        # contains no non-Name, non-Constant subexpressions referring to
        # the loop target.
        # First, conservatively forbid Subscript / Call / BinOp that we
        # can't fully analyze.  Actually, allow them — the deciding
        # factor is whether the rhs reads any non-invariant name.
        rhs_reads = names_read(rhs)
        for r in rhs_reads:
            if not _is_loop_invariant(
                r,
                assigns_by_target,
                all_written,
                loop_target,
                invariant_cache,
                visiting,
            ):
                invariant = False
                break
        if not invariant:
            break
    visiting.discard(canon)
    invariant_cache[canon] = invariant
    return invariant


def _resolve_root_name(
    name: str,
    assigns_by_target: dict[str, list[ast.expr]],
    all_written: set[str],
    visited: set[str],
) -> str | None:
    """Trace a chain of single-assignment ``x_copy = x_root`` aliases back
    to the root name defined OUTSIDE the loop.

    Every link must be in ``assigns_by_target``, i.e. a plain assignment
    that runs before each of its reads within one iteration
    (``_collect_assigns_in_body``); a link written anywhere else in the
    loop, or read before it is written, ends the resolution.  Returns the
    outermost name (one not in ``all_written``) or None when the chain
    can't be cleanly resolved (multiple defs, non-Name RHS, cycle, ...).
    """
    canon = _canonical(name)
    if canon in visited:
        return None
    if canon not in all_written:
        return canon
    rhs_list = assigns_by_target.get(canon)
    if rhs_list is None or len(rhs_list) != 1:
        return None
    rhs = rhs_list[0]
    if not isinstance(rhs, ast.Name):
        return None
    visited.add(canon)
    return _resolve_root_name(rhs.id, assigns_by_target, all_written, visited)


def _find_invariant_div_binops(
    loop_body: list[ast.stmt],
    loop_target: str | None,
) -> dict[str, list[ast.BinOp]]:
    """Walk loop_body and find ``x / DIVISOR`` BinOp nodes where DIVISOR
    is loop-invariant.  Maps the loop-EXTERNAL root divisor-name ->
    list of BinOp nodes.

    Only considers float-style divides (ast.Div), not floor-divides.
    """
    assigns_by_target, all_written = _collect_assigns_in_body(loop_body)
    invariant_cache: dict[str, bool] = {}
    found: dict[str, list[ast.BinOp]] = {}
    for stmt in loop_body:
        for sub in _outside_lambdas(stmt):
            if (
                isinstance(sub, ast.BinOp)
                and isinstance(sub.op, ast.Div)
                and isinstance(sub.right, ast.Name)
            ):
                divisor_name = sub.right.id
                if not _is_loop_invariant(
                    divisor_name,
                    assigns_by_target,
                    all_written,
                    loop_target,
                    invariant_cache,
                    set(),
                ):
                    continue
                # Resolve the divisor to its loop-EXTERNAL root name so
                # the hoisted reciprocal computation can reference a name
                # visible outside the loop.
                root = _resolve_root_name(
                    divisor_name, assigns_by_target, all_written, set()
                )
                if root is None:
                    continue
                found.setdefault(root, []).append(sub)
    return found


def _rewrite_div_to_mul(node: ast.BinOp, inv_name: str) -> None:
    """In-place rewrite of ``x / DIVISOR`` to ``x * INV_NAME``."""
    node.op = ast.Mult()
    node.right = ast.Name(id=inv_name, ctx=ast.Load())
    ast.fix_missing_locations(node)


def _reads_its_body_once_at_least(loop: ast.For) -> bool:
    """Whether tracing ``loop`` evaluates its body at least once, so that a
    value computed ahead of it from names its body reads reads nothing the
    loop would not: a staged loop (its body traced once whatever its trip
    count) or an unrolled one that ``_surely_runs``.  Ahead of an unrolled
    loop of no trips, ``1.0 / d`` would read ``d`` where nothing does."""
    return is_staged_loop(loop) or _surely_runs(loop)


def _hoist_invariant_recips_in_for(
    for_node: ast.For,
    parent_body: list[ast.stmt],
    for_idx: int,
    live_recips: dict[str, str] | None = None,
) -> int:
    """Try to hoist loop-invariant divisions in a single for-loop.

    ``live_recips`` maps divisor names to reciprocals hoisted earlier in the
    same body that are still valid (the divisor was not rebound since); a
    later sibling loop dividing by the same name reuses them instead of
    computing another reciprocal.  Returns the number of statements inserted
    before ``for_idx`` (so the caller can adjust subsequent indices).
    """
    if not _reads_its_body_once_at_least(for_node):
        return 0
    loop_target = for_node.target.id if isinstance(for_node.target, ast.Name) else None
    divisor_map = _find_invariant_div_binops(for_node.body, loop_target)
    if not divisor_map:
        return 0

    inserted = 0
    for divisor_name, binop_list in divisor_map.items():
        inv_name = live_recips.get(divisor_name) if live_recips is not None else None
        if inv_name is None:
            inv_name = _new_inv_name()
            decl = statement_from_string(f"{inv_name} = 1.0 / {divisor_name}")
            parent_body.insert(for_idx + inserted, decl)
            inserted += 1
            if live_recips is not None:
                live_recips[divisor_name] = inv_name
        for binop in binop_list:
            _rewrite_div_to_mul(binop, inv_name)
    return inserted


def _hoist_in_body(body: list[ast.stmt]) -> list[ast.stmt]:
    """Walk ``body`` recursively.  For each for-loop at this level, look
    for loop-invariant divisions and hoist the reciprocal computation.

    Returns the (possibly modified) body list — mutates in place when
    hoists fire.  Walks OUTER-IN so the outermost legal scope receives
    the hoist (avoids cascade aliases of the form
    ``_helion_inv_div_N = 1.0 * _helion_inv_div_{N+1}``).
    """
    if _is_placeholder_body(body):
        return body
    # OUTER-IN walk: hoist at this level first, then recurse into the
    # (possibly modified) child bodies.  By hoisting outermost first, the
    # nested bodies see ``... * _helion_inv_div_N`` (a Mult, not a Div)
    # and have nothing left to hoist — so they don't emit cascade aliases.
    # Reciprocals hoisted at this level stay valid for later sibling loops
    # until any statement (at this level or nested) binds their divisor again.
    live_recips: dict[str, str] = {}
    i = 0
    while i < len(body):
        stmt = body[i]
        if isinstance(stmt, ast.For) and not stmt.orelse:
            inserted = _hoist_invariant_recips_in_for(stmt, body, i, live_recips)
            # Skip past the inserted decls and the for-loop itself.
            i += inserted + 1
        else:
            i += 1
        for bound in _names_bound_by(stmt, through=True):
            live_recips.pop(_canonical(bound), None)
            live_recips.pop(bound, None)

    # Now recurse into nested bodies for any remaining hoists that are
    # only legal at deeper scopes (e.g., divisor defined inside the outer
    # loop but invariant w.r.t. an inner loop).
    for stmt in body:
        if isinstance(stmt, (ast.For, ast.While, ast.If, ast.With, ast.FunctionDef)):
            stmt.body = _hoist_in_body(stmt.body)
        if isinstance(stmt, (ast.For, ast.While, ast.If)):
            stmt.orelse = _hoist_in_body(stmt.orelse)
    return body


class _NameReplacer(ast.NodeTransformer):
    """Replace every Load reference to a name of ``new_names`` with the name
    it maps to.  No new name may be one of those replaced, so that one visit
    replaces what a visit per name would.

    Does NOT rewrite Store / Del contexts (we only care about read sites),
    nor inside a ``lambda``: a lambda that the alias step sees loads only its
    own parameters and names the body does not bind
    (``_holds_unmodeled_constructs``), so a name there that spells a
    replaced one is a parameter's.
    """

    def __init__(self, new_names: dict[str, str]) -> None:
        self.new_names = new_names

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if isinstance(node.ctx, ast.Load) and node.id in self.new_names:
            return ast.copy_location(
                ast.Name(id=self.new_names[node.id], ctx=ast.Load()), node
            )
        return node

    def visit_Lambda(self, node: ast.Lambda) -> ast.Lambda:
        return node


def _with_item_exprs(stmt: ast.With) -> list[ast.expr]:
    """What a ``with`` statement evaluates around its body: each item's
    context manager and the target its value is bound to, which reads names
    where it subscripts or takes an attribute (``as dest[i]``)."""
    exprs: list[ast.expr] = []
    for item in stmt.items:
        exprs.append(item.context_expr)
        if item.optional_vars is not None:
            exprs.append(item.optional_vars)
    return exprs


class _NamesReadOnce:
    """``names_read`` of each node it is asked about, found once: for the
    questions about one tree that nothing changes while they are asked
    (``_read_after_its_body`` for every alias of a body, each of which would
    walk the statements after that body again)."""

    def __init__(self) -> None:
        # By id; each entry holds its node, so the id stays its own.
        self._found: dict[int, tuple[ast.AST, set[str]]] = {}

    def __call__(self, node: ast.AST) -> set[str]:
        entry = self._found.get(id(node))
        if entry is None:
            entry = self._found[id(node)] = (node, names_read(node))
        return entry[1]


def _reads_before_rebinding(
    stmts: list[ast.stmt],
    name: str,
    reads: Callable[[ast.AST], set[str]] = names_read,
) -> bool | None:
    """Whether ``stmts``, run in order, read ``name`` before they rebind it:
    True for a read first, False for a rebinding first (a plain ``name =``
    at this level, which every later statement sees), None for neither.  A
    rebinding nested in a loop, branch or ``with`` covers only the reads
    after it in its own block: the block may not run (a loop of no trips, a
    branch not taken).  ``reads`` gives the names a node reads
    (``names_read``)."""
    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            if name in reads(stmt.value) or any(
                not isinstance(target, ast.Name) and name in reads(target)
                for target in stmt.targets
            ):
                return True
            if any(
                isinstance(target, ast.Name) and target.id == name
                for target in stmt.targets
            ):
                return False
            continue
        headers: list[ast.expr] = []
        blocks: list[list[ast.stmt]] = []
        if isinstance(stmt, ast.For):
            headers, blocks = [stmt.iter], [stmt.body, stmt.orelse]
        elif isinstance(stmt, (ast.If, ast.While)):
            headers, blocks = [stmt.test], [stmt.body, stmt.orelse]
        elif isinstance(stmt, ast.With):
            headers, blocks = _with_item_exprs(stmt), [stmt.body]
        else:
            # A name an AugAssign rebinds it reads first; any other statement
            # only reads.
            if name in reads(stmt) or (
                isinstance(stmt, ast.AugAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == name
            ):
                return True
            continue
        if any(name in reads(header) for header in headers):
            return True
        if any(_reads_before_rebinding(block, name, reads) for block in blocks):
            return True
    return None


def _headers(stmt: ast.stmt) -> list[ast.expr]:
    """The expressions ``stmt`` evaluates around its blocks: a loop's
    iterable or test, a branch's test, a ``with``'s items
    (``_with_item_exprs``)."""
    if isinstance(stmt, ast.For):
        return [stmt.iter]
    if isinstance(stmt, (ast.If, ast.While)):
        return [stmt.test]
    if isinstance(stmt, ast.With):
        return _with_item_exprs(stmt)
    return []


def _blocks(stmt: ast.stmt) -> list[list[ast.stmt]]:
    if isinstance(stmt, (ast.For, ast.While, ast.If)):
        return [stmt.body, stmt.orelse]
    if isinstance(stmt, (ast.With, ast.FunctionDef)):
        return [stmt.body]
    return []


def _read_after_its_body(
    name: str,
    scopes: _Scopes,
    reads: Callable[[ast.AST], set[str]] = names_read,
) -> bool:
    """Whether a read outside the body that binds ``name`` can see that
    binding.  At each enclosing level, innermost first, such a read is one
    that runs after the body and before a rebinding hides it:

    * in the holding statement itself: a loop's ``else`` block after its
      body, a ``while`` test after each pass of its body;
    * where the level is a loop's body or lies inside one, so that the
      holding statement runs again in the next iteration: its iterable or
      test, and its other blocks;
    * in the statements after the holding statement, or, where the level is
      a loop's body or lies inside one, before it in the next iteration.

    A plain rebinding at a level (``_reads_before_rebinding``) hides the
    binding from every later read.  ``reads`` gives the names a node reads
    (``names_read``)."""
    # Whether each level is a loop's body or lies inside one: the next
    # iteration runs all of it again, the branches off the path to the
    # binding's body included.
    repeats: list[bool] = []
    looped = False
    for _, _, loop_body, _ in reversed(scopes):
        looped = looped or loop_body
        repeats.append(looped)
    repeats.reverse()
    for (body, index, _, block), repeated in zip(scopes, repeats, strict=True):
        holder = body[index]
        if isinstance(holder, (ast.For, ast.While)) and block is holder.body:
            if _reads_before_rebinding(holder.orelse, name, reads):
                return True
        if isinstance(holder, ast.While) and name in reads(holder.test):
            return True
        if repeated:
            if any(name in reads(header) for header in _headers(holder)):
                return True
            if any(
                _reads_before_rebinding(other, name, reads)
                for other in _blocks(holder)
                if other is not block
            ):
                return True
        after = _reads_before_rebinding(body[index + 1 :], name, reads)
        if after is not None:
            return after
        if repeated and _reads_before_rebinding(body[:index], name, reads):
            return True
    return False


def _inline_invariant_aliases_in_body(
    body: list[ast.stmt], scopes: _Scopes = ()
) -> None:
    """Inline pure SSA-style alias chains of the form ``NAME = ROOT_NAME``
    in ``body`` (single straight-line scope only).

    The alias chain ``mi_copy = mi; mi_copy_0 = mi_copy`` (typical of
    Helion's SSA maintenance, inserted by
    ``inductor_lowering.py::call_kernel_subgraph`` to handle phi nodes
    on loop inputs) collapses to direct ``mi`` reads with both alias
    assignments removed.

    Safety rule: an alias ``NAME = ROOT`` is inlinable iff
      1. ``NAME`` is assigned exactly ONCE in this body
      2. ``NAME`` has no Load references inside nested scopes (the
         ROOT's value seen there could differ from the snapshot)
      3. Every Load of ``NAME`` at this level comes after the alias
         definition (an earlier one, in a loop's body, reads the previous
         iteration's snapshot) and strictly BEFORE any assignment to
         ``ROOT`` at this level that comes after the alias definition
         (so the inlined ``ROOT`` read returns the same value the snapshot
         would have).  A chain link ``NAME_0 = NAME`` is such a Load of
         ``NAME``.
      4. No read outside ``body`` sees this binding of ``NAME``
         (``_read_after_its_body``: after the body, in a re-evaluated loop
         header or test, or in the next iteration of an enclosing loop): a
         name bound in a loop body stays bound after the loop, and a packet
         store flushed after a constexpr V-loop addresses its row through
         the snapshot its scalar store took inside the loop
         (``LanePacketEmitter.flush_store``: ``v_23_copy = v_23`` in the
         V-loop, ``_cute_store_u16_vec(out0.iterator + v_23_copy * ...)``
         after it).  Dropped as unused there, the snapshot left the flush an
         undefined name, and its root then went as dead.  The same name
         bound again ahead of a read (a peeled copy of the loop takes its
         own snapshot) hides this binding from that read.

    An assignment of a name, for rules 1 and 3, is a write to it anywhere
    in a statement at this level -- in a nested block, a loop target, an
    augmented or destructuring assignment, a walrus -- counted at that
    statement's index.

    Chains are resolved transitively: ``c_N -> c_{N-1} -> ... -> ROOT``
    inline directly to ``ROOT`` when every intermediate link satisfies
    the rule.

    Mutates ``body`` in place.  Does NOT recurse into nested bodies —
    the caller's outer walk handles those.
    """

    # Pass 1: collect single-Name aliases (target = Name) along with
    # position; remember when a name is assigned more than once so we
    # can disqualify it later.  Only the ``_copy`` snapshots that
    # ``inductor_lowering.call_kernel_subgraph`` inserts for loop-input
    # phi handling are eligible aliases — user-level reassignments
    # like ``mi = mi_next`` happen to share the ``target = Name`` shape
    # but are NOT snapshots and must be left intact (inlining them
    # would shift the loop-carry to the per-iter update value).
    def _is_helion_snapshot_alias(target: str, rhs: str) -> bool:
        # Helion's loop-input phi snapshot generates ``X_copy``,
        # ``X_copy_0``, ``X_copy_1_0`` etc. — all contain ``_copy`` and
        # have the chain root (or an earlier link of the same chain) as
        # the RHS Name.  User-level reassignments (``mi = mi_next``)
        # don't contain ``_copy`` in the target and stay intact.
        return "_copy" in target and target.startswith(rhs)

    if not any(
        (assignment := name_assignment(stmt)) is not None
        and isinstance(assignment[1], ast.Name)
        and _is_helion_snapshot_alias(assignment[0], assignment[1].id)
        for stmt in body
    ):
        return

    alias_def_idx: dict[str, int] = {}
    alias_rhs: dict[str, str] = {}
    multi_assigned: set[str] = set()
    non_alias_assign_idx: dict[str, list[int]] = {}

    def _record_write(name: str, idx: int) -> None:
        """A write to ``name`` at ``idx`` other than an alias definition."""
        if name in alias_def_idx:
            multi_assigned.add(name)
        non_alias_assign_idx.setdefault(name, []).append(idx)
        # Also record this write under its canonical (post-rename)
        # name so the Pass-4 root-reassignment safety check can see
        # that a snapshot's chain root is reassigned through a renamed
        # alias (e.g. ``v_9 = acc_cnt + ...`` writes canonical
        # ``acc_cnt``). Without this, a snapshot taken before that
        # write could be inlined past the reassignment, dropping the
        # loop-carried value.
        canon = _RENAME_GROUPS.get(name, name)
        if canon != name:
            non_alias_assign_idx.setdefault(canon, []).append(idx)

    for idx, stmt in enumerate(body):
        # Every binding in the statement but its plain target -- in a nested
        # block (``if c: x = y``), a loop target, an augmented or a
        # destructuring assignment, a comprehension's target
        # (``_names_bound_by``) -- is a reassignment at this index too: Pass
        # 4 must not inline a snapshot of ``x`` past it, where the snapshot
        # holds the value from before it and the root may not.
        assignment = name_assignment(stmt)
        written = _names_bound_by(assignment[1] if assignment else stmt)
        for name in written:
            _record_write(name, idx)
        if assignment is None:
            continue
        assert isinstance(stmt, ast.Assign)
        name = assignment[0]
        # A snapshot-shaped name (``X_copy_..._N``) is load-bearing
        # when it participates in an ``ast_rename`` group — either as
        # a variant that collapses to a user-visible canonical, or as
        # the canonical itself when other variants rename TO it.  In
        # either case the assignment is the end-of-iter loop-carry
        # update for some user variable; treat it as a non-alias
        # assignment so the rewrite still inlines its RHS alias chain
        # but the statement itself is preserved.
        is_loop_carry_snapshot = name in _RENAME_GROUPS
        if (
            isinstance(stmt.value, ast.Name)
            and not is_loop_carry_snapshot
            and _is_helion_snapshot_alias(name, stmt.value.id)
        ):
            if name in alias_def_idx or name in non_alias_assign_idx:
                multi_assigned.add(name)
            alias_def_idx[name] = idx
            alias_rhs[name] = stmt.value.id
        else:
            _record_write(name, idx)
    for name in multi_assigned:
        alias_def_idx.pop(name, None)
        alias_rhs.pop(name, None)
    if not alias_def_idx:
        return

    # Pass 2: resolve each alias to its chain root (following
    # alias_rhs until we hit a non-alias name).
    def _resolve(name: str, visited: set[str]) -> str | None:
        if name in visited:
            return None  # cycle
        if name not in alias_rhs:
            return name
        visited.add(name)
        return _resolve(alias_rhs[name], visited)

    alias_to_root: dict[str, str] = {}
    for name in alias_def_idx:
        root = _resolve(name, set())
        if root is not None and root != name:
            alias_to_root[name] = root

    if not alias_to_root:
        return

    # Pass 3: collect Load refs per name at THIS level and per name
    # inside nested scopes.  We need to bail when a name is referenced
    # inside a nested for/if/with body, because the ROOT's value at
    # that point may differ from the alias snapshot.
    top_level_loads: dict[str, list[int]] = {n: [] for n in alias_to_root}
    nested_loads: set[str] = set()

    def _collect_loads(node: ast.AST, into: set[str]) -> None:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                into.add(sub.id)

    for idx, stmt in enumerate(body):
        # Skip the alias's own RHS (a single Name that's about to be dropped).
        is_alias_def = (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id in alias_to_root
            and isinstance(stmt.value, ast.Name)
        )
        if is_alias_def:
            # A chain link ``NAME_0 = NAME`` reads ``NAME`` here: if
            # ``NAME_0`` stays and ``NAME`` goes, the rewrite moves that
            # read to the root, so it must see no reassignment of the root
            # before it either.
            assert isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Name)
            if stmt.value.id in top_level_loads:
                top_level_loads[stmt.value.id].append(idx)
            continue
        if isinstance(stmt, (ast.For, ast.If, ast.While, ast.With)):
            # Iter / test / context expressions are top-level reads.
            header_loads: set[str] = set()
            if isinstance(stmt, ast.For):
                _collect_loads(stmt.iter, header_loads)
            elif isinstance(stmt, (ast.If, ast.While)):
                _collect_loads(stmt.test, header_loads)
            else:
                for expr in _with_item_exprs(stmt):
                    _collect_loads(expr, header_loads)
            for name in header_loads:
                if name in top_level_loads:
                    top_level_loads[name].append(idx)
            # Body / orelse loads are nested.
            for nested_stmt in getattr(stmt, "body", []):
                _collect_loads(nested_stmt, nested_loads)
            for nested_stmt in getattr(stmt, "orelse", []) or []:
                _collect_loads(nested_stmt, nested_loads)
        else:
            # Any other statement reads what it names, at this level (the
            # RHS and the target subscripts of a straight-line statement).
            loads_here: set[str] = set()
            _collect_loads(stmt, loads_here)
            for name in loads_here:
                if name in top_level_loads:
                    top_level_loads[name].append(idx)

    # Drop aliases used inside nested scopes — the snapshot semantics
    # don't survive the boundary.
    for name in list(alias_to_root):
        if name in nested_loads:
            del alias_to_root[name]
            top_level_loads.pop(name, None)

    if not alias_to_root:
        return

    # Pass 4: positional safety check.  The chain's snapshot is taken at
    # the FIRST link (the one whose RHS is the chain root); inlining a
    # leaf use to the root is safe only when the root is not reassigned
    # between that snapshot position and every use of the leaf.

    def _snapshot_idx(alias: str) -> int:
        """Walk the chain to the link whose RHS is the chain root and
        return its definition index — that's when the snapshot was
        taken.  For a single-link alias this is just ``alias_def_idx[alias]``.
        """
        current = alias
        seen: set[str] = set()
        while current in alias_rhs and alias_rhs[current] in alias_rhs:
            if current in seen:
                return alias_def_idx[alias]
            seen.add(current)
            current = alias_rhs[current]
        return alias_def_idx.get(current, alias_def_idx[alias])

    def _link_reads_ahead(alias: str) -> bool:
        """Whether a link of ``alias``'s chain reads a link defined after
        it in this body."""
        current, seen = alias, set()
        while current in alias_rhs and alias_rhs[current] in alias_def_idx:
            if current in seen:
                return True
            seen.add(current)
            if alias_def_idx[alias_rhs[current]] > alias_def_idx[current]:
                return True
            current = alias_rhs[current]
        return False

    safe_aliases: dict[str, str] = {}
    for alias, root in alias_to_root.items():
        snapshot_idx = _snapshot_idx(alias)
        uses = top_level_loads.get(alias, [])
        # ROOT reassignments at this level: any non-alias assignment
        # of ROOT, plus any alias assignment to ROOT (those candidates
        # are dropped only after the safety check, so they still count
        # as reassignment points if they exist).
        root_assign_idxs = list(non_alias_assign_idx.get(root, []))
        # Also count reassignments of ROOT's canonical (post-rename)
        # name: a renamed alias like ``v_9 = acc_cnt + ...`` writes the
        # same logical loop-carried variable as ``root``, and inlining
        # the snapshot past it would drop the carried value.
        canon_root = _RENAME_GROUPS.get(root, root)
        if canon_root != root:
            root_assign_idxs.extend(non_alias_assign_idx.get(canon_root, []))
        if root in alias_def_idx:
            root_assign_idxs.append(alias_def_idx[root])
        # Reassignments strictly between the snapshot and any use are
        # unsafe to inline through.
        if not uses:
            # Unused alias; safe to drop (no replacements needed).
            safe_aliases[alias] = root
            continue
        if min(uses) < alias_def_idx[alias] or _link_reads_ahead(alias):
            # A read before the definition, in a loop's body, sees the
            # previous iteration's snapshot (or one bound outside), not
            # the root's value at the read; so does a link that reads a
            # link defined after it (``x_copy_0 = x_copy`` ahead of
            # ``x_copy = x``).
            continue
        last_use = max(uses)
        offending = [i for i in root_assign_idxs if snapshot_idx <= i <= last_use]
        if not offending:
            safe_aliases[alias] = root

    # Rule 4, last, so that it looks outside the body only for the aliases
    # the rewrite would drop: keep every one a read outside the body sees.
    # (The names each node reads, found once for every alias: the enclosing
    # bodies do not change until the rewrite below.)
    reads = _NamesReadOnce()
    safe_aliases = {
        alias: root
        for alias, root in safe_aliases.items()
        if not _read_after_its_body(alias, scopes, reads)
    }
    if not safe_aliases:
        return

    # Pass 5: rewrite the body in place — drop the dead alias defs and
    # rewrite the Load references at this level to point at the chain root.
    # (A root is no alias, ``_resolve``: one visit of a statement replaces
    # every alias.)
    replacer = _NameReplacer(safe_aliases)
    new_stmts: list[ast.stmt] = []
    for stmt in body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id in safe_aliases
            and isinstance(stmt.value, ast.Name)
        ):
            continue
        stmt = replacer.visit(stmt)
        ast.fix_missing_locations(stmt)
        new_stmts.append(stmt)
    body[:] = new_stmts


# The node kinds and statement forms that every step of this module models,
# the five of ``hoist_loop_invariant_recips`` and the exact division's redo:
# those that the bodies these passes are given hold, as a census of the
# suite's bodies found them, and no others.  ``_holds_unmodeled_constructs``
# asks at the entry of both passes whether a body holds anything else, and
# such a body comes back as it came.  The statements of the modeled forms bind
# names only by a stored ``Name`` (``_names_bound_by``), and open no scope but
# a list comprehension (it runs where it stands, and its targets count as
# bindings of its statement) and a ``lambda`` (let through only where it
# reads nothing of the body; the three matchers do not look into it:
# ``_outside_lambdas``).
_MODELED_NODES = (
    ast.Assign,
    ast.AugAssign,
    ast.Expr,
    ast.For,
    ast.While,
    ast.If,
    ast.With,
    ast.withitem,
    ast.Pass,
    ast.Assert,
    ast.Name,
    ast.Constant,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Starred,
    ast.Call,
    ast.keyword,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Tuple,
    ast.List,
    ast.Dict,
    ast.ListComp,
    ast.comprehension,
    ast.Lambda,
    ast.arguments,
    ast.arg,
    ast.expr_context,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
)


def _element_of_a_name(node: ast.expr) -> bool:
    """``x[...]``: a subscript of a name."""
    return isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)


def _store_is_modeled(target: ast.expr) -> bool:
    """A target of the forms the census found: a name, ``x[...]``,
    ``x[...][...]``, ``x.attr``, a tuple of names, a tuple of ``x[...]``.
    The lowering builds some targets in a ``Load`` context; a target binds
    by its position (``_names_bound_by``), whatever its context."""
    if isinstance(target, ast.Name):
        return True
    if isinstance(target, ast.Attribute):
        return isinstance(target.value, ast.Name)
    if isinstance(target, ast.Subscript):
        return isinstance(target.value, ast.Name) or _element_of_a_name(target.value)
    if isinstance(target, ast.Tuple) and target.elts:
        return all(isinstance(e, ast.Name) for e in target.elts) or all(
            _element_of_a_name(e) for e in target.elts
        )
    return False


def _form_is_modeled(node: ast.AST) -> bool:
    """Whether a statement or a comprehension has one of the forms the census
    found: an assignment of one target (``_store_is_modeled``), an augmented
    assignment of a name or of ``x[...]``, a ``for`` over a stored name and a
    ``while`` without an ``else``, a ``with`` of one item without ``as``, a
    comprehension over a name; any ``if``, expression statement, ``pass`` and
    ``assert``."""
    if isinstance(node, ast.Assign):
        return len(node.targets) == 1 and _store_is_modeled(node.targets[0])
    if isinstance(node, ast.AugAssign):
        return isinstance(node.target, ast.Name) or _element_of_a_name(node.target)
    if isinstance(node, ast.For):
        return isinstance(node.target, ast.Name) and not node.orelse
    if isinstance(node, ast.While):
        return not node.orelse
    if isinstance(node, ast.With):
        return len(node.items) == 1 and node.items[0].optional_vars is None
    if isinstance(node, ast.comprehension):
        return isinstance(node.target, ast.Name) and not node.is_async
    return True


def _outside_lambdas(node: ast.AST) -> Iterator[ast.AST]:
    """``ast.walk`` of ``node``, in its order, that does not enter a
    ``lambda``: its loads are of its own parameters or of names the body
    does not bind (``_holds_unmodeled_constructs``), and it runs where it is
    called."""
    todo = collections.deque([node])
    while todo:
        sub = todo.popleft()
        if not isinstance(sub, ast.Lambda):
            todo.extend(ast.iter_child_nodes(sub))
        yield sub


def _lambda_reads_only_its_own(
    node: ast.Lambda, visible: frozenset[str], bound: set[str]
) -> bool:
    """Whether ``node`` loads no name that ``bound`` holds, but for its own
    parameters (and ``visible``, those of the lambdas around it) in its body:
    its defaults run where it stands and may name no bound name at all.  The
    root of an attribute chain is the name it loads (``cute.math.max`` loads
    ``cute``).  A nested lambda is judged the same way."""
    args = node.args
    params = {
        arg.arg
        for arg in (
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            *(a for a in (args.vararg, args.kwarg) if a is not None),
        )
    }
    defaults = [*args.defaults, *(d for d in args.kw_defaults if d is not None)]
    return all(_loads_only(d, visible, bound) for d in defaults) and _loads_only(
        node.body, visible | params, bound
    )


def _loads_only(tree: ast.AST, visible: frozenset[str], bound: set[str]) -> bool:
    """Whether ``tree`` loads no name of ``bound`` outside ``visible``
    (``_lambda_reads_only_its_own``)."""
    todo: list[ast.AST] = [tree]
    while todo:
        node = todo.pop()
        if isinstance(node, ast.Lambda):
            if not _lambda_reads_only_its_own(node, visible, bound):
                return False
            continue
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in bound
            and node.id not in visible
        ):
            return False
        todo.extend(ast.iter_child_nodes(node))
    return True


def _holds_unmodeled_constructs(body: list[ast.stmt]) -> bool:
    """Whether a statement of ``body`` holds a node of a kind outside
    ``_MODELED_NODES``, a statement or comprehension of a form outside
    ``_form_is_modeled``, or a ``lambda`` that loads a name that a statement
    of ``body`` binds (``_names_bound_by``) other than its own parameters.
    Asked once, at the entry of each pass: no step of either runs on a body
    for which it answers yes."""
    if any(
        not isinstance(node, _MODELED_NODES) or not _form_is_modeled(node)
        for stmt in body
        for node in ast.walk(stmt)
    ):
        return True
    # The outermost lambdas; each judges the lambdas inside it.
    lambdas = [
        node
        for stmt in body
        for node in _outside_lambdas(stmt)
        if isinstance(node, ast.Lambda)
    ]
    if not lambdas:
        return False
    bound = set().union(*(_names_bound_by(stmt) for stmt in body))
    return not all(
        _lambda_reads_only_its_own(node, frozenset(), bound) for node in lambdas
    )


def _inline_invariant_aliases(
    body: list[ast.stmt], scopes: _Scopes = (), loop_body: bool = False
) -> list[ast.stmt]:
    """Walk down into every nested loop body and inline alias chains
    whose chain root is loop-external for THAT body.

    By doing this at every scope, even nested aliases get cleaned up.
    ``scopes`` holds the enclosing bodies (``_read_after_its_body``) and
    ``loop_body`` says whether ``body`` is a loop's.
    """
    if _is_placeholder_body(body):
        return body
    # Process this body first.
    _inline_invariant_aliases_in_body(body, scopes)
    # Recurse into for/while/if/with bodies that remain after rewrite.
    for index, stmt in enumerate(body):
        if isinstance(stmt, (ast.For, ast.While, ast.If, ast.With, ast.FunctionDef)):
            _inline_invariant_aliases(
                stmt.body,
                ((body, index, loop_body, stmt.body), *scopes),
                isinstance(stmt, (ast.For, ast.While)),
            )
        if isinstance(stmt, (ast.For, ast.While, ast.If)):
            _inline_invariant_aliases(
                stmt.orelse, ((body, index, loop_body, stmt.orelse), *scopes)
            )
    return body


_SCALE_COUNTER: list[int] = [0]


def _new_scaled_name(reserved: set[str], *, frame: bool) -> str:
    prefix = "frame" if frame else "scaled"
    while True:
        name = f"_helion_{prefix}_{_SCALE_COUNTER[0]}"
        _SCALE_COUNTER[0] += 1
        if name not in reserved:
            return name


def _is_numeric_const(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float))


def _find_sub_assign_in_body(
    name: str,
    assigns_by_target: dict[str, list[ast.expr]],
) -> ast.BinOp | None:
    """If ``name`` has exactly ONE assignment whose RHS is a ``BinOp(Sub)``
    of the form ``A - INV`` (where INV is a Name), return that Sub.

    Otherwise return None.
    """
    rhs_list = assigns_by_target.get(name)
    if rhs_list is None or len(rhs_list) != 1:
        return None
    rhs = rhs_list[0]
    if isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.Sub):
        return rhs
    return None


@dataclasses.dataclass
class _Placement:
    """Where the expression nodes of a loop body sit and where its statement
    lists bind each variable: one walk of the body for the first, one of a
    list for the second, for all the named matches of a pass over the body.
    """

    # id(node) -> the innermost statement list with a statement that holds
    # the node, and that statement's index.  None for a node object that
    # sits at two positions (one statement spliced into two places): it has
    # no one position to check from.  The contents of ``except`` handlers
    # are left out.
    positions: dict[int, tuple[list[ast.stmt], int] | None]
    # id(statement list) -> variable -> the sorted indices of the statements
    # that bind it, anywhere inside them.
    bindings: dict[int, dict[str, list[int]]] = dataclasses.field(default_factory=dict)

    @staticmethod
    def of(stmts: list[ast.stmt]) -> _Placement:
        positions: dict[int, tuple[list[ast.stmt], int] | None] = {}

        def visit(stmts: list[ast.stmt]) -> None:
            for idx, stmt in enumerate(stmts):
                nested = [
                    block
                    for field in ("body", "orelse", "finalbody")
                    if isinstance(block := getattr(stmt, field, None), list)
                ]
                # A compound statement holds its header's nodes; its blocks'
                # statements hold their own.
                holders = (
                    [
                        child
                        for child in ast.iter_child_nodes(stmt)
                        if not isinstance(child, (ast.stmt, ast.excepthandler))
                    ]
                    if nested
                    else [stmt]
                )
                for holder in holders:
                    for node in ast.walk(holder):
                        key = id(node)
                        positions[key] = None if key in positions else (stmts, idx)
                for block in nested:
                    visit(block)

        visit(stmts)
        return _Placement(positions)

    def binds_between(
        self, stmts: list[ast.stmt], after: int, before: int, variables: set[str]
    ) -> bool:
        """Whether a statement of ``stmts`` strictly between the two indices
        binds one of ``variables`` (canonical names)."""
        index = self.bindings.get(id(stmts))
        if index is None:
            index = self.bindings[id(stmts)] = {}
            for idx, stmt in enumerate(stmts):
                bound = _names_bound_by(stmt, through=True)
                for variable in {_canonical(name) for name in bound}:
                    index.setdefault(variable, []).append(idx)
        for variable in variables:
            where = index.get(variable, ())
            first = bisect.bisect_right(where, after)
            if first < len(where) and where[first] < before:
                return True
        return False


# The conversions the scale hoist looks through: the DSL's constructors of
# fp32 and fp64, as the CuTe printers spell them (``dtypes.CUTLASS_DTYPE_NAME``).
# ``f(A - INV) * C`` becomes ``f(A) * C - INV * C``: the conversion moves from
# the difference to ``A``, so the subtraction is taken in the types of
# ``f(A) * C`` and ``INV * C`` instead of ``A``'s, which changes its precision
# and its range (``cutlass.Float64`` of an fp32 difference that overflows to
# infinity becomes a finite fp64 value), and where ``f`` narrows ``A`` its
# rounding can be all of the difference: ``cutlass.Float32`` of an fp64 value
# or of an integer beyond 2**24, ``cutlass.Float64`` of an integer beyond
# 2**53.  The pass does not know ``A``'s type, so these stay the hoist's
# ``fast_math`` approximation.  An fp16, bf16, integer or 8-bit-float
# conversion narrows an fp32 value (fp16(2049) - 2048 is 0) and is never
# looked through; ``abs``, a math function or a user's function is no
# conversion at all.
_SCALE_CAST_NAMES = frozenset(
    CUTLASS_DTYPE_NAME[dtype] for dtype in (torch.float32, torch.float64)
)


def _scale_cast(node: ast.expr) -> ast.Call | None:
    """``node`` if it is a ``_SCALE_CAST_NAMES`` conversion of one value."""
    if (
        isinstance(node, ast.Call)
        and len(node.args) == 1
        and not node.keywords
        and ast.unparse(node.func) in _SCALE_CAST_NAMES
    ):
        return node
    return None


# The nodes of an operand that reads only variables: names, constants and
# arithmetic on them (``_read_moves_to_the_product``).
_PLAIN_OPERAND_NODES = (
    ast.Name,
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.expr_context,
    ast.operator,
    ast.unaryop,
)


def _read_moves_to_the_product(
    placement: _Placement,
    sub_node: ast.BinOp,
    mult_node: ast.BinOp,
    operand: ast.expr,
) -> bool:
    """Pattern B rewrites ``t = A - INV`` ... ``u = t * CONST`` into
    ``u = A * CONST - SCALED``: ``operand`` (``A``) is read at the product
    instead of at the subtraction.  Whether that reads the same values: the
    two statements are in one statement list, the product's runs its
    expressions once, when it runs, ``operand`` is names, constants and
    arithmetic on them, and no statement after the subtraction, up to and
    including the product's own, binds, anywhere inside it, a variable that
    ``operand`` reads (canonically: a name the rename merges with one of
    them binds it too).  ``d = prev - m``,
    ``prev = cur``, ``exp(d)`` must keep reading the old ``prev``; a
    subscript, an attribute or a call may read memory that a statement
    between them writes (``d = a[0] - m``, ``a[0] = 4.0``), which no name
    binding shows, so such an operand is left where it is."""
    if not all(isinstance(node, _PLAIN_OPERAND_NODES) for node in ast.walk(operand)):
        return False
    held = placement.positions.get(id(sub_node))
    product = placement.positions.get(id(mult_node))
    if held is None or product is None or held[0] is not product[0]:
        return False
    stmts, sub_idx = held
    mult_idx = product[1]
    sub_stmt = stmts[sub_idx]
    if not (
        sub_idx < mult_idx
        and isinstance(sub_stmt, ast.Assign)
        and sub_stmt.value is sub_node
        and isinstance(stmts[mult_idx], _EAGER_STMT_TYPES)
    ):
        return False
    read = {
        _canonical(node.id) for node in ast.walk(operand) if isinstance(node, ast.Name)
    }
    # Through the product's own statement: a binding in it (a comprehension's
    # target around the product) can come before the product reads.
    return not placement.binds_between(stmts, sub_idx, mult_idx + 1, read)


def _exponential_inputs(body: list[ast.stmt]) -> set[ast.AST]:
    """Expressions that can feed an exponential, including named products.

    Follow all definitions of each variable once, across loop boundaries
    and through the names that ast_rename will merge. An extra definition
    only keeps a subtraction centered instead of distributing its scale.
    """
    pending: list[ast.AST] = []
    mutations: list[ast.AST] = []
    assignments = []
    for stmt in body:
        for node in _outside_lambdas(stmt):
            if isinstance(node, (ast.Assign, ast.AugAssign)):
                assignments.append(node)
                # A store to slots[i] can reach a read through another
                # name for the same container, just like slots.append().
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                if any(
                    # Generated targets can retain an expression's Load context.
                    isinstance(t, (ast.Subscript, ast.Attribute))
                    for target in targets
                    for t in ast.walk(target)
                ):
                    mutations.append(node.value)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in _REDO_LIST_MUTATORS:
                    mutations.append(node)
                elif (
                    len(node.args) == 1
                    and node.func.attr in ("exp", "exp2")
                    and ast.unparse(node.func)
                    in ("cute.math.exp", "cute.math.exp2", "cute.arch.exp2")
                ):
                    pending.append(node.args[0])
    if not pending:
        return set()
    # A trace-time list can carry a product out of its loop, possibly
    # through another name for the list. Keep values passed to its mutators
    # centered without having to prove which reads see each element.
    pending.extend(mutations)
    definitions: dict[str, list[ast.expr]] = {}
    for assignment in assignments:
        for name in _names_bound_by(assignment, through=True):
            definitions.setdefault(_canonical(name), []).append(assignment.value)
    inputs: set[ast.AST] = set()
    while pending:
        node = pending.pop()
        if node in inputs:
            continue
        inputs.add(node)
        if isinstance(node, ast.Name):
            pending.extend(definitions.pop(_canonical(node.id), ()))
        pending.extend(ast.iter_child_nodes(node))
    return inputs


def _find_invariant_scale_subs(
    loop_body: list[ast.stmt],
    loop_target: str | None,
    exponents: set[ast.AST] | None = None,
) -> dict[tuple[str, float | None], list[tuple[ast.BinOp, ast.BinOp, str]]]:
    """Walk loop_body and find one of two patterns equivalent to
    ``(A - B) * CONST`` where one of A/B is loop-invariant:

      Pattern A (in-place Sub):
        ``BinOp(Mult)`` with a numeric Constant on one side and the
        other side either a ``BinOp(Sub)`` directly or a single-arg Call
        (cast) wrapping a Sub.

      Pattern B (Sub assigned to a Name earlier):
        ``BinOp(Mult)`` with a numeric Constant on one side and the
        other side a Name (possibly cast-wrapped) where the Name has
        exactly ONE Assign in the loop body whose RHS is a Sub, and the
        Sub's other operand reads the same values at the product
        (``_read_moves_to_the_product``).

    For each match, returns a tuple ``(mult_binop, sub_binop, inv_side)``
    where ``inv_side`` is ``"right"`` (``A - INV``) or ``"left"``
    (``INV - A``).

    Maps ``(root_name_of_INVARIANT, const_value)`` -> list of those
    tuples so the caller can rewrite each to use a single hoisted
    ``INVARIANT * CONST`` scaled name. For an exponential centered on an
    invariant, ``None`` requests a snapshot of the unscaled frame instead.
    """
    assigns_by_target, all_written = _collect_assigns_in_body(loop_body)
    invariant_cache: dict[str, bool] = {}
    found: dict[tuple[str, float | None], list[tuple[ast.BinOp, ast.BinOp, str]]] = {}
    if exponents is None:
        exponents = _exponential_inputs(loop_body)
    # Where each node sits, for Pattern B; built at its first match.
    placement: _Placement | None = None

    def _peel_cast(node: ast.expr) -> ast.expr:
        """If ``node`` is a float conversion of one value
        (``_scale_cast``), return that value; else node."""
        cast = _scale_cast(node)
        return cast.args[0] if cast is not None else node

    for stmt in loop_body:
        for sub in _outside_lambdas(stmt):
            if not (isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult)):
                continue
            # Identify which side is the constant.
            const_side: ast.Constant | None = None
            other_side: ast.expr | None = None
            if _is_numeric_const(sub.right):
                const_side = sub.right  # type: ignore[assignment]
                other_side = sub.left
            elif _is_numeric_const(sub.left):
                const_side = sub.left  # type: ignore[assignment]
                other_side = sub.right
            if const_side is None or other_side is None:
                continue
            # Peel off a single cast wrapper if present.
            inner = _peel_cast(other_side)

            sub_node: ast.BinOp | None = None
            # Pattern A: inner is a Sub directly.
            if isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Sub):
                sub_node = inner
            # Pattern B: inner is a Name that points to a single-assigned Sub.
            elif isinstance(inner, ast.Name):
                sub_node = _find_sub_assign_in_body(inner.id, assigns_by_target)

            if sub_node is None:
                continue
            # Try invariant on the RIGHT of the Sub first (``A - INV``);
            # fall back to LEFT (``INV - A``).  Both rewrites still
            # preserve sign order.
            inv_side: str  # 'right' or 'left'
            inv_name: str | None = None
            if isinstance(sub_node.right, ast.Name) and _is_loop_invariant(
                sub_node.right.id,
                assigns_by_target,
                all_written,
                loop_target,
                invariant_cache,
                set(),
            ):
                inv_side = "right"
                inv_name = sub_node.right.id
            elif isinstance(sub_node.left, ast.Name) and _is_loop_invariant(
                sub_node.left.id,
                assigns_by_target,
                all_written,
                loop_target,
                invariant_cache,
                set(),
            ):
                inv_side = "left"
                inv_name = sub_node.left.id
            else:
                continue
            assert inv_name is not None
            root = _resolve_root_name(inv_name, assigns_by_target, all_written, set())
            if root is None:
                continue
            # Pattern B moves the read of the Sub's other operand (``A``)
            # to the product.  Pattern A doesn't: the Sub stays in place.
            if sub_node is not inner:
                if placement is None:
                    placement = _Placement.of(loop_body)
                if not _read_moves_to_the_product(
                    placement,
                    sub_node,
                    sub,
                    sub_node.left if inv_side == "right" else sub_node.right,
                ):
                    continue
            const_val = const_side.value
            # This reassociation targets floating-point FMA expressions. Without
            # a typed integer proof, retain integer arithmetic exactly: turning
            # its scale into a float can round indices and add conversions.
            if not isinstance(const_val, float):
                continue
            # Scaling either operand first can overflow even for exp(x - x).
            # Keep both softmax (x - max) and softmin (min - x) centered.
            # An inline difference needs no further rewrite.
            centered = sub in exponents
            if centered and sub_node is inner:
                continue
            key = (root, None if centered else const_val)
            found.setdefault(key, []).append((sub, sub_node, inv_side))
    return found


def _rewrite_scale_sub_to_fma(
    node: ast.BinOp,
    sub_node: ast.BinOp,
    scaled_name: str,
    inv_side: str,
    assigns_by_target: dict[str, list[ast.expr]],
) -> None:
    """In-place rewrite of the outer ``cast(SUB) * CONST`` Mult.

    Two cases:

      ``inv_side == "right"``: ``cast(A - INV) * CONST`` becomes
      ``cast(A) * CONST - SCALED_NAME`` where ``SCALED_NAME = INV * CONST``.

      ``inv_side == "left"``: ``cast(INV - A) * CONST`` becomes
      ``SCALED_NAME - cast(A) * CONST``.

    The cast wrapper (if present) is preserved on the non-invariant
    side so the type stays consistent.  When ``A`` is a Name whose
    single assignment is already a ``cast(...)`` with the same target
    type, the outer cast is a redundant no-op and we strip it.
    """
    # Identify the const + other side again.
    if _is_numeric_const(node.right):
        other_side = node.left
        const_node = node.right
    else:
        other_side = node.right
        const_node = node.left

    # Peel off a single float conversion (``_scale_cast``).
    cast_call = _scale_cast(other_side)

    # The non-invariant operand of the Sub ("A") becomes the operand of
    # the new Mult.
    a_expr = sub_node.left if inv_side == "right" else sub_node.right

    # Build ``cast(A) * CONST`` (preserving cast if present), but skip
    # the outer cast when ``A`` is a Name already assigned ``cast(X)``
    # of the same target type — the outer wrap is a no-op.
    needs_cast = cast_call is not None
    if needs_cast and isinstance(a_expr, ast.Name) and cast_call is not None:
        a_rhs_list = assigns_by_target.get(a_expr.id)
        if a_rhs_list and len(a_rhs_list) == 1:
            a_rhs = a_rhs_list[0]
            if isinstance(a_rhs, ast.Call) and ast.unparse(a_rhs.func) == ast.unparse(
                cast_call.func
            ):
                needs_cast = False
    if needs_cast and cast_call is not None:
        new_a_mult_inner: ast.expr = ast.Call(
            func=cast_call.func, args=[a_expr], keywords=[]
        )
    else:
        new_a_mult_inner = a_expr
    new_a_mult = ast.BinOp(left=new_a_mult_inner, op=ast.Mult(), right=const_node)

    # Replace the outer Mult node with the FMA-friendly Sub.
    node.op = ast.Sub()
    if inv_side == "right":
        node.left = new_a_mult
        node.right = ast.Name(id=scaled_name, ctx=ast.Load())
    else:
        node.left = ast.Name(id=scaled_name, ctx=ast.Load())
        node.right = new_a_mult
    setattr(node, SCALED_SUBTRACTION_ATTR, True)
    ast.fix_missing_locations(node)


def _hoist_invariant_scaled_subs_in_for(
    for_node: ast.For,
    parent_body: list[ast.stmt],
    for_idx: int,
    reserved: set[str],
    exponents: set[ast.AST],
) -> int:
    """Hoist ``INV * CONST`` out of ``(A - INV) * CONST`` patterns where
    INV is loop-invariant.

    Returns the count of statements inserted before ``for_idx``.
    """
    if not _reads_its_body_once_at_least(for_node):
        return 0
    loop_target = for_node.target.id if isinstance(for_node.target, ast.Name) else None
    scale_map = _find_invariant_scale_subs(for_node.body, loop_target, exponents)
    if not scale_map:
        return 0

    # Re-collect assigns so the rewrite can drop redundant casts.
    assigns_by_target, _ = _collect_assigns_in_body(for_node.body)

    inserted = 0
    for (root_name, const_value), match_list in scale_map.items():
        scaled_name = _new_scaled_name(reserved, frame=const_value is None)
        rhs = root_name if const_value is None else f"{root_name} * {const_value!r}"
        decl = statement_from_string(f"{scaled_name} = {rhs}")
        parent_body.insert(for_idx + inserted, decl)
        inserted += 1
        for mult_node, sub_node, inv_side in match_list:
            if const_value is None:
                # The cluster pair needs a distinct snapshot per sweep.
                # Keep the conversion on the difference, as written.
                frame = ast.Name(id=scaled_name, ctx=ast.Load())
                shift = ast.BinOp(
                    left=frame if inv_side == "left" else sub_node.left,
                    op=ast.Sub(),
                    right=frame if inv_side == "right" else sub_node.right,
                )
                left = _is_numeric_const(mult_node.right)
                cast_call = _scale_cast(mult_node.left if left else mult_node.right)
                if cast_call is not None:
                    cast_call.args[0] = shift
                elif left:
                    mult_node.left = shift
                else:
                    mult_node.right = shift
                ast.fix_missing_locations(mult_node)
                continue
            _rewrite_scale_sub_to_fma(
                mult_node, sub_node, scaled_name, inv_side, assigns_by_target
            )
    return inserted


def _hoist_scaled_subs_in_body(
    body: list[ast.stmt], exponents: set[ast.AST], reserved: set[str] | None = None
) -> list[ast.stmt]:
    """Outer-in walk to hoist ``(A - INV) * CONST`` patterns."""
    if _is_placeholder_body(body):
        return body
    if reserved is None:
        reserved = {
            node.id
            for stmt in body
            for node in ast.walk(stmt)
            if isinstance(node, ast.Name)
        }
        reserved.update(_RENAME_GROUPS)
        reserved.update(_RENAME_GROUPS.values())
    i = 0
    while i < len(body):
        stmt = body[i]
        if isinstance(stmt, ast.For) and not stmt.orelse:
            inserted = _hoist_invariant_scaled_subs_in_for(
                stmt, body, i, reserved, exponents
            )
            i += inserted + 1
        else:
            i += 1

    for stmt in body:
        if isinstance(stmt, (ast.For, ast.While, ast.If, ast.With, ast.FunctionDef)):
            stmt.body = _hoist_scaled_subs_in_body(stmt.body, exponents, reserved)
        if isinstance(stmt, (ast.For, ast.While, ast.If)):
            stmt.orelse = _hoist_scaled_subs_in_body(stmt.orelse, exponents, reserved)
    return body


# Statements whose expressions are evaluated exactly once, in program
# order, when the statement runs.  Divisions inside compound statements
# (for/if/while headers) are left to the hoist above; their bodies are
# visited as blocks of their own.
_EAGER_STMT_TYPES = (
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Expr,
    ast.Return,
    ast.Assert,
)
# Expressions whose body runs later (or repeatedly) in its own scope; a
# reciprocal computed before the enclosing statement may be stale there.
_DEFERRED_EXPR_TYPES = (
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def _eager_nodes(stmt: ast.stmt) -> list[ast.AST]:
    """Breadth-first list of every node of ``stmt`` that is evaluated when
    ``stmt`` runs, skipping ``_DEFERRED_EXPR_TYPES`` subtrees."""
    nodes: list[ast.AST] = []
    todo: list[ast.AST] = [stmt]
    while todo:
        node = todo.pop(0)
        if isinstance(node, _DEFERRED_EXPR_TYPES):
            continue
        nodes.append(node)
        todo.extend(ast.iter_child_nodes(node))
    return nodes


def _names_bound_by(
    node: ast.AST,
    *,
    blocks: bool = True,
    comprehensions: bool = True,
    through: bool = False,
) -> set[str]:
    """Every name ``node`` may (re)bind anywhere inside it, for every step of
    this module that asks: each name in a binding position (an assignment's
    target, a tuple element of one, an augmented assignment's, a loop's, a
    comprehension's), by its position and whatever its context (the lowering
    builds some targets in a ``Load`` context), and each ``Store`` name.
    Every such step runs only on a body that ``_holds_unmodeled_constructs``
    admitted, whose statements bind names in no other way.  Nested bodies are included
    conservatively -- an ``if`` branch may or may not run, so any name it
    binds has to be treated as changed after the ``if`` -- unless ``blocks``
    is False, which leaves out the statement blocks of ``node`` itself (a
    compound statement's header alone).  A comprehension's target binds in
    the comprehension's own scope; a step that asks which names the body
    surely binds (the redo's ``_bound_before``) passes ``comprehensions``
    False to leave them out, the others count them as bindings of the
    statement, which only keeps more.  ``through`` adds the root name of
    every subscript or attribute the node stores to (``x[i] = v``,
    ``x.a[i] += v``): the store changes what the name holds without binding
    it, which the steps that take a name's value for unchanged across
    statements (the reciprocal hoist and sharing, the scale hoist) count as
    a write.
    """
    bound: set[str] = set()

    def bind(target: ast.expr) -> None:
        if isinstance(target, ast.Name):
            bound.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                bind(element)
        elif isinstance(target, ast.Starred):
            bind(target.value)
        elif through and isinstance(target, (ast.Subscript, ast.Attribute)):
            root = target.value
            while isinstance(root, (ast.Subscript, ast.Attribute)):
                root = root.value
            if isinstance(root, ast.Name):
                bound.add(root.id)

    todo = [node]
    while todo:
        sub = todo.pop()
        if not comprehensions and isinstance(sub, ast.ListComp):
            continue
        if isinstance(sub, ast.Assign):
            for target in sub.targets:
                bind(target)
        elif isinstance(sub, (ast.AugAssign, ast.For, ast.comprehension)):
            bind(sub.target)
        elif isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            bound.add(sub.id)
        todo.extend(
            child
            for child in ast.iter_child_nodes(sub)
            if blocks or sub is not node or not isinstance(child, ast.stmt)
        )
    return bound


def _is_reciprocal_div(node: ast.BinOp) -> bool:
    """``1.0 / d`` (or ``1 / d``) already IS a reciprocal -- e.g. a
    declaration the loop-invariant hoist emitted.  Rewriting it to
    ``1.0 * inv`` would only add a multiply."""
    left = node.left
    return (
        isinstance(left, ast.Constant)
        and isinstance(left.value, (int, float))
        and left.value == 1
    )


def _share_repeated_recips_in_block(body: list[ast.stmt]) -> None:
    """Sub-pass 3 for ONE straight-line block: divisions by the same
    divisor value share a single ``inv = 1.0 / d`` reciprocal.

    Divisions are grouped by ``(canonical divisor name, version)`` where
    the version is bumped after every statement that may rebind the
    divisor (``_names_bound_by``), so all members of a group observe the
    same value of ``d``.  Names are canonicalized through the rename-group
    map so a rebind through a to-be-renamed alias (``v_1_0`` -> ``mi``)
    also starts a new version.  Groups with at least two members get the
    reciprocal declared immediately before their first use (where ``d``
    is known to be bound) and every member rewritten to ``x * inv``.

    Mutates ``body`` in place.  Does NOT recurse into nested bodies --
    ``_share_repeated_recips_in_body`` handles those as separate blocks.
    """
    version: dict[str, int] = {}
    groups: dict[tuple[str, int], list[ast.BinOp]] = {}
    first_use: dict[tuple[str, int], int] = {}
    for idx, stmt in enumerate(body):
        if isinstance(stmt, _EAGER_STMT_TYPES):
            for node in _eager_nodes(stmt):
                if (
                    isinstance(node, ast.BinOp)
                    and isinstance(node.op, ast.Div)
                    and isinstance(node.right, ast.Name)
                    and not _is_reciprocal_div(node)
                ):
                    canon = _canonical(node.right.id)
                    key = (canon, version.get(canon, 0))
                    groups.setdefault(key, []).append(node)
                    first_use.setdefault(key, idx)
        # Rebinds take effect AFTER the statement's reads; a store through
        # the divisor (``d[i] = v``) changes it too.
        for name in _names_bound_by(stmt, through=True):
            canon = _canonical(name)
            version[canon] = version.get(canon, 0) + 1

    decls: list[tuple[int, int, ast.stmt]] = []
    for key, binops in groups.items():
        if len(binops) < 2:
            continue
        inv_name = _new_inv_name()
        # Spell the divisor as the first member does: that name is read
        # by the very statement the declaration is placed in front of.
        divisor = binops[0].right
        assert isinstance(divisor, ast.Name)
        decl = statement_from_string(f"{inv_name} = 1.0 / {divisor.id}")
        decls.append((first_use[key], len(decls), decl))
        for binop in binops:
            _rewrite_div_to_mul(binop, inv_name)
    # Insert back-to-front so earlier indices stay valid; the descending
    # group order for same-index declarations keeps them in program order.
    for idx, _order, decl in sorted(decls, key=operator.itemgetter(0, 1), reverse=True):
        body.insert(idx, decl)


def _share_repeated_recips_in_body(body: list[ast.stmt]) -> list[ast.stmt]:
    """Apply ``_share_repeated_recips_in_block`` to ``body`` and, recursively,
    to every nested block (each is an independent straight-line scope)."""
    if _is_placeholder_body(body):
        return body
    _share_repeated_recips_in_block(body)
    for stmt in body:
        if isinstance(stmt, (ast.For, ast.While, ast.If, ast.With, ast.FunctionDef)):
            stmt.body = _share_repeated_recips_in_body(stmt.body)
        if isinstance(stmt, (ast.For, ast.While, ast.If)):
            stmt.orelse = _share_repeated_recips_in_body(stmt.orelse)
    return body


def _collect_all_name_reads(body: list[ast.stmt]) -> set[str]:
    """Walk ``body`` recursively and return the set of all Name LOAD
    references anywhere in any statement RHS, expression, condition, or
    iter.

    Used by the DCE pass to identify Assign statements whose target is
    never read afterwards.
    """
    reads: set[str] = set()

    def _walk(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            # Skip the LHS targets of Assign but include the RHS.  Use
            # ast.walk on stmt.value to collect Loads.
            if isinstance(stmt, ast.Assign):
                reads.update(names_read(stmt.value))
                # Also collect from any non-Name LHS components
                # (Subscripts, Attributes — those count as reads of
                # base names).
                for target in stmt.targets:
                    if not isinstance(target, ast.Name):
                        reads.update(names_read(target))
                continue
            if isinstance(stmt, ast.AugAssign):
                reads.update(names_read(stmt.value))
                reads.update(names_read(stmt.target))
                continue
            if isinstance(stmt, ast.Expr):
                reads.update(names_read(stmt.value))
                continue
            if isinstance(stmt, ast.If):
                reads.update(names_read(stmt.test))
                _walk(stmt.body)
                _walk(stmt.orelse)
                continue
            if isinstance(stmt, ast.For):
                reads.update(names_read(stmt.iter))
                _walk(stmt.body)
                _walk(stmt.orelse)
                continue
            if isinstance(stmt, ast.While):
                reads.update(names_read(stmt.test))
                _walk(stmt.body)
                _walk(stmt.orelse)
                continue
            if isinstance(stmt, ast.With):
                for expr in _with_item_exprs(stmt):
                    reads.update(names_read(expr))
                _walk(stmt.body)
                continue
            if isinstance(stmt, ast.FunctionDef):
                # The body, and the decorators, defaults and annotations,
                # which run where the definition stands.
                reads.update(names_read(stmt))
                continue
            if isinstance(stmt, ast.Return):
                if stmt.value is not None:
                    reads.update(names_read(stmt.value))
                continue
            # Fallback: walk the whole stmt.
            reads.update(names_read(stmt))

    _walk(body)
    # An augmented assignment reads its target without a load of it: removing
    # the assignment ahead of ``v += 1`` would leave it a NameError.
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                reads.add(node.target.id)
    return reads


def _dce_pure_assigns(body: list[ast.stmt]) -> list[ast.stmt]:
    """Remove ``NAME = pure-expr`` statements where NAME is never read
    anywhere in the kernel, and ``pure-expr`` has no side effects.

    A pure-expr is conservatively any expression with no Call nodes, no
    comprehension and no starred element.

    Reads are collected ONCE across the ENTIRE body before any DCE so an
    assignment inside an ``if`` branch is never removed when the name is
    read in an enclosing scope (a per-scope read set would miss those outer
    reads and silently drop the assignment).  That whole-body read set also
    counts the reads of the statements removed here, so the head of a dead
    chain (``v_10 = v_9 - mi; v_X = v_10 + 1``) stays when only its tail is
    dead: every removal is decided against the same set, which makes one
    pass over each scope complete.

    Mutates ``body`` in place.
    """

    def _is_pure(node: ast.expr) -> bool:
        # A call, a comprehension, a starred element and a ``**`` in a dict
        # display may consume an iterator (``[x for x in it]``, ``[*it]``)
        # or have another effect.
        return all(
            not isinstance(sub, (ast.Call, ast.ListComp, ast.Starred))
            and not (isinstance(sub, ast.Dict) and None in sub.keys)
            for sub in ast.walk(node)
        )

    def _eligible_target(stmt: ast.Assign) -> str | None:
        if len(stmt.targets) != 1:
            return None
        target = stmt.targets[0]
        if not isinstance(target, ast.Name):
            return None
        # Only DCE names that look like compiler-generated temporaries
        # (start with ``v_``, ``_helion_``, or single-letter + digits).
        # This conservatively avoids DCE'ing user-defined names that
        # may be load-bearing for the renamer.
        name = target.id
        if not name.startswith(
            ("v_", "_helion_", "_tile_unroll_", "_mask_to", "_fuse_cache_")
        ):
            return None
        # Skip names that will be renamed by ``ast_rename`` to a name
        # other than themselves (e.g. ``v_8 -> di``).  Such names ARE
        # load-bearing: removing them would drop the assignment to the
        # user-visible ``di`` post-rename.
        canon = _RENAME_GROUPS.get(name, name)
        if canon != name:
            return None
        return name

    # The full body's reads: every scope decides against this one set, so a
    # name assigned in an ``if`` branch and read after it is never removed.
    reads = _collect_all_name_reads(body)

    def _walk(stmts: list[ast.stmt]) -> list[ast.stmt]:
        if _is_placeholder_body(stmts):
            return stmts
        new_stmts = []
        for stmt in stmts:
            if isinstance(
                stmt, (ast.For, ast.While, ast.If, ast.With, ast.FunctionDef)
            ):
                stmt.body = _walk(stmt.body)
            if isinstance(stmt, (ast.For, ast.While, ast.If)):
                stmt.orelse = _walk(stmt.orelse)
            if isinstance(stmt, ast.Assign):
                name = _eligible_target(stmt)
                if name is not None and name not in reads and _is_pure(stmt.value):
                    continue
            new_stmts.append(stmt)
        return new_stmts

    body[:] = _walk(body)
    return body


def _fill_emptied_bodies(body: list[ast.stmt]) -> None:
    """``pass`` into each body of a statement the steps recurse into that
    they left empty: the alias inlining drops dead snapshots and
    ``_dce_pure_assigns`` dead assignments, which may be all that a body
    held.  A body may not be empty; an ``else`` block may."""
    for stmt in body:
        if isinstance(stmt, (ast.For, ast.While, ast.If, ast.With, ast.FunctionDef)):
            _fill_emptied_bodies(stmt.body)
            if not stmt.body:
                stmt.body.append(ast.copy_location(ast.Pass(), stmt))
        if isinstance(stmt, (ast.For, ast.While, ast.If)):
            _fill_emptied_bodies(stmt.orelse)


# --------------------------------------------------------------------------
# Exact loop-invariant fp32 division hoist (the IEEE result, bit for bit)
# --------------------------------------------------------------------------
#
# ``v = x / d`` with an fp32 scalar divisor ``d`` that is invariant across a
# ``for`` loop becomes, once per divisor above the loop::
#
#     _helion_exdiv_y_K = 1.0 / d                                   # RN(1/d)
#     _helion_exdiv_lo_K, _helion_exdiv_hi_K = _cute_exact_div_bounds_f32(d)
#
# and the loop is speculated (the "redo" form)::
#
#     _helion_exdiv_min_K = cutlass.Float32(float('inf'))   # running min |x|
#     _helion_exdiv_max_K = cutlass.Float32(0.0)            # running max |x|
#     _helion_exdiv_save_K_acc = acc                        # loop-carried values
#     for ...:                                              # the speculative pass
#         v = cutlass.Float32(_cute_exact_div_fast_f32(x, d, y))
#         _helion_exdiv_min_K = cute.arch.fmin(_helion_exdiv_min_K, cute.math.abs(x), nan=True)
#         _helion_exdiv_max_K = cute.arch.fmax(_helion_exdiv_max_K, cute.math.abs(x), nan=True)
#     if _cute_exact_div_redo_f32(_helion_exdiv_min_K, _helion_exdiv_max_K, lo, hi):
#         acc = _helion_exdiv_save_K_acc                    # roll back, then
#         for ...:                                          # the original loop
#             v = x / d
#
# i.e. the Markstein quotient ``q = RN(x*y); r = RN(x - d*q); RN(q + r*y)``
# per element plus two FMNMX, and the hard cases (some ``|x|`` outside the
# hoisted window) re-dividing with ``div.rn.f32`` itself.  Every dividend
# of the loop inside the window means every speculative quotient was the
# IEEE one and the pass computed exactly what the original loop computes;
# otherwise (a NaN dividend makes the maximum NaN and fails the test too)
# the original loop runs from the restored state and overwrites every
# store.  That is sound only for loops that read no memory they write
# (tensor arguments need a disjointness proof, register fragments are per
# thread), contain nothing but pure arithmetic, plain loads and stores and
# per-iteration Python lists (no barriers, shuffles, reductions, atomics,
# async copies, control flow or unknown helpers), take no quotient into an
# address, array index or trip count, and whose loop-carried values are DSL
# scalars; ``_redo_eligible`` checks each condition.  The redo form goes on
# the outermost loop that can be re-executed verbatim, else on the child
# loops that can; a site in no such loop keeps the plain ``x / d`` (and a
# divisor none of whose sites is placed is not hoisted at all: the render
# is the plain render).  A per-element guard (``if not admitted: x / d``,
# the retired ``guard`` form of ``cute_exact_div_form``) is NOT an option:
# its branch changes the compiled shape of the loop so much (no unrolling,
# spills, a BSSY/BRA/BSYNC trio per element) that ptxas contracts the plain
# lowering's unmarked fp32 ``mul``/``add``/``sub`` chains around the
# quotient differently, and reductions over the quotients differed from
# the plain render by 1-2 ulp on ragged shapes.
# The result equals ``x / d`` bit for bit --
# ``helion/_compiler/cute/exact_division.py`` states the argument (an
# exhaustive significand-pair check plus the exponent-scaling lemma) and
# ``test/test_cute_exact_division.py`` checks it -- so unlike the
# ``fast_math`` reciprocal hoist this one may depend on the loops a config
# creates.  Only the generic lowering's ``v_N = a / b`` statements are
# rewritten (hand-emitted flash/matmul bodies spell their temporaries
# differently and pin their own sequences), only when both operands are
# proved fp32 scalars (``cutlass.Float32(...)``, ``.bitcast(cutlass.Float32)``,
# ``cute.math`` results, fp32 tensor loads, fp32 scalar kernel arguments and
# arithmetic over them), never when a per-thread select (``... if mask
# else cutlass.Float32(0)``, the tail of a ragged reduction axis or a
# partial row block) may reach the dividend (``_select_derived_names``:
# the masked zero would make the redo fire for the tail threads of every
# row while the rest keep the speculative pass, and with both loop copies
# live ptxas contracted the fp32 chains around the quotient differently
# from the plain kernel -- 1 ulp in a sum of squares), and never for a
# reciprocal (``1.0 / d`` is already the hoisted form).  Integer ``//``/
# ``%`` and 16-bit divisions are untouched.
#
# Four rules keep the rewrite sound on the bodies codegen produces:
#
# * The divisor's loop invariance is the ``_collect_assigns_in_body`` proof:
#   the root and every alias link are unwritten in the loop (nested loops
#   included), or written once by a plain assignment that precedes every
#   read within one iteration.  ``for ...: v = x / d; d = e`` divides by the
#   pre-loop ``d`` first and by ``e`` afterwards; it is left alone.
# * Every position of the tree is its own node (``dealias_shared_nodes``)
#   before the first in-place rewrite, so a statement placed in two sweeps
#   is rewritten in each sweep's own context (its own hoisted names and
#   divisor).
# * The values the redo copy rolls back are the names the loop rebinds that
#   were bound when it starts -- under the DSL's staging rules
#   (``_bound_before`` / ``_is_unrolled_region``): the kernel's parameters,
#   the statements before the loop, the headers of the loops enclosing it,
#   the bindings of every unrolled region (``cutlass.range_constexpr``,
#   ``cutlass.const_expr`` tests, ``with``) that ends before it, and of a
#   staged region (``range``, a dynamic test) only the names that existed
#   before that region.  Missing one is unsound (a stale accumulator after
#   the redo), so where the rule is uncertain the walk keeps the name.
# * The pass runs after every structural pass (``hoist_exact_invariant_divisions``
#   is called right before the rename), so the matchers that recognize the
#   plain ``v = x / d`` sweeps (the independent partial accumulators of
#   ``split_rolled_vector_sums``, pipelined/packed loads, the cluster pairs,
#   the scalar epilogue) see what the plain render sees and the redo render
#   keeps the plain render's structure and summation order.

EXACT_DIV_BOUNDS_HELPER = "_cute_exact_div_bounds_f32"
EXACT_DIV_PREFIX = "_helion_exdiv_"
_FP32_DTYPE_STR = "cutlass.Float32"
_EXACT_COUNTER: list[int] = [0]
_Kind = Literal["fp32", "literal"] | None


def _new_exact_names() -> tuple[str, str, str]:
    index = _EXACT_COUNTER[0]
    _EXACT_COUNTER[0] += 1
    return (
        f"{EXACT_DIV_PREFIX}y_{index}",
        f"{EXACT_DIV_PREFIX}lo_{index}",
        f"{EXACT_DIV_PREFIX}hi_{index}",
    )


class _CanonicalKinds:
    """``name -> kind`` keyed by post-rename canonical names (so ``v_8`` and
    the ``di`` it renames to share one entry); ``_kind`` only calls ``get``.
    ``selected`` holds the names ``_select_derived_names`` found: a value
    that may come from a masked select is never a dividend of an exact
    division."""

    def __init__(self) -> None:
        self.kinds: dict[str, _Kind] = {}
        self.selected: set[str] = set()

    def get(self, name: str, default: _Kind = None) -> _Kind:
        return self.kinds.get(_canonical(name), default)

    def __contains__(self, name: str) -> bool:
        return _canonical(name) in self.kinds

    def select_derived(self, node: ast.expr) -> bool:
        """Whether ``node`` is, or reads as a value a name that may hold,
        the result of a per-thread select."""
        return _contains_select(node) or any(
            _canonical(name) in self.selected for name in _value_reads(node)
        )


# Cross-thread reductions: their result is one value for every thread of
# the group, so whatever a select did to their operands cannot make the
# redo decision differ between the threads of a row.
_REDUCTION_CALL_PREFIXES = (
    "_cute_grouped_reduce_",
    "_cute_lane_reduce_",
    "cute.arch.warp_reduction",
)


def _is_pointer_expr(node: ast.AST) -> bool:
    """``t.iterator + ...``: an address (the clamped operand of a packet
    load, ``ptr if lane < n else ptr0``, selects no value)."""
    if isinstance(node, ast.Attribute):
        return node.attr == "iterator"
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return _is_pointer_expr(node.left) or _is_pointer_expr(node.right)
    if isinstance(node, ast.IfExp):
        return _is_pointer_expr(node.body) or _is_pointer_expr(node.orelse)
    return False


def _is_reduction_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and ast.unparse(node.func).startswith(
        _REDUCTION_CALL_PREFIXES
    )


def _value_walk(node: ast.AST) -> Iterator[ast.AST]:
    """``node``'s subtree minus addresses, subscript indices and the
    operands of cross-thread reductions: what flows into the VALUE of
    ``node`` thread by thread."""
    todo = [node]
    while todo:
        sub = todo.pop()
        if _is_pointer_expr(sub) or _is_reduction_call(sub):
            continue
        yield sub
        if isinstance(sub, ast.Subscript):
            todo.append(sub.value)
        else:
            todo.extend(ast.iter_child_nodes(sub))


def _contains_select(node: ast.AST) -> bool:
    """Whether a conditional expression selects a value of ``node``."""
    return any(isinstance(sub, ast.IfExp) for sub in _value_walk(node))


def _value_reads(node: ast.AST) -> set[str]:
    return {
        sub.id
        for sub in _value_walk(node)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
    }


def _select_derived_names(
    body: list[ast.stmt], unselected_packets: Collection[str] = ()
) -> set[str]:
    """Canonical names whose value may come from a per-thread conditional
    expression (``... if mask else cutlass.Float32(0)``: the packet form of
    a masked load or register-cache reload, the masked operand of a
    reduction) -- bound by one, or computed from such a name through
    arithmetic, a ``cutlass.Float32(...)`` / ``.to(...)`` conversion (which
    ``_kind`` accepts as fp32 whatever its operand) or a register cache
    written from one (``cache[k] = ...`` taints ``cache``).  Not through an
    address (``cute.arch.load(ptr if lane < n else ptr0, ...)`` clamps
    where the packet is read, not what it holds), a subscript index, or a
    cross-thread reduction (its result is row-uniform: the first-tile max
    and the NaN guard of the online softmax select, but every thread of
    the row then agrees).  Fixpoint over every assignment of the body.

    A division whose DIVIDEND is such a name keeps the plain division: a
    masked zero makes the redo fire for the tail threads of every row of a
    ragged reduction axis while the other threads keep the speculative
    pass, and the kernel with both loop copies live compiled the fp32
    chains around the quotient differently from the plain kernel (1 ulp in
    a sum of the quotients' squares, two rows of 53 x 4000).  The divisor
    is one value for every thread of the sweep (a row sum, a row scale),
    so a masked divisor fires the redo for all of them alike.  The scalar
    spelling of a masked load (``(t.iterator + i).load() if mask else 0``)
    already failed closed because ``_kind`` knows no ``.load()``; this is
    the same rule for every spelling.  ``unselected_packets`` are packets
    whose masked-off lanes take no select, because no consumer observes
    them (``CuteLaneState.unselected_packets``): they hold the anchor's
    bytes there instead of the zero, and count as selected."""
    assigns = [
        node
        for stmt in body
        for node in ast.walk(stmt)
        if isinstance(node, (ast.Assign, ast.AugAssign))
    ]
    facts = []
    for stmt in assigns:
        bound = {_canonical(name) for name in _names_bound_by(stmt)}
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
        for target in targets:
            for sub in ast.walk(target):
                if isinstance(sub, ast.Subscript):
                    bound.update(_canonical(n) for n in names_read(sub.value))
        reads = {_canonical(n) for n in _value_reads(stmt.value)}
        facts.append((_contains_select(stmt.value), reads, bound))
    tainted = {_canonical(name) for name in unselected_packets}
    changed = True
    while changed:
        changed = False
        for selects, reads, bound in facts:
            if (selects or reads & tainted) and bound - tainted:
                tainted |= bound
                changed = True
    return tainted


def _iterator_tensor(node: ast.AST) -> str | None:
    """The tensor whose ``.iterator`` a pointer expression offsets."""
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Attribute)
            and sub.attr == "iterator"
            and isinstance(sub.value, ast.Name)
        ):
            return sub.value.id
    return None


def _register_fragment_dtypes(body: list[ast.stmt]) -> dict[str, str]:
    """Canonical name -> element type of each register fragment: a name every
    ``Store`` or ``Del`` of which is the target of ``NAME =
    cute.make_rmem_tensor(size, dtype)`` with one dtype, and which is read
    only through its elements (a cross-sweep load cache, for one)."""
    nodes = [node for stmt in body for node in ast.walk(stmt)]
    declared = {
        id(node.targets[0]): ast.unparse(node.value.args[1])
        for node in nodes
        if is_name_assign(node)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "cute.make_rmem_tensor"
        and len(node.value.args) == 2
    }
    dtypes: dict[str, str | None] = {}
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            name, dtype = _canonical(node.id), declared.get(id(node))
            same = dtype is not None and dtypes.get(name, dtype) == dtype
            dtypes[name] = dtype if same else None
    # A fragment read other than as one element (``alias = cache``, a view
    # ``cache[None]``, a call's argument) may be written through another name,
    # whose stores the masked values reach (``_select_derived_names``): it
    # gets no element type.
    elements = {
        id(node.value)
        for node in nodes
        if isinstance(node, ast.Subscript) and _picks_one_element(node.slice)
    }
    for node in nodes:
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and id(node) not in elements
        ):
            dtypes[_canonical(node.id)] = None
    return {name: dtype for name, dtype in dtypes.items() if dtype is not None}


def _expression_kind(
    node: ast.expr,
    kinds: _CanonicalKinds,
    tensor_dtypes: Mapping[str, str],
    fragments: Mapping[str, str],
) -> _Kind:
    """``_kind`` plus the scalar loads: ``(t.iterator + ...).load()``, whose
    dtype is the tensor argument's, the helper forms that spell it, and an
    element of an fp32 register fragment (``fragments``)."""
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and fragments.get(_canonical(node.value.id)) == _FP32_DTYPE_STR
        and _picks_one_element(node.slice)
    ):
        return "fp32"
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "load"
        and not node.args
        and not node.keywords
    ):
        tensor = _iterator_tensor(node.func.value)
        if tensor is not None and tensor_dtypes.get(tensor) == _FP32_DTYPE_STR:
            return "fp32"
        return None
    if isinstance(node, ast.Call) and len(node.args) >= 2:
        # ``_cute_scalar_policy_load(ptr, cutlass.Float32, policy)`` and the
        # scalar ``cute.arch.load(ptr, cutlass.Float32, ...)`` spell their
        # dtype (the packet form passes an ``ir.VectorType`` instead).
        path = ast.unparse(node.func)
        if path in {"_cute_scalar_policy_load", "cute.arch.load"}:
            return "fp32" if ast.unparse(node.args[1]) == _FP32_DTYPE_STR else None
    return _kind(node, kinds)  # pyrefly: ignore[bad-argument-type]


def _picks_one_element(index: ast.expr) -> bool:
    """Whether a fragment subscript's ``index`` names one element: a view
    (a ``None`` mode, a slice or an ellipsis anywhere in it, a nested
    coordinate's included) is no fp32 scalar."""
    return not any(
        isinstance(node, ast.Slice)
        or (isinstance(node, ast.Constant) and node.value in (None, Ellipsis))
        for node in ast.walk(index)
    )


def _infer_scalar_kinds(
    body: list[ast.stmt],
    *,
    float_scalar_names: Collection[str],
    tensor_dtypes: Mapping[str, str],
    unselected_packets: Collection[str] = (),
) -> _CanonicalKinds:
    """Forward dataflow over every assignment of the kernel body.  A name
    keeps a kind only if all of its assignments agree (loop-carried fp32
    accumulators do; anything assigned a non-fp32 value, destructured or
    augmented is unknown).  The names a masked select may reach are
    recorded separately (``_select_derived_names``)."""
    kinds = _CanonicalKinds()
    kinds.selected = _select_derived_names(body, unselected_packets)
    for name in float_scalar_names:
        kinds.kinds[_canonical(name)] = "fp32"
    seeded = set(kinds.kinds)
    unknown: set[str] = set()
    assigns = [
        node for stmt in body for node in ast.walk(stmt) if isinstance(node, ast.stmt)
    ]
    fragments = _register_fragment_dtypes(body)
    # Two rounds: the first defines in program order, the second re-derives
    # every assignment with the complete map and records disagreements.
    for _round in range(2):
        for stmt in assigns:
            if isinstance(stmt, ast.AugAssign):
                unknown.update(_canonical(name) for name in _names_bound_by(stmt))
                continue
            if not isinstance(stmt, ast.Assign):
                continue
            target = stmt.targets[0] if len(stmt.targets) == 1 else None
            if not isinstance(target, ast.Name):
                unknown.update(_canonical(name) for name in _names_bound_by(stmt))
                continue
            name = _canonical(target.id)
            if name in seeded:
                # A reassigned scalar argument is no longer the argument.
                unknown.add(name)
                continue
            kind = _expression_kind(stmt.value, kinds, tensor_dtypes, fragments)
            if name not in kinds.kinds:
                kinds.kinds[name] = kind
            elif kinds.kinds[name] != kind:
                unknown.add(name)
    for name in unknown:
        kinds.kinds[name] = None
    return kinds


def _is_unit_constant(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and node.value == 1
    # ``cutlass.Float32(1.0) / x``: the reciprocal the flash emitters spell.
    return (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == _FP32_DTYPE_STR
        and len(node.args) == 1
        and not node.keywords
        and _is_unit_constant(node.args[0])
    )


def _exact_division_candidates(
    loop_body: list[ast.stmt],
    loop_target: str | None,
    kinds: _CanonicalKinds,
) -> dict[str, list[ast.Assign]]:
    """``v_N = x / d`` statements anywhere in ``loop_body`` whose divisor is
    loop-invariant and resolves to a root name defined outside the loop,
    with both operands proved fp32 scalars and a dividend no per-thread
    select reaches (``_select_derived_names``).  Maps root -> statements."""
    assigns_by_target, all_written = _collect_assigns_in_body(loop_body)
    invariant_cache: dict[str, bool] = {}
    found: dict[str, list[ast.Assign]] = {}
    for stmt in loop_body:
        for node in ast.walk(stmt):
            if not (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id.startswith("v_")
            ):
                continue
            value = node.value
            if not (
                isinstance(value, ast.BinOp)
                and isinstance(value.op, ast.Div)
                and isinstance(value.right, ast.Name)
            ):
                continue
            if _is_unit_constant(value.left):
                continue
            ctx = _EXACT_CTX[0]
            if ctx is not None and _canonical(node.targets[0].id) not in ctx.reads:
                continue
            if not _is_loop_invariant(
                value.right.id,
                assigns_by_target,
                all_written,
                loop_target,
                invariant_cache,
                set(),
            ):
                continue
            root = _resolve_root_name(
                value.right.id, assigns_by_target, all_written, set()
            )
            if root is None or kinds.get(root) != "fp32":
                continue
            if _kind(value.left, kinds) != "fp32":  # pyrefly: ignore[bad-argument-type]
                continue
            if kinds.select_derived(value.left):
                continue
            found.setdefault(root, []).append(node)
    return found


EXACT_DIV_FAST_HELPER = "_cute_exact_div_fast_f32"
EXACT_DIV_REDO_HELPER = "_cute_exact_div_redo_f32"
# Marks the ``if`` holding a redo copy so the walks never descend into it.
EXACT_DIV_REDO_ATTR = "_helion_cute_exact_division_redo"
_REDO_COUNTER: list[int] = [0]

# Call forms a loop may contain and still be re-executed verbatim: pure
# arithmetic and conversions, plain loads, plain stores and the per-iteration
# Python lists the store packets are built from.  Anything else (barriers,
# shuffles, reductions, atomics, async copies, unknown helpers, any other
# ``cutlass.`` member such as ``cutlass.printf`` or ``cutlass.inttoptr``)
# makes the loop ineligible for the redo form; its sites keep the plain
# division unless a child loop can take them.
_REDO_PURE_PREFIXES = ("cute.math.",)
# ``cutlass.<Type>(...)`` conversions plus these lowercase members.
_REDO_CUTLASS_CALLS = frozenset(
    {"range", "range_constexpr", "const_expr", "select_", "min", "max"}
)
_REDO_IR_CALLS = frozenset({"ir.VectorType.get"})
_REDO_CUTE_ARCH_CALLS = frozenset(
    {
        "load",
        "fmax",
        "fmin",
        "thread_idx",
        "block_idx",
        "block_dim",
        "grid_dim",
        "rcp_approx",
        "fma_packed_f32x2",
        "mul_packed_f32x2",
        "add_packed_f32x2",
        "cvt_f32_tf32",
    }
)
_REDO_HELPER_PREFIXES = (
    "_cute_load_",
    "_cute_scalar_policy_load",
    "_cute_store_",
    "_cute_exact_div_",
    "_cute_join_cast",
    "_cute_lane_value",
    "_cute_copysign",
    "_cute_gelu_erf_exact_f32x2",
    "_cute_hypot",
    "_cute_numeric_extremum",
    "_cute_python_mod",
    "_cute_fp8",
    "_cute_float4_",
    "_cute_bfloat16_",
    "_cute_signed_bitfield",
    "_cute_inline_asm_elementwise",
)
_REDO_LOAD_HELPER_PREFIXES = ("_cute_load_", "_cute_scalar_policy_load")
_REDO_STORE_HELPER_PREFIX = "_cute_store_"
_REDO_PYTHON_BUILTINS = frozenset({"range", "int", "float", "len"})
_REDO_LIST_MUTATORS = frozenset(
    {"append", "extend", "insert", "pop", "remove", "clear"}
)
_REDO_PURE_METHODS = frozenset({"bitcast", "to"})
_PYTHON_OBJECT_RHS = (
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.Lambda,
)


class _ExactContext:
    """Kernel-level facts the redo eligibility test needs."""

    def __init__(
        self,
        body: list[ast.stmt],
        *,
        tensor_args: Collection[str],
        argument_names: Collection[str],
        disjoint_pairs: Collection[frozenset[str]],
    ) -> None:
        self.body = body
        # Names the kernel reads (canonical): a quotient nobody reads is a
        # dead pure assignment the DCE sub-pass removes; rewriting it would
        # keep it alive as a helper call.
        self.reads = {_canonical(name) for name in _collect_all_name_reads(body)}
        self.tensor_args = set(tensor_args)
        self.argument_names = set(argument_names)
        self.disjoint_pairs = set(disjoint_pairs)
        self.rmem: set[str] = set()
        self.python_objects: set[str] = set()
        for stmt in body:
            for node in ast.walk(stmt):
                if not (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                ):
                    continue
                name = _canonical(node.targets[0].id)
                value = node.value
                if (
                    isinstance(value, ast.Call)
                    and ast.unparse(value.func) == "cute.make_rmem_tensor"
                ):
                    self.rmem.add(name)
                elif isinstance(value, _PYTHON_OBJECT_RHS):
                    self.python_objects.add(name)


_EXACT_CTX: list[_ExactContext | None] = [None]


def _new_redo_names() -> tuple[str, str]:
    index = _REDO_COUNTER[0]
    _REDO_COUNTER[0] += 1
    return f"{EXACT_DIV_PREFIX}min_{index}", f"{EXACT_DIV_PREFIX}max_{index}"


# The DSL preprocessor outlines a ``for`` over ``range`` / ``cutlass.range`` /
# ``range_dynamic`` and an ``if`` / ``while`` on a dynamic test into a region
# function: the names such a region binds for the first time are not visible
# after it (only names that already existed are yielded back).  Everything
# else -- ``cutlass.range_constexpr`` and any non-``range`` iterable, an
# ``if`` / ``while`` on ``cutlass.const_expr(...)``, a ``with`` -- stays
# Python, runs while tracing, and keeps its bindings like any Python block.


def _is_unrolled_region(stmt: ast.stmt) -> bool:
    """Whether Python itself runs ``stmt`` while tracing, so the names it
    binds stay visible afterwards (see the comment above)."""
    if isinstance(stmt, ast.With):
        return True
    if isinstance(stmt, ast.For):
        return not is_staged_loop(stmt)
    if isinstance(stmt, (ast.If, ast.While)):
        return is_trace_time_test(stmt.test)
    return False


def _surely_runs(stmt: ast.stmt) -> bool:
    """Whether an unrolled region runs its body on every trace: a ``with``,
    or a ``for`` over a non-empty literal tuple or list or over
    ``range`` / ``cutlass.range_constexpr`` of literal bounds that give at
    least one trip.  A loop of another iterable, an ``if`` and a ``while``
    may not run it."""
    if isinstance(stmt, ast.With):
        return True
    if not isinstance(stmt, ast.For):
        return False
    it = stmt.iter
    if isinstance(it, (ast.Tuple, ast.List)):
        return bool(it.elts)
    if (
        isinstance(it, ast.Call)
        and ast.unparse(it.func) in {"range", "cutlass.range_constexpr"}
        and not it.keywords
        and 1 <= len(it.args) <= 3
        and all(isinstance(a, ast.Constant) and type(a.value) is int for a in it.args)
    ):
        return len(range(*(a.value for a in it.args))) > 0  # type: ignore[union-attr]
    return False


def _bound_before(
    body: list[ast.stmt], target: ast.stmt, *, bound: Collection[str] = ()
) -> tuple[set[str], bool, set[str]] | None:
    """Canonical names defined when ``target`` starts, under the DSL's
    staging rules: ``bound`` (the kernel's parameters, bound before any
    statement), the statements before it in program order, the headers of
    the loops enclosing it, the bindings of every unrolled region
    (``_is_unrolled_region``) that ends before it, and -- for a staged
    region that ends before it -- only the names that already existed
    before that region.  A comprehension's target is the comprehension's
    own and binds nothing here.  Also reports whether every statement
    enclosing ``target`` is a ``for``, and the names that are only maybe
    defined: those that only an unrolled region binds that may not run
    (``_surely_runs``: a loop of no trips, the branch an ``if`` does not
    take), which the caller must not take for bound (a save of one is a
    trace-time ``NameError``) nor for unbound (a missed rollback).
    ``None`` when ``target`` is not in ``body``.

    Under-approximating this set is unsound (a loop-carried accumulator
    the redo form would not roll back; a parameter the loop rebinds is one
    too); over-approximating it saves an unbound name, a trace-time
    ``NameError`` for a kernel that compiled."""
    maybe: set[str] = set()

    def walk(stmts: list[ast.stmt], defined: set[str]) -> tuple[bool, bool]:
        for stmt in stmts:
            if stmt is target:
                return True, True
            if isinstance(stmt, (ast.For, ast.While, ast.If, ast.With)):
                # Each block starts from the region's start, on a copy: when
                # the target is found inside, this level's ``defined`` is
                # replaced wholesale by that block's (clearing a shared set
                # would empty both).
                start = set(defined)
                if isinstance(stmt, ast.For):
                    start.update(
                        _canonical(n.id)
                        for n in ast.walk(stmt.target)
                        if isinstance(n, ast.Name)
                    )
                ends: list[set[str]] = []
                for nested in (stmt.body, getattr(stmt, "orelse", [])):
                    inner = set(start)
                    found, only_for = walk(nested, inner)
                    if found:
                        defined.clear()
                        defined.update(inner)
                        return True, only_for and isinstance(stmt, ast.For)
                    ends.append(inner)
                if _is_unrolled_region(stmt):
                    if isinstance(stmt, ast.If):
                        # One of the two blocks runs (a missing ``else`` is
                        # an empty one): what both bind is bound.
                        surely = ends[0] & ends[1]
                        defined.update(surely)
                        maybe.update((ends[0] | ends[1]) - surely)
                    elif _surely_runs(stmt):
                        defined.update(ends[0])
                    else:
                        maybe.update(ends[0] - defined)
            else:
                defined.update(
                    _canonical(n) for n in _names_bound_by(stmt, comprehensions=False)
                )
        return False, True

    defined: set[str] = {_canonical(name) for name in bound}
    found, only_for = walk(body, defined)
    if not found:
        return None
    return defined, only_for, maybe - defined


def _call_path(node: ast.Call) -> str:
    return ast.unparse(node.func)


def _pointer_tensor(node: ast.expr) -> str | None:
    """The one tensor a pointer expression offsets (a masked tail spells
    ``t.iterator + i if ok else t.iterator + 0``), or None."""
    tensors = {
        sub.value.id if isinstance(sub.value, ast.Name) else None
        for sub in ast.walk(node)
        if isinstance(sub, ast.Attribute) and sub.attr == "iterator"
    }
    if len(tensors) != 1:
        return None
    return next(iter(tensors))


def _redo_memory(
    loop: ast.For, local_names: set[str], ctx: _ExactContext
) -> tuple[set[str], set[str], list[ast.expr]] | None:
    """(loaded tensors, stored tensors, address expressions) of ``loop``,
    or None when some memory access is not a recognized plain load/store."""
    loads: set[str] = set()
    stores: set[str] = set()
    addresses: list[ast.expr] = []
    recognized: list[ast.AST] = []
    for node in ast.walk(loop):
        if isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "load"
                and not node.args
                and not node.keywords
            ):
                tensor = _pointer_tensor(func.value)
                if tensor is None:
                    return None
                loads.add(tensor)
                addresses.append(func.value)
                recognized.append(func.value)
            elif (
                isinstance(func, ast.Attribute)
                and func.attr == "store"
                and len(node.args) == 1
            ):
                tensor = _pointer_tensor(func.value)
                if tensor is None:
                    return None
                stores.add(tensor)
                addresses.append(func.value)
                recognized.append(func.value)
            else:
                path = _call_path(node)
                is_load = path == "cute.arch.load" or path.startswith(
                    _REDO_LOAD_HELPER_PREFIXES
                )
                is_store = path.startswith(_REDO_STORE_HELPER_PREFIX)
                if is_load or is_store:
                    if not node.args:
                        return None
                    tensor = _pointer_tensor(node.args[0])
                    if tensor is None:
                        return None
                    (loads if is_load else stores).add(tensor)
                    addresses.append(node.args[0])
                    recognized.append(node.args[0])
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            base = _canonical(node.value.id)
            if isinstance(node.ctx, ast.Store):
                if base not in ctx.rmem:
                    return None
                stores.add(base)
                addresses.append(node.slice)
            elif base in ctx.rmem:
                loads.add(base)
                addresses.append(node.slice)
            elif base not in local_names:
                # Shared memory, a Python object from outside the loop, ...
                return None
    # Every ``.iterator`` must belong to a recognized access.
    all_iterators = sum(
        1
        for node in ast.walk(loop)
        if isinstance(node, ast.Attribute) and node.attr == "iterator"
    )
    seen_iterators = sum(
        1
        for root in recognized
        for node in ast.walk(root)
        if isinstance(node, ast.Attribute) and node.attr == "iterator"
    )
    if all_iterators != seen_iterators:
        return None
    return loads, stores, addresses


def _redo_calls_allowed(loop: ast.For, local_names: set[str]) -> bool:
    for node in ast.walk(loop):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            if func.attr in _REDO_LIST_MUTATORS:
                if not (
                    isinstance(func.value, ast.Name)
                    and _canonical(func.value.id) in local_names
                ):
                    return False
                continue
            if func.attr in _REDO_PURE_METHODS or func.attr in {"load", "store"}:
                continue
        path = _call_path(node)
        if path.startswith("cute.arch."):
            if path[len("cute.arch.") :] not in _REDO_CUTE_ARCH_CALLS:
                return False
            continue
        if path.startswith("cutlass."):
            member = path[len("cutlass.") :]
            if member in _REDO_CUTLASS_CALLS or (
                "." not in member and member[:1].isupper()
            ):
                continue
            return False
        if path.startswith(_REDO_PURE_PREFIXES) or path in _REDO_IR_CALLS:
            continue
        if path in _REDO_PYTHON_BUILTINS:
            continue
        if path.startswith(_REDO_HELPER_PREFIXES):
            if path == "_cute_inline_asm_elementwise" and any(
                keyword.arg == "is_pure"
                and not (
                    isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is True
                )
                for keyword in node.keywords
            ):
                return False
            continue
        return False
    return True


def _redo_statements_allowed(loop: ast.For) -> bool:
    for node in ast.walk(loop):
        if isinstance(node, ast.stmt) and not isinstance(
            node, (ast.For, ast.Assign, ast.AugAssign, ast.Expr, ast.Pass)
        ):
            return False
        if isinstance(node, _PYTHON_OBJECT_RHS) and not isinstance(node, ast.List):
            return False
        if isinstance(node, (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await)):
            return False
        if isinstance(node, ast.For) and (
            node.orelse or not isinstance(node.target, ast.Name)
        ):
            return False
        if isinstance(node, ast.Expr) and not isinstance(node.value, ast.Call):
            return False
    return True


def _tainted_names(loop: ast.For, seeds: set[str]) -> set[str]:
    """Canonical names of ``loop`` whose value depends on a seed."""
    tainted = set(seeds)
    changed = True
    while changed:
        changed = False
        for node in ast.walk(loop):
            if isinstance(node, (ast.Assign, ast.AugAssign)):
                reads = {_canonical(n) for n in names_read(node.value)}
                if isinstance(node, ast.AugAssign):
                    reads |= {_canonical(n) for n in names_read(node.target)}
                if reads & tainted:
                    for name in _names_bound_by(node):
                        canon = _canonical(name)
                        if canon not in tainted:
                            tainted.add(canon)
                            changed = True
    return tainted


def _redo_eligible(
    loop: ast.For,
    sites: list[ast.Assign],
    ctx: _ExactContext,
) -> set[str] | None:
    """The loop-carried names to roll back when ``loop`` can be re-executed
    verbatim, or None when it cannot (see the module section comment)."""
    before = _bound_before(ctx.body, loop, bound=ctx.argument_names)
    if before is None:
        return None
    bound_before, only_for, maybe_bound = before
    if not only_for:
        return None
    if not _redo_statements_allowed(loop):
        return None
    # An augmented assignment through a subscript (``cache[k] += v``) reads
    # and rewrites a register fragment: the redo would accumulate into it a
    # second time and no name identifies it for the rollback.
    for node in ast.walk(loop):
        if isinstance(node, ast.AugAssign) and not isinstance(node.target, ast.Name):
            return None
    local_names = {_canonical(n) for n in _names_bound_by(loop)}
    if not _redo_calls_allowed(loop, local_names):
        return None
    memory = _redo_memory(loop, local_names, ctx)
    if memory is None:
        return None
    loads, stores, addresses = memory
    for loaded in loads:
        for stored in stores:
            if loaded == stored:
                return None
            if loaded in ctx.tensor_args and stored in ctx.tensor_args:
                if frozenset({loaded, stored}) not in ctx.disjoint_pairs:
                    return None
    # A quotient must reach no address, trip count or array index: the
    # speculative pass may be wrong there and would read or write off the
    # tensor before the redo could correct it.
    for site in sites:
        if not isinstance(site.value, ast.BinOp) or not isinstance(
            site.value.left, ast.Name
        ):
            return None
    tainted = _tainted_names(
        loop,
        {_canonical(site.targets[0].id) for site in sites},  # pyrefly: ignore
    )
    guarded: list[ast.expr] = list(addresses)
    for node in ast.walk(loop):
        if isinstance(node, ast.For):
            guarded.append(node.iter)
    for expression in guarded:
        if {_canonical(n) for n in names_read(expression)} & tainted:
            return None
    # Roll back what the loop reads and updates (accumulators); its own
    # loop variables and the temporaries it defines before reading are
    # re-derived by the redo.
    loop_targets = {
        _canonical(name.id)
        for node in ast.walk(loop)
        if isinstance(node, ast.For)
        for name in ast.walk(node.target)
        if isinstance(name, ast.Name)
    }
    read_in_loop = {_canonical(name) for name in names_read(loop)}
    # An augmented assignment reads its target (a Store context, which
    # ``names_read`` does not count).
    read_in_loop |= {
        _canonical(name)
        for node in ast.walk(loop)
        if isinstance(node, ast.AugAssign)
        for name in _names_bound_by(node)
    }
    carried = (local_names & bound_before & read_in_loop) - loop_targets
    if carried & ctx.python_objects:
        return None
    # A name the loop updates and reads that only a region which may not
    # run binds before it: saving it may read an unbound name, leaving it
    # out may miss its rollback.
    if (local_names & read_in_loop & maybe_bound) - loop_targets:
        return None
    return carried


def _rewrite_fast_division(
    stmt: ast.Assign, root: str, y_name: str, tracker: tuple[str, str]
) -> list[ast.stmt]:
    """``v = x / d`` -> the unguarded fast quotient plus the two running
    extrema of ``|x|`` the redo test reads after the loop."""
    value = stmt.value
    assert isinstance(value, ast.BinOp) and isinstance(value.left, ast.Name)
    dividend = value.left.id
    replacement = expr_from_string(
        f"{_FP32_DTYPE_STR}({EXACT_DIV_FAST_HELPER}({{left}}, {root}, {y_name}))",
        left=value.left,
    )
    assert isinstance(replacement, ast.expr)
    stmt.value = ast.copy_location(replacement, value)
    ast.fix_missing_locations(stmt)
    min_name, max_name = tracker
    return [
        statement_from_string(
            f"{min_name} = cute.arch.fmin({min_name}, cute.math.abs({dividend}), nan=True)"
        ),
        statement_from_string(
            f"{max_name} = cute.arch.fmax({max_name}, cute.math.abs({dividend}), nan=True)"
        ),
    ]


def _insert_after(body: list[ast.stmt], anchor: ast.stmt, new: list[ast.stmt]) -> None:
    """Insert ``new`` right after ``anchor`` in the body list that holds it."""
    for stmts in _bodies_containing(body, anchor):
        index = next(i for i, stmt in enumerate(stmts) if stmt is anchor)
        stmts[index + 1 : index + 1] = new
        return
    raise AssertionError("anchor statement not found")


def _bodies_containing(
    body: list[ast.stmt], anchor: ast.stmt
) -> Iterator[list[ast.stmt]]:
    if any(stmt is anchor for stmt in body):
        yield body
        return
    for stmt in body:
        for attr in ("body", "orelse"):
            nested = getattr(stmt, attr, None)
            if isinstance(nested, list):
                yield from _bodies_containing(nested, anchor)


def _apply_redo_form(
    loop: ast.For,
    parent_body: list[ast.stmt],
    loop_idx: int,
    sites_by_root: dict[str, list[ast.Assign]],
    names_by_root: dict[str, tuple[str, str, str]],
    carried: set[str],
) -> int:
    """Rewrite ``loop`` into its speculative form and append the redo copy.
    Returns the number of statements inserted before ``loop_idx``."""
    original = deep_clone(loop)
    before: list[ast.stmt] = []
    tests: list[str] = []
    for root, sites in sites_by_root.items():
        y_name, lo_name, hi_name = names_by_root[root]
        tracker = _new_redo_names()
        min_name, max_name = tracker
        before.extend(
            (
                statement_from_string(f"{min_name} = cutlass.Float32(float('inf'))"),
                statement_from_string(f"{max_name} = cutlass.Float32(0.0)"),
            )
        )
        tests.append(
            f"{EXACT_DIV_REDO_HELPER}({min_name}, {max_name}, {lo_name}, {hi_name})"
        )
        for site in sites:
            trackers = _rewrite_fast_division(site, root, y_name, tracker)
            _insert_after(loop.body, site, trackers)
    restores: list[ast.stmt] = []
    for name in sorted(carried):
        save = f"{EXACT_DIV_PREFIX}save_{_REDO_COUNTER[0]}_{name}"
        before.append(statement_from_string(f"{save} = {name}"))
        restores.append(statement_from_string(f"{name} = {save}"))
    redo = statement_from_string(f"if {' | '.join(tests)}:\n    pass")
    assert isinstance(redo, ast.If)
    redo.body = [*restores, original]
    setattr(redo, EXACT_DIV_REDO_ATTR, True)
    ast.fix_missing_locations(redo)
    parent_body[loop_idx + 1 : loop_idx + 1] = [redo]
    parent_body[loop_idx:loop_idx] = before
    return len(before)


def _direct_child_loops(loop: ast.For) -> list[ast.For]:
    return [stmt for stmt in loop.body if isinstance(stmt, ast.For)]


def _contains(node: ast.AST, target: ast.AST) -> bool:
    return any(sub is target for sub in ast.walk(node))


_RedoPlan = list[tuple[ast.For, dict[str, list[ast.Assign]], set[str]]]


def _plan_redo_loops(
    loop: ast.For,
    sites_by_root: dict[str, list[ast.Assign]],
    ctx: _ExactContext,
) -> _RedoPlan:
    """The loops of ``loop``'s nest that take the redo form, each with the
    sites it covers and the names its redo copy rolls back: ``loop`` itself
    when it can be re-executed verbatim, else (recursively) the child loops
    that can.  A site in no such loop keeps the plain division.  Decides
    only; nothing is rewritten."""
    all_sites = [site for sites in sites_by_root.values() for site in sites]
    carried = _redo_eligible(loop, all_sites, ctx)
    if carried is not None:
        return [(loop, sites_by_root, carried)]
    plan: _RedoPlan = []
    for child in _direct_child_loops(loop):
        child_sites = {
            root: [site for site in sites if _contains(child, site)]
            for root, sites in sites_by_root.items()
        }
        child_sites = {root: sites for root, sites in child_sites.items() if sites}
        if child_sites:
            plan.extend(_plan_redo_loops(child, child_sites, ctx))
    return plan


def _hoist_exact_divisions_in_for(
    for_node: ast.For,
    parent_body: list[ast.stmt],
    for_idx: int,
    live: dict[str, tuple[str, str, str]],
    kinds: _CanonicalKinds,
) -> int:
    """Hoist the divisor-only work of every candidate division of one
    ``for`` loop whose sites some loop of the nest takes in the redo form;
    ``live`` shares the hoisted names with later sibling loops dividing by
    the same, not yet rebound, root.  Returns the number of statements
    inserted before ``for_idx``.  A loop none of whose sites can be placed
    is left exactly as it is (no hoist, no helper: the plain render)."""
    loop_target = for_node.target.id if isinstance(for_node.target, ast.Name) else None
    candidates = _exact_division_candidates(for_node.body, loop_target, kinds)
    if not candidates:
        return 0
    ctx = _EXACT_CTX[0]
    assert ctx is not None
    plan = _plan_redo_loops(for_node, candidates, ctx)
    placed_roots = {
        root for _loop, sites_by_root, _carried in plan for root in sites_by_root
    }
    inserted = 0
    names_by_root: dict[str, tuple[str, str, str]] = {}
    for root in candidates:
        if root not in placed_roots:
            continue
        names = live.get(root)
        if names is None:
            names = _new_exact_names()
            y_name, lo_name, hi_name = names
            for decl in (
                statement_from_string(f"{y_name} = 1.0 / {root}"),
                statement_from_string(
                    f"{lo_name}, {hi_name} = {EXACT_DIV_BOUNDS_HELPER}({root})"
                ),
            ):
                parent_body.insert(for_idx + inserted, decl)
                inserted += 1
            live[root] = names
        names_by_root[root] = names
    for loop, sites_by_root, carried in plan:
        # Each rewrite shifts the statements after it in its own body list;
        # the loop's position is taken when its turn comes.
        body = next(_bodies_containing(parent_body, loop))
        loop_idx = next(i for i, stmt in enumerate(body) if stmt is loop)
        before = _apply_redo_form(
            loop, body, loop_idx, sites_by_root, names_by_root, carried
        )
        if body is parent_body:
            inserted += before
    return inserted


def _hoist_exact_divisions_in_body(
    body: list[ast.stmt], kinds: _CanonicalKinds
) -> list[ast.stmt]:
    """Outer-in walk (as ``_hoist_in_body``): the outermost ``for`` whose body
    keeps the divisor invariant receives the hoist, nested bodies are then
    visited for divisors that are invariant only deeper down."""
    if _is_placeholder_body(body):
        return body
    live: dict[str, tuple[str, str, str]] = {}
    i = 0
    while i < len(body):
        stmt = body[i]
        if isinstance(stmt, ast.For) and not stmt.orelse:
            inserted = _hoist_exact_divisions_in_for(stmt, body, i, live, kinds)
            i += inserted + 1
        else:
            i += 1
        for bound in _names_bound_by(stmt):
            live.pop(_canonical(bound), None)
            live.pop(bound, None)
    for stmt in body:
        if getattr(stmt, EXACT_DIV_REDO_ATTR, False):
            # A redo copy re-executes the original loop verbatim.
            continue
        if isinstance(stmt, (ast.For, ast.While, ast.If, ast.With, ast.FunctionDef)):
            stmt.body = _hoist_exact_divisions_in_body(stmt.body, kinds)
        if isinstance(stmt, (ast.For, ast.While, ast.If)):
            stmt.orelse = _hoist_exact_divisions_in_body(stmt.orelse, kinds)
    return body


def has_hoistable_fp32_divisions(graphs: Iterable[torch.fx.Graph]) -> bool:
    """Whether some traced fp32 ``aten.div`` divides by a scalar (a Python
    float argument, a symbolic float) or by a tensor of fewer elements than
    its result (a row value broadcast over the row): the divisions the
    exact hoist can take, so ``cute_exact_div_form`` has something to pick.
    The AST pass still proves loop invariance per site; this is only the
    gate that exposes the knob.  A kernel can pass it and still have no
    eligible site (the divisor is loop-carried at every loop, or the config
    creates no loop around the division): both forms then render
    identically and the knob is inert for that kernel -- one more
    autotuner dimension, never a different result."""
    for graph in graphs:
        for node in graph.nodes:
            if node.op != "call_function" or node.target not in (
                torch.ops.aten.div.Tensor,
                torch.ops.aten.div.Scalar,
            ):
                continue
            result = node.meta.get("val")
            if (
                not isinstance(result, torch.Tensor)
                or result.dtype is not torch.float32
            ):
                continue
            if len(node.args) < 2:
                continue
            divisor = node.args[1]
            if not isinstance(divisor, torch.fx.Node):
                return True  # a Python number
            value = divisor.meta.get("val")
            if not isinstance(value, torch.Tensor):
                return True  # a symbolic float
            if value.dtype is torch.float32 and (
                value.ndim < result.ndim
                or any(
                    d == 1 and r != 1
                    for d, r in zip(value.shape, result.shape, strict=False)
                )
            ):
                return True
    return False


def _has_division_statement(body: list[ast.stmt]) -> bool:
    """Whether some ``v_N = a / name`` statement exists at all: the only
    shape the exact hoist rewrites, so a body without one is left untouched
    (not even de-aliased)."""
    for stmt in body:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id.startswith("v_")
                and isinstance(node.value, ast.BinOp)
                and isinstance(node.value.op, ast.Div)
                and isinstance(node.value.right, ast.Name)
            ):
                return True
    return False


def hoist_exact_invariant_divisions(
    body: list[ast.stmt],
    rename_groups: Mapping[str, str] | None = None,
    *,
    float_scalar_names: Collection[str] = (),
    tensor_dtypes: Mapping[str, str] | None = None,
    argument_names: Collection[str] = (),
    proven_disjoint_tensor_pairs: Collection[frozenset[str]] = (),
    unselected_packets: Collection[str] = (),
) -> list[ast.stmt]:
    """Sub-pass 2' (exact arithmetic): see the section comment above.

    Runs in canonical-aware invariance mode with ``rename_groups`` (the
    pre-rename -> canonical map ``hoist_loop_invariant_recips`` takes, so a
    loop-carried update spelled through a to-be-renamed alias counts as a
    write of the divisor).  ``argument_names`` (every kernel parameter:
    bound before any statement, so one a sweep rebinds is rolled back) and
    ``proven_disjoint_tensor_pairs`` feed the redo eligibility test; a
    division in no loop the redo form can take is left as written.
    ``unselected_packets`` count as masked selects (``_select_derived_names``).
    The ``plain`` form of ``cute_exact_div_form`` skips this pass altogether.

    The caller runs this LAST among the structural passes (right before the
    rename): the Markstein helper calls, the fmin/fmax trackers and the
    redo ``if`` are not statement shapes the sweep matchers
    (``split_rolled_vector_sums``, the pipelined and packed loads, the
    cluster pairs, the scalar epilogue) recognize, so running earlier would
    silently switch those passes off for the configs that enable them --
    and, for ``cute_independent_reduction``, change the summation order.
    Running last, the redo render keeps the structure the plain render has.
    ``HELION_DISABLE_HOIST_RECIP`` turns this pass off with the others.
    """
    import os

    if os.environ.get("HELION_DISABLE_HOIST_RECIP"):
        return body
    if not _has_division_statement(body):
        return body
    _EXACT_COUNTER[0] = 0
    _REDO_COUNTER[0] = 0
    # The same guard as ``hoist_loop_invariant_recips``'s: a body of another
    # kind or form comes back as it came, before any rewrite.
    if _holds_unmodeled_constructs(body):
        return body
    tensor_dtypes = tensor_dtypes or {}
    global _RENAME_GROUPS
    prev_renames = _RENAME_GROUPS
    prev_canonical = _USE_CANONICAL_INVARIANCE[0]
    previous = _EXACT_CTX[0]
    _RENAME_GROUPS = dict(rename_groups or {})
    _USE_CANONICAL_INVARIANCE[0] = True
    try:
        # Each position gets its own node before any in-place rewrite, should
        # an earlier pass have placed one statement object in two sweeps.
        dealias_shared_nodes(body)
        kinds = _infer_scalar_kinds(
            body,
            float_scalar_names=float_scalar_names,
            tensor_dtypes=tensor_dtypes,
            unselected_packets=unselected_packets,
        )
        _EXACT_CTX[0] = _ExactContext(
            body,
            tensor_args=tensor_dtypes,
            argument_names=argument_names,
            disjoint_pairs=proven_disjoint_tensor_pairs,
        )
        return _hoist_exact_divisions_in_body(body, kinds)
    finally:
        _EXACT_CTX[0] = previous
        _USE_CANONICAL_INVARIANCE[0] = prev_canonical
        _RENAME_GROUPS = prev_renames


def hoist_loop_invariant_recips(
    body: list[ast.stmt],
    rename_groups: dict[str, str] | None = None,
    *,
    fast_math: bool,
    distribute_scale: bool = True,
) -> list[ast.stmt]:
    """Apply the hoist passes to a list of kernel-body statements.

    Runs four sub-passes (2, 3 and 4 only when ``fast_math``, the setting,
    allows rounding to depend on the config; the bit-exact fp32 hoist 2',
    ``hoist_exact_invariant_divisions``, is a separate entry point the
    caller runs after the structural passes):

      1. Inline pure SSA alias chains (``mi_copy_1 = mi`` →
         direct use of ``mi``) so subsequent passes see clean root names.
      2. Hoist ``x / scalar`` divisions where the divisor is
         loop-invariant (transitively) into ``inv = 1.0 / scalar +
         x * inv``.
      3. Share one ``inv = 1.0 / d`` between ``n >= 2`` divisions by the
         same divisor value inside one straight-line block (the residual
         divisions whose divisor is recomputed every iteration, e.g.
         ``swiglu_bwd``'s three quotients by ``exp(x) + 1``).  Same
         rounding as sub-pass 2 -- see the module docstring for the
         <= 1 ulp argument.
      4. Hoist ``(A - INV) * CONST`` patterns where INV is
         loop-invariant — emits ``INV_scaled = INV * CONST`` outside
         and rewrites the inner expression to ``A * CONST - INV_scaled``
         (an FMA-friendly form). For a centered exponential, capture the
         unscaled invariant instead. Scaling a large maximum before the
         subtraction can overflow even for equal inputs.

    ``rename_groups`` (if provided) maps pre-rename name -> canonical
    post-rename name.  This lets the invariance analysis treat aliases
    that will collapse under ``ast_rename`` (e.g. ``v_1_0`` -> ``mi``)
    as the SAME variable.  Without it, the FMA hoist would mistakenly
    classify ``mi`` as loop-invariant in the reduce loop and capture
    its stale initial value.

    Returns the (possibly modified) body.  Safe to call on any kernel
    body — only rewrites loop bodies where the analysis can prove
    invariance, and returns a body that holds a node of a kind or form
    outside ``_MODELED_NODES`` and ``_form_is_modeled`` (or a lambda that
    reads a name of the body) as it came.

    Set ``HELION_DISABLE_HOIST_RECIP=1`` to skip the entire pass (escape
    hatch for cases where the extra hoist regresses register pressure).
    """
    import os

    if os.environ.get("HELION_DISABLE_HOIST_RECIP"):
        return body
    _HOIST_COUNTER[0] = 0
    _SCALE_COUNTER[0] = 0
    # Every step models the kinds and forms of ``_MODELED_NODES`` and
    # ``_form_is_modeled`` only: a body that holds anything else comes back
    # as it came (the steps add only assignments and arithmetic, so the
    # answer holds for each).
    if _holds_unmodeled_constructs(body):
        return body
    # Stash the rename map for the duration of this pass.  Using a
    # module-level global keeps the helper signatures stable across
    # the recursive walk.
    global _RENAME_GROUPS
    prev_renames = _RENAME_GROUPS
    _RENAME_GROUPS = rename_groups or {}
    try:
        # 1. Alias DCE first — inlines pure ``NAME = ROOT`` chains
        #    (Helion's SSA snapshots) so subsequent passes see clean
        #    root-name views.  Runs WITHOUT canonical-aware mode: the
        #    inlining is purely local (read-before-write inside one
        #    iter body), and canonicalization would prevent
        #    perfectly-safe chains from resolving when the chain's
        #    root has a renamed alias.  Safety check inside
        #    ``_inline_invariant_aliases_in_body`` rejects any alias
        #    whose use crosses a root reassignment or escapes into a
        #    nested scope, preserving load-bearing loop-carry updates.
        _USE_CANONICAL_INVARIANCE[0] = False
        _inline_invariant_aliases(body)
        # 2. Hoist reciprocals — runs WITH canonical-aware mode so that
        #    ``di`` is not classified as invariant when ``v_8`` (renamed
        #    to ``di``) is reassigned inside the loop.
        _USE_CANONICAL_INVARIANCE[0] = True
        if fast_math:
            body = _hoist_in_body(body)
            # 3. Share reciprocals between the divisions sub-pass 2 could
            #    not hoist (divisor recomputed per iteration) — same
            #    canonical-aware mode so a rebind through a to-be-renamed
            #    alias ends the sharing group.
            body = _share_repeated_recips_in_body(body)
            # 4. Hoist scaled-sub patterns — same canonical-aware mode.
            if distribute_scale:
                body = _hoist_scaled_subs_in_body(body, _exponential_inputs(body))
        # 5. DCE dead pure assigns left behind by the rewrites
        #    (e.g. ``v_10 = v_9 - mi`` now unused because the Mult was
        #    rewritten to read ``v_9`` directly).
        body = _dce_pure_assigns(body)
        _fill_emptied_bodies(body)
    finally:
        _USE_CANONICAL_INVARIANCE[0] = False
        _RENAME_GROUPS = prev_renames
    return body
