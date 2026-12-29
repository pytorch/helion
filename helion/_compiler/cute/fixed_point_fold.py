"""Fold a cell's limb sums over its threads in integers
(``cute_fixed_point_fold``).

``cute_fixed_point_sums`` keeps a thread's two sums of fp32 values in
integer limbs and converts them to fp64 once, behind the thread's loop; the
kernel then folds the two fp64 sums over the threads of the cell::

    base, forced = _cute_fxw_begin(pivot)
    ...
    acc1, acc2 = _cute_fxw_finish(acc1, acc2, used, xh, xl, hh, hl, ll, n, base, pivot)
    lane = cutlass.Int32(cute.arch.thread_idx()[0])
    lane_in_group = lane % 128
    lane_mod_pre = lane_in_group % 1
    sum_1 = _cute_grouped_reduce_shared_two_stage(
        acc1,
        "sum",
        cutlass.Float64(0),
        lane,
        lane_in_group,
        lane_mod_pre,
        pre=1,
        group_span=128,
        group_count=1,
    )
    ...
    sum_2 = _cute_grouped_reduce_shared_two_stage(acc2, "sum", ...)

On a GPU whose fp64 unit runs one warp instruction at a time, every warp of
the cell runs the conversions and the ten fp64 adds of its two butterflies:
at four warps a cell 56 fp64 warp instructions where the cell's two sums
need two conversions.  One LayerNorm kernel over [4096, 2048] with its
row's moments in limb sums (GB300, cold, the generated kernel alone): 23.5
us with two warps a row, 29.4 with four and 50.7 with eight.

Limb sums on one grid add exactly.  The pass replaces the conversion and
the two folds by one call (``fixed_point_sums_runtime``: ``fxw_warp_fold``,
``fxw_shared_fold``) that takes each thread's pivot out of its own sums,
adds the sums of the cell's threads in integers (digits by ``redux.sync``,
128-bit totals across warps) and converts the cell's total, rounded once.
The threads of a warp fold where they hold their sums in one window and
none of them has used its fp64 accumulators (for an element outside its
window, or a drain), which the call tests; where they do not, each converts
its own sums and the warp folds in fp64, as the kernel's statements do, and
the cell adds its warps' sums in the order of the kernel's own fold.  So
that they do, the site's threads start in a window with more room above
the pivot (``fxw_fold_begin`` for ``fxw_begin``): threads that share their
pivot share it until one of them raises its own.

The result is the cell's sum with more of it taken exactly where the
threads' elements lie in the fold's window: the sum is exact and rounded
once there, where each thread's conversion rounded before and their adds
again.  A cell none of whose warps folds is summed as it is without the
pass, in the fold's window: a cell with some such warps has their partials
as before and the others' rounded once.  The fold's window is not the one
the sums have without the pass.  It has eight more binades of room above
the pivot and ends eight binades higher below it, so an element between
2**-27 and 2**-20 of the pivot's binade, which the limb sums take exactly
without the pass, is summed by the kernel's fp64 statements with it (and
its thread's warp does not fold).  For such elements the pass is as
accurate as the fp64 statements and less exact than the limb sums alone.

What it takes, in one statement list:

- the conversion of a limb site with a pivot (a site without one places
  each thread's window by its own elements);
- behind it the two folds, each the only reader of its sum behind the
  conversion, over cells of whole warps (``redux.sync`` adds over a warp):
  both ``cutlass.Float64(cute.arch.warp_reduction_sum(acc,
  threads_in_group=32))`` (the cell's threads are one warp), or both
  ``_cute_grouped_reduce_shared_two_stage(acc, 'sum', cutlass.Float64(0),
  lane, ...)`` with ``pre=1`` and one ``group_span`` of whole warps (the
  cell's threads are consecutive threads of the CTA), and between the
  conversion and the second fold nothing but bindings of other names
  (``a = ...`` or ``a, b = ...``: the conversion or the fold of another
  site of the list among them, so each site of a list is taken by itself).

Anything else keeps the conversion and the kernel's folds.  The sums of
16-bit elements (``fx_finish``) keep theirs: their windows follow each
thread's elements, so the threads of most cells are on different grids.
"""

from __future__ import annotations

import ast

from ..ast_extension import statement_from_string
from ._ast_pass_utils import call_path_str
from .fixed_point_sums import WIDE_BEGIN_HELPER
from .fixed_point_sums import WIDE_FINISH_HELPER
from .fixed_point_sums import WIDE_GROUP_HELPER
from .fixed_point_sums import _Kernel

_RUNTIME = "helion._compiler.cute.fixed_point_sums_runtime"
FOLD_BEGIN_HELPER = "_cute_fxw_fold_begin"
WARP_FOLD_HELPER = "_cute_fxw_warp_fold"
SHARED_FOLD_HELPER = "_cute_fxw_shared_fold"
HELPER_IMPORTS = {
    FOLD_BEGIN_HELPER: f"from {_RUNTIME} import fxw_fold_begin as {FOLD_BEGIN_HELPER}",
    WARP_FOLD_HELPER: f"from {_RUNTIME} import fxw_warp_fold as {WARP_FOLD_HELPER}",
    SHARED_FOLD_HELPER: f"from {_RUNTIME} import fxw_shared_fold as {SHARED_FOLD_HELPER}",
}

# The 64-bit words a warp hands the cell's first warp (``fxw_shared_fold``):
# ``sum((X - P)**2)`` and ``sum(X - P)`` in two words each, the word of its
# window, and its two fp64 sums (of a warp that did not fold).  Here and not
# in the runtime module, which imports the CuTe DSL: the backend imports
# this module, and has to import without it.
FOLD_WORDS = 7


def fold_words(group_span: int, group_count: int) -> int:
    """The 64-bit words of shared memory ``fxw_shared_fold`` takes for
    ``group_count`` cells of ``group_span`` threads: ``FOLD_WORDS`` a warp,
    and two results a cell."""
    return group_count * ((group_span // 32) * FOLD_WORDS + 2)


_WARP_SUM = "cute.arch.warp_reduction_sum"
_SHARED_SUM = "_cute_grouped_reduce_shared_two_stage"
_FP64 = "cutlass.Float64"


def _name(node: ast.AST) -> str | None:
    return node.id if isinstance(node, ast.Name) else None


def _integer(node: ast.AST | None) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def _finish(statement: ast.stmt) -> list[str] | None:
    """The argument names of ``acc1, acc2 = _cute_fxw_finish(acc1, acc2,
    used, xh, xl, hh, hl, ll, n, base, pivot)``."""
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(target := statement.targets[0], ast.Tuple)
        and len(target.elts) == 2
        and isinstance(call := statement.value, ast.Call)
        and not call.keywords
        and call_path_str(call.func) == WIDE_FINISH_HELPER
    ):
        return None
    names = [arg.id for arg in call.args if isinstance(arg, ast.Name)]
    if len(names) != len(call.args) or len(names) != 11:
        # (a site without a pivot passes ``None``, a constant)
        return None
    if [_name(elt) for elt in target.elts] != names[:2]:
        return None
    return names


def _begins(kernel: _Kernel, base: str, pivot: str) -> list[ast.Call] | None:
    """The calls that place the window ``base``: every binding of ``base``
    that is no result of its site's groups is ``base, forced =
    _cute_fxw_begin(pivot)``, and there is one."""
    calls = []
    for statement in kernel.stores.get(base, []):
        if not (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(target := statement.targets[0], ast.Tuple)
            and isinstance(call := statement.value, ast.Call)
        ):
            return None
        path = call_path_str(call.func)
        if path == WIDE_GROUP_HELPER:
            continue
        if not (
            path == WIDE_BEGIN_HELPER
            and len(target.elts) == 2
            and _name(target.elts[0]) == base
            and len(call.args) == 1
            and not call.keywords
            and _name(call.args[0]) == pivot
        ):
            return None
        calls.append(call)
    return calls or None


def _folded(statement: ast.stmt) -> tuple[str, ast.Call] | None:
    """``(target, call)`` of ``target = call`` or ``target =
    cutlass.Float64(call)``."""
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and (target := _name(statement.targets[0])) is not None
    ):
        return None
    value = statement.value
    if (
        isinstance(value, ast.Call)
        and call_path_str(value.func) == _FP64
        and len(value.args) == 1
        and not value.keywords
    ):
        value = value.args[0]
    return (target, value) if isinstance(value, ast.Call) else None


def _warp_fold(statement: ast.stmt, acc: str) -> str | None:
    """The target of ``target = cutlass.Float64(cute.arch.
    warp_reduction_sum(acc, threads_in_group=32))``."""
    found = _folded(statement)
    if found is None:
        return None
    target, value = found
    if not (
        call_path_str(value.func) == _WARP_SUM
        and len(value.args) == 1
        and _name(value.args[0]) == acc
        and len(value.keywords) == 1
        and value.keywords[0].arg == "threads_in_group"
        # (a cell of one whole warp: ``redux.sync`` adds over a warp)
        and _integer(value.keywords[0].value) == 32
    ):
        return None
    return target


def _shared_fold(
    statement: ast.stmt, acc: str
) -> tuple[str, str, int, int, bool] | None:
    """``(target, lane, group_span, group_count, owner_fold)`` of ``target =
    _cute_grouped_reduce_shared_two_stage(acc, 'sum', cutlass.Float64(0),
    lane, lane_in_group, lane_mod_pre, pre=1, group_span=S, group_count=C)``
    over whole warps."""
    found = _folded(statement)
    if found is None:
        return None
    target, value = found
    if not (
        call_path_str(value.func) == _SHARED_SUM
        and len(value.args) == 6
        and _name(value.args[0]) == acc
        and isinstance(value.args[1], ast.Constant)
        and value.args[1].value == "sum"
        and ast.unparse(value.args[2]) == f"{_FP64}(0)"
        and (lane := _name(value.args[3])) is not None
    ):
        return None
    keywords = {item.arg: item.value for item in value.keywords}
    if set(keywords) - {"pre", "group_span", "group_count", "owner_fold"}:
        return None
    span = _integer(keywords.get("group_span"))
    count = _integer(keywords.get("group_count"))
    if _integer(keywords.get("pre")) != 1 or span is None or count is None:
        return None
    if span < 32 or span % 32 or count < 1:
        return None
    owner = keywords.get("owner_fold")
    if owner is not None and not (
        isinstance(owner, ast.Constant) and type(owner.value) is bool
    ):
        return None
    return target, lane, span, count, owner is not None and bool(owner.value)


def _binds_names(statement: ast.stmt) -> bool:
    """Whether ``statement`` binds names and nothing else: ``a = ...`` or
    ``a, b = ...`` (another site's conversion, or its fold)."""
    return isinstance(statement, ast.Assign) and all(
        isinstance(target, ast.Name)
        or (
            isinstance(target, ast.Tuple)
            and all(isinstance(item, ast.Name) for item in target.elts)
        )
        for target in statement.targets
    )


def _after(
    kernel: _Kernel, reader: ast.stmt, block: list[ast.stmt], start: int
) -> bool:
    """Whether ``reader`` stands behind ``block[start]`` in ``block``, itself
    or inside a statement of the block; a reader elsewhere (the loop that
    sums, ahead of the conversion) does not.  Its place is read from
    ``block`` as it is now: the rewrite of an earlier site of the block took
    statements out ahead of it, and the index holds the places of the body
    as it was (a statement that a rewrite took out reads nothing any
    more)."""
    for holder in kernel.chain(reader):
        if kernel.place(holder).block is block:
            return any(later is holder for later in block[start + 1 :])
    return False


def fold_fixed_point_sums(body: list[ast.stmt]) -> list[ast.stmt]:
    """Fold the limb sums of ``body`` in integers where its sites allow
    (module docstring)."""
    kernel = _Kernel(body)
    site = 0
    # (the conversions first: a rewrite moves the statements behind it, and
    # the positions the index holds for them go stale; the rewrite and
    # ``_after`` read them from the statement lists)
    conversions = [
        (place.block, place.block[place.index])
        for place in kernel.places.values()
        if _finish(place.block[place.index]) is not None
    ]
    for block, statement in conversions:
        names = _finish(statement)
        assert names is not None
        acc1, acc2 = names[0], names[1]
        begins = _begins(kernel, names[9], names[10])
        if begins is None:
            continue
        start = block.index(statement)
        first = None
        second = None
        kind = None
        for index in range(start + 1, len(block)):
            candidate = block[index]
            acc = acc1 if first is None else acc2
            warp = _warp_fold(candidate, acc)
            shared = _shared_fold(candidate, acc)
            if warp is None and shared is None:
                if not _binds_names(candidate):
                    break
                continue
            this = "warp" if warp is not None else "shared"
            if first is None:
                first, kind = index, this
            elif this == kind:
                second = index
                break
            else:
                break
        if first is None or second is None:
            continue
        between = block[start + 1 : first] + block[first + 1 : second]
        geometry = None
        if kind == "warp":
            one = _warp_fold(block[first], acc1)
            two = _warp_fold(block[second], acc2)
            assert one is not None and two is not None
            targets = (one, two)
        else:
            left = _shared_fold(block[first], acc1)
            right = _shared_fold(block[second], acc2)
            assert left is not None and right is not None
            if left[2:] != right[2:]:
                continue
            targets = (left[0], right[0])
            geometry = left[1:]
        # Nothing between the conversion and the second fold reads a sum or
        # the second result, or binds a name the fold reads or writes.
        fixed = {*names, *targets}
        if any(
            fixed
            & {
                node.id
                for node in ast.walk(other)
                if isinstance(node, ast.Name)
                and (
                    isinstance(node.ctx, ast.Store)
                    or node.id in (acc1, acc2, targets[1])
                )
            }
            for other in between
        ):
            continue
        # Behind the conversion each sum is read by its fold alone.
        folds = {acc1: block[first], acc2: block[second]}
        if any(
            reader is not folds[acc]
            for acc in (acc1, acc2)
            for reader in kernel.reads.get(acc, [])
            if reader is not statement and _after(kernel, reader, block, start)
        ):
            continue
        arguments = ", ".join(names)
        if geometry is None:
            fold = [
                statement_from_string(
                    f"{targets[0]}, {targets[1]} = {WARP_FOLD_HELPER}({arguments})"
                )
            ]
        else:
            lane, span, count, owner = geometry
            buffer = f"_fxfold{site}_words"
            if buffer in kernel.names:
                continue
            words = fold_words(span, count)
            fold = [
                statement_from_string(
                    f"{buffer} = cute.make_tensor(cute.arch.alloc_smem(cutlass.Int64, {words}), ({words},))"
                ),
                statement_from_string(
                    f"{targets[0]}, {targets[1]} = {SHARED_FOLD_HELPER}({arguments}, {buffer}, {lane}, {span}, {owner})"
                ),
            ]
        site += 1
        for call in begins:
            call.func = ast.Name(id=FOLD_BEGIN_HELPER, ctx=ast.Load())
        # (the later statement first: the indices of the earlier ones stand)
        del block[second]
        block[first : first + 1] = fold
        del block[start]
    return body
