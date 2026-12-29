"""Run what follows a cross-warp fold on the fold's owner lanes
(``cute_owner_epilogue``).

A statistics kernel sweeps a partial's elements with a thread group that
spans several warps, folds the threads' sums through shared memory and ends
with a few scalar statements a partial, its epilogue::

    sums = _cute_grouped_reduce_shared_two_stage(
        acc,
        "sum",
        cutlass.Float64(0),
        lane,
        lane_in_group,
        lane_mod_pre,
        pre=16,
        group_span=128,
        group_count=1,
    )
    mean = sums / count
    m2 = squares - sums * mean
    (mean_p.iterator + ...).store(cutlass.Float64(mean))
    (m2_p.iterator + ...).store(cutlass.Float64(m2))

The fold hands every thread of the group the sum of its sibling class (the
lanes that share its residue modulo ``pre``), so every thread runs the
epilogue and every thread of a class stores the same values to the same
addresses.  One lane a class is enough, and on a GPU whose fp64 unit runs
one warp instruction at a time an epilogue in fp64 (a division among its
statements) occupies the SM once for every warp of the group: 4 times at
128 threads a partial.  The first statistics kernel of a BatchNorm port
with one partial a CTA and 128 threads read 3 us of its 30 for the three
warps' copies of the epilogue (GB300, cold).

The pass puts the statements behind the kernel's last such fold under the
fold's own owner test, ``lane < pre`` (the lanes that fold in the
interleaved forms of the helper): the warps that hold no owner lane skip
them.  The owners compute what they computed and store what they stored, so
the kernel's outputs are the same bits.

What it takes, on the kernel's own statement list (a fold inside a loop or
a branch is not looked at):

- The fold is the last ``_cute_grouped_reduce_shared_two_stage`` of the
  list, of one group that is the whole CTA (``group_count=1`` and
  ``group_span`` the launched thread count, which must be proven), with
  ``pre`` below the first warp boundary under ``group_span``: otherwise
  every warp holds an owner lane and nothing is skipped.
- Its lane is the flattened thread index, a mixed-radix sum of
  ``cute.arch.thread_idx()[axis]`` over the launched block, whose axes
  below ``pre`` span exactly the sibling classes: the *reduced* axes are
  those with a stride that ``pre`` divides, and the owner of a thread is the
  thread with its coordinates on the other axes and zero on the reduced
  ones.
- Every statement behind the fold is a binding of one name to a pure
  expression (arithmetic, casts, loads: ``_is_proven_relocatable_call``), a
  plain store, or a branch of such stores on a pure test.  No barrier, no
  collective, no loop: those need every thread.
- No value the statements read varies along a reduced axis.  The proof is
  by provenance over the list: a name is *known* with the thread axes it
  varies along when it is a parameter, or its latest binding in the list is
  a pure expression of known names and of ``thread_idx()[axis]`` (the other
  thread intrinsics are not followed), or it is the result of a fold of the
  same shape (which varies along the axes that are not reduced).  A name
  bound in any other way (in a loop, by a helper), bound to a list or a
  tuple, stored through or the receiver of a method call since (a
  trace-time list that a loop appends to) is not known, and a statement
  that reads it ends the section.

A thread and its owner then evaluate the same expressions of the same
values, so the thread's stores are the owner's, address and value, and
leaving them out changes nothing.  (A load they share could only differ
between the two when another thread stores to its address in between, which
is a race the kernel had before; with the test one thread a class runs.)

Statements behind the section (a second sweep that normalizes with the
statistics) need every thread, and some of the section's values: the
section then ends at the first statement that is none of the above, and the
owners hand over what the later statements read of it, a word a class
through shared memory behind one barrier::

    _cute_owner_0 = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 1), (1,))
    if lane < 1:
        ...
        rstd = cutlass.Float32(v_28)
        _cute_owner_0[lane] = rstd
    cute.arch.sync_threads()
    rstd = cutlass.Float32(_cute_owner_0[lane % 1])

- A value is handed over when its one binding in the section is a cast to
  fp32, fp64 or a 32- or 64-bit integer, which types its word.  Any other
  value the later statements read is bound again by every thread behind the
  handover, when its binding is arithmetic on numbers and on values handed
  over that are no fp64; otherwise the kernel stays as it is.
- The section does not hold the bindings at its end that read nothing it
  binds (a load of a weight for the later sweep, behind the last store):
  every thread binds those where it bound them.
- A barrier among the section's statements is left out where the fold has
  one class (one owner a CTA runs the section in program order, the fold's
  own barrier is behind everything ahead of it, and the handover's barrier
  ahead of everything behind); with several classes it ends the section.

Where a fold of the site's shape takes the helper's serial form (one class
over 2 to 8 warps, in which every thread folds the warps' partials) and its
result is read under the owner test alone, the call is marked
``owner_fold=True``: the owner's warp folds, the others keep the identity.
(A binding ahead of the test that is arithmetic on the result counts as the
result: the other warps bind it from the identity and read it nowhere.  One
that loads, or subscripts, does not: the fold then stays every thread's.)

A kernel without such a site renders the same either way.
"""

from __future__ import annotations

import ast
import dataclasses
import math
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import torch

from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..ast_read_writes import binding_names
from ..ast_read_writes import binding_targets
from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import assigned_name
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import is_name_assign
from ._ast_pass_utils import name_assignment
from .lane_loops.owner_guards import _linear_thread_axis_strides
from .reduce_call import ReduceCall
from .reduce_call import ReduceScope
from .reduce_routing import use_serial_block_reduce
from .scalar_policy_loads import _ELEMENT_POLICY_LOAD
from .scalar_policy_loads import _ELEMENT_POLICY_LOAD_IF
from .scalar_policy_loads import _SCALAR_POLICY_LOAD

if TYPE_CHECKING:
    from collections.abc import Collection

    from ..device_ir import DeviceIR

_THREAD_INTRINSICS = frozenset({"thread_idx", "lane_idx", "warp_idx"})
_AXES = frozenset({0, 1, 2})
_WARP = 32
# One element's load with a cache hint (``lower_scalar_policy_loads``): a
# load like the plain one it replaced.
_ELEMENT_LOADS = frozenset(
    {_SCALAR_POLICY_LOAD, _ELEMENT_POLICY_LOAD, _ELEMENT_POLICY_LOAD_IF}
)

_FP64_FOLDS = frozenset(
    {
        torch.ops.aten.sum.dim_IntList,
        torch.ops.aten.sum.default,
        torch.ops.aten.mean.dim,
        torch.ops.aten.mean.default,
    }
)


def has_owner_epilogue_sites(device_ir: DeviceIR) -> bool:
    """Whether the kernel traces an fp64 sum or mean: what offers
    ``cute_owner_epilogue`` to the autotuner.  Structure only, a proxy for
    statistics in fp64 behind a fold (where a warp's copy of the epilogue
    costs most); the pass proves the site on the generated code, and a
    kernel without one renders the same either way."""
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            value = node.meta.get("val")
            if (
                isinstance(value, torch.Tensor)
                and value.dtype is torch.float64
                and node.op == "call_function"
                and node.target in _FP64_FOLDS
            ):
                return True
    return False


def _direct_axes(node: ast.AST) -> frozenset[int] | None:
    """The thread axes ``node`` reads as ``cute.arch.thread_idx()[axis]``;
    None when it names a thread intrinsic in any other form."""
    axes: set[int] = set()
    followed: set[int] = set()
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Subscript):
            continue
        value = sub.value
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "thread_idx"
            and not value.args
            and not value.keywords
            and isinstance(sub.slice, ast.Constant)
            and type(sub.slice.value) is int
            and sub.slice.value in _AXES
        ):
            axes.add(sub.slice.value)
            followed.add(id(value.func))
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Attribute)
            and sub.attr in _THREAD_INTRINSICS
            and id(sub) not in followed
        ) or (isinstance(sub, ast.Name) and sub.id in _THREAD_INTRINSICS):
            return None
    return frozenset(axes)


def _axes(
    node: ast.AST, known: dict[str, frozenset[int]], local: Collection[str]
) -> frozenset[int] | None:
    """The thread axes the value of ``node`` varies along, None when it
    reads a local name that is not known or a thread intrinsic the proof
    does not follow.  A name that the kernel never binds is a module's or a
    helper's: the same on every thread."""
    axes = _direct_axes(node)
    if axes is None:
        return None
    result = set(axes)
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            if sub.id in known:
                result.update(known[sub.id])
            elif sub.id in local:
                return None
    return frozenset(result)


def _pure(node: ast.AST, *, skip: ast.Call | None = None) -> bool:
    """Whether every call under ``node`` (but ``skip``) is arithmetic, a
    cast or a load."""
    return all(
        call_path_str(call.func) in _ELEMENT_LOADS
        or _is_proven_relocatable_call(call, allow_load=True)
        for call in ast.walk(node)
        if isinstance(call, ast.Call) and call is not skip
    )


def _arithmetic(value: ast.AST) -> bool:
    """Whether ``value`` is arithmetic and casts on names and numbers: every
    call proven pure without a load, and no subscript (a tensor's subscript
    reads memory, as ``operator.getitem`` of one does)."""
    return all(
        not isinstance(sub, ast.Subscript)
        and not (
            isinstance(sub, ast.Call)
            and (
                call_path_str(sub.func) == "operator.getitem"
                or not _is_proven_relocatable_call(sub, allow_load=False)
            )
        )
        for sub in ast.walk(value)
    )


def _plain_store(statement: ast.stmt) -> ast.Call | None:
    """The call of ``pointer.store(value)`` as a statement of pure
    operands."""
    if not (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)):
        return None
    call = statement.value
    if not (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "store"
        and len(call.args) == 1
        and not call.keywords
        and _pure(call, skip=call)
    ):
        return None
    return call


class _Site(NamedTuple):
    """The kernel's last cross-warp fold, ``body[index]``: its lane, the
    number of its sibling classes and the thread axes it reduces."""

    index: int
    lane: ast.expr
    pre: int
    reduced: frozenset[int]


def _shape(
    call: ast.Call,
    definitions: dict[str, ast.expr],
    dims: tuple[int, int, int],
) -> tuple[int, frozenset[int]] | None:
    """``(pre, reduced axes)`` of a fold over the whole CTA whose lane is the
    flattened thread index of the launched block ``dims`` and whose sibling
    classes are the coordinates on the axes below ``pre``."""
    reduce = ReduceCall.parse(call)
    if reduce is None or reduce.scope is not ReduceScope.SHARED_TWO_STAGE:
        return None
    threads = math.prod(dims)
    pre, span = reduce.pre, reduce.group_span
    if (
        reduce.group_count != 1
        or pre is None
        or pre < 1
        or span is None
        or span != threads
        or span % pre != 0
    ):
        return None
    lane: ast.expr = call.args[3]
    seen: set[str] = set()
    while isinstance(lane, ast.Name) and lane.id in definitions:
        if lane.id in seen:
            return None
        seen.add(lane.id)
        lane = definitions[lane.id]
    strides = _linear_thread_axis_strides(lane)
    if strides is None or any(axis not in _AXES for axis in strides):
        return None
    # A mixed-radix index of the launched block: the strides are the running
    # products of the extents, so each thread has one lane in [0, threads).
    expected = 1
    for axis in sorted(_AXES, key=lambda axis: strides.get(axis, 0) or threads):
        stride = strides.get(axis, 0)
        if dims[axis] == 1 and stride == 0:
            continue
        if stride != expected:
            return None
        expected *= dims[axis]
    if expected != threads:
        return None
    reduced = frozenset(
        axis for axis, stride in strides.items() if stride and stride % pre == 0
    )
    # The other axes span exactly the classes: [0, pre).
    below = math.prod(dims[axis] for axis in _AXES - reduced)
    if below != pre or not reduced:
        return None
    return pre, reduced


def _root(node: ast.AST) -> str | None:
    """The name an attribute or subscript chain hangs on."""
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _changed(node: ast.AST) -> set[str]:
    """The names a statement may give another value: those it binds
    (generated targets carry no Store context: ``binding_names``), those it
    stores through (``name[i] = ...``, ``name.field = ...``) and those it
    calls a method of (``name.append(...)``)."""
    changed = binding_names(node)
    for sub in ast.walk(node):
        for target in binding_targets(sub):
            root = _root(target)
            if root is not None:
                changed.add(root)
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            root = _root(sub.func.value)
            if root is not None:
                changed.add(root)
    return changed


# A value of several elements (a trace-time list of lanes): a later
# statement can change it in place, so no name is known by an expression
# that builds one anywhere (``[None] * n``), nor by a name of such a name.
_CONTAINERS = (
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def _builds_container(value: ast.AST) -> bool:
    return any(isinstance(sub, _CONTAINERS) for sub in ast.walk(value))


def _find(
    body: list[ast.stmt],
    parameters: Collection[str],
    local: Collection[str],
    dims: tuple[int, int, int],
) -> tuple[_Site, dict[str, frozenset[int]], list[int]] | None:
    """The site of ``body``, the provenance of the names its statements up
    to the fold leave known, and the places of the folds of the site's
    shape."""
    # A name with one binding in the whole kernel, at the top of the list:
    # what a lane's name stands for wherever it is read.
    counts: dict[str, int] = {}
    counted: set[int] = set()
    for sub in ast.walk(ast.Module(body=body, type_ignores=[])):
        targets = [t for t in binding_targets(sub) if isinstance(t, ast.Name)]
        if isinstance(sub, ast.Name) and not isinstance(sub.ctx, ast.Load):
            targets.append(sub)
        for target in targets:
            if id(target) not in counted:
                counted.add(id(target))
                counts[target.id] = counts.get(target.id, 0) + 1
    definitions = {
        binding[0]: binding[1]
        for statement in body
        if (binding := name_assignment(statement)) is not None
        and counts.get(binding[0]) == 1
    }
    last: tuple[int, ast.Call] | None = None
    for index, statement in enumerate(body):
        if is_name_assign(statement) and isinstance(statement.value, ast.Call):
            reduce = ReduceCall.parse(statement.value)
            if reduce is not None and reduce.scope is ReduceScope.SHARED_TWO_STAGE:
                last = (index, statement.value)
    if last is None:
        return None
    index, call = last
    shape = _shape(call, definitions, dims)
    if shape is None:
        return None
    pre, reduced = shape
    threads = math.prod(dims)
    if -(-pre // _WARP) * _WARP >= threads:
        # Every warp holds an owner lane.
        return None
    # A name (one of ``definitions``: ``_shape`` followed it) or the index
    # itself.
    lane = call.args[3]
    if not isinstance(lane, ast.Name) and not (
        _direct_axes(lane) is not None and _pure(lane)
    ):
        return None
    known: dict[str, frozenset[int]] = dict.fromkeys(parameters, frozenset())
    folds: list[int] = []
    for place, statement in enumerate(body[: index + 1]):
        binding = name_assignment(statement)
        # What the statement binds, read before the names it changes go.
        axes: frozenset[int] | None = None
        if binding is not None:
            value = binding[1]
            if isinstance(value, ast.Call) and ReduceCall.parse(value) is not None:
                if _shape(value, definitions, dims) == shape:
                    axes = _AXES - reduced
                    folds.append(place)
            elif not _builds_container(value) and _pure(value):
                axes = _axes(value, known, local)
        for name in _changed(statement):
            known.pop(name, None)
        if binding is not None and axes is not None:
            known[binding[0]] = axes
    return _Site(index, lane, pre, reduced), known, folds


def _loads(node: ast.AST) -> set[str]:
    return {
        sub.id
        for sub in ast.walk(node)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
    }


def _fold_on_owners(
    head: list[ast.stmt], folds: list[int], outside: list[ast.stmt], threads: int
) -> None:
    """Mark the serial folds among ``head[folds]`` whose results only the
    owners read (module docstring): no statement of ``head`` behind the fold
    but a binding of arithmetic (``_arithmetic``: no load, no subscript),
    and none of ``outside`` (what follows the owner test), reads the result
    or a name bound from it."""
    for place in folds:
        statement = head[place]
        binding = name_assignment(statement)
        assert binding is not None
        reduce = ReduceCall.parse(binding[1])
        assert reduce is not None and reduce.pre is not None
        if not use_serial_block_reduce(reduce.pre, threads, 1):
            continue
        from_fold = {binding[0]}
        read_outside = False
        for later in head[place + 1 :]:
            if not (_loads(later) & from_fold):
                continue
            bound = name_assignment(later)
            # A binding of arithmetic on the result is the result's as well
            # (the warps without an owner bind it from the identity, and read
            # it nowhere); a load among it would be a read at an address made
            # of the identity.
            if (
                bound is None
                or ReduceCall.parse(bound[1]) is not None
                or not _arithmetic(bound[1])
            ):
                read_outside = True
                break
            from_fold.add(bound[0])
        if read_outside or any(_loads(later) & from_fold for later in outside):
            continue
        assert isinstance(statement, ast.Assign)
        statement.value = cast(
            "ast.expr",
            expr_from_string(dataclasses.replace(reduce, owner_fold=True).render()),
        )


def _is_barrier(statement: ast.stmt) -> bool:
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and call_path_str(statement.value.func) == "cute.arch.sync_threads"
        and not statement.value.args
        and not statement.value.keywords
    )


class _Section:
    """The statements behind the fold that one lane a class can run:
    ``owned`` (the barriers among them left out), the number of stores
    among them and the names they bind once (with the statement that binds
    each and its place among the section's bindings)."""

    def __init__(self) -> None:
        self.owned: list[ast.stmt] = []
        self.stores = 0
        self.bound: dict[str, ast.Assign] = {}
        self.place: dict[str, int] = {}
        self.rebound: set[str] = set()
        # ``owned[tail:]`` are the bindings behind the section's last store
        # and barrier.
        self.tail = 0


def _section(
    statements: list[ast.stmt],
    known: dict[str, frozenset[int]],
    local: Collection[str],
    site: _Site,
) -> tuple[_Section, list[ast.stmt]]:
    """The section at the head of ``statements`` and the statements behind
    it.  A statement joins it when a thread and its owner run it alike
    (module docstring); the first that does not ends it."""

    def same(node: ast.AST) -> bool:
        axes = _axes(node, known, local)
        return axes is not None and not (axes & site.reduced)

    def branch_stores(statement: ast.stmt) -> int | None:
        """The stores of a statement that is a plain store, ``pass``, or a
        branch of such statements on a pure test; None for another."""
        if isinstance(statement, ast.Pass):
            return 0
        if isinstance(statement, ast.If):
            if not (_pure(statement.test) and same(statement.test)):
                return None
            total = 0
            for nested in (*statement.body, *statement.orelse):
                count = branch_stores(nested)
                if count is None:
                    return None
                total += count
            return total
        store = _plain_store(statement)
        return 1 if store is not None and same(store) else None

    section = _Section()
    for index, statement in enumerate(statements):
        if _is_barrier(statement):
            # One owner a CTA runs the section in program order; the fold's
            # own barrier is behind everything ahead of it (module
            # docstring).  Several owners could need the barrier between
            # them.
            if site.pre != 1:
                return _without_tail(section, statements[index:])
            section.tail = len(section.owned)
            continue
        count = branch_stores(statement)
        if count is not None:
            section.stores += count
            section.owned.append(statement)
            section.tail = len(section.owned)
            continue
        if not (
            is_name_assign(statement)
            and not _builds_container(statement.value)
            and _pure(statement.value)
        ):
            return _without_tail(section, statements[index:])
        axes = _axes(statement.value, known, local)
        target = assigned_name(statement)
        if axes is None or axes & site.reduced or target is None:
            return _without_tail(section, statements[index:])
        for name in _changed(statement):
            known.pop(name, None)
        known[target] = axes
        if target in section.bound or target in section.rebound:
            section.bound.pop(target, None)
            section.rebound.add(target)
        else:
            section.bound[target] = statement
            section.place[target] = len(section.place)
        section.owned.append(statement)
    return section, []


def _without_tail(
    section: _Section, rest: list[ast.stmt]
) -> tuple[_Section, list[ast.stmt]]:
    """``section`` without the bindings at its end that read nothing it
    binds, which join ``rest``: statements that follow need every thread,
    and a value that owes the section nothing (the load of a weight the
    later sweep scales by) is every thread's to bind, where it was bound,
    behind the section's stores and barriers."""
    cut = len(section.owned)
    while cut > section.tail:
        statement = section.owned[cut - 1]
        binding = name_assignment(statement)
        if (
            binding is None
            or section.bound.get(binding[0]) is not statement
            or any(
                name in section.bound or name in section.rebound
                for name in _loads(binding[1])
            )
        ):
            break
        del section.bound[binding[0]]
        del section.place[binding[0]]
        cut -= 1
    rest = [*section.owned[cut:], *rest]
    del section.owned[cut:]
    return section, rest


# What a published value is typed by: the cast that binds its name.
_PUBLISHED = frozenset(
    {"cutlass.Float32", "cutlass.Float64", "cutlass.Int32", "cutlass.Int64"}
)


def _publication(
    section: _Section,
    rest: list[ast.stmt],
    local: Collection[str],
    parameters: Collection[str],
) -> tuple[list[tuple[str, str]], list[ast.stmt]] | None:
    """How the threads that skip the section get what the statements behind
    it read of it: the names to hand over through shared memory, each with
    its type, and the bindings to run again behind the handover, in order.
    None when a value they read can be had neither way."""
    needed = [
        name
        for name in dict.fromkeys(
            sub.id
            for statement in rest
            for sub in ast.walk(statement)
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
        )
        if name in section.bound or name in section.rebound
    ]
    published: dict[str, str] = {}
    again: set[str] = set()
    # The names that a binding run again reads.
    wide: set[str] = set()
    while needed:
        name = needed.pop()
        if name in published or name in again:
            continue
        binding = section.bound.get(name)
        if binding is None:
            # Bound more than once: which binding a reader means is its
            # place, which the handover does not keep.
            return None
        value = binding.value
        kind = call_path_str(value.func) if isinstance(value, ast.Call) else None
        if kind is not None and kind in _PUBLISHED:
            published[name] = kind
            continue
        # Not typed by its binding: every thread binds it again behind the
        # handover, from numbers and from values handed over that are no
        # fp64 (and so, by the casts, from nothing the section computed in
        # fp64): no thread repeats the section's fp64 arithmetic.
        if not _arithmetic(value):
            return None
        again.add(name)
        for sub in ast.walk(value):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                if sub.id in local or sub.id in parameters:
                    # A name the section binds at or behind this read (the
                    # binding's own target among them) stood for an earlier
                    # value here, which the handover replaces.
                    if (
                        sub.id not in section.bound
                        or section.place[sub.id] >= section.place[name]
                    ):
                        return None
                    needed.append(sub.id)
                    wide.add(sub.id)
    if any(published.get(name) == "cutlass.Float64" for name in wide):
        return None
    order = [name for name in section.bound if name in published]
    return (
        [(name, published[name]) for name in order],
        [deep_clone(section.bound[name]) for name in section.bound if name in again],
    )


def owner_epilogue(
    body: list[ast.stmt],
    *,
    parameters: Collection[str],
    thread_block_dims: tuple[int, int, int] | None,
) -> list[ast.stmt]:
    """Put the statements behind the last cross-warp fold of ``body``, the
    kernel's statement list, under the fold's owner test (module
    docstring).  ``parameters`` are the kernel's parameter names and
    ``thread_block_dims`` its proven launch block; a kernel without a site,
    or with an unproven block, is returned as it is."""
    if thread_block_dims is None:
        return body
    # Every name the kernel binds, its parameters among them where it binds
    # one again: such a name is known only by its latest binding.
    local = binding_names(ast.Module(body=body, type_ignores=[]))
    found = _find(body, parameters, local, thread_block_dims)
    if found is None:
        return body
    site, known, folds = found
    threads = math.prod(thread_block_dims)
    head = body[: site.index + 1]
    section, rest = _section(body[site.index + 1 :], known, local, site)
    guard = statement_from_string(
        f"if {{lane}} < {site.pre}:\n    pass", lane=deep_clone(site.lane)
    )
    assert isinstance(guard, ast.If)
    if not rest:
        if not section.stores:
            return body
        guard.body = section.owned
        _fold_on_owners(head, folds, [], threads)
        return [*head, guard]
    plan = _publication(section, rest, local, parameters)
    if plan is None:
        return body
    published, again = plan
    if not section.stores and not published:
        return body
    # ``_cute_owner_<k>``: one word a class for each value handed over.
    buffers = [f"_cute_owner_{position}" for position in range(len(published))]
    if any(name in local or name in parameters for name in buffers):
        return body
    allocate = [
        statement_from_string(
            f"{buffer} = cute.make_tensor("
            f"cute.arch.alloc_smem({kind}, {site.pre}), ({site.pre},))"
        )
        for buffer, (_name, kind) in zip(buffers, published, strict=True)
    ]
    write = [
        statement_from_string(
            f"{buffer}[{{lane}}] = {name}", lane=deep_clone(site.lane)
        )
        for buffer, (name, _kind) in zip(buffers, published, strict=True)
    ]
    read = [
        statement_from_string(
            f"{name} = {kind}({buffer}[{{lane}} % {site.pre}])",
            lane=deep_clone(site.lane),
        )
        for buffer, (name, kind) in zip(buffers, published, strict=True)
    ]
    guard.body = [*section.owned, *write]
    barrier = statement_from_string("cute.arch.sync_threads()")
    behind = [*allocate, barrier, *read, *again, *rest]
    _fold_on_owners(head, folds, behind, threads)
    return [*head, *allocate, guard, *behind[len(allocate) :]]
