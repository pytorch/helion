"""Run a reload's read-after-write barrier once, ahead of the loops that
store nothing it orders.

A load that may read what another thread of the CTA stored earlier is put
behind a CTA barrier (``memory_ops``: ``cute.arch.sync_threads()``, tagged
with the tensors whose stores it orders,
``HELION_RAW_BARRIER_TENSORS_ATTR``).  Inside a rolled reduction sweep the
barrier stays in the lane body, an element at a time, so that the sweep's
reload stays one scalar load an element for the passes that forward it from
an earlier sweep's registers::

    for offset in range(...):  # the sweep that reloads
        for lane in cutlass.range_constexpr(8):
            cute.arch.sync_threads()
            stored = (out.iterator + ...).load()
            ...

A reload that no such pass took (the tensor is an output the kernel returns)
keeps a barrier an element: a rendezvous of the CTA's threads in front of
every load, which also keeps the loads of a thread from being in flight
together.

A barrier that still carries its tag orders only the stores of those tensors
(the barrier pass removes the tag of one it relies on for anything else).
The stores a barrier inside a loop orders ahead of its load are those the
program ran before it.  When the loop stores nothing to a tensor the tagged
ones may alias, all of them precede the loop, and one barrier ahead of the
loop orders them before every load of the loop: the barrier moves out of
the outermost such loop around it.  The loops it leaves are counted
(``for ... in range(...)`` and trace-time ``cutlass.range_constexpr``), whose
statement lists every thread of the CTA runs with the same trip counts, as
the barrier's own placement already required; a branch or a ``while`` ends
the walk.

What a loop may store is read conservatively, from what its statements say:

- Every call of the loop is one the pass knows: a load (``(x.iterator +
  ...).load()``, ``cute.arch.load(...)``, a ``_cute_load*`` helper, the
  element policy load), a store whose address names its tensor
  (``(y.iterator + ...).store(v)``, a ``_cute_store_*`` helper), a scalar
  constructor or a cast, register arithmetic (``cute.math``, the thread's
  coordinates, the wide multiplies, the warp folds) or a trace-time list's
  ``append``.  Any other call (a helper that takes a descriptor, an atomic,
  a copy) keeps the barrier where it is: the pass cannot tell what it writes.
- A tensor that the tagged ones may alias is mentioned only as metadata
  (``x.layout``, ``x.shape``) or as the address of a load.  So is a name
  that the kernel binds to an address of such a tensor anywhere (``pointer =
  x.iterator + ...``): a store through it is a store of the tensor.

The pass runs behind every pass that gives a reload its form (of the passes
that follow, ``owner_epilogue`` takes a barrier a section holds with the
section, ``fixed_point_fold`` replaces a conversion and its folds and
touches no load, and ``share_sincos`` reads no load), so the loads keep
that form behind the barrier: only the barrier moves.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from ..ast_read_writes import HELION_RAW_BARRIER_TENSORS_ATTR
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import tensor_roots_may_alias
from .lane_loops.barriers import is_barrier

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Mapping

_METADATA = frozenset({"layout", "shape", "element_type", "dtype"})
_LOAD_HELPERS = ("_cute_load", "_cute_element_policy_load")
_STORE_HELPERS = ("_cute_store_",)
_COUNTED_LOOPS = frozenset({"range", "cutlass.range_constexpr"})
# Calls that read and write registers alone.
_REGISTER_CALLS = frozenset(
    {
        "range",
        "len",
        "min",
        "max",
        "int",
        "float",
        "bool",
        "abs",
        "ir.VectorType.get",
        "cute.arch.thread_idx",
        "cute.arch.block_idx",
        "cute.arch.block_dim",
        "cute.arch.grid_dim",
        "cute.arch.lane_idx",
        "cute.arch.warp_idx",
        "cute.arch.mul_wide",
        "cute.arch.mul_hi",
        "cute.arch.popc",
        "cute.arch.clz",
        "cute.arch.activemask",
        "cute.arch.shuffle_sync",
        "cute.arch.shuffle_sync_bfly",
        "cute.arch.shuffle_sync_up",
        "cute.arch.shuffle_sync_down",
        "cute.arch.warp_reduction",
        "cute.arch.warp_reduction_sum",
        "cute.arch.warp_reduction_max",
        "cute.arch.sync_threads",
    }
)
_REGISTER_PREFIXES = (
    "cutlass.",
    "cute.math.",
    "_cute_fx_",
    "_cute_fxw_",
    "_cute_lane_quotients",
    "_cute_nan_",
    "_cute_copysign",
    "_cute_hypot",
)
_REGISTER_METHODS = frozenset({"append", "bitcast"})


def _is_counted_loop(statement: ast.stmt) -> bool:
    return (
        isinstance(statement, ast.For)
        and not statement.orelse
        and isinstance(statement.iter, ast.Call)
        and call_path_str(statement.iter.func) in _COUNTED_LOOPS
        and not any(
            isinstance(node, (ast.Break, ast.Continue, ast.Return))
            for node in ast.walk(statement)
        )
    )


def _is_load_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute) and func.attr == "load" and not node.args:
        return True
    path = call_path_str(func)
    return path is not None and (
        path == "cute.arch.load" or path.startswith(_LOAD_HELPERS)
    )


def _pointed(
    node: ast.AST, tensors: Collection[str], addresses: Mapping[str, set[str]]
) -> set[str]:
    """The kernel tensors whose addresses ``node`` holds: ``x.iterator``, or a
    name bound to such an address.  What a load returns is a value, not the
    address it was loaded through."""
    found: set[str] = set()
    stack = [node]
    while stack:
        child = stack.pop()
        if _is_load_call(child):
            continue
        if (
            isinstance(child, ast.Attribute)
            and child.attr == "iterator"
            and isinstance(child.value, ast.Name)
            and child.value.id in tensors
        ):
            found.add(child.value.id)
        elif isinstance(child, ast.Name) and child.id in addresses:
            found |= addresses[child.id]
        stack.extend(ast.iter_child_nodes(child))
    return found


def _address_names(
    body: list[ast.stmt], tensors: Collection[str]
) -> dict[str, set[str]]:
    """The names ``body`` binds to an expression that holds an address of a
    kernel tensor, with the tensors they may point into."""
    names: dict[str, set[str]] = {}
    bindings: list[tuple[list[ast.expr], ast.expr]] = []
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.Assign):
            bindings.append((node.targets, node.value))
        elif isinstance(node, (ast.AugAssign, ast.NamedExpr, ast.AnnAssign)):
            value = node.value
            if value is not None:
                bindings.append(([node.target], value))
    changed = True
    while changed:
        changed = False
        for targets, value in bindings:
            pointed = _pointed(value, tensors, names)
            if not pointed:
                continue
            for target in targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name) and not isinstance(
                        name.ctx, ast.Load
                    ):
                        known = names.setdefault(name.id, set())
                        if not pointed <= known:
                            known |= pointed
                            changed = True
    return names


class _Loop:
    """What a loop's statements say about the memory they touch."""

    def __init__(
        self,
        loop: ast.stmt,
        tensors: Collection[str],
        addresses: Mapping[str, set[str]],
    ) -> None:
        self.tensors = tensors
        self.addresses = addresses
        self.parents: dict[int, ast.AST] = {}
        self.nodes = list(ast.walk(loop))
        for node in self.nodes:
            for child in ast.iter_child_nodes(node):
                self.parents[id(child)] = node
        # The address expressions of the loop's loads, and the tensors its
        # stores' addresses name.
        self.loaded: set[int] = set()
        self.stored: set[str] = set()
        self.known = all(
            [self._call(node) for node in self.nodes if isinstance(node, ast.Call)]
        )

    def _call(self, call: ast.Call) -> bool:
        """Whether the pass knows what ``call`` writes; records its load
        address or its store."""
        func = call.func
        path = call_path_str(func)
        if _is_load_call(call):
            if isinstance(func, ast.Attribute) and func.attr == "load":
                self.loaded.add(id(func.value))
            elif call.args:
                self.loaded.add(id(call.args[0]))
            else:
                return False
            return True
        if isinstance(func, ast.Attribute) and func.attr == "store":
            pointed = _pointed(func.value, self.tensors, self.addresses)
            self.stored |= pointed
            return bool(pointed)
        if path is not None and path.startswith(_STORE_HELPERS):
            if not call.args:
                return False
            pointed = _pointed(call.args[0], self.tensors, self.addresses)
            self.stored |= pointed
            return bool(pointed)
        if path is not None and (
            path in _REGISTER_CALLS or path.startswith(_REGISTER_PREFIXES)
        ):
            return True
        return isinstance(func, ast.Attribute) and func.attr in _REGISTER_METHODS

    def _in_load_address(self, node: ast.AST) -> bool:
        current: ast.AST | None = node
        while current is not None:
            if id(current) in self.loaded:
                return True
            current = self.parents.get(id(current))
        return False

    def stores_nothing_of(self, ordered: Collection[str]) -> bool:
        """Whether the loop stores nothing to the tensors ``ordered`` (those
        the barrier's tensors may alias), by what its statements say."""
        if not self.known or self.stored & set(ordered):
            return False
        for node in self.nodes:
            if not isinstance(node, ast.Name):
                continue
            if node.id in ordered:
                parent = self.parents.get(id(node))
                if not (
                    isinstance(node.ctx, ast.Load)
                    and isinstance(parent, ast.Attribute)
                    and parent.value is node
                ):
                    return False
                if parent.attr in _METADATA:
                    continue
                if parent.attr != "iterator" or not self._in_load_address(parent):
                    return False
            elif self.addresses.get(node.id, set()) & set(ordered):
                if not (isinstance(node.ctx, ast.Load) and self._in_load_address(node)):
                    return False
        return True


def hoist_reload_barriers(
    body: list[ast.stmt],
    *,
    tensor_names: Collection[str],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    renames: Mapping[str, str],
) -> list[ast.stmt]:
    """Move each tagged read-after-write barrier of ``body`` ahead of the
    outermost counted loop around it that stores nothing it orders (module
    docstring).  ``tensor_names`` are the kernel's tensors and
    ``proven_disjoint_tensor_pairs`` the pairs known not to overlap, both by
    their names in ``body``; ``renames`` maps a tag's names to those."""
    addresses: dict[str, set[str]] | None = None
    loops: dict[int, _Loop] = {}

    def aliases(tagged: frozenset[str]) -> frozenset[str]:
        ordered = frozenset(renames.get(name, name) for name in tagged)
        return frozenset(
            name
            for name in tensor_names
            if tensor_roots_may_alias(
                frozenset({name}), ordered, proven_disjoint_tensor_pairs
            )
        )

    def facts(loop: ast.stmt) -> _Loop:
        nonlocal addresses
        if addresses is None:
            addresses = _address_names(body, tensor_names)
        if id(loop) not in loops:
            loops[id(loop)] = _Loop(loop, tensor_names, addresses)
        return loops[id(loop)]

    def walk(
        block: list[ast.stmt], around: list[tuple[list[ast.stmt], ast.stmt]]
    ) -> None:
        """``around``: the counted loops around ``block``, outermost first,
        each with the statement list that holds it, back to the nearest
        statement that is none."""
        for statement in list(block):
            if is_barrier(statement):
                tagged = getattr(statement, HELION_RAW_BARRIER_TENSORS_ATTR, None)
                if tagged is None or not around:
                    continue
                ordered = aliases(tagged)
                target = None
                for outer_block, loop in reversed(around):
                    if not facts(loop).stores_nothing_of(ordered):
                        break
                    target = (outer_block, loop)
                if target is None:
                    continue
                outer_block, loop = target
                block.remove(statement)
                # The loops it left hold one statement less.
                loops.clear()
                index = outer_block.index(loop)
                before = outer_block[index - 1] if index else None
                earlier = (
                    getattr(before, HELION_RAW_BARRIER_TENSORS_ATTR, None)
                    if before is not None and is_barrier(before)
                    else None
                )
                if earlier is not None:
                    # One barrier ahead of the loop orders both loads' stores.
                    setattr(before, HELION_RAW_BARRIER_TENSORS_ATTR, earlier | tagged)
                    continue
                outer_block.insert(index, statement)
                continue
            counted = _is_counted_loop(statement)
            for field in ("body", "orelse", "finalbody"):
                child = getattr(statement, field, None)
                if isinstance(child, list):
                    walk(child, [*around, (block, statement)] if counted else [])
            for handler in getattr(statement, "handlers", ()):
                walk(handler.body, [])

    walk(body, [])
    return body
