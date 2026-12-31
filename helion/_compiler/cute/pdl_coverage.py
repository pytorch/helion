"""Does every global memory access of a generated CuTe body sit behind a
``griddepcontrol_wait`` on its own path?

A kernel launched as a programmatic dependent (``cute_pdl``) may start while
the previous kernel in the stream still writes its outputs; every read of
global memory must follow a ``cute.arch.griddepcontrol_wait()`` executed by
the same threads. The tcgen05 lowerings place their waits late (the
TMA-load warp ahead of its first load, the epilogue warps ahead of their
first auxiliary read) so the prologue overlaps the previous kernel; this
module checks, in program order, that nothing reads global memory ahead of
a wait on its path, and ``passes.pdl.pdl_applies`` puts a wait at
the top of the body when something does.

The analysis is structural: a wait at the top level of a statement list
covers every statement after it; a wait inside a conditional or loop body
covers only the rest of that body (the other branch, and the statements
after the compound statement, may run without it). It is conservative: a
``cute.copy`` with a TMA operand, a ``.load()`` / ``.store()`` through a
``.iterator`` or ``.llvm_ptr`` pointer, ``cp.async``, atomics and the
``ldg``/``ld_global``/``st_global`` helpers count as global accesses;
register / shared-memory copies and fragment loads do not.

Given the names of the kernel's tensor arguments, every other expression that
uses one of them, or a view or a pointer made from one, is an access too::

    scale = cutlass.Float32(in1[cutlass.min(row, 255)])
    cute.autovec_copy(cute.local_tile(in1, (8,), (chunk,)), r_scale)

unless all it does is compute an address or a view (``_ADDRESS_CALLS``),
read a layout, or prefetch.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Sequence

    from ..device_function import DeviceFunction

_WAIT = "cute.arch.griddepcontrol_wait"
_GLOBAL_FUNC_MARKERS = (
    "cp_async",
    "atomic",
    "ldg",
    "ld_global",
    "st_global",
    "tma_load",
    "tma_store",
    "bulk",
)
# Calls that take a tensor or a pointer and only compute another one, or its
# size. What they return is as global as what they take.
_ADDRESS_CALLS = frozenset(
    (
        "append",
        "assume",
        "ceil_div",
        "domain_offset",
        "filter_zeros",
        "flat_divide",
        "flatten_modes",
        "group_modes",
        "local_partition",
        "local_tile",
        "logical_divide",
        "make_ptr",
        "make_tensor",
        "partition",
        "partition_A",
        "partition_B",
        "partition_C",
        "partition_D",
        "partition_S",
        "recast_ptr",
        "recast_tensor",
        "select",
        "slice_",
        "tile_to_shape",
        "tiled_divide",
        "tma_partition",
        "toint",
        "transform_partitioned_tensor_layout",
        "zipped_divide",
        "Int32",
        "Int64",
        "Uint64",
    )
)
# Calls and attributes that name a tensor but touch none of its memory, and
# return nothing that reaches it: a size, or registers of the same shape.
_NO_ACCESS_CALLS = frozenset(
    (
        "cosize",
        "epilogue_tmem_copy_and_partition",
        "is_static",
        "make_fragment_like",
        "make_rmem_tensor_like",
        "max_common_vector",
        "prefetch",
        "prefetch_descriptor",
        "rank",
        "size",
        "size_in_bytes",
    )
)
_NO_ACCESS_ATTRIBUTES = frozenset(("alignment", "dtype", "layout", "shape", "stride"))


def global_names(fn: DeviceFunction) -> set[str]:
    """The arguments of ``fn`` through which it reaches global memory."""
    return {
        *(arg.name for arg in fn._tensor_args.values()),
        *(arg.name for arg in fn._tensor_descriptor_args.values()),
        *fn.wrapper_only_params,
        *fn.codegen._extra_params,
    }


def reads_need_a_wait(fn: DeviceFunction) -> bool:
    """Whether this kernel can start while a kernel that writes one of its inputs
    still runs, whoever chose that launch: ``cute_pdl``, or a wrapper plan that
    launches with ``use_pdl`` whatever the knob says, as cluster launch control
    needs.

    The consumer of a materialized operand starts early too, behind its
    producer, but the producer is an ordinary launch: every kernel before it has
    finished. Only the loads of what the producer writes need the wait, which
    ``materialized_fission_codegen`` checks."""
    from .state import cute_codegen_state

    if fn.config.get("tcgen05_materialized_pdl"):
        return False
    return fn.cute_state.tcgen05.pdl_entry_wait or any(
        plan.get("use_pdl") for plan in cute_codegen_state(fn.codegen).wrapper_plans
    )


def _call_name(call: ast.Call) -> str:
    func = call.func
    return func.attr if isinstance(func, ast.Attribute) else ast.unparse(func)


def _uses(node: ast.AST, names: Collection[str]) -> bool:
    """Whether the value of ``node`` is made from one of the global ``names``."""
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.Attribute) and node.attr in _NO_ACCESS_ATTRIBUTES:
        return False
    if isinstance(node, ast.Call) and _call_name(node) in _NO_ACCESS_CALLS:
        return False
    return any(_uses(child, names) for child in ast.iter_child_nodes(node))


def _accesses(node: ast.AST, names: Collection[str]) -> bool:
    """Whether evaluating ``node`` touches the memory behind ``names``."""
    if not _uses(node, names):
        # Nothing global comes out of size(x) or prefetch(x.iterator + ids[0]),
        # but the second one loads ids[0].
        return any(_accesses(child, names) for child in ast.iter_child_nodes(node))
    if isinstance(node, ast.Subscript) and _uses(node.value, names):
        index = node.slice
        parts = index.elts if isinstance(index, ast.Tuple) else [index]
        # x[None, i] is a view of a column, and x[i, j] an element.
        view = any(isinstance(q, ast.Constant) and q.value is None for q in parts)
        if not view:
            return True
    if isinstance(node, ast.Call) and _call_name(node) not in _ADDRESS_CALLS:
        return True
    return any(_accesses(child, names) for child in ast.iter_child_nodes(node))


def _with_aliases(statements: Sequence[ast.AST], names: Collection[str]) -> set[str]:
    """``names`` and every variable that holds a view or an address of them."""
    found = set(names)
    assigns = [
        node
        for statement in statements
        for node in ast.walk(statement)
        if isinstance(node, ast.Assign)
    ]
    size = 0
    while size != len(found):
        size = len(found)
        for assign in assigns:
            if _uses(assign.value, found) and not _accesses(assign.value, found):
                found.update(
                    node.id
                    for target in assign.targets
                    for node in ast.walk(target)
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
                )
    return found


def _is_wait(call: ast.Call) -> bool:
    return ast.unparse(call.func) == _WAIT


def _is_global_access(call: ast.Call) -> bool:
    func = ast.unparse(call.func)
    if func == _WAIT or func.endswith("prefetch_descriptor"):
        return False
    if func == "cute.copy":
        # a TMA copy names its atom / tensor / barrier; on-chip copies do not
        for node in ast.walk(call):
            if isinstance(node, ast.Name) and (
                node.id.startswith("tma_") or "_tma_" in node.id
            ):
                return True
        return any(keyword.arg == "tma_bar_ptr" for keyword in call.keywords)
    if isinstance(call.func, ast.Attribute) and call.func.attr in ("load", "store"):
        return any(
            isinstance(node, ast.Attribute) and node.attr in ("iterator", "llvm_ptr")
            for node in ast.walk(call.func.value)
        )
    tail = func.rsplit(".", 1)[-1]
    return any(marker in tail for marker in _GLOBAL_FUNC_MARKERS)


def _calls_outside_bodies(statement: ast.AST) -> list[ast.Call]:
    """Calls of ``statement`` itself (its test / iter / targets / value), not
    of the statement lists nested under it."""
    skip: set[int] = set()
    for field in ("body", "orelse", "finalbody", "handlers"):
        for inner in getattr(statement, field, None) or []:
            skip.update(id(node) for node in ast.walk(inner))
    return [
        node
        for node in ast.walk(statement)
        if isinstance(node, ast.Call) and id(node) not in skip
    ]


def holds_wait(statements: Iterable[ast.AST]) -> bool:
    """Whether a wait stands anywhere in ``statements``."""
    return any(
        isinstance(node, ast.Call) and _is_wait(node)
        for statement in statements
        for node in ast.walk(statement)
    )


def _own_expressions(statement: ast.AST) -> list[ast.AST]:
    """The expressions of ``statement`` itself, without its nested bodies."""
    return [
        child
        for field, value in ast.iter_fields(statement)
        if field not in ("body", "orelse", "finalbody", "handlers")
        for child in (value if isinstance(value, list) else [value])
        if isinstance(child, ast.AST)
    ]


def waits_cover_global_reads(
    statements: Sequence[ast.AST], names: Collection[str] = ()
) -> bool:
    """Whether every global access in ``statements`` follows a wait on its path.

    ``names`` are the kernel's tensor arguments (``global_names``)."""
    names = _with_aliases(statements, names)

    def covered(stmts: Sequence[ast.AST], waited: bool) -> bool:
        for statement in stmts:
            calls = _calls_outside_bodies(statement)
            if not waited and (
                any(_is_global_access(call) for call in calls)
                or any(_accesses(node, names) for node in _own_expressions(statement))
            ):
                return False
            if any(_is_wait(call) for call in calls):
                waited = True
            for field in ("body", "orelse", "finalbody"):
                inner = getattr(statement, field, None)
                if isinstance(inner, list) and inner and isinstance(inner[0], ast.stmt):
                    if not covered(inner, waited):
                        return False
        return True

    return covered(statements, False)
