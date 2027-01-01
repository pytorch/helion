"""Cache policies for a kernel's scalar global stores (``cute_scalar_store_policy``).

``cute_store_policy`` reaches the 16-byte packet flushes
(``packet_store_policy``) and the output stores of two templates of their
own (the paired attention body, the ragged-K TMA epilogue), not a store that
codegen writes as one element: ``(out.iterator + offset).store(
cutlass.Float64(value))`` keeps the default policy under every value of it.
This key gives those stores an L2 policy of their own, for the whole kernel:
every scalar store of the form below to a global tensor parameter becomes
the helper of the policy (``SCALAR_STORE_BY_POLICY``), which stores the same
bits at the same address with a cache hint (``l2_policy.store_scalar_*``).
A hint changes no value and no memory ordering: the helper is one weak
``st.global`` as the plain store is.

The rewrite runs on the finished kernel (``CuteBackend.finalize_kernel_def``,
after every pass and installer but ``idle_threads.end_idle_threads``, which
knows the helpers), so no pass that recognizes a plain
``.store`` statement (the lane pairing, the staged loads and stores, the
guarded lanes, the element-load hints and the late installers) sees a
helper call in its place.  A store is left as it is unless all of these
hold:

- it is a statement of its own, ``P.store(V)``, with one argument and no
  keyword (``cute.arch.store`` with a memory order, atomics, TMA copies,
  tensor stores and the packet flushes are calls of other forms);
- ``V`` is a cutlass scalar constructor of 1, 2, 4 or 8 bytes
  (``SCALAR_STORE_VALUE_TYPES``), so the stored width is explicit;
- ``P`` is the element pointer of one global tensor parameter that the
  kernel does not rebind: ``T.iterator``, that pointer plus or minus
  offsets that name no other pointer, or ``cute.recast_ptr`` of it to
  another such type (shared, register and stack pointers are not);
- the statement is not inside a nested function or class;
- the target takes the policy (``scalar_store_policy_supported``).

Only the kernel's own definition is rewritten: the body that
``fallback_cluster`` outlines into a module-level helper, one call per
cluster shape, keeps its stores.

The policy ``default`` rewrites nothing, so a kernel without the key keeps
its source byte for byte.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from ._ast_pass_utils import loop_target_names
from ._ast_pass_utils import names_stored_or_deleted
from .cutedsl_compat import fixed_l2_evict_last_store_policy_supported
from .packet_flush_names import SCALAR_STORE_BY_POLICY

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet

SCALAR_STORE_POLICY_KEY = "cute_scalar_store_policy"
# ``default`` first: the value of a config that does not name the key.
SCALAR_STORE_POLICIES: tuple[str, ...] = (
    "default",
    "l2_evict_last",
    "l2_evict_first",
    "streaming",
)
# The policies whose stores pass a fixed L2 policy descriptor, validated for
# one target and toolchain (``fixed_l2_evict_last_store_policy_supported``).
DESCRIPTOR_POLICIES = frozenset({"l2_evict_last", "l2_evict_first"})

# The cutlass scalar constructors a rewritten store's value may be: the
# types of 1, 2, 4 and 8 bytes that ``Pointer.store`` writes as whole bytes
# (``cutlass.Boolean`` is stored as an ``i1`` and is left alone).
SCALAR_STORE_VALUE_TYPES = frozenset(
    {
        "cutlass.Float64",
        "cutlass.Int64",
        "cutlass.Uint64",
        "cutlass.Float32",
        "cutlass.Int32",
        "cutlass.Uint32",
        "cutlass.Float16",
        "cutlass.BFloat16",
        "cutlass.Int16",
        "cutlass.Uint16",
        "cutlass.Int8",
        "cutlass.Uint8",
        "cutlass.Float8E4M3FN",
        "cutlass.Float8E5M2",
    }
)


def scalar_store_policy_supported(
    policy: str,
    target_device_capability: tuple[int, int] | None,
    cuda_version: str | None,
) -> bool:
    """Whether ``policy`` changes the scalar stores of a kernel for this
    target: ``streaming`` (``st.global.cs``) everywhere, the descriptor
    policies where their fixed descriptor is validated, ``default`` and an
    unknown name nowhere."""
    if policy == "streaming":
        return True
    if policy in DESCRIPTOR_POLICIES:
        return fixed_l2_evict_last_store_policy_supported(
            target_device_capability, cuda_version
        )
    return False


def _names_a_pointer(node: ast.expr) -> bool:
    """Whether ``node`` may compute or read a pointer: a tensor's iterator,
    ``cute.make_ptr`` or ``cute.recast_ptr`` anywhere in it."""
    return any(
        (isinstance(sub, ast.Attribute) and sub.attr == "iterator")
        or (
            isinstance(sub, ast.Call)
            and ast.unparse(sub.func) in ("cute.make_ptr", "cute.recast_ptr")
        )
        for sub in ast.walk(node)
    )


def _pointer_tensor(node: ast.expr) -> str | None:
    """The tensor whose element pointer ``node`` computes, or None.

    ``T.iterator``; ``P + offset`` and ``P - offset`` of such a pointer,
    where the offset names no pointer; ``cute.recast_ptr(P, dtype=X)`` of
    one, with ``X`` a type of ``SCALAR_STORE_VALUE_TYPES``."""
    if (
        isinstance(node, ast.Attribute)
        and node.attr == "iterator"
        and isinstance(node.value, ast.Name)
    ):
        return node.value.id
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        if _names_a_pointer(node.right):
            return None
        return _pointer_tensor(node.left)
    if (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == "cute.recast_ptr"
        and len(node.args) == 1
        and len(node.keywords) == 1
        and node.keywords[0].arg == "dtype"
        and ast.unparse(node.keywords[0].value) in SCALAR_STORE_VALUE_TYPES
    ):
        return _pointer_tensor(node.args[0])
    return None


def _scalar_store(
    statement: ast.stmt, tensors: AbstractSet[str]
) -> tuple[ast.expr, ast.expr] | None:
    """``(P, V)`` of a statement ``P.store(V)`` that takes the policy."""
    if not isinstance(statement, ast.Expr):
        return None
    call = statement.value
    if not (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "store"
        and len(call.args) == 1
        and not call.keywords
    ):
        return None
    (value,) = call.args
    if not (
        isinstance(value, ast.Call)
        and ast.unparse(value.func) in SCALAR_STORE_VALUE_TYPES
        and len(value.args) == 1
        and not value.keywords
        and not isinstance(value.args[0], ast.Starred)
    ):
        return None
    pointer = call.func.value
    if _pointer_tensor(pointer) not in tensors:
        return None
    return pointer, value


def _bound_names(statements: list[ast.stmt]) -> set[str]:
    """Every name ``statements`` bind anywhere, nested functions included:
    assignment, ``with`` and walrus targets, deletions, loop targets (a
    generated one may carry no Store context: ``loop_target_names``),
    function and class names, parameters, imports, exception names, match
    captures and ``global`` / ``nonlocal`` declarations."""
    names: set[str] = set()
    for statement in statements:
        names |= names_stored_or_deleted(statement)
        names.update(name.id for name in loop_target_names(statement))
        for node in ast.walk(statement):
            if isinstance(node, ast.arg):
                names.add(node.arg)
            elif isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                names.add(node.name)
            elif isinstance(node, ast.alias):
                names.add((node.asname or node.name).split(".")[0])
            elif (
                isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar))
                and node.name
            ):
                names.add(node.name)
            elif isinstance(node, ast.MatchMapping) and node.rest:
                names.add(node.rest)
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                names.update(node.names)
    return names


def lower_scalar_store_policy(
    body: list[ast.stmt],
    *,
    policy: str,
    global_tensor_names: AbstractSet[str],
    target_device_capability: tuple[int, int] | None,
    cuda_version: str | None,
) -> list[ast.stmt]:
    """``body`` with each scalar store to a global tensor parameter written as
    the helper of ``policy`` (see the module docstring for which stores take
    it); ``body`` unchanged, the same object, where the policy changes
    nothing for this target."""
    helper = SCALAR_STORE_BY_POLICY.get(policy)
    if helper is None or not scalar_store_policy_supported(
        policy, target_device_capability, cuda_version
    ):
        return body
    # A rebound parameter no longer names its global argument.
    tensors = frozenset(global_tensor_names) - _bound_names(body)

    def rewrite(statements: list[ast.stmt]) -> None:
        for index, statement in enumerate(statements):
            if isinstance(
                statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            store = _scalar_store(statement, tensors)
            if store is not None:
                pointer, value = store
                call = ast.Call(
                    func=ast.Name(id=helper, ctx=ast.Load()),
                    args=[pointer, value],
                    keywords=[],
                )
                statements[index] = ast.fix_missing_locations(
                    ast.copy_location(ast.Expr(value=call), statement)
                )
                continue
            for field in ("body", "orelse", "finalbody"):
                nested = getattr(statement, field, None)
                if isinstance(nested, list):
                    rewrite(nested)
            for handler in getattr(statement, "handlers", ()):
                rewrite(handler.body)
            for case in getattr(statement, "cases", ()):
                rewrite(case.body)

    rewrite(body)
    return body
