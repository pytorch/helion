"""Resolve local names used exclusively for a stable host tensor's storage."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections import deque
from functools import cache
from typing import TYPE_CHECKING

import torch

from .. import language as hl
from ..language import _MEMORY_OPS
from .ast_extension import ExtendedAST
from .ast_extension import LoopType
from .ast_read_writes import _TENSOR_METADATA_ATTRIBUTES
from .type_info import CallableType
from .type_info import IterType
from .type_info import NestedFunctionType
from .type_info import SequenceType
from .type_info import TensorType
from .type_info import TileIndexType

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .host_function import HostFunction


def resolve_stable_tensor_aliases(host: HostFunction) -> None:
    """Substitute only uses dominated by one straight-line reference binding.

    The assignment itself stays in the tree: its ordinary SSA value can
    carry tile-shape information even when no emitted instruction reads it.
    The storage-use analysis and emitted kernel then see the original operand.
    """
    body = ast.Module(body=host.body, type_ignores=[])
    # A use reachable only in a later static step must be proved and
    # rewritten too. Its enclosing loop still occupies one suite position.
    nodes: list[ast.AST] = []
    parents: dict[ast.AST, ast.AST] = {}
    pending: deque[ast.AST] = deque([body])
    while pending:
        parent = pending.popleft()
        nodes.append(parent)
        children = list(ast.iter_child_nodes(parent))
        if isinstance(parent, ExtendedAST) and parent._static_steps:
            children.extend(parent._static_steps)
        if (
            isinstance(parent, ast.Call)
            and isinstance(parent.func, ExtendedAST)
            and isinstance(callee := parent.func._type_info, NestedFunctionType)
            and isinstance(callee.func_node, ExtendedAST)
            and callee.func_node._static_source is not None
            and callee.func_node not in parents
        ):
            children.append(callee.func_node)
        for child in children:
            if (
                isinstance(parent, (ast.For, ast.comprehension))
                and child is parent.iter
                and child in parents
            ):
                # The iterable is evaluated once, before the steps.
                continue
            parents[child] = parent
            pending.append(child)
    positions = {
        statement: (sequence, index)
        for owner in nodes
        for field in ("body", "orelse")
        if isinstance(sequence := getattr(owner, field, None), list)
        for index, statement in enumerate(sequence)
        if isinstance(statement, ast.stmt)
    }
    writes: dict[str, list[ast.Name]] = defaultdict(list)
    reads: dict[str, list[ast.Name]] = defaultdict(list)
    for node in nodes:
        if isinstance(node, ast.Name):
            parent = parents.get(node)
            if (
                isinstance(parent, ast.AnnAssign)
                and parent.target is node
                and parent.value is None
            ):
                continue
            (reads if isinstance(node.ctx, ast.Load) else writes)[node.id].append(node)

    @cache
    def root(node: ast.AST) -> ast.For | None:
        if (
            isinstance(node, ast.For)
            and isinstance(node, ExtendedAST)
            and node._loop_type is LoopType.GRID
        ):
            return node
        parent = parents.get(node)
        return root(parent) if parent is not None else None

    local_writes = {
        n
        for n, assignments in writes.items()
        if any(root(a) is not None for a in assignments)
    }
    private_names = {a.arg for a in nodes if isinstance(a, ast.arg)}
    private_names.update(
        name
        for stmt in nodes
        if isinstance(stmt, (ast.Nonlocal, ast.Global))
        for name in stmt.names
    )

    def dominated(
        read: ast.Name, assignment: ast.stmt, suite: list[ast.stmt], index: int
    ) -> bool:
        current = read
        while current in parents and parents[current] is not parents[assignment]:
            current = parents[current]
            if isinstance(
                current,
                (
                    ast.FunctionDef,
                    ast.Lambda,
                    ast.ListComp,
                    ast.DictComp,
                    ast.SetComp,
                    ast.GeneratorExp,
                ),
            ):
                return False
        if not isinstance(current, ast.stmt):
            return False
        located = positions.get(current)
        return located is not None and located[0] is suite and located[1] > index

    def use(
        read: ast.Name, assignment: ast.Assign, suite: list[ast.stmt], index: int
    ) -> bool | str | ast.Call:
        if not dominated(read, assignment, suite, index):
            return False
        parent = parents[read]
        if isinstance(parent, ast.Subscript) and parent.value is read:
            return True
        if (
            isinstance(parent, ast.Attribute)
            and parent.value is read
            and parent.attr in _TENSOR_METADATA_ATTRIBUTES | {"numel", "element_size"}
        ):
            # A saved bound metadata method has the same receiver as an
            # immediate call. It is not itself a storage operation.
            return "metadata"
        call = parents.get(parent) if isinstance(parent, ast.keyword) else parent
        if (
            not isinstance(call, ast.Call)
            or not isinstance(call.func, ExtendedAST)
            or not isinstance(call.func._type_info, CallableType)
        ):
            return False
        operation = call.func._type_info.value
        if call.args and call.args[0] is read:
            if (
                operation is getattr
                and len(call.args) > 1
                and isinstance(call.args[1], ast.Constant)
                and call.args[1].value
                in _TENSOR_METADATA_ATTRIBUTES | {"numel", "element_size"}
            ):
                return "metadata"
            if any(
                operation is getattr(torch.Tensor, attr, None)
                for attr in _TENSOR_METADATA_ATTRIBUTES | {"numel", "element_size"}
            ):
                return "metadata"
        if not any(operation is op for op in (*_MEMORY_OPS, hl.prefetch)):
            return False
        if call.args and call.args[0] is read:
            return True
        if (
            isinstance(parent, ast.keyword)
            and parent.arg in {"tensor", "target"}
            and not call.args
        ):
            return call
        return False

    plans: list[tuple[ast.Name, Sequence[ast.Name], list[bool | str | ast.Call]]] = []
    copied_names: set[str] = set()
    for name, bindings in writes.items():
        live = [
            n for n in bindings if root(n) is None or n in host.device_host_bindings
        ]
        multiple = len(live) + (name in host.params.arguments) > 1
        for target in live:
            if not host.device_host_bindings.get(target, False):
                continue
            statement: ast.AST = target
            while not isinstance(statement, ast.stmt):
                statement = parents[statement]
            simple_source = (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and statement.targets[0] is target
                and isinstance(statement.value, ast.Name)
                or isinstance(statement, ast.AnnAssign)
                and statement.target is target
                and isinstance(statement.value, ast.Name)
            )
            crosses = False
            if statement in positions:
                suite, at = positions[statement]
                crosses = any(
                    root(r) is not None
                    and isinstance(r, ExtendedAST)
                    and r._type_info is not None
                    and not dominated(r, statement, suite, at)
                    for r in reads[name]
                )
            # _assign has already unpacked the true type of each target.
            # A single projection remains the original element; escaping
            # or multiply bound tensor names may get a fresh phi layout.
            if multiple or crosses or simple_source:
                copied_names.add(name)
                break
    # Copies of one assignment in static steps share a source site.
    # Require each read to be dominated by its own step's assignment.
    single_site = {
        name
        for name, bindings in writes.items()
        if len(
            {
                (n._static_source or n) if isinstance(n, ExtendedAST) else n
                for n in bindings
            }
        )
        == 1
    }
    for stmt in nodes:
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(alias := stmt.targets[0], ast.Name)
            and isinstance(source := stmt.value, ast.Name)
            and isinstance(source, ExtendedAST)
            and isinstance(source._type_info, TensorType)
            and source._type_info.origin.is_host()
            and alias.id in single_site
            and alias.id not in host.params.arguments
            and alias.id not in private_names
            and source.id not in private_names
            and source.id not in local_writes
            and root(stmt) is not None
            and stmt in positions
        ):
            continue
        suite, index = positions[stmt]
        # The typed specialization omits unevaluated constexpr arms.
        actual = list(
            dict.fromkeys(
                n
                for n in reads[alias.id]
                if isinstance(n, ExtendedAST)
                and n._type_info is not None
                and (len(writes[alias.id]) == 1 or dominated(n, stmt, suite, index))
            )
        )
        if not actual:
            continue
        roles = [use(n, stmt, suite, index) for n in actual]
        if not all(roles):
            continue
        plans.append((source, actual, roles))

    if not any(any(role != "metadata" for role in roles) for _, _, roles in plans):
        return
    covered = {read for _, actual, _ in plans for read in actual}

    def is_scalar_memory_index(read: ast.Name) -> bool:
        if (
            not isinstance(read, ExtendedAST)
            or not isinstance(read._type_info, TensorType)
            or read._type_info.fake_value.ndim != 0
        ):
            return False
        current: ast.AST = read
        parent = parents[current]
        while isinstance(parent, (ast.List, ast.Tuple)):
            current = parent
            parent = parents[current]
        if isinstance(parent, ast.Subscript) and parent.slice is current:
            return True
        call = parents.get(parent) if isinstance(parent, ast.keyword) else parent
        return (
            isinstance(call, ast.Call)
            and isinstance(call.func, ExtendedAST)
            and isinstance(call.func._type_info, CallableType)
            and any(
                call.func._type_info.value is op for op in (*_MEMORY_OPS, hl.prefetch)
            )
            and (
                len(call.args) > 1
                and call.args[1] is current
                or isinstance(parent, ast.keyword)
                and parent.arg == "index"
            )
        )

    # Commit no rewrite until the entire newly admitted program is proven.
    # A bare copy used as data, passed in a container or through a helper is
    # still eligible for the exact legacy lowering when its old path works.
    # In particular, constructing [x] directly does not copy tensor x.
    for name in copied_names:
        if any(
            read not in covered
            and isinstance(read, ExtendedAST)
            and read._type_info is not None
            and root(read) is not None
            and not is_scalar_memory_index(read)
            for read in reads[name]
        ):
            # No incomplete plan may tell a functional backend that a caller
            # write is absent: unsupported uses might themselves be stores.
            host.unresolved_storage_name = name
            return
    for source, actual, roles in plans:
        assert isinstance(source, ExtendedAST)
        for read, role in zip(actual, roles, strict=True):
            if role != "metadata":
                ancestor = parents[read]
                while ancestor in parents:
                    if (
                        isinstance(ancestor, ast.For)
                        and isinstance(ancestor.iter, ExtendedAST)
                        and isinstance(ancestor.iter._type_info, IterType)
                    ):
                        item = ancestor.iter._type_info.inner
                        for part in (
                            item.unpack() if isinstance(item, SequenceType) else (item,)
                        ):
                            if isinstance(part, TileIndexType):
                                host.stable_alias_loop_blocks.add(part.block_id)
                    ancestor = parents[ancestor]
            read.id = source.id
            assert isinstance(read, ExtendedAST)
            read._type_info = source._type_info
            if isinstance(role, ast.Call):
                call = role
                # A stable name is effect-free. Normalize just this operand
                # so the existing scalar mutation and pipeline walks see it.
                keyword = parents[read]
                assert isinstance(keyword, ast.keyword)
                call.keywords.remove(keyword)
                call.args.insert(0, read)
        if any(role != "metadata" for role in roles):
            host.stable_alias_sources.add(source.id)
