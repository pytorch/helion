"""Load a later sweep's row operand in the first sweep (``cute_early_sweep_loads``).

A row reduction that reads an operand only after its reductions -- the
residual a BatchNorm adds to the normalized row,
``y = (x - mean) * rstd * w + b + residual`` -- loads it in its last sweep,
behind the reductions' barriers, where nothing else is in flight to hide the
loads' latency.  Under the knob this pass copies such a load, with the index
arithmetic it needs, to the end of the first sweep of the same loop group,
next to the loads the reductions read; ``fuse_two_pass_loads`` then caches it
there and the later sweep reads the cached value, as it does for a load that
both sweeps make.

The copy is a load and pure index arithmetic, so it changes no value: the
later sweep reads the copy's value only where the fuser proves it is the same
element (same lanes and slots, no store in between that may write it), and
where the fuser declines it ``drop_unused_early_loads`` removes the copy again.

A load is copied when it is a scalar element load of a later sweep's lane
body (the loops of a group share their target and range, and their lane
loops theirs), the first sweep stores nothing and loads nothing from its
tensor, and every name
its index reads is a loop target of the sweep, a statement of the later
sweep's body before it (copied along, renamed), one the first sweep's body
binds with the same text exactly once (shared: ``rindex = roffset + ...``),
one that no statement from the first sweep to the later one rebinds, or one
that every statement binding it from the first sweep to the later one binds
with the first body's text (a constant codegen restates ahead of a sweep).
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import torch

from ...language.memory_ops import load
from ..inductor_lowering import ReductionLowering
from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import names_read
from ._ast_pass_utils import names_stored_or_deleted
from ._ast_pass_utils import rename_names
from .fuse_two_pass_loads import _load_kind

if TYPE_CHECKING:
    from collections.abc import Collection

    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR


# The prefix of the names the copies bind; ``drop_unused_early_loads`` removes
# a copy whose name nothing reads.
EARLY_LOAD_PREFIX = "_early_load_"


def _assigned(stmt: ast.stmt) -> str | None:
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    ):
        return stmt.targets[0].id
    return None


def _pure(node: ast.expr) -> bool:
    return all(
        not isinstance(child, (ast.NamedExpr, ast.Lambda, ast.Await, ast.Yield))
        and (
            not isinstance(child, ast.Call)
            or _is_proven_relocatable_call(child, allow_load=False)
        )
        for child in ast.walk(node)
    )


def _sweep_body(loop: ast.For) -> tuple[list[ast.stmt], ast.For | None] | None:
    """The statement list holding a sweep's element loads: its lane loop's
    body, or the sweep's own body when it has no lane loop."""
    nested = [stmt for stmt in loop.body if isinstance(stmt, ast.For)]
    if not nested:
        return loop.body, None
    lane = nested[0]
    if len(nested) != 1 or lane.orelse or not isinstance(lane.target, ast.Name):
        return None
    return lane.body, lane


def _element_load_tensor(stmt: ast.stmt, tensors: Collection[str]) -> str | None:
    """The tensor a scalar element load ``name = (T.iterator + ...).load()``
    (masked or not) reads, else None."""
    if _assigned(stmt) is None:
        return None
    value = cast_assign(stmt).value
    if _load_kind(value) not in ("masked", "unmasked"):
        return None
    roots = names_read(value) & set(tensors)
    return next(iter(roots)) if len(roots) == 1 else None


def _writes_memory(node: ast.AST) -> bool:
    """Whether ``node`` may write memory: a ``store`` or an atomic call."""
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            path = ast.unparse(child.func)
            if "store" in path or "atomic" in path:
                return True
    return False


def cast_assign(stmt: ast.stmt) -> ast.Assign:
    assert isinstance(stmt, ast.Assign)
    return stmt


class _Copier:
    def __init__(self, tensors: Collection[str]) -> None:
        self.tensors = set(tensors)
        self.serial = 0

    def visit_list(self, stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            for field in ("body", "orelse", "finalbody"):
                child = getattr(stmt, field, None)
                if isinstance(child, list) and all(
                    isinstance(item, ast.stmt) for item in child
                ):
                    self.visit_list(child)
            for handler in getattr(stmt, "handlers", ()):
                self.visit_list(handler.body)
        groups: dict[tuple[str, str], list[ast.For]] = {}
        for stmt in stmts:
            if (
                isinstance(stmt, ast.For)
                and not stmt.orelse
                and isinstance(stmt.target, ast.Name)
            ):
                key = (stmt.target.id, ast.unparse(stmt.iter))
                groups.setdefault(key, []).append(stmt)
        for group in groups.values():
            for later in group[1:]:
                self.copy_group(stmts, group[0], later)

    def copy_group(self, stmts: list[ast.stmt], first: ast.For, later: ast.For) -> None:
        first_shape = _sweep_body(first)
        later_shape = _sweep_body(later)
        if first_shape is None or later_shape is None:
            return
        first_body, first_lane = first_shape
        later_body, later_lane = later_shape
        if _writes_memory(first):
            # A copy at the end of the first sweep's body would read what that
            # sweep's earlier iterations or other threads stored, where the
            # fuser compares it with the later sweep's load as one that the
            # first sweep makes ahead of its stores.
            return
        if (first_lane is None) != (later_lane is None):
            return
        targets = {cast_name(first.target)}
        if first_lane is not None and later_lane is not None:
            if ast.unparse(first_lane.target) != ast.unparse(
                later_lane.target
            ) or ast.unparse(first_lane.iter) != ast.unparse(later_lane.iter):
                return
            targets.add(cast_name(first_lane.target))
        start, stop = stmts.index(first), stmts.index(later)
        # Names some statement from the first sweep up to the later one may
        # rebind: an index reading one would differ between the sweeps.
        rebound: set[str] = set()
        for stmt in stmts[start:stop]:
            rebound |= names_stored_or_deleted(stmt)
        rebound |= names_stored_or_deleted(later)
        first_defs = _bindings(first_body)
        span = _bindings(stmts[start : stop + 1])
        first_loaded = {
            tensor
            for stmt in ast.walk(first)
            if isinstance(stmt, ast.stmt)
            and (tensor := _element_load_tensor(stmt, self.tensors)) is not None
        }
        later_counts = {name: len(found) for name, found in _bindings([later]).items()}
        copies: list[ast.stmt] = []
        for index, stmt in enumerate(later_body):
            tensor = _element_load_tensor(stmt, self.tensors)
            if tensor is None or tensor in first_loaded:
                continue
            chain = self.chain(
                later_body[:index],
                stmt,
                targets=targets,
                rebound=rebound,
                first_defs=first_defs,
                later_counts=later_counts,
                span=span,
            )
            if chain is None:
                continue
            prefix = f"{EARLY_LOAD_PREFIX}{self.serial}_"
            self.serial += 1
            renames = {name: prefix + name for name in map(_assigned, chain) if name}
            copies.extend(rename_names(deep_clone(part), renames) for part in chain)
            first_loaded.add(tensor)
        first_body.extend(copies)

    def chain(
        self,
        before: list[ast.stmt],
        load: ast.stmt,
        *,
        targets: set[str],
        rebound: set[str],
        first_defs: dict[str, list[ast.stmt | None]],
        later_counts: dict[str, int],
        span: dict[str, list[ast.stmt | None]],
    ) -> list[ast.stmt] | None:
        """The statements of ``before`` the load's value needs, in order,
        with the load last; None when a name it reads has no value in the
        first sweep's body."""
        defs = {name: stmt for stmt in before if (name := _assigned(stmt))}
        selected: set[int] = set()
        # (name, shared): a name a shared statement reads must have its value
        # in the first sweep's body as well, so it cannot be copied.
        pending = [(name, False) for name in names_read(cast_assign(load).value)]
        seen: set[tuple[str, bool]] = set()
        while pending:
            name, shared = pending.pop()
            if (name, shared) in seen or name in targets or name in self.tensors:
                continue
            seen.add((name, shared))
            definition = defs.get(name)
            if definition is not None:
                if later_counts.get(name) != 1:
                    return None
                twins = first_defs.get(name, [])
                if (
                    len(twins) == 1
                    and twins[0] is not None
                    and _assigned(twins[0]) == name
                    and ast.unparse(twins[0]) == ast.unparse(definition)
                ):
                    # Bound by the same statement in the first sweep's body.
                    pending.extend(
                        (read, True)
                        for read in names_read(cast_assign(definition).value)
                    )
                    continue
                value = cast_assign(definition).value
                if shared or not _pure(value):
                    return None
                selected.add(id(definition))
                pending.extend((read, False) for read in names_read(value))
                continue
            if name in rebound or name in first_defs:
                # Still the same value at the end of the first sweep's body
                # when every binding from the first sweep to the later one is
                # the first body's one statement (codegen restates constants
                # and offsets ahead of each sweep).
                twins = first_defs.get(name, [])
                if (
                    len(twins) != 1
                    or (twin := twins[0]) is None
                    or _assigned(twin) != name
                    or not _pure(cast_assign(twin).value)
                    or any(
                        found is None or ast.unparse(found) != ast.unparse(twin)
                        for found in span.get(name, [])
                    )
                ):
                    return None
                pending.extend(
                    (read, True) for read in names_read(cast_assign(twin).value)
                )
        chain = [stmt for stmt in before if id(stmt) in selected]
        chain.append(load)
        return chain


def _bindings(stmts: list[ast.stmt]) -> dict[str, list[ast.stmt | None]]:
    """Every binding of a name under ``stmts``: its simple statements, and
    ``None`` for a loop target."""
    found: dict[str, list[ast.stmt | None]] = {}
    for node in ast.walk(ast.Module(body=stmts, type_ignores=[])):
        if isinstance(node, ast.For):
            for name in names_read(node.target) | names_stored_or_deleted(node.target):
                found.setdefault(name, []).append(None)
        elif isinstance(node, ast.stmt) and not isinstance(
            node, (ast.If, ast.While, ast.With, ast.Try, ast.Module)
        ):
            for name in names_stored_or_deleted(node):
                found.setdefault(name, []).append(node)
    return found


def cast_name(node: ast.expr) -> str:
    assert isinstance(node, ast.Name)
    return node.id


def copy_early_sweep_loads(
    body: list[ast.stmt], tensors: Collection[str]
) -> list[ast.stmt]:
    """Copy later sweeps' element loads into their groups' first sweeps."""
    _Copier(tensors).visit_list(body)
    return body


def drop_unused_early_loads(body: list[ast.stmt]) -> list[ast.stmt]:
    """Remove the copies whose values nothing reads (the fuser declined them),
    and then the index arithmetic only they read."""
    while _prune_unread(body, names_read(ast.Module(body=body, type_ignores=[]))):
        pass
    return body


def _prune_unread(stmts: list[ast.stmt], reads: set[str]) -> bool:
    """Remove from ``stmts`` (and the statement lists nested in it) the
    copies whose names ``reads`` lacks; whether any went."""
    removed = False
    kept = []
    for stmt in stmts:
        name = _assigned(stmt)
        if (
            name is not None
            and name.startswith(EARLY_LOAD_PREFIX)
            and name not in reads
        ):
            removed = True
            continue
        for field in ("body", "orelse", "finalbody"):
            child = getattr(stmt, field, None)
            if isinstance(child, list) and all(
                isinstance(item, ast.stmt) for item in child
            ):
                removed = _prune_unread(child, reads) or removed
        kept.append(stmt)
    stmts[:] = kept
    return removed


def has_late_read_operands(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether a reduction kernel loads a tensor that no reduction reads,
    indexed by the reduction dimension and every tiled one: an ``hl.load`` of
    a tensor none of whose loads reaches a reduction, whose tile spans one of
    the reductions' dimensions and each dimension of the kernel's grid (the
    residual a BatchNorm adds to its normalized rows, ``in3[x, r]``).  Not a
    LayerNorm's weight ``w[r]``, which every row shares, nor a mask
    ``m[x, r]`` of a kernel tiled over y and x, which every tile along y
    shares: such a tensor stays cached between the tiles that read it, so
    loading it early only holds more registers.  Nor a later sweep's reload
    of a tensor the reductions read, which the first sweep loads already.
    Structure only, so ``cute_early_sweep_loads`` is offered at every shape
    of such a kernel; whether a config's sweeps let the copy and its cache
    through is the passes' to prove at codegen."""
    tiled = {
        env.canonical_block_id(block)
        for block_ids in device_ir.grid_block_ids
        for block in block_ids
    }
    reduced_tensors: set[int] = set()
    late: list[tuple[torch.fx.Node, set[int]]] = []
    for info in device_ir.graphs:
        graph = info.graph
        reductions = [
            node
            for node in graph.nodes
            if isinstance(node.meta.get("lowering"), ReductionLowering)
        ]
        if not reductions:
            continue
        reduced = {
            env.canonical_block_id(node.meta["lowering"].block_index)
            for node in reductions
        }
        feeding: set[torch.fx.Node] = set()
        pending = list(reductions)
        while pending:
            for arg in pending.pop().all_input_nodes:
                if arg not in feeding:
                    feeding.add(arg)
                    pending.append(arg)
        for node in graph.find_nodes(op="call_function", target=load):
            if node in feeding:
                reduced_tensors.add(_loaded_tensor(node))
            else:
                late.append((node, reduced))
    for node, reduced in late:
        value = node.meta.get("val")
        if _loaded_tensor(node) in reduced_tensors or not isinstance(
            value, torch.Tensor
        ):
            continue
        blocks = {
            None if block is None else env.canonical_block_id(block)
            for block in map(env.get_block_id, value.shape)
        }
        grid = tiled - reduced
        if blocks & reduced and grid and grid <= blocks:
            return True
    return False


def _loaded_tensor(node: torch.fx.Node) -> int:
    """The identity of the host tensor an ``hl.load`` reads: every graph's
    ``_host_tensor`` node for one argument carries the same fake tensor."""
    tensor = node.args[0]
    if isinstance(tensor, torch.fx.Node):
        return id(tensor.meta.get("val", tensor))
    return id(tensor)
