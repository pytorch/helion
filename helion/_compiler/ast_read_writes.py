from __future__ import annotations

import ast
import collections
import typing
from typing import TYPE_CHECKING
from typing import TypeVar
from typing import overload

from .ast_extension import ExtendedAST
from .ast_scoped_rename import rename as _scoped_rename

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Mapping

    _A = TypeVar("_A", bound=ast.AST)


def target_leaves(target: ast.AST) -> Iterator[ast.AST]:
    """The actual lvalues, without their unpacking syntax."""
    if isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            yield from target_leaves(elt)
    elif isinstance(target, ast.Starred):
        yield from target_leaves(target.value)
    else:
        yield target


def target_names(target: ast.AST) -> set[str]:
    """Names an assignment target binds; a subscript or attribute binds none."""
    return {leaf.id for leaf in target_leaves(target) if isinstance(leaf, ast.Name)}


def binding_field(node: ast.AST) -> str | None:
    """Which child field is an lvalue, even if a generated target has Load context."""
    if isinstance(node, (ast.Assign, ast.Delete)):
        return "targets"
    if isinstance(
        node, (ast.For, ast.comprehension, ast.AugAssign, ast.AnnAssign, ast.NamedExpr)
    ):
        return "target"
    if isinstance(node, ast.withitem):
        return "optional_vars"
    return None


def binding_targets(node: ast.AST) -> Iterator[ast.AST]:
    """The lvalues bound directly by this statement, after unpacking."""
    field = binding_field(node)
    if field is not None:
        targets = getattr(node, field)
        for target in targets if isinstance(targets, list) else (targets,):
            if target is not None:
                yield from target_leaves(target)


def binding_names(node: ast.AST) -> set[str]:
    """Bindings in generated code, including targets without Store context."""
    result: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
            result.add(child.id)
        result.update(t.id for t in binding_targets(child) if isinstance(t, ast.Name))
    return result


# The factory runs with an independent globals dictionary. Module-level
# rewrites such as Inductor placeholder substitution must skip its body.
HELION_PRIVATE_GLOBALS_ATTR = "_helion_private_globals"
HELION_LANE_LOOP_VAR_ATTR = "_helion_lane_loop_var"
# On a CuTe atomic call: the lane variables of the synthetic lane loops along
# whose tile axes the atomic is uniform (``cute/atomic_ops.py``); the lane-loop
# distribution pins the atomic to their first lane when it runs inside them.
HELION_ATOMIC_UNIFORM_LANES_ATTR = "_helion_atomic_uniform_lanes"
# On a CuTe atomic call of an ``hl.atomic_add``: the lane variables of the
# synthetic lane loops whose tile axis the update value spans
# (``cute/atomic_ops.py``).  The program adds the value once for every element
# of such an axis, so the add runs in every lane; the reduction hoist refuses
# one that would run once, or with one lane's partial of a reduction
# (``cute/hoist_warp_reduce.py``).
HELION_ATOMIC_ADD_VALUE_LANES_ATTR = "_helion_atomic_add_value_lanes"
# On a CuTe atomic call: the launch thread axes its guard decided at the call,
# the ones the atomic varies along and the ones it runs on the leader of
# (``cute/atomic_ops.py``); an axis the launch claims after the call gets its
# leader once codegen is done (``guard_atomics_on_later_thread_axes``).
HELION_ATOMIC_THREAD_AXES_ATTR = "_helion_atomic_thread_axes"
# On a CuTe ``cute.arch.sync_threads()`` statement: the barrier ordering every
# thread's accesses around a release / acquire atomic (``cute/atomic_ops.py``),
# ``"release"`` before the atomic or ``"acquire"`` after it.  The lane-loop
# distribution places it in that atomic's lane loops, as a fence of its own,
# instead of pinning it inside every lane loop.
HELION_FENCE_BARRIER_ATTR = "_helion_fence_barrier"
# Set on a VecLaneWrapper's constexpr V-loop: the lane variable it is nested in.
HELION_VEC_LANE_OF_ATTR = "_helion_vec_lane_of"
# On a CuTe load or store call: the elements the tile program's access covers,
# per tensor dimension, as ``(begin, end)`` SymPy bounds or None for a
# dimension without a known interval (``language/memory_ops.py``,
# ``_cute_access_regions``); the lane-loop distribution's barrier analysis
# needs no barrier between accesses whose regions are apart.
HELION_ACCESS_REGIONS_ATTR = "_helion_access_regions"
# On a CuTe statement: the tensors whose accesses across the lanes of one lane
# loop the emitter has already proven ordered as the program reads them (the
# staging buffer of an ``hl.split`` exchange, ``cute/split_exchange.py``); the
# lane-loop distribution's barrier analysis does not pair two such statements
# on those tensors at the lane level.
HELION_LANE_ORDERED_ATTR = "_helion_lane_ordered"
# On a CuTe ``if`` statement: its condition is the same for every thread of the
# CTA (``cute/block_uniform.py``), so a block-wide barrier may be placed inside
# either side.
HELION_BLOCK_UNIFORM_ATTR = "_helion_block_uniform"
# On the ``for`` statement of a device loop that the program wrote (CuTe): a
# function that gives the names of the tensors whose stores the program does not
# order between the loop's iterations (``cute/store_order.py``).
HELION_UNORDERED_STORES_ATTR = "_helion_unordered_stores"
# On the CuTe ``cute.arch.sync_threads()`` a marked read-after-write load puts
# before itself (``cute/memory_ops.py``): the frozenset of the tensor names
# whose earlier stores it orders.  The barrier pass
# (``cute/lane_loops/barriers.py``) removes the tag of one it counts on, so a
# pass may treat only a still tagged barrier as ordering just those stores.
HELION_RAW_BARRIER_TENSORS_ATTR = "_helion_raw_barrier_tensors"

# Accessing these tensor attributes only reads host-side metadata, not tensor
# storage.  Keep counting them as ordinary reads for liveness, but identify them
# separately for analyses that specifically care about memory dependencies.
# Keep this list conservative: unknown tensor attributes remain storage reads.
_TENSOR_METADATA_ATTRIBUTES = frozenset(
    {"device", "dim", "dtype", "ndim", "ndimension", "shape", "size", "stride"}
)


def _is_tensor_metadata_read(node: ast.Attribute) -> bool:
    if (
        not isinstance(node.ctx, ast.Load)
        or node.attr not in _TENSOR_METADATA_ATTRIBUTES
        or not isinstance(node.value, ExtendedAST)
    ):
        return False

    # Import lazily: type_info imports CompileEnvironment, whose finalization
    # imports this module after type propagation has annotated the AST.
    from .type_info import TensorType

    return isinstance(node.value._type_info, TensorType)


# TODO(oulgen): This visitor is extremely primitive, does not consider alpha renaming or scopes
class _ReadWriteVisitor(ast.NodeVisitor):
    _private: frozenset[str] = frozenset()

    def __init__(self) -> None:
        super().__init__()
        self.rw = ReadWrites(
            collections.Counter(),
            collections.Counter(),
            collections.Counter(),
            collections.Counter(),
            set(),
            set(),
            collections.Counter(),
            collections.Counter(),
        )

    def _update(self, name: str, ctx: ast.expr_context) -> None:
        if name in self._private:
            return
        if isinstance(ctx, ast.Load):
            self.rw.reads[name] += 1
        elif isinstance(ctx, ast.Store):
            self.rw.writes[name] += 1

    def visit_Name(self, node: ast.Name) -> None:
        self._update(node.id, node.ctx)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if (
            _is_tensor_metadata_read(node)
            and isinstance(node.value, ast.Name)
            and node.value.id not in self._private
        ):
            self.rw.tensor_metadata_reads[node.value.id] += 1
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.value, ast.Name) and node.value.id not in self._private:
            self._update(node.value.id, node.ctx)
            if isinstance(node.ctx, ast.Store):
                self.rw.inplace_writes[node.value.id] += 1
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        # Detect explicit memory/atomic operations as writes to their first
        # argument.  e.g. hl.store(x, [i], value) and hl.atomic_add(x, ...).
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and (func.attr == "store" or func.attr.startswith("atomic_"))
            and isinstance(func.value, ast.Name)
            and node.args
        ):
            first_arg = node.args[0]
            if isinstance(first_arg, ast.Name) and first_arg.id not in self._private:
                self.rw.writes[first_arg.id] += 1
                self.rw.inplace_writes[first_arg.id] += 1
                if func.attr.startswith("atomic_"):
                    self.rw.atomic_reads.add(first_arg.id)
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id not in self._private
            and func.attr.endswith("_")
            and not func.attr.endswith("__")
        ):
            self.rw.method_writes[func.value.id] += 1
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        target = node.target
        if isinstance(target, ast.Name):
            self.rw.reads[target.id] += 1
            self.rw.augassign_reads.add(target.id)
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            self.rw.reads[target.value.id] += 1
            self.rw.augassign_reads.add(target.value.id)
        self.generic_visit(node)

    def _iteration_updates(self, node: ast.AST) -> None:
        if isinstance(node, ExtendedAST) and node._iteration_updates:
            for name in node._iteration_updates:
                if name not in self._private:
                    self.rw.method_writes[name] += 1

    def visit_ListComp(
        self, node: ast.ListComp | ast.GeneratorExp | ast.DictComp | ast.SetComp
    ) -> None:
        # A comprehension reads its iterable in the enclosing scope.
        # Only its targets are private. A walrus can still write a name
        # that a later statement or a later loop trip reads.
        self._iteration_updates(node)
        outer = self._private
        for generator in node.generators:
            self.visit(generator.iter)
            self._private = self._private.union(target_names(generator.target))
            self.visit(generator.target)
            for condition in generator.ifs:
                self.visit(condition)
        self._visit_element(node)
        if isinstance(node, ExtendedAST) and node._static_steps:
            # A later element can read a different tensor from the first.
            for step in node._static_steps:
                assert isinstance(step, (ast.ListComp, ast.DictComp, ast.GeneratorExp))
                self._visit_element(step)
        self._private = outer

    def _visit_element(
        self, node: ast.ListComp | ast.GeneratorExp | ast.DictComp | ast.SetComp
    ) -> None:
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)

    visit_GeneratorExp = visit_DictComp = visit_SetComp = visit_ListComp

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        # A nonempty, statically unrolled sequence assigns its target
        # like a normal statement. The dynamic loop indices stay local.
        if isinstance(node, ExtendedAST) and node._static_steps is not None:
            self._iteration_updates(node)
            self.visit(node.target)
            for leaf in target_leaves(node.target):
                if isinstance(leaf, ast.Name):
                    self.rw.static_writes[leaf.id] += 1
        for stmt in node.body:
            self.visit(stmt)
        if isinstance(node, ExtendedAST) and node._static_steps:
            # A nested loop can first be reached (and classified as
            # static) on a later step. The iterable is shared by all steps.
            for step in node._static_steps:
                assert isinstance(step, ast.For)
                for stmt in step.body:
                    self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)


class ReadWrites(typing.NamedTuple):
    reads: dict[str, int]
    writes: dict[str, int]
    # TODO(tcombes): inplace_writes only tracks subscript stores (x[tile] = ...) and
    # atomic ops (hl.atomic_*(x, ...)).  In-place tensor methods (x.copy_(),
    # x.fill_()) land in ``method_writes``, which only the device IR reads, so
    # the readers of this field (``_dynamo``'s mutated parameters) miss them.
    inplace_writes: dict[str, int]
    # Reads of tensor shape/type/device metadata do not access tensor storage.
    # They remain present in ``reads`` for general dependency tracking.
    tensor_metadata_reads: dict[str, int]
    # AugAssign targets are reads semantically, but branch argument ordering
    # historically placed them with writes. Keep that ordering stable while
    # exposing the read to analyses that consume ``reads`` directly.
    augassign_reads: set[str]
    # Atomic operations are read-modify-writes even when the generic Name walk
    # sees only the synthetic first-argument read paired with the in-place write.
    atomic_reads: set[str]
    # Receivers of trailing-underscore method calls (``acc.add_(x)``) and
    # tensors that a static iteration target updates in place. An
    # in-place tensor method rebinds a device value to its result, which loops
    # and branches carry out like an assignment (``device_ir``).  A module
    # function ending in an underscore (``cutlass.select_``) lands here too, so
    # only analyses that know their receivers are tensors read this.
    method_writes: dict[str, int]
    # The subset of writes made by a static loop binding its target.
    static_writes: dict[str, int]

    def __iter__(self) -> typing.Iterator[str]:
        return iter({**self.reads, **self.writes})

    @staticmethod
    def from_list(body: list[ast.AST] | list[ast.stmt]) -> ReadWrites:
        visitor = _ReadWriteVisitor()
        for node in body:
            visitor.visit(node)
        return visitor.rw

    @staticmethod
    def from_ast(node: ast.AST) -> ReadWrites:
        """
        Analyze an Abstract Syntax Tree (AST) node to determine the variables
        that are read and written within it.

        This function traverses the given AST node and collects information
        about variable reads and writes using the `_ReadWriteVisitor` class.

        Args:
            node: The root AST node to analyze.

        Returns:
            A `ReadWrites` object containing dictionaries of read and
            written variable names.
        """
        visitor = _ReadWriteVisitor()
        visitor.visit(node)
        return visitor.rw


class Liveness:
    """The names that are live at places of some statements: read there or later,
    ahead of an assignment to them.  A subclass may know more about the code."""

    def __init__(self) -> None:
        # What is live behind each loop and each branch.
        self.behind: dict[ast.stmt, set[str]] = {}
        # What is live where a pass of each loop ends, as the next one reads it.
        self.next_pass: dict[ast.stmt, set[str]] = {}

    def ahead(self, body: list[ast.stmt], live: set[str]) -> set[str]:
        """The names that are live ahead of ``body``, with ``live`` behind it."""
        for statement in reversed(body):
            if isinstance(statement, (ast.For, ast.If, ast.While)):
                self.behind[statement] = live | self.behind.get(statement, set())
            if isinstance(statement, ast.If):
                arms = [self.ahead(arm, live) for arm in self.arms(statement)]
                live = self.reads(statement, live).union(*arms)
            elif isinstance(statement, (ast.For, ast.While)):
                live = self._ahead_of_loop(statement, live)
            else:
                assigned: set[str] = set()
                if (
                    isinstance(statement, (ast.AnnAssign, ast.Assign))
                    and statement.value is not None
                ):
                    targets = binding_targets(statement)
                    assigned = {t.id for t in targets if isinstance(t, ast.Name)}
                live = (live - assigned) | self.reads(statement, live)
        return live

    def _ahead_of_loop(self, loop: ast.For | ast.While, live: set[str]) -> set[str]:
        next_pass = self.next_pass.setdefault(loop, set())
        while True:
            start = self.ahead(loop.body, live | next_pass)
            if isinstance(loop, ast.For):
                start = start - target_names(loop.target)
            else:
                start = start | self.reads(loop, live)
            found = self.passed_on(loop, start)
            if found <= next_pass:
                break
            next_pass |= found
        if isinstance(loop, ast.For):
            start = start | self.reads(loop, live)
        return start if self.runs(loop) else start | live

    def reads(self, statement: ast.stmt, live: set[str]) -> set[str]:
        """The names that ``statement`` reads, with ``live`` behind it; of a loop or a
        branch only its bounds or its condition."""
        node: ast.AST = statement
        if isinstance(statement, ast.For):
            node = statement.iter
        elif isinstance(statement, (ast.If, ast.While)):
            node = statement.test
        return {*ReadWrites.from_ast(node).reads}

    def passed_on(self, loop: ast.For | ast.While, names: set[str]) -> set[str]:
        """Those of ``names`` whose value a pass takes from the one before."""
        return names

    def runs(self, loop: ast.For | ast.While) -> bool:
        """Whether ``loop`` has at least one pass."""
        return False

    def arms(self, branch: ast.If) -> list[list[ast.stmt]]:
        """The arms of ``branch`` that may run."""
        return [branch.body, branch.orelse]


@overload
def ast_rename(node: ast.expr, renames: dict[str, str]) -> ast.expr: ...


@overload
def ast_rename(node: _A, renames: dict[str, str]) -> _A: ...


def ast_rename(node: ast.AST, renames: dict[str, str]) -> ast.AST:
    """Coalesce outer compiler names, preserving lambda and comprehension locals.

    Statements and modules are updated in place. Use the return value for a
    bare lambda: avoiding a collision with a parameter may wrap the callback.
    """
    return _scoped_rename(node, renames) if renames else node


class _PreserveRequiredSuites(ast.NodeTransformer):
    def _visit_required_suite(
        self,
        node: ast.If
        | ast.For
        | ast.AsyncFor
        | ast.While
        | ast.With
        | ast.AsyncWith
        | ast.FunctionDef
        | ast.AsyncFunctionDef
        | ast.ClassDef
        | ast.Try
        | ast.ExceptHandler
        | ast.match_case,
    ) -> ast.AST:
        self.generic_visit(node)
        if not node.body:
            # Keep the surrounding control flow and its effects when cleanup
            # removes every statement from a required suite.
            node.body = [ast.copy_location(ast.Pass(), node)]
        return node

    visit_If = _visit_required_suite
    visit_For = _visit_required_suite
    visit_AsyncFor = _visit_required_suite
    visit_While = _visit_required_suite
    visit_With = _visit_required_suite
    visit_AsyncWith = _visit_required_suite
    visit_FunctionDef = _visit_required_suite
    visit_AsyncFunctionDef = _visit_required_suite
    visit_ClassDef = _visit_required_suite
    visit_ExceptHandler = _visit_required_suite
    visit_match_case = _visit_required_suite

    def visit_Try(self, node: ast.Try) -> ast.AST:
        had_finally = bool(node.finalbody)
        self._visit_required_suite(node)
        if (had_finally or not node.handlers) and not node.finalbody:
            node.finalbody = [ast.copy_location(ast.Pass(), node)]
        return node

    visit_TryStar = visit_Try


class _DeleteAssignments(_PreserveRequiredSuites):
    def __init__(
        self,
        to_remove: set[str],
        removable: Callable[[ast.Assign], bool] | None = None,
    ) -> None:
        super().__init__()
        self.to_remove = to_remove
        self.removable = removable
        self.changed = False

    def visit_Assign(self, node: ast.Assign) -> ast.Assign | None:
        """
        Visit an assignment node and remove it if the target variable is in
        the to_remove set and ``removable``, when given, accepts it.

        Args:
            node: The assignment node to visit.

        Returns:
            The modified assignment node, or None if it should be removed.
        """
        if len(node.targets) == 1:
            (target,) = node.targets
            if (
                isinstance(target, ast.Name)
                and target.id in self.to_remove
                and (self.removable is None or self.removable(node))
            ):
                self.changed = True
                return None
        return node


def _delete_assignments(
    body: list[ast.AST],
    to_remove: set[str],
    removable: Callable[[ast.Assign], bool] | None = None,
) -> tuple[list[ast.AST], bool]:
    """``body`` without the plain assignments to ``to_remove`` that
    ``removable`` accepts (every one without it), and whether any assignment
    was removed."""
    new_body = []
    transformer = _DeleteAssignments(to_remove, removable)
    for node in body:
        new_node = transformer.visit(node)
        if new_node is not None:
            new_body.append(new_node)
    return new_body, transformer.changed


class _DeleteDeadLaneLoops(ast.NodeTransformer):
    def __init__(self, rename_groups: Mapping[str, str]) -> None:
        super().__init__()
        self.changed = False
        self.rename_groups = rename_groups

    def _visit_stmt_list(self, body: list[ast.stmt]) -> list[ast.stmt]:
        new_body: list[ast.stmt] = []
        for stmt in body:
            new_stmt = self.visit(stmt)
            if isinstance(new_stmt, list):
                new_body.extend(new_stmt)
            elif new_stmt is not None:
                new_body.append(new_stmt)
        return new_body

    def generic_visit(self, node: ast.AST) -> ast.AST:
        for field in ("body", "orelse", "finalbody"):
            old_value = getattr(node, field, None)
            if isinstance(old_value, list) and all(
                isinstance(stmt, ast.stmt) for stmt in old_value
            ):
                setattr(node, field, self._visit_stmt_list(old_value))
        return node

    def visit_For(self, node: ast.For) -> ast.For | list[ast.stmt]:
        self.generic_visit(node)
        lane_var = getattr(node, HELION_LANE_LOOP_VAR_ATTR, None)
        if (
            lane_var is None
            or node.orelse
            or not isinstance(node.target, ast.Name)
            or node.target.id != lane_var
        ):
            return node
        if (
            lane_var in ReadWrites.from_list(node.body).reads
            or _carries_a_value(node.body, self.rename_groups)
            or _fills_a_list(node.body)
        ):
            return node
        self.changed = True
        return node.body


def _fills_a_list(body: list[ast.stmt]) -> bool:
    """Whether ``body`` appends to a list that it does not make itself.

    ``y[:, tile] = weight[:, None]`` with packets of four columns collects one
    value per lane::

        vals = []
        for vec_lane in cutlass.range_constexpr(4):
            vals.append(cutlass.Float32(load).bitcast(cutlass.Uint32))
        _cute_store_u32_vec(ptr, vals)

    One append in place of the loop leaves one value in ``vals``, and the store
    writes one column of the four.
    """
    nodes = [node for stmt in body for node in ast.walk(stmt)]
    made = {
        target.id
        for node in nodes
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.List)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    return any(
        # (``shape = cute.append(rows, 4)`` fills none)
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "append"
        and isinstance(node.value.func.value, ast.Name)
        and node.value.func.value.id not in made
        for node in nodes
    )


def _carries_a_value(body: list[ast.stmt], rename_groups: Mapping[str, str]) -> bool:
    """Whether an iteration of ``body`` reads a variable an earlier one wrote.

    A variable the body writes (a register array through a subscript store
    too) and reads before the iteration itself defines it.  Names compare
    through ``rename_groups``, the device function's aliases of each carried
    value, which only the final rename pass merges.
    """
    exposed: set[str] = set()
    written: set[str] = set()

    def canonical(name: str) -> str:
        return rename_groups.get(name, name)

    def read(node: ast.AST | None, defined: set[str]) -> None:
        if node is None:
            return
        exposed.update(
            canonical(child.id)
            for child in ast.walk(node)
            if isinstance(child, ast.Name)
            and isinstance(child.ctx, ast.Load)
            and canonical(child.id) not in defined
        )

    def store(target: ast.expr, defined: set[str], *, update: bool) -> None:
        if isinstance(target, ast.Name):
            if update:
                read(ast.Name(id=target.id, ctx=ast.Load()), defined)
            written.add(canonical(target.id))
            defined.add(canonical(target.id))
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            # An element write: the array is not defined by it.
            if update:
                read(target.value, defined)
            read(target.slice, defined)
            written.add(canonical(target.value.id))
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                store(element, defined, update=update)
        else:
            read(target, defined)

    def visit(statements: list[ast.stmt], defined: set[str]) -> set[str]:
        for stmt in statements:
            if isinstance(stmt, ast.Assign):
                read(stmt.value, defined)
                for target in stmt.targets:
                    store(target, defined, update=False)
            elif isinstance(stmt, ast.AnnAssign):
                read(stmt.value, defined)
                store(stmt.target, defined, update=False)
            elif isinstance(stmt, ast.AugAssign):
                read(stmt.value, defined)
                store(stmt.target, defined, update=True)
            elif isinstance(stmt, ast.If):
                read(stmt.test, defined)
                defined |= visit(stmt.body, set(defined)) & visit(
                    stmt.orelse, set(defined)
                )
            elif isinstance(stmt, ast.For):
                # The body may not run: its definitions stay inside.
                read(stmt.iter, defined)
                inner = set(defined)
                store(stmt.target, inner, update=False)
                visit(stmt.body, inner)
                visit(stmt.orelse, set(defined))
            else:
                read(stmt, defined)
                written.update(
                    canonical(child.id)
                    for child in ast.walk(stmt)
                    if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
                )
        return defined

    visit(body, set())
    return bool(exposed & written)


def dead_lane_loop_elimination(
    body: list[ast.AST], rename_groups: Mapping[str, str] | None = None
) -> bool:
    """Splice generated lane loops whose lane variable became dead.

    CuTe lane loops are compiler-generated scalarization loops whose target
    variable is expected to feed lane-dependent indices. Normal DCE can remove
    those index assignments, leaving an invariant loop that repeats identical
    side effects. Only loops explicitly marked by codegen are eligible here.
    A loop whose body carries a variable from one iteration to the next
    repeats no identical effect and stays: the per-lane accumulation of a
    reduction whose input ignores the lane (``hl.full(...).sum()``) counts
    every lane.  So does the list that a packet takes a value of each lane from
    (``_fills_a_list``).
    """
    transformer = _DeleteDeadLaneLoops(rename_groups or {})
    new_body: list[ast.AST] = []
    for node in body:
        new_node = transformer.visit(node)
        if isinstance(new_node, list):
            new_body.extend(new_node)
        elif new_node is not None:
            new_body.append(new_node)
    if transformer.changed:
        body[:] = new_body
    return transformer.changed


class _NotPureException(Exception):
    pass


class _PureExpressionVisitor(ast.NodeVisitor):
    """
    AST visitor that determines if an expression is guaranteed to be pure.
    """

    def __init__(self, *, allow_compiler_shape_helpers: bool = False) -> None:
        super().__init__()
        self.allow_compiler_shape_helpers = allow_compiler_shape_helpers

    def generic_visit(self, node: ast.AST) -> None:
        # Anything without a specific visitor is not pure
        raise _NotPureException

    def visit_Constant(self, node: ast.Constant) -> None:
        pass

    def visit_Name(self, node: ast.Name) -> None:
        pass

    def visit_Tuple(self, node: ast.Tuple) -> None:
        for elt in node.elts:
            self.visit(elt)

    def visit_List(self, node: ast.List) -> None:
        for elt in node.elts:
            self.visit(elt)

    def visit_Set(self, node: ast.Set) -> None:
        for elt in node.elts:
            self.visit(elt)

    def visit_Dict(self, node: ast.Dict) -> None:
        for key in node.keys:
            if key is not None:  # Handle dict unpacking
                self.visit(key)
        for value in node.values:
            self.visit(value)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        self.visit(node.left)
        self.visit(node.right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        self.visit(node.operand)

    def visit_Starred(self, node: ast.Starred) -> None:
        self.visit(node.value)

    def visit_Call(self, node: ast.Call) -> None:
        # Math methods and compiler-emitted integer shape helpers are pure.
        is_math = (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "math"
        )
        is_triton_shape_helper = (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "triton"
            and node.func.attr in {"cdiv", "next_power_of_2"}
        )
        # ``max`` clamps a dynamic reduction block to 1 (dynamic_rdim_size_expr).
        is_backend_shape_helper = isinstance(node.func, ast.Name) and node.func.id in {
            "_cdiv",
            "_next_power_of_2",
            "max",
        }
        is_compiler_shape_helper = (
            is_triton_shape_helper or is_backend_shape_helper
        ) and self.allow_compiler_shape_helpers
        if not (is_math or is_compiler_shape_helper):
            raise _NotPureException

        # Recurse into children except for func
        for arg in node.args:
            self.visit(arg)

        for keyword in node.keywords:
            self.visit(keyword.value)


def definitely_does_not_have_side_effects(
    expr: ast.expr,
    *,
    allow_compiler_shape_helpers: bool = False,
) -> bool:
    try:
        _PureExpressionVisitor(
            allow_compiler_shape_helpers=allow_compiler_shape_helpers
        ).visit(expr)
        return True
    except _NotPureException:
        return False


class _DeletePureExpressions(_PreserveRequiredSuites):
    def visit_Expr(self, node: ast.Expr) -> ast.Expr | None:
        if definitely_does_not_have_side_effects(node.value):
            return None
        return node


def dead_assignment_elimination(
    body: list[ast.AST],
    dce_vars: list[str],
    num_iterations: int = 8,
    input_rw: ReadWrites | None = None,
    removable: Callable[[ast.Assign], bool] | None = None,
) -> bool:
    """
    Eliminates dead assignments from body; returns whether any was removed.

    Without ``removable`` every plain assignment to a dead name goes, for
    names whose every assignment the caller knows to be removable (compiler
    temporaries).  With it, only the assignments it accepts: a name the
    caller chose for one pure assignment may have others that must run
    (``flag = 0`` beside ``flag = x.add_(1)``).
    """

    # num_iterations and input_rw are not compatible with each other
    assert num_iterations == 1 or input_rw is None
    changed = False
    for _ in range(num_iterations):
        rw = input_rw if input_rw is not None else ReadWrites.from_list(body)
        to_remove = set()
        for name in dce_vars:
            if name in rw.writes and name not in rw.reads:
                to_remove.add(name)
        if not to_remove:
            break
        body[:], removed = _delete_assignments(body, to_remove, removable)
        if not removed:
            # The dead names are not simple assignments: another pass over
            # the same body would find the same statements to keep.
            break
        changed = True
    return changed


def is_string_expr(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def dead_expression_elimination(body: list[ast.AST]) -> None:
    """
    Eliminates dead expressions from body
    """
    new_body = []
    for node in body:
        if is_string_expr(node):
            # triple quoted comments and strings are indistinguishable
            # do not eliminate them
            new_body.append(node)
            continue
        new_node = _DeletePureExpressions().visit(node)
        if new_node is not None:
            new_body.append(new_node)
    body[:] = new_body
