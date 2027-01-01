"""Takes the copy of a row out of the lane loops that would repeat it.

Role: device-body pass (``root_passes``).  A sort or a serial scan of a row to which its
loop also stores ranks a copy of the row (``scan_ops.cute_reread``).  The copy stands
where the load does, and a loop over a thread's lanes would copy again what an earlier
lane stored::

    for synthetic_lane_1 in range(16):
        for reread_i in range(16):
            reread_row[reread_i] = x[indices_0, reread_i]
        ...  # ranks reread_row
        total = _helion_lane_reduce(load_1, ...)
        x....store(sorted_vals + total)

A body without reductions is placed when its nest is built, the copy with it
(``placement.distribute_lane_loops``).  That of a register tile is not, so a kernel with a
copy is generated without one (``scan_ops.cute_reread``).  A body with a reduction is left
to the lane split, which places what the reduction needs.  So the copy leaves the loops
ahead of the split (``lift_row_copies``).  Behind a store of the loop it cannot, and the
split may set it between its two passes: the first one stores the row, the second one
ranks the copy.  A loop that still repeats a copy is refused when the passes are through
(``check_row_copies``).

If the store comes first through a different argument, even the first
load needs the stores of all lanes to have run. ``separate_scan_stores``
can give that store a loop of its own.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from typing import cast

from .... import exc
from ...ast_extension import expr_from_string
from ...ast_extension import iter_statements
from ...ast_extension import statement_from_string
from ...ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
from ...ast_read_writes import HELION_VEC_LANE_OF_ATTR
from ...ast_read_writes import ReadWrites
from ...compile_environment import CompileEnvironment
from ...device_function import TensorArg
from ...runtime_tensor_guards import storage_query
from ...runtime_tensor_guards import tensors_have_proven_disjoint_storage
from .._ast_pass_utils import HELION_ROW_COPY_ALIASES_ATTR
from .._ast_pass_utils import HELION_ROW_COPY_ATTR
from .._ast_pass_utils import _backward_slice
from .._ast_pass_utils import _is_proven_relocatable_assignment
from .._ast_pass_utils import assigned_name
from .._ast_pass_utils import deep_clone
from .._ast_pass_utils import exposed_reads
from .._ast_pass_utils import tensor_roots_may_alias
from .markers import _HELION_LANE_REDUCE_MARKER
from .markers import HELION_REDUCTION_VLOOP_ATTR
from .markers import is_outer_barrier
from .owner_guards import _bound_names
from .placement import _prepare
from .placement import unplaceable_nest_error
from .statements import _address_base
from .statements import _addressed_tensors
from .statements import _plain_accesses
from .statements import _tensor_accesses
from .statements import _tensor_names

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Mapping
    from typing_extensions import TypeGuard

    from ...device_function import DeviceFunction


class ScanViewsUnplaced(exc.Base):
    """Keep a root's original accesses if only some streams can be ordered.

    Two views of the same elements can give identical suffixes even
    when each reads back the output. Ordering only one changes their
    difference. A store can also feed scans along different axes
    of the same tile. Regenerate all of them with the same layout.
    """

    def __init__(self, root_id: int) -> None:
        super().__init__(root_id)
        self.root_id = root_id


def separate_scan_stores(
    fn: DeviceFunction,
    renames: Mapping[str, str],
    disjoint: Collection[frozenset[str]],
) -> None:
    """Finish a leading store through another argument before reading the row.

    A barrier inside the lane loop still leaves later lanes unwritten. Give
    an independent store its own pass with the loop's actual coordinates
    and masks, including those of a vector inside the loop. Nothing from
    either pass needs to be saved across the two.
    """
    from .nest_check import thread_axis_sizes

    stores = fn.cute_state.lanes.stores_before_scan
    sync = any(size != 1 for size in thread_axis_sizes(fn).values())
    disjoint = with_copies_apart(fn.body, renames, disjoint)

    def independent(node: ast.stmt, written: frozenset[str]) -> bool:
        # A packet load can already stand in front of a vector. Cross
        # or repeat only reads through known, disjoint arguments.
        # A barrier that only the last round of the barrier pass asks for orders
        # other accesses. Without it the store goes to the same place.
        return is_outer_barrier(node) or (
            _is_proven_relocatable_assignment(node, allow_load=True)
            and all(
                _addressed_tensors(_address_base(address))
                for _, address in _plain_accesses(node)
            )
            and not tensor_roots_may_alias(
                written, frozenset(_tensor_names(node)), disjoint
            )
        )

    def sweep(loop: ast.For, store: ast.stmt) -> tuple[ast.For, ast.For] | None:
        """The pass that issues the store and the loop it leaves."""
        for i, stmt in enumerate(loop.body):
            if stmt is store:
                part, owner = stmt, loop
            elif _runs_lanes(stmt) and store in iter_statements(stmt.body):
                inner = sweep(stmt, store)
                if inner is None:
                    return None
                part, owner = inner
            else:
                continue
            prefix = loop.body[:i]
            reads, written = _tensor_accesses(store)
            if (
                reads
                or not written
                or not all(independent(node, frozenset(written)) for node in prefix)
            ):
                return None
            needed = set(ReadWrites.from_ast(part).reads)
            taken, _ = _backward_slice([*prefix], needed, renames)
            before = deep_clone(loop)
            before.body = [*(before.body[j] for j in taken), part]
            # A value carried across iterations would be stale in the first pass.
            if exposed_reads([before], renames=renames) & _canonical(
                _bound_names(loop), renames
            ):
                return None
            return before, owner
        return None

    class Split(ast.NodeTransformer):
        def visit_For(self, node: ast.For) -> ast.For | list[ast.stmt]:
            if not _runs_lanes(node):
                self.generic_visit(node)
                return node
            # Start at the outermost lane around the store. Even a scan
            # along columns alone can read the next row through a view.
            # The emitted nest omits dead lanes from shape-only loads.
            passes: list[ast.stmt] = []
            for store in list(iter_statements(node.body)):
                if store not in stores:
                    continue
                required, root_id = stores.pop(store)
                pair = sweep(node, store)
                if pair is None:
                    raise ScanViewsUnplaced(root_id)
                before, owner = pair
                covered = {
                    loop.target.id
                    for loop in iter_statements([before])
                    if _runs_lanes(loop) and isinstance(loop.target, ast.Name)
                }
                if not required <= covered:
                    raise ScanViewsUnplaced(root_id)
                owner.body.remove(store)
                passes.append(before)
                if sync:
                    passes.append(statement_from_string("cute.arch.sync_threads()"))
            self.generic_visit(node)
            if not passes:
                return node
            passes.append(node)
            if sync:
                # No thread may write the next tile before all have read this one.
                passes.append(statement_from_string("cute.arch.sync_threads()"))
            return passes

    Split().visit(ast.Module(body=cast("list[ast.stmt]", fn.body), type_ignores=[]))
    if stores:
        # A pass replaced or cloned one of the recorded statements.
        raise ScanViewsUnplaced(next(iter(stores.values()))[1])


def _is_row_copy(node: ast.AST) -> bool:
    return bool(getattr(node, HELION_ROW_COPY_ATTR, False))


def _runs_lanes(node: ast.AST) -> TypeGuard[ast.For]:
    return isinstance(node, ast.For) and (
        getattr(node, HELION_LANE_LOOP_VAR_ATTR, None) is not None
        or getattr(node, HELION_VEC_LANE_OF_ATTR, None) is not None
        or getattr(node, HELION_REDUCTION_VLOOP_ATTR, False)
    )


def _canonical(names: Iterable[str], renames: Mapping[str, str]) -> set[str]:
    return {renames.get(name, name) for name in names}


class LanesTurned(exc.Base):
    """A reverse scan has turned the lanes of the ``loops``, which a sort, a top-k or a
    scan of a stored row before it took to run upward
    (``scan_ops._lanes_find_the_loaded_row``).

    ``generate_ast`` generates the kernel again, and that first reader turns the lanes:
    it then has a copy of the row where it needs one (``CuteEnvState.turned_lane_loops``).
    """

    def __init__(self, loops: set[tuple[int, int]]) -> None:
        super().__init__(loops)
        self.loops = loops


def _disjoint_in_every_call(
    fn: DeviceFunction, pairs: Collection[frozenset[str]]
) -> Collection[frozenset[str]]:
    """Those of ``pairs``, the tensor arguments that this binding proves disjoint, which
    are disjoint in each call of the generated code."""
    # Importing ``view_ops`` registers its lowerings.
    from ..view_ops import calls_are_checked
    from ..view_ops import no_call_is_asked

    env = CompileEnvironment.current()
    if calls_are_checked(env):
        return pairs
    tensors = {
        arg.name: arg.fake_value for arg in fn.arguments if isinstance(arg, TensorArg)
    }
    with storage_query(env, allow_unbound=False):
        return {
            frozenset((left, right))
            for left, right in map(tuple, pairs)
            if tensors_have_proven_disjoint_storage(
                env, tensors[left], tensors[right], runtime_proof=no_call_is_asked
            )
        }


def lift_row_copies(
    fn: DeviceFunction,
    renames: Mapping[str, str],
    disjoint_tensor_pairs: Collection[frozenset[str]],
) -> list[ast.AST]:
    """The body of ``fn`` with each copy of a row ahead of the lane loops whose lanes it
    does not read, next to the definitions that it needs.

    A copy stays behind a barrier, a call of unknown effects and a store that may change
    what it loads: its row, or the mask or the index of the row."""
    body: list[ast.AST] = [*fn.body]
    if not any(map(_is_row_copy, iter_statements(body))):
        return body
    pairs = _disjoint_in_every_call(fn, disjoint_tensor_pairs)
    return _with_copies_lifted(body, renames, pairs)


def _with_copies_lifted(
    body: list[ast.AST],
    renames: Mapping[str, str],
    disjoint_tensor_pairs: Collection[frozenset[str]],
) -> list[ast.AST]:
    result: list[ast.AST] = []
    for node in body:
        for field in ("body", "orelse", "finalbody"):
            if children := getattr(node, field, None):
                setattr(
                    node,
                    field,
                    _with_copies_lifted(children, renames, disjoint_tensor_pairs),
                )
        if _runs_lanes(node):
            for copy in [other for other in node.body if _is_row_copy(other)]:
                definitions = _definitions_to_lift(
                    copy, node, renames, disjoint_tensor_pairs
                )
                if definitions is not None:
                    node.body = [other for other in node.body if other is not copy]
                    result += [*map(deep_clone, definitions), copy]
        result.append(node)
    return result


def _definitions_to_lift(
    copy: ast.stmt,
    loop: ast.For,
    renames: Mapping[str, str],
    disjoint_tensor_pairs: Collection[frozenset[str]],
) -> list[ast.stmt] | None:
    """What defines the names that ``copy`` reads in ``loop``, or None if the copy has to
    stay in it."""
    at = next(i for i, node in enumerate(loop.body) if node is copy)
    in_loop = _bound_names(loop)

    def names(node: ast.AST) -> set[str]:
        # An argument of the kernel is no definition of the loop, which may store to it.
        arguments = _tensor_names(node) - in_loop
        return _canonical(set(ReadWrites.from_ast(node).reads) - arguments, renames)

    taken, _ = _backward_slice([*loop.body[:at]], names(copy), renames)
    moved = {*taken, at}
    definitions = [loop.body[i] for i in taken]
    if not all(
        _is_proven_relocatable_assignment(node, allow_load=True) for node in definitions
    ):
        return None
    bound = set().union(*map(_bound_names, definitions))
    if _canonical(bound, renames) & exposed_reads(
        loop.body, renames=renames, defines="writes"
    ):
        # The first lane would read what now stands ahead of the loop.
        return None
    needed = set().union(*(names(loop.body[i]) for i in moved))
    staying = _bound_names(loop.target).union(
        *(_bound_names(node) for i, node in enumerate(loop.body) if i not in moved)
    )
    if needed & _canonical(staying, renames):
        return None
    reduced = frozenset(
        id(call)
        for call in ast.walk(loop)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == _HELION_LANE_REDUCE_MARKER
    )
    statements, _, _ = _prepare(
        [*loop.body], [], renames, reduced, unnamed_writes_every_tensor=True
    )
    loaded = frozenset().union(*(statements[i].tensors_read for i in moved))
    if any(
        passed.pinned
        or passed.fence
        or tensor_roots_may_alias(passed.tensors_written, loaded, disjoint_tensor_pairs)
        for i, passed in enumerate(statements[:at])
        if i not in moved
    ):
        return None
    return definitions


def with_copies_apart(
    body: list[ast.AST],
    renames: Mapping[str, str],
    disjoint_tensor_pairs: Collection[frozenset[str]],
) -> Collection[frozenset[str]]:
    """``disjoint_tensor_pairs``, and the copy of each row with every tensor.

    A store to an argument may change another one, but no register.  Without these pairs
    ``placement._place_kept_lane_loop`` would take the store to ``y`` for one to the copy,
    find no order for the statements and leave the loop as it is, where each lane sums
    what the lanes before it stored::

        for synthetic_lane_1 in range(16):
            for synthetic_lane_2 in range(32):
                sum_1_lane_acc = sum_1_lane_acc + (x.iterator + ...).load()
            (y.iterator + ...).store(...)
            for synthetic_lane_2 in range(32):
                ...  # scans reread_row
                (x.iterator + ...).store(scan_acc)
    """
    copies = filter(_is_row_copy, iter_statements(body))
    arrays = _canonical(
        set().union(*(_tensor_accesses(copy)[1] for copy in copies)), renames
    )
    if not arrays:
        return disjoint_tensor_pairs
    named = set().union(*disjoint_tensor_pairs, *map(_tensor_names, body))
    tensors = _canonical(named, renames)
    return {
        *disjoint_tensor_pairs,
        *(frozenset((array, name)) for array in arrays for name in tensors - {array}),
    }


def expand_swept_rows(
    body: list[ast.AST], slots: Mapping[str, tuple[int, str]]
) -> None:
    """Keep a row per lane when a sweep separates its copy from its use.

    The allocation from emit_row_copy is outside all the lane loops.
    Keep its element type and index both the copy and the later reads
    by the same flattened lane number, including any vector lanes.
    """
    offsets: dict[str, str] = {}
    for stmt in iter_statements(body):
        name = assigned_name(stmt)
        if name is None or name not in slots:
            continue
        assert isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call)
        count, slot = slots[name]
        width = ast.unparse(stmt.value.args[0])
        offsets[name] = f"({slot}) * ({width})"
        stmt.value.args[0] = cast("ast.expr", expr_from_string(f"{count} * ({width})"))
    assert offsets.keys() == slots.keys()
    accesses = {
        node
        for stmt in body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in offsets
    }
    for access in accesses:
        assert isinstance(access.value, ast.Name)
        access.slice = cast(
            "ast.expr",
            expr_from_string(
                f"{offsets[access.value.id]} + {{index}}", index=access.slice
            ),
        )


def check_row_copies(body: list[ast.AST], renames: Mapping[str, str]) -> None:
    """Refuse a lane loop that would repeat the copy of a row behind a store to it."""
    for loop in filter(_runs_lanes, iter_statements(body)):
        for copy in filter(_is_row_copy, iter_statements(loop.body)):
            row = _canonical(_tensor_accesses(copy)[0], renames)
            _, written = _tensor_accesses(
                loop, unnamed_writes=frozenset(_tensor_names(loop))
            )
            stored = row & _canonical(written, renames)
            if stored and not _reads_the_lane(copy, loop, renames):
                aliases = getattr(copy, HELION_ROW_COPY_ALIASES_ATTR, None)
                if aliases and aliases[0] is not None:
                    raise ScanViewsUnplaced(aliases[0])
                raise unplaceable_nest_error(
                    f"a lane-invariant load of {', '.join(sorted(stored))} would "
                    "repeat after a per-lane store to it once per "
                    f"{ast.unparse(loop.target)}"
                )


def _reads_the_lane(copy: ast.stmt, loop: ast.For, renames: Mapping[str, str]) -> bool:
    """Whether the row that ``copy`` takes follows the lane of ``loop``."""
    definitions: list[tuple[set[str], set[str]]] = []
    for node in iter_statements(loop.body):
        if isinstance(node, ast.For):
            written, read = {ast.unparse(node.target)}, ReadWrites.from_ast(node.iter)
        elif isinstance(node, (ast.If, ast.While)):
            continue
        else:
            read = ReadWrites.from_ast(node)
            written = set(read.writes)
        definitions.append(
            (_canonical(written, renames), _canonical(read.reads, renames))
        )
    # The destination may now have a slot per swept lane. Only the
    # source address and its guard tell us whether the row itself varies.
    needed = _canonical(
        (
            name
            for write in iter_statements([copy])
            if isinstance(write, ast.Assign)
            and any(isinstance(target, ast.Subscript) for target in write.targets)
            for name in ReadWrites.from_ast(write.value).reads
        ),
        renames,
    )
    size = -1
    while size != len(needed):
        size = len(needed)
        for written, read in definitions:
            if written & needed:
                needed |= read
    return not needed.isdisjoint(_canonical([ast.unparse(loop.target)], renames))
