"""Add up a thread's atomic adds to the same elements before they leave it.

``cute_atomic_add_slots``: the GPU runs the atomic adds to one address one after the
other. In a kernel that adds many rows to a few rows of a table::

    for rows, cols in hl.tile([x.size(0), x.size(1)]):
        hl.atomic_add(table, [ids[rows], cols], x[rows, cols])

nearly all adds wait for others if most ``ids`` are the same. A thread that runs its rows
one after another ::

    for lane_0 in range(64):
        i = (ids.iterator + ...).load()
        ...
        _cute_red_add_f32_vec(
            (table.iterator + cute.crd2idx((i, column), table.layout)).llvm_ptr,
            lane_adds,
        )

then adds up what goes to the same elements in registers, and its 64 adds to one row are a
single one::

    atomic_add_slots = _cute_atomic_add_slots(table, slots=4, copies=1, width=4)
    ...
    atomic_add_slots.clear()
    for lane_0 in range(64):
        i = (ids.iterator + ...).load()
        ...
        atomic_add_slots.add(0, cute.crd2idx((i, column), table.layout), lane_adds)
    atomic_add_slots.flush()

``atomic_add_slots_runtime.py`` has the registers: each of four slots keeps the elements
that it got first, and one more sum is for runs of any other elements. An add looks for
its slot by the offset of its elements in the table, so the pass needs to know neither the
table's shape nor what the offset is made of.

The sums are held back over the outermost loop whose own index the offset is not computed
from (``_place``): above, ``lane_0`` only says where ``i`` is loaded. A loop over columns
never comes back to an offset, and held back over one, each slot would be stuck with its
first column. If the pass takes a loop for the wrong kind, the kernel is slower and as
right as before, since each add compares its own offset.

What has to hold is that nobody can tell when the sums get to the table. The kernel does
nothing else with it than relaxed adds whose results it drops, and orders no memory for
others (``atomic_privatization.added_storages``, as for the shared-memory copies of
``cute_privatize_atomics``). In ::

    hl.atomic_add(table, [ids[rows]], x[rows])
    seen[rows] = hl.atomic_add(other, [ids[rows]], 0)

no call of the kernel may hand it one memory as ``table`` and ``other``: the second line
would not see what the first one added. Where nothing holds a call to that, as in an
Inductor graph, the adds stay as they are. And a thread that has added to a slot gets to
the ``flush()``: in the loop it neither returns nor ends.

Adding up first rounds differently. In fp32 and fp64 the order of the adds was never fixed,
but a thread's sum can also be out of range where the table's own is not: with 2e38 twice,
to an element that holds -3e38. So the option is off by default, and a search checks its
results. A bf16 table gets one rounding for each sum instead of one for each row. Sums for
fp16 would end at 65504, which a few hundred rows can reach, so those tables have no
slots.
"""

from __future__ import annotations

import ast
import dataclasses
import itertools
from typing import TYPE_CHECKING
from typing import cast

import torch

from ... import exc
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..host_function import HostFunction
from ..runtime_tensor_guards import storage_query
from ..runtime_tensor_guards import tensors_have_proven_disjoint_storage
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import dealias_shared_nodes
from ._ast_pass_utils import is_constexpr_range
from ._ast_pass_utils import loop_extent
from .atomic_add_targets import slotted_storages
from .atomic_ops import _CUTE_VECTOR_ATOMIC_HELPERS
from .autotune.config_keys import ATOMIC_ADD_SLOTS_KEY
from .half_atomics import HALF_ADD_HELPERS
from .idle_blocks import END_BLOCK
from .idle_threads import _is_load
from .lane_memory_order import pairs_proven_for_the_calls
from .unroll_lane_loads import _loop_trips

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Mapping

    from ..device_function import DeviceFunction

# ``CuteBackend.library_imports`` has its import.
HELPER = "_cute_atomic_add_slots"
# A thread has 255 registers.
_MAX_REGISTERS = 255


@dataclasses.dataclass(frozen=True, eq=False)
class _Loop:
    statement: ast.For | ast.While
    # The statement list that holds the loop.
    parent: list[ast.stmt]
    # How often it runs, where that is a constant.
    trips: int | None

    @property
    def name(self) -> str | None:
        target = getattr(self.statement, "target", None)
        return target.id if isinstance(target, ast.Name) else None

    @property
    def unrolled(self) -> bool:
        """Whether the trace runs the loop, and the kernel has a copy for each trip."""
        return is_constexpr_range(self.statement)


@dataclasses.dataclass(frozen=True)
class _Add:
    """``(table.iterator + offset).llvm_ptr`` gets ``values``."""

    statement: ast.Expr
    table: str
    offset: ast.expr
    # A list of them, one for each element from ``offset`` on.
    values: ast.expr
    width: int
    # From the outermost one on.
    loops: tuple[_Loop, ...]


def _adds(
    body: list[ast.stmt],
    tables: frozenset[str],
    constants: dict[str, int],
    loops: tuple[_Loop, ...] = (),
    ahead: tuple[ast.stmt, ...] = (),
) -> Iterator[_Add]:
    """The adds to ``tables`` in ``body``, which is inside ``loops`` and behind the
    statements ``ahead``."""
    for index, statement in enumerate(body):
        behind = (*ahead, *body[:index])
        if isinstance(statement, ast.Expr):
            add = _add(statement, loops, behind, constants)
            if add is not None and add.table in tables:
                yield add
            continue
        inside = loops
        if isinstance(statement, (ast.For, ast.While)):
            trips = (
                _loop_trips(statement, constants)
                if isinstance(statement, ast.For)
                else None
            )
            inside = (*loops, _Loop(statement, body, trips))
        for field in ("body", "orelse"):
            yield from _adds(
                getattr(statement, field, []), tables, constants, inside, behind
            )


def _length(
    values: ast.expr, ahead: tuple[ast.stmt, ...], constants: dict[str, int]
) -> int | None:
    """The number of elements that the list ``values`` has behind the statements
    ``ahead``, or None where that is not plain. It is 4 for ::

        lane_adds = []
        for lane in cutlass.range_constexpr(4):
            ...
            lane_adds.append(v)
        _cute_red_add_f32_vec(..., lane_adds)

    and 2 for ``lane_adds[0:2]``, one of the packets where not all lanes add."""
    match values:
        case ast.List(elts=elements):
            return len(elements)
        case ast.Subscript(
            value=ast.Name() as whole,
            slice=ast.Slice(
                lower=ast.Constant(value=int(first)),
                upper=ast.Constant(value=int(last)),
                step=None,
            ),
        ):
            length = _length(whole, ahead, constants)
            return (
                last - first
                if length is not None and 0 <= first < last <= length
                else None
            )
        case ast.Name():
            pass
        case _:
            return None
    length = 0
    for statement in reversed(ahead):
        if isinstance(statement, ast.Assign) and [
            *map(ast.unparse, statement.targets)
        ] == [values.id]:
            first = _length(statement.value, (), constants)
            return None if first is None else first + length
        more = _appended(statement, values.id, constants)
        if more is None:
            return None
        length += more
    return None


def _appended(statement: ast.stmt, name: str, constants: dict[str, int]) -> int | None:
    """How many elements ``statement`` appends to the list ``name``."""
    if not any(
        isinstance(node, ast.Name) and node.id == name for node in ast.walk(statement)
    ):
        return 0
    match statement:
        case ast.Expr(
            value=ast.Call(
                func=ast.Attribute(value=ast.Name(), attr="append"), args=[_]
            )
        ):
            return 1
        case ast.For(body=body) if is_constexpr_range(statement):
            each = [_appended(inside, name, constants) for inside in body]
            trips = _loop_trips(statement, constants)
            if trips is not None and None not in each:
                return trips * sum(n for n in each if n is not None)
    return None


def _add(
    statement: ast.Expr,
    loops: tuple[_Loop, ...],
    ahead: tuple[ast.stmt, ...],
    constants: dict[str, int],
) -> _Add | None:
    call = statement.value
    if not isinstance(call, ast.Call):
        return None
    path = call_path_str(call.func)
    match call.args:
        case [_, values] if path in _CUTE_VECTOR_ATOMIC_HELPERS.values():
            width = _length(values, ahead, constants)
        case [_] if path in {"cute.arch.atomic_add", *HALF_ADD_HELPERS.values()}:
            # (``val``, or what the DSL's version calls it; a copy in shared memory has a
            # ``scope`` as well)
            match sorted(call.keywords, key=lambda keyword: keyword.arg == "sem"):
                case [
                    ast.keyword(value=value),
                    ast.keyword(arg="sem", value=ast.Constant(value="relaxed")),
                ]:
                    values, width = ast.List([value], ast.Load()), 1
                case _:
                    return None
        case _:
            return None
    match call.args[0]:
        case ast.Attribute(
            value=ast.BinOp(
                left=ast.Attribute(value=ast.Name(id=table), attr="iterator"),
                op=ast.Add(),
                right=offset,
            ),
            attr="llvm_ptr",
        ) if width is not None:
            return _Add(statement, table, offset, values, width, loops)
    return None


class _Bindings:
    """What the names in a kernel's body are bound to."""

    def __init__(self, body: list[ast.stmt]) -> None:
        # What an array or a list of that name holds counts as well.
        self.values: dict[str, list[ast.expr]] = {}
        for statement in body:
            for node in ast.walk(statement):
                match node:
                    case ast.Assign(targets=targets, value=value):
                        for target in targets:
                            self._bind(target, value)
                    case ast.AugAssign(target=target, value=value):
                        self._bind(target, value)
                    case ast.For(target=target, iter=iterated):
                        self._bind(target, iterated)
                    case ast.Call(func=ast.Attribute(value=held, attr="append")):
                        for value in node.args:
                            self._bind(held, value)

    def _bind(self, target: ast.expr, value: ast.expr) -> None:
        for node in ast.walk(target):
            if isinstance(node, ast.Name):
                self.values.setdefault(node.id, []).append(value)

    def computed_from(self, value: ast.expr) -> set[str]:
        """The names that ``value`` is computed from, without those that only say where
        a part of it is loaded, or whether. For the offset of::

            i = (ids.iterator + indices_0).load() if indices_0 < 1000 else 0
            cute.crd2idx((i, indices_1), table.layout)

        these are ``i``, ``indices_1`` and the names that ``indices_1`` is computed from,
        but not ``indices_0``."""
        names: set[str] = set()
        todo: list[ast.AST] = [value]
        while todo:
            node = todo.pop()
            if isinstance(node, ast.Name):
                if node.id not in names:
                    names.add(node.id)
                    todo += self.values.get(node.id, [])
            elif isinstance(node, ast.IfExp):
                todo += [node.body, node.orelse]
            elif isinstance(node, ast.Subscript):
                # An element of a loaded packet, or of a list of loaded values.
                todo.append(node.value)
            elif not _is_load(node):
                todo += ast.iter_child_nodes(node)
        return names


def _place(add: _Add, bindings: _Bindings) -> tuple[_Loop, list[_Loop]] | None:
    """The loop over which ``add`` holds its sums back, and the unrolled loops inside
    it whose copies of the add go to different elements."""
    steps = bindings.computed_from(add.offset)
    held: _Loop | None = None
    for loop in reversed(add.loops):
        if loop.unrolled or loop.trips == 1:
            continue
        if loop.name is None or loop.name in steps:
            break
        held = loop
    if held is None or any(
        isinstance(node, ast.Return)
        or (isinstance(node, ast.Call) and call_path_str(node.func) == END_BLOCK)
        for node in ast.walk(held.statement)
    ):
        return None
    inside = add.loops[add.loops.index(held) :]
    copies = [loop for loop in inside if loop.unrolled and loop.name in steps]
    # Their indices number the copies, ``atomic_add_slots.add(lane_1, ...)``, so they have
    # to count from 0.
    counted = all(loop_extent(loop.statement) is not None for loop in copies)
    return (held, copies) if counted else None


def _tables(
    env: CompileEnvironment, tensors: Mapping[str, torch.Tensor]
) -> frozenset[str]:
    """Those of the kernel's ``tensors`` whose adds can take slots, with no other one in
    their memory in any call of the kernel."""
    storages = slotted_storages(env, HostFunction.current().device_ir)
    # (``DeviceFunction.proven_disjoint_tensor_pairs`` has no pair of two tensors that
    # come in one list.)
    with storage_query(env, allow_unbound=False):
        apart = {
            frozenset((one, other))
            for one, other in itertools.combinations(tensors, 2)
            if tensors_have_proven_disjoint_storage(env, tensors[one], tensors[other])
        }
    apart = pairs_proven_for_the_calls(env, tensors, apart)
    storage = {name: id(tensor.untyped_storage()) for name, tensor in tensors.items()}
    return frozenset(
        name
        for name in tensors
        if storage[name] in storages
        and all(
            storage[other] == storage[name] or frozenset((name, other)) in apart
            for other in tensors
        )
    )


def hold_atomic_adds(
    fn: DeviceFunction,
    body: list[ast.stmt],
    tensors: Mapping[str, torch.Tensor],
    constants: dict[str, int],
) -> None:
    """Give the adds in ``body`` to the kernel's ``tensors`` slots, by the config."""
    slots = fn.config.cute_atomic_add_slots
    env = CompileEnvironment.current()
    tables = _tables(env, tensors)
    dealias_shared_nodes(body)
    bindings = _Bindings(body)
    made: list[ast.stmt] = []
    registers = 0
    for add in list(_adds(body, tables, constants)):
        place = _place(add, bindings)
        if place is None:
            continue
        held, copies = place
        count, copy = 1, "0"
        for loop in copies:
            assert loop.trips is not None
            count *= loop.trips
            copy = (
                loop.name if copy == "0" else f"({copy}) * {loop.trips} + {loop.name}"
            )
        # A table of 2**31 elements or more has the kernel use another index type.
        wide = env.index_dtype is not torch.int32
        words = -(-tensors[add.table].dtype.itemsize // 4)
        registers += count * (slots + 1) * (1 + wide + words * add.width)
        name = fn.new_var("atomic_add_slots")
        offset = ", wide_offsets=True" if wide else ""
        made.append(
            statement_from_string(
                f"{name} = {HELPER}({add.table}, slots={slots}, copies={count}, "
                f"width={add.width}{offset})"
            )
        )
        add.statement.value = cast(
            "ast.expr",
            expr_from_string(
                f"{name}.add({copy}, {{offset}}, {{values}})",
                offset=add.offset,
                values=add.values,
            ),
        )
        at = held.parent.index(held.statement)
        held.parent[at : at + 1] = [
            statement_from_string(f"{name}.clear()"),
            held.statement,
            statement_from_string(f"{name}.flush()"),
        ]
    if registers > _MAX_REGISTERS:
        raise exc.InvalidConfig(
            f"{ATOMIC_ADD_SLOTS_KEY}={slots}: the sums of this config take {registers} "
            f"registers, and a thread has {_MAX_REGISTERS}"
        )
    body[:0] = made
