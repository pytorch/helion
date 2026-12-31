"""One vector reduction for the relaxed adds that the lanes of a loop make.

Role: AST pass over the finished lane loops, behind ``vectorize_affine_tile_lanes``.
A sum over rows that also adds them into picked rows of a table::

    for rows in hl.tile(x.size(0)):
        row = x[rows, :]
        sums[rows] = row.sum(1)
        hl.atomic_add(table, [ids[rows], :], row)

adds one element in each lane, which is a compare-and-swap loop for bf16::

    for lane in cutlass.range_constexpr(4):
        column = base + cutlass.Int32(lane)
        ...
        cute.arch.atomic_add(
            (table.iterator + cute.crd2idx((row, column), table.layout)).llvm_ptr,
            val=v,
            sem="relaxed",
        )

From sm_90 one instruction adds them all, each still by an atomic add of its own::

    lane_adds = []
    for lane in cutlass.range_constexpr(4):
        ...
        lane_adds.append(v)
    _cute_red_add_bf16_vec(
        (table.iterator + cute.crd2idx((row, base + 0), table.layout)).llvm_ptr,
        lane_adds,
    )

The lanes can be those of a rolled row, of a whole one or of a tile, and the address
a row and a column or one flat index.  The lanes have to step by one element from the
packet's own boundary on, and all of them add or none does.

The packet adds behind the loop, so the loop may hold only what lanes are made of:
values, elements of registers, of loaded packets and of lists, loads and stores of
tensors that are disjoint from the table, and relaxed adds to those (``accessed``).
The address and the guard may be made of values that the loop does not change
(``computed``).  Any other loop keeps its adds, and so does one that runs (``range``).

(``atomic_ops._cute_vector_atomic_site`` makes such a packet while it lowers an add
along the consecutive lanes of a tile.  This pass finds what is left.)
"""

from __future__ import annotations

import ast
import collections
import dataclasses
import math
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

from ..ast_extension import expr_from_string
from ..ast_extension import iter_statements
from ..ast_extension import statement_from_string
from ..ast_read_writes import binding_names
from ..compile_environment import CompileEnvironment
from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import names_read
from .affine_vector_io import _conjunction
from .affine_vector_io import _Decline
from .affine_vector_io import _launch_coordinate
from .affine_vector_io import _moved_tensors
from .affine_vector_io import _stored_value_defined
from .affine_vector_io import _Vectorizer
from .atomic_ops import _CUTE_VECTOR_ATOMIC_HELPERS
from .atomic_ops import _CUTE_VECTOR_ATOMIC_MIN_CAPABILITY
from .hoist_lane_invariant_loads import _address_roots
from .interchanged_store_dce import _is_relaxed_atomic_add_call
from .lane_loops.statements import _is_atomic_call
from .lane_loops.statements import _is_relaxed_atomic
from .memory_ops import tensor_proven_base_alignment
from .packet_access import call_write_roots
from .packet_access import is_store_call
from .packet_access import match_packet_access
from .persistent_branch_vec import PACKET_STORE_BYTES
from .persistent_branch_vec import _and_terms
from .persistent_branch_vec import _clone_expr
from .persistent_branch_vec import _definition_snapshots
from .persistent_branch_vec import _expand
from .persistent_branch_vec import _needed_definition_names
from .persistent_branch_vec import _plain_arithmetic
from .persistent_branch_vec import _pointer_integer_affine_form
from .persistent_branch_vec import _range_extent
from .persistent_branch_vec import _tensor_stride_reference
from .promote_output_axis import launches_traced_tensors
from .scalar_integer import _integer_expression
from .scalar_integer import integer_address_parameter_kinds

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Set as AbstractSet

    from ..device_function import DeviceFunction

# The bytes of the widest vector reduction.
_PACKET_BYTES = 16


@dataclasses.dataclass(frozen=True)
class _LaneAdd:
    """``if guard: cute.arch.atomic_add(pointer, val=value, sem='relaxed')``, where
    ``pointer`` is that of ``table[coordinates]``."""

    call: ast.Call
    guard: ast.expr | None
    table: str
    coordinates: list[ast.expr]
    value: ast.expr


def _lane_add(statement: ast.stmt) -> _LaneAdd | None:
    guard = None
    if isinstance(statement, ast.If) and len(statement.body) == 1:
        if any(not isinstance(other, ast.Pass) for other in statement.orelse):
            return None
        guard, statement = statement.test, statement.body[0]
    if not (
        isinstance(statement, ast.Expr)
        and isinstance(call := statement.value, ast.Call)
        and _is_relaxed_atomic_add_call(call)
    ):
        return None
    # (the keyword of the value depends on the DSL's version)
    values = [keyword.value for keyword in call.keywords if keyword.arg != "sem"]
    match call.args:
        case [
            ast.Attribute(
                value=ast.BinOp(
                    left=ast.Attribute(value=ast.Name(id=table), attr="iterator"),
                    op=ast.Add(),
                    right=ast.Call(
                        func=ast.Attribute(value=ast.Name(id="cute"), attr="crd2idx"),
                        args=[
                            ast.Tuple(elts=coordinates),
                            ast.Attribute(value=ast.Name(id=same), attr="layout"),
                        ],
                    ),
                ),
                attr="llvm_ptr",
            )
        ] if same == table and len(values) == 1:
            return _LaneAdd(call, guard, table, coordinates, values[0])
    return None


# The syntax of a lane loop's body: no jump, no inner loop, no ``:=``.
_LANE_NODES = (
    ast.Assign,
    ast.Expr,
    ast.If,
    ast.Pass,
    ast.Name,
    ast.Constant,
    ast.Attribute,
    ast.Subscript,
    ast.Tuple,
    ast.List,
    ast.Call,
    ast.keyword,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.expr_context,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
)


def _lanes_add(statement: ast.AST) -> bool:
    """Whether ``statement`` is a loop over a constant number of lanes that add."""
    return (
        isinstance(statement, ast.For)
        and isinstance(statement.target, ast.Name)
        and _range_extent(statement) is not None
        and any(_lane_add(one) is not None for one in statement.body)
    )


def _launch_value(node: ast.expr) -> bool:
    """A coordinate of the thread or the block, or a stride."""
    return _launch_coordinate(node) or _tensor_stride_reference(node) is not None


def _append(statement: ast.stmt) -> tuple[str, ast.expr] | None:
    """The list and the value of ``list.append(value)``."""
    match statement:
        case ast.Expr(
            value=ast.Call(
                func=ast.Attribute(value=ast.Name(id=name), attr="append"),
                args=[value],
            )
        ):
            return name, value
    return None


def _appended_to(node: ast.AST) -> str | None:
    match node:
        case ast.Call(func=ast.Attribute(value=ast.Name(id=name), attr="append")):
            return name
    return None


def _changed(node: ast.AST) -> Iterator[str]:
    """The names that ``node`` binds, or changes an element of."""
    match node:
        case ast.Assign(targets=targets):
            for target in targets:
                while isinstance(target, (ast.Subscript, ast.Attribute)):
                    target = target.value
                yield from (
                    one.id for one in ast.walk(target) if isinstance(one, ast.Name)
                )
        case ast.NamedExpr(target=ast.Name(id=name)):
            yield name
    if (name := _appended_to(node)) is not None:
        yield name


def _containers(kernel: list[ast.AST]) -> set[str]:
    """The register tensors, loaded packets and lists that have one name: each use is
    an element (``name[lane]``), an append or the values of a packet that is stored or
    added.  Loaded packets may also be picked from, as in
    ``(name, other)[lane // 4][lane % 4]``."""
    made: dict[str, list[ast.expr]] = {}
    uses = collections.Counter(node.id for node in kernel if isinstance(node, ast.Name))
    picked: collections.Counter[str] = collections.Counter()
    for node in kernel:
        match node:
            case ast.Assign(targets=[ast.Name(id=name)], value=value):
                made.setdefault(name, []).append(value)
                uses[name] -= 1
            case ast.Subscript(value=ast.Name(id=name), ctx=ast.Load() | ast.Store()):
                uses[name] -= 1
            case ast.Subscript(value=ast.Subscript(value=ast.Tuple(elts=packets))):
                picked.update(one.id for one in packets if isinstance(one, ast.Name))
            case ast.Call(func=ast.Name(id=helper), args=[_, ast.Name(id=name)]) if (
                helper in PACKET_STORE_BYTES
                or helper in _CUTE_VECTOR_ATOMIC_HELPERS.values()
            ):
                uses[name] -= 1
        if (name := _appended_to(node)) is not None:
            uses[name] -= 1

    def loaded(name: str) -> bool:
        return all(match_packet_access(value) is not None for value in made[name])

    return {
        name
        for name, values in made.items()
        if uses[name] == (picked[name] if loaded(name) else 0)
        and all(
            isinstance(value, ast.List)
            or match_packet_access(value) is not None
            or isinstance(value, ast.Call)
            and call_path_str(value.func) == "cute.make_rmem_tensor"
            for value in values
        )
    }


class _AtLane(ast.NodeTransformer):
    """An index in one lane.  A thread with several packets spells its lanes
    ``lane // 4 * 32 + lane % 4``, and a loop behind another one may read what that
    one kept, ``kept[lane]`` (``_LaneAdds.snapshots``)."""

    def __init__(self, lane: str, value: int, known: Mapping[str, ast.expr]) -> None:
        self.lane = lane
        self.value = value
        self.known = known

    def visit_Name(self, node: ast.Name) -> ast.expr:
        return ast.Constant(self.value) if node.id == self.lane else node

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        self.generic_visit(node)
        match node:
            case ast.BinOp(
                left=ast.Constant(value=int(value)),
                op=ast.FloorDiv() | ast.Mod(),
                right=ast.Constant(value=int(by)),
            ) if by > 0:
                floor = isinstance(node.op, ast.FloorDiv)
                return ast.Constant(value // by if floor else value % by)
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        self.generic_visit(node)
        match node:
            case ast.Subscript(
                value=ast.Name(id=name), slice=ast.Constant(value=int(value))
            ) if isinstance(kept := self.known.get(name), ast.Lambda):
                (argument,) = kept.args.args
                inner = _AtLane(argument.arg, value, self.known)
                return inner.visit(_clone_expr(kept.body))
        return node


class _LaneAdds(_Vectorizer):
    """``_Vectorizer`` walks the kernel and hands over each loop with what is known
    around it: definitions, multiples and integers."""

    def __init__(
        self,
        body: list[ast.stmt],
        *,
        tensors: AbstractSet[str],
        helpers: Mapping[str, tuple[str, int]],
        **facts: Any,  # noqa: ANN401
    ) -> None:
        super().__init__(body, dtypes={}, **facts)
        kernel = [node for statement in body for node in ast.walk(statement)]
        # The kernel's tensors, and of each one that takes packets the helper and
        # the bytes of an element.  What is known of them holds for the arguments: a
        # kernel that binds one of their names again gets no packets.
        self.tensors = {*tensors}
        bound = self.aliases(set().union(*map(binding_names, body)))
        self.helpers = {} if bound & self.tensors else helpers
        self.containers = {
            name for name in _containers(kernel) if self.aliases({name}) == {name}
        }
        # The lists that are made and appended to once, and only read then.
        appends = [
            append
            for statement in iter_statements(body)
            if (append := _append(statement)) is not None
        ]
        changes = collections.Counter(
            name for node in kernel for name in _changed(node)
        )
        self.lists = {
            name
            for name, _ in appends
            if name in self.containers and changes[name] == 2
        }
        # The statements whose body may not run.
        self.branches = [
            node
            for node in kernel
            if isinstance(node, (ast.If, ast.While, ast.Try, ast.With))
            or isinstance(node, ast.For)
            and _range_extent(node) is None
        ]
        # The names that the addresses and the guards of the adds are made from.
        statements = [*iter_statements(body)]
        adds = [add for one in statements if (add := _lane_add(one)) is not None]
        parts = [part for add in adds for part in (*add.coordinates, add.guard)]
        parts.extend(one.iter for one in statements if isinstance(one, ast.For))
        self.needed = _needed_definition_names(
            [
                *statements,
                # (``kept[lane]`` needs what the lanes appended)
                *(
                    ast.Assign(targets=[ast.Name(name, ast.Store())], value=value)
                    for name, value in appends
                ),
            ],
            {name for part in parts if part is not None for name in names_read(part)},
        )

    def snapshots(
        self, body: list[ast.stmt], outer: dict[str, ast.expr] | None = None
    ) -> list[dict[str, ast.expr]] | None:
        """The definitions ahead of each statement.  A list that the lanes of a loop
        filled is one, too: behind ::

            kept = []
            for lane in cutlass.range_constexpr(4):
                column = base + cutlass.Int32(lane)
                kept.append(column)

        it is ``lambda lane: base + cutlass.Int32(lane)``.  ``outer`` is not needed:
        the address of an add may keep a name of the enclosing scope."""
        told: list[ast.stmt] = []
        places: list[int] = []
        empty: set[str] = set()
        for statement in body:
            places.append(len(told))
            told.append(statement)
            filled = empty & names_read(statement)
            if filled and isinstance(statement, ast.For):
                told.extend(self.kept(statement, filled))
            empty -= filled
            match statement:
                case ast.Assign(targets=[ast.Name(id=name)], value=ast.List(elts=[])):
                    empty.add(name)
        found = _definition_snapshots(
            told,
            required_names=self.needed,
            # (registers of their own: a store into them changes no other value)
            admit=lambda _, value: (
                not (
                    isinstance(value, ast.Call)
                    and call_path_str(value.func) == "cute.make_rmem_tensor"
                )
            ),
            written_aliases=self.aliases if self.proof_renames else None,
        )
        return None if found is None else [found[place] for place in places]

    def kept(self, loop: ast.For, filled: set[str]) -> list[ast.stmt]:
        appends = [_append(statement) for statement in loop.body]
        if not any(append and append[0] in self.needed for append in appends):
            return []
        local = self.snapshots(loop.body)
        if (
            local is None
            or _range_extent(loop) is None
            or not isinstance(loop.target, ast.Name)
            or self.body_tensors(loop) is None
        ):
            return []
        lane = loop.target.id
        writes = self.writes(loop)
        result: list[ast.stmt] = []
        for append, known in zip(appends, local, strict=True):
            if append is None or append[0] not in filled & self.needed:
                continue
            name, value = append
            value = _expand(value, known, lane)
            if (
                name in self.lists
                and not names_read(value) & writes
                and self.computed(value)
            ):
                result.append(
                    statement_from_string(
                        f"{name} = lambda {lane}: {{value}}", value=value
                    )
                )
        return result

    def writes(self, loop: ast.For) -> set[str]:
        """The names that the body of ``loop`` changes."""
        nodes = [node for statement in loop.body for node in ast.walk(statement)]
        return self.aliases({name for node in nodes for name in _changed(node)})

    def candidate_loop(self, loop: ast.For) -> bool:
        return _lanes_add(loop)

    def loop(
        self,
        original: ast.For,
        outer: dict[str, ast.expr],
        multiples: dict[str, int],
        int32_names: frozenset[str],
    ) -> list[ast.stmt] | None:
        if not self.candidate_loop(original):
            return None
        assert isinstance(original.target, ast.Name)
        lane, extent = original.target.id, _range_extent(original)
        assert extent is not None
        snapshots = self.snapshots(original.body)
        if snapshots is None:
            return None
        writes = self.writes(original)
        # The names that the way to an add may leave without a value.
        optional = self.aliases(
            {
                name
                for branch in self.branches
                if original not in [*ast.walk(branch)]
                for name in binding_names(branch)
            }
        )
        before: list[ast.stmt] = []
        body: list[ast.stmt] = []
        after: list[ast.stmt] = []
        for statement, local in zip(original.body, snapshots, strict=True):
            body.append(statement)
            add = _lane_add(statement)
            if add is None or not self.alone(original, add):
                continue
            # Behind the loop the address and the guard have to be what they are here.
            coordinates = [_expand(index, local, lane) for index in add.coordinates]
            moved = [*coordinates]
            guard = add.guard and _expand(add.guard, local, lane)
            if guard is not None:
                moved.append(guard)
            if any(
                names_read(part) & writes or not self.computed(part) for part in moved
            ):
                continue
            # The value goes ahead of the guard, which may be what makes it one.
            if add.guard is not None and (
                names_read(add.value) & optional
                or not _stored_value_defined(add.value, self.is_integer)
                or any(match_packet_access(part) for part in ast.walk(add.value))
            ):
                continue
            width = self.packet_width(
                add.table, coordinates, lane, extent, outer, multiples
            )
            if width is None:
                continue
            facts = (outer, multiples, lane, extent, writes, int32_names)
            # One test for all packets if they share it, else for as many as do.
            for lanes in range(extent, 0, -width):
                if extent % lanes == 0 and (tests := self.tests(guard, lanes, *facts)):
                    break
            else:
                continue
            values = self.fresh("_lane_adds")
            before.append(statement_from_string(f"{values} = []"))
            body[-1] = statement_from_string(
                f"{values}.append({{value}})", value=add.value
            )
            pointer = _expand(add.call.args[0], local, lane)
            packets: list[ast.stmt] = []
            for first in range(0, extent, width):
                part = "" if width == extent else f"[{first}:{first + width}]"
                call = f"{self.helpers[add.table][0]}({{pointer}}, {values}{part})"
                start = _AtLane(lane, first, {}).visit(_clone_expr(pointer))
                packets.append(statement_from_string(call, pointer=start))
            for place, test in enumerate(tests):
                part = packets[place * lanes // width : (place + 1) * lanes // width]
                if test is None:
                    after.extend(part)
                else:
                    after.append(ast.If(test=test, body=part, orelse=[]))
        if not after:
            return None
        original.body = body
        return [*before, original, *after]

    def packet_width(
        self,
        table: str,
        coordinates: list[ast.expr],
        lane: str,
        extent: int,
        outer: dict[str, ast.expr],
        multiples: dict[str, int],
    ) -> int | None:
        """The widest packets in which the ``extent`` lanes can add: each holds
        consecutive elements, from a multiple of the width on."""
        if table not in self.helpers or table in self.moved:
            return None
        _, itemsize = self.helpers[table]
        # The index and the stride of each dim, in each lane.
        lanes: list[list[tuple[ast.expr, int]]] = []
        for value in range(extent):
            lanes.append([])
            for dim, coordinate in enumerate(coordinates):
                index = _AtLane(lane, value, outer).visit(_clone_expr(coordinate))
                stride = self.strides.get((table, dim))
                if stride is None:
                    return None
                lanes[-1].append((index, stride))
        elements = [self.element(indices) for indices in lanes]

        def packed(first: int, width: int) -> bool:
            if (start := elements[first]) is None:
                return False
            if any(
                elements[first + step] != (start[0], start[1] + step)
                for step in range(width)
            ):
                return False
            for dims in zip(*lanes[first : first + width], strict=True):
                (index, stride), *_ = dims
                # The dim's share of the alignment.
                part = width // math.gcd(width, stride)
                if part > 1 and not (
                    self.integral(index)
                    and self.divisible(index, part, outer, multiples)
                ):
                    return False
                if not self.unbroken(
                    [index for index, _ in dims], part, outer, multiples
                ):
                    return False
            return True

        width = _PACKET_BYTES // itemsize
        while width > 1:
            if (
                extent % width == 0
                and self.alignments.get(table, 1) % (width * itemsize) == 0
                and all(packed(first, width) for first in range(0, extent, width))
            ):
                return width
            width //= 2
        return None

    def tests(
        self,
        guard: ast.expr | None,
        width: int,
        outer: dict[str, ast.expr],
        multiples: dict[str, int],
        lane: str,
        extent: int,
        writes: set[str],
        int32_names: frozenset[str],
    ) -> list[ast.expr | None] | None:
        """What ``guard`` is for each ``width`` of the ``extent`` lanes.  None if two of
        these lanes may differ.  They do not in the guard of a row of 96 elements that
        32 threads load in packets of 8::

            base + cutlass.Int32(lane // 8 * 256) < 96
        """
        tests = []
        for first in range(0, extent, width):
            terms = []
            for term in [] if guard is None else _and_terms(guard):
                at, *others = (
                    _AtLane(lane, value, {}).visit(_clone_expr(term))
                    for value in range(first, first + width)
                )
                if any(ast.dump(other) != ast.dump(at) for other in others):
                    # The lanes of these, counted from 0.
                    place = cast("ast.expr", expr_from_string(f"{first} + {lane}"))
                    at = _expand(term, {}, lane, place) if first else term
                terms.append(at)
            facts = (outer, multiples, lane, width, writes, int32_names)
            try:
                guards, uniform = self.guard(_conjunction(terms), {}, *facts)
            except _Decline:
                return None
            if not uniform:
                return None
            tests.append(_conjunction(guards))
        return tests

    def unbroken(
        self,
        lanes: list[ast.expr],
        part: int,
        definitions: dict[str, ast.expr],
        multiples: dict[str, int],
    ) -> bool:
        """Whether no step in the computation of an index wraps between these lanes:
        in ``cutlass.Int64(cutlass.Int32(n + lane)) + m`` with an ``n`` of 2**31 - 2,
        lane 2 lies 2**32 before lane 1.  A step that the lanes do not share has to
        start at a multiple of ``part`` and to end before the next one, which 2**31
        cannot part.  A step that is a number has to be an int32, written out."""
        for steps in zip(*map(ast.walk, lanes), strict=True):
            if not isinstance(first := steps[0], ast.expr):
                continue
            places = [
                self.element([(step, 1)]) for step in cast("tuple[ast.expr]", steps)
            ]
            terms = [place[0] for place in places if place is not None]
            numbers = [place[1] for place in places if place is not None]
            if terms and not any(terms):
                if (
                    min(numbers) < -(1 << 31)
                    or max(numbers) >= 1 << 31
                    or names_read(first) - {"cutlass"}
                ):
                    return False
            elif any(place != places[0] for place in places) and not (
                len(terms) == len(places)
                and all(one == terms[0] for one in terms)
                and numbers[0] == min(numbers)
                and max(numbers) < numbers[0] + part
                and self.divisible(first, part, definitions, multiples)
            ):
                return False
        return True

    def element(
        self, indices: list[tuple[ast.expr, int]]
    ) -> tuple[dict[str, int], int] | None:
        """The offset of an element: factors of terms that no lane reads, and a
        number."""
        terms: dict[str, int] = {}
        number = 0
        for index, stride in indices:
            # (what is converted from a float is one term, whatever it adds)
            form = (
                _pointer_integer_affine_form(index, "", self.strides, set(), "")
                if self.integral(index)
                else (0, {ast.dump(index): 1}, 0)
            )
            if form is None:
                return None
            for term, factor in form[1].items():
                terms[term] = terms.get(term, 0) + factor * stride
            number += form[2] * stride
        return terms, number

    def is_integer(self, name: str) -> bool:
        return self.address_facts.is_integer(self.canonical(name))

    def integral(self, node: ast.expr) -> bool:
        """Whether ``node`` is computed from integers alone."""
        integers = {name for name in names_read(node) if self.is_integer(name)}
        return _integer_expression(
            node, "", integers, integer_tensors=self.integer_tensors
        )

    def divisible(
        self,
        node: ast.expr,
        width: int,
        definitions: dict[str, ast.expr],
        multiples: dict[str, int],
        active: frozenset[str] = frozenset(),
    ) -> bool:
        # (``cutlass.Int64(w * 128)`` is 96 for a ``w`` of 0.75)
        if isinstance(node, ast.Call) and node.args and not self.integral(node.args[0]):
            return False
        return super().divisible(node, width, definitions, multiples, active)

    def accessed(self, node: ast.AST) -> frozenset[str] | None:
        """The tensors that ``node`` itself loads from or stores to.  None, for any
        tensor, if ``node`` is a subscript or a call that lanes are not made of, or
        orders the accesses around it."""

        def roots(pointer: ast.expr) -> frozenset[str] | None:
            if isinstance(pointer, ast.Attribute) and pointer.attr == "llvm_ptr":
                pointer = pointer.value
            return _address_roots(pointer, self.tensors)

        def known(*names: ast.AST) -> bool:
            return all(
                isinstance(name, ast.Name) and name.id in self.containers
                for name in names
            )

        if isinstance(node, ast.Subscript):
            match node.value:
                case ast.Tuple():
                    harmless = True  # one of these values
                case ast.Subscript(value=ast.Tuple(elts=names)):
                    harmless = known(*names)
                case value:
                    harmless = known(value) or _launch_value(node)
            return frozenset() if harmless else None
        if not isinstance(node, ast.Call):
            return frozenset()
        if (
            _is_atomic_call(node) or any(one.arg == "sem" for one in node.keywords)
        ) and not _is_relaxed_atomic(node):
            return None
        if (access := match_packet_access(node)) is not None:
            return roots(access.pointer)
        if is_store_call(node):
            return call_write_roots(node, roots)
        name = call_path_str(node.func)
        harmless = (
            name == "cute.crd2idx"
            or _appended_to(node) in self.containers
            or name != "operator.getitem"
            and _is_proven_relocatable_call(node, allow_load=False)
        )
        return frozenset() if harmless else None

    def body_tensors(
        self, loop: ast.For, but: AbstractSet[int] = frozenset()
    ) -> set[str] | None:
        """The tensors that the body of ``loop`` loads from or stores to, except by the
        nodes ``but``.  None if it holds more than lanes are made of."""
        result: set[str] = set()
        for node in (node for one in loop.body for node in ast.walk(one)):
            if not isinstance(node, _LANE_NODES) or (
                isinstance(node, ast.Assign)
                and not all(
                    isinstance(q, (ast.Name, ast.Subscript)) for q in node.targets
                )
            ):
                return None
            if id(node) in but:
                continue
            if (tensors := self.accessed(node)) is None:
                return None
            result |= tensors
        return result

    def computed(self, node: ast.expr) -> bool:
        """Whether ``node`` is arithmetic on names, on indexes that the lanes kept, and
        on what a launch does not change."""
        lists = self.lists

        class Elements(ast.NodeTransformer):
            def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
                kept = isinstance(node.value, ast.Name) and node.value.id in lists
                if kept and _plain_arithmetic(node.slice) or _launch_value(node):
                    return ast.Constant(0)
                return node

        return _plain_arithmetic(Elements().visit(_clone_expr(node)))

    def alone(self, loop: ast.For, add: _LaneAdd) -> bool:
        """Whether nothing but ``add`` may access its table in ``loop``: the packet
        adds behind it what a later lane, or a statement behind the add, would see."""
        own = {id(node) for node in (add.call, *ast.walk(add.call.args[0]))}
        tensors = self.body_tensors(loop, own)
        return tensors is not None and all(
            frozenset((one, add.table)) in self.disjoint for one in tensors
        )


def pack_lane_adds(
    body: list[ast.stmt],
    device_function: DeviceFunction,
    constexpr_values: dict[str, int],
) -> list[ast.stmt]:
    """``body`` with the adds of its lane loops in packets, where that is proven."""
    from ..device_function import TensorArg

    env = CompileEnvironment.current()
    capability = env.config_spec.target_device_capability
    if (
        not any(map(_lanes_add, iter_statements(body)))
        or capability is None
        or capability < _CUTE_VECTOR_ATOMIC_MIN_CAPABILITY
        # (such a bundle runs the code for inputs at any address)
        or env.config_spec.unversioned_aot_code
        or not launches_traced_tensors(device_function)
    ):
        return body
    tensors = {
        argument.name: argument.fake_value
        for argument in device_function.arguments
        if isinstance(argument, TensorArg)
    }
    helpers = {
        name: (_CUTE_VECTOR_ATOMIC_HELPERS[tensor.dtype], tensor.dtype.itemsize)
        for name, tensor in tensors.items()
        if tensor.dtype in _CUTE_VECTOR_ATOMIC_HELPERS
    }
    strides = device_function.proven_tensor_stride_values()
    alignments = {}
    for name in helpers:
        for dim, stride in enumerate(tensors[name].stride()):
            if isinstance(stride, int):
                strides[name, dim] = stride
        if (aligned := tensor_proven_base_alignment(env, tensors[name])) is not None:
            alignments[name] = aligned
    integer_parameters, _ = integer_address_parameter_kinds(
        device_function, device_function.arguments, constexpr_values
    )
    packer = _LaneAdds(
        body,
        tensors=tensors.keys(),
        helpers=helpers,
        strides=strides,
        alignments=alignments,
        disjoint=device_function.proven_disjoint_tensor_pairs(),
        constexpr=constexpr_values,
        parameter_names=frozenset(arg.name for arg in device_function.arguments),
        integer_parameters=integer_parameters,
        integer_tensors=frozenset(
            name
            for name, tensor in tensors.items()
            if not (tensor.is_floating_point() or tensor.is_complex())
        ),
        renames=device_function.variable_renames(),
        moved=_moved_tensors(env, device_function),
    )
    return ast.fix_missing_locations(
        ast.Module(body=packer.body(body), type_ignores=[])
    ).body
