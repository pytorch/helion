"""Compute each value of an unrolled row once, and store it where it dies.

A persistent row of several dependent reductions runs one lane loop (a
sweep) per reduction and a last one with every store, and each sweep
recomputes what it needs from the loads on
(``lane_loops.split._split_dependent_lane_reductions``).  Two chained
RMSNorms, ``a = x * r1; b = a * w + y; c = b * r2``, become

    for lane in cutlass.range_constexpr(24):
        x = <load x>;  s1 = s1 + x * x
    r1 = rsqrt(warp_reduction_sum(s1))
    for lane in cutlass.range_constexpr(24):
        x = <load x>;  a = x * r1;  y = <load y>;  b = a * w + y
        s2 = s2 + b * b
    r2 = rsqrt(warp_reduction_sum(s2))
    for lane in cutlass.range_constexpr(24):
        x = <load x>;  a = x * r1;  y = <load y>;  b = a * w + y
        c = b * r2
        <store a>;  <store c>

The text grows with the square of the reductions, and ``a`` keeps its
registers up to the last sweep for its store alone.  The lanes of these loops
are unrolled while the kernel is traced, so a value crosses from one sweep to
a later one in a Python list, which costs no instruction:

    for lane in cutlass.range_constexpr(24):
        x = <load x>;  s1 = s1 + x * x;  _swept_x.append(x)
    r1 = rsqrt(warp_reduction_sum(s1))
    for lane in cutlass.range_constexpr(24):
        x = _swept_x[lane];  a = x * r1;  y = <load y>;  b = a * w + y
        s2 = s2 + b * b;  _swept_b.append(b);  <store a>
    r2 = rsqrt(warp_reduction_sum(s2))
    for lane in cutlass.range_constexpr(24):
        b = _swept_b[lane];  c = b * r2;  <store c>

Two statements hold one value when they are the same expression of the same
values (``_Numbering``); a load also needs no write that may reach its tensor
in between, nor one of another lane of its own sweep.  A list, a register
fragment, a view of memory and their elements are no such values
(``_Memory.is_fixed``).  Constants and the arithmetic of addresses and masks
are computed again: they hold no register, and the packet passes read an
access's index in its own loop.

A store moves, with what it computes for itself, to the last sweep that reads
one of its operands anyway: it lengthens no operand's life, and its own value
dies there (``_store_sweeps``).  It passes the loads and stores of the later
sweeps, whose tensors must all be proven disjoint from its own.  A row's stores
move only where that frees enough registers (``_MIN_FREED_REGISTERS``).

A sweep that loads elements a later pass may pack (``_packs_elements``) hands
nothing on, and a store of such elements stays in the last sweep: that pass
mostly tests the packet at run time, and both arms of the test are traced, so
each would fill the lists.  Neither does a sweep that selects between loads,
the parts of a cat (``x = a if k < n else b``): ``fuse_two_pass_loads`` keeps
each load in a register of its own until the last sweep, but with the chosen
value alone kept, ptxas loads several of them into one register in turn, each
waiting for the one before (one row of 3200 fp16 on 256 threads, B200: 2.7
against 3.1 us).

This is the ``register`` reload policy (``cute_reduction_reloads``): under
``gmem`` the later sweeps load again.
"""

from __future__ import annotations

import ast
import itertools
import re
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

from ..ast_extension import statement_from_string
from ..ast_read_writes import binding_targets
from ._ast_pass_utils import _FOLD_DOT_HELPER
from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import assigned_name
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import loop_extent
from ._ast_pass_utils import names_read
from ._ast_pass_utils import nontrivial_rename_names
from ._ast_pass_utils import statement_lists
from ._ast_pass_utils import tensor_roots_may_alias
from .affine_vector_io import chunked_lane_mapping
from .fuse_two_pass_loads import _CuteFuseTwoPassLoads
from .hoist_lane_invariant_loads import _address_roots
from .packet_access import PERSISTENT_BRANCH_VEC_LOAD
from .packet_access import PERSISTENT_BRANCH_VEC_STORE
from .packet_access import SWEEP_LIST_PREFIX
from .packet_access import call_write_roots
from .packet_access import fragment_writes
from .packet_access import is_store_call
from .packet_access import match_packet_access
from .packet_access import store_pointer
from .sweep_values import bound_names

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence

_Roots = frozenset[str] | None

# The fewest registers that moving a row's stores has to give back to a thread:
# one for each lane of each value that it no longer holds through the last
# reduction.  On a GB300 the move cost two kernels time that got back 8 and 16
# (0.91x and 0.92x as fast) and gained for two that got back 24 or more (1.06x
# and 1.03x).  On a GB200 it makes little difference (a median of 1.00x over 156
# kernels that get back 4 to 64).
_MIN_FREED_REGISTERS = 24

_DISPLAYS = (ast.List, ast.ListComp, ast.Dict, ast.DictComp, ast.Set, ast.SetComp)
_OPERATIONS = (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp)
_MODULES = frozenset(("cute", "cutlass", "ir", "math", "operator"))
# The fields of a tensor or a view that hold integers.
_FIELDS = frozenset(("layout", "shape", "stride"))
# Calls that return a tuple of integers.
_INDICES = frozenset(
    f"cute.arch.{name}" for name in ("block_dim", "block_idx", "grid_dim", "thread_idx")
)


def _calls(node: ast.AST) -> list[ast.Call]:
    return [child for child in ast.walk(node) if isinstance(child, ast.Call)]


def _is_load(call: ast.Call) -> bool:
    """(A call that is no known load, store or pure computation may write any
    tensor, for ``call_write_roots``.)"""
    return call_path_str(call.func) == PERSISTENT_BRANCH_VEC_LOAD or (
        _is_proven_relocatable_call(call, allow_load=True)
        and not _is_proven_relocatable_call(call, allow_load=False)
    )


def _reads_fixed(node: ast.Subscript) -> bool:
    """Whether ``node`` reads the shape or the strides of what a name holds, or
    a coordinate."""
    base = node.value
    if isinstance(base, ast.Attribute):
        return base.attr in ("shape", "stride") and call_path_str(base) is not None
    return isinstance(base, ast.Call) and call_path_str(base.func) in _INDICES


def _read_containers(node: ast.AST) -> list[ast.expr]:
    """What ``node`` reads elements of: ``c`` in ``c[i]``."""
    found = [
        each.value
        for each in ast.walk(node)
        if isinstance(each, ast.Subscript)
        and isinstance(each.ctx, ast.Load)
        and not _reads_fixed(each)
    ]
    return found + [
        call.args[0]
        for call in _calls(node)
        if call_path_str(call.func) == "operator.getitem" and call.args
    ]


def _written_containers(node: ast.AST) -> list[ast.expr]:
    """What ``node`` stores elements into, by a subscript, by a call that
    fills a fragment or by an append."""
    found = [
        each.value
        for each in ast.walk(node)
        if isinstance(each, ast.Subscript)
        and isinstance(each.ctx, (ast.Store, ast.Del))
    ]
    for call in _calls(node):
        found += [ast.Name(id=name, ctx=ast.Load()) for name in fragment_writes(call)]
        if isinstance(call.func, ast.Attribute) and call.func.attr == "append":
            found.append(call.func.value)
    return found


def _in_chunks(loop: ast.For) -> bool:
    """Whether the lanes of a row lie in chunks (``chunked_lane_mapping``), or
    its padding is masked by chunks: ``mask_1 = base + cutlass.Int32(lane // 4 *
    128) < 96``, which ``reduction_emitter`` writes."""
    lane = cast("ast.Name", loop.target).id
    mask = re.compile(rf"mask_\d+ = .+ \+ cutlass\.Int32\({lane} // \d+ \* \d+\) < .+")
    return chunked_lane_mapping(loop) is not None or any(
        mask.fullmatch(ast.unparse(stmt)) for stmt in loop.body
    )


def _packs_elements(loop: ast.For) -> set[int]:
    """The statements of ``loop``, by id, that load or store elements a later
    pass may pack (``vectorize_affine_tile_lanes``): elements that differ
    between the lanes, outside the packets of ``persistent_branch_vec`` (whose
    markers hold the element access they replace).  The address reads no value
    the loop loads or selects (``i if i < n else 0``).

    None of a row in chunks (``_in_chunks``).  That pass packs each chunk
    behind a test of its own, for the alignment and for the mask, and a row
    gains as much or more from computing each value once: with the packets six
    padded rows took 1.03x to 1.22x the time on a GB200, and 24 rows of both
    kinds a median of 1.01x on a B200 (0.84x to 1.70x)."""
    if _in_chunks(loop):
        return set()
    lane = cast("ast.Name", loop.target).id
    varying = {lane}
    opaque: set[str] = set()

    def packs(node: ast.AST) -> bool:
        if isinstance(node, ast.Call):
            if call_path_str(node.func) in (
                PERSISTENT_BRANCH_VEC_LOAD,
                PERSISTENT_BRANCH_VEC_STORE,
            ):
                return False
            address = store_pointer(node) if is_store_call(node) else node
            if address is not node or _is_load(node):
                reads = names_read(address or node)
                return bool(reads & varying) and not reads & opaque
        return any(map(packs, ast.iter_child_nodes(node)))

    found: set[int] = set()
    for stmt in loop.body:
        if packs(stmt):
            found.add(id(stmt))
        if names_read(stmt) & varying:
            varying |= bound_names(stmt)
        if (
            names_read(stmt) & opaque
            or any(isinstance(node, ast.IfExp) for node in ast.walk(stmt))
            or any(map(_is_load, _calls(stmt)))
        ):
            opaque |= bound_names(stmt)
    return found


def _merges_loads(loop: ast.For) -> bool:
    """Whether ``loop`` selects between values of different loads."""
    loads: dict[str, frozenset[int]] = {}

    def of(node: ast.AST) -> frozenset[int]:
        found = {id(call) for call in _calls(node) if _is_load(call)}
        return frozenset(found).union(*(loads.get(n, ()) for n in names_read(node)))

    for stmt in loop.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.IfExp):
                chosen, other = of(node.body), of(node.orelse)
                if chosen - other and other - chosen:
                    return True
        if (name := assigned_name(stmt)) is not None:
            loads[name] = of(stmt)
    return False


class _Memory:
    """What statements of ``body`` read and write, and which tensors may be
    one."""

    def __init__(
        self,
        body: list[ast.stmt],
        tensors: Collection[str],
        disjoint: Collection[frozenset[str]],
        strides: Mapping[tuple[str, int], int],
        renames: Mapping[str, str],
    ) -> None:
        self.tensors = set(tensors)
        self.disjoint = disjoint
        self.renames = renames
        self._fuser = _CuteFuseTwoPassLoads(
            tensor_dtypes=dict.fromkeys(tensors, ""),
            proven_disjoint_tensor_pairs=set(disjoint),
            proven_tensor_stride_values=dict(strides),
            rename_groups=dict(renames),
        )
        self._classify_names(ast.Module(body=body, type_ignores=[]))

    def _classify_names(self, tree: ast.Module) -> None:
        # The names that may hold anything but numbers and pointers.  A name
        # the body does not bind is a launch parameter or a constant: a number,
        # unless it is a tensor or has elements.
        self.changing = self.spelled(self.tensors) | self.spelled(
            each.id
            for each in (*_read_containers(tree), *_written_containers(tree))
            if isinstance(each, ast.Name)
        )
        # Those bound to new lists and fragments alone, which are no memory.
        self.registers: set[str] = set()
        others = self.spelled(self.tensors)
        bound: set[str] = set()
        values: list[tuple[set[str], ast.expr]] = []
        for node in ast.walk(tree):
            targets = list(binding_targets(node))
            names = self.spelled(t.id for t in targets if isinstance(t, ast.Name))
            bound |= names
            if (
                isinstance(node, ast.Assign)
                and all(isinstance(each, ast.Name) for each in node.targets)
                and (
                    isinstance(node.value, _DISPLAYS)
                    or isinstance(node.value, ast.Call)
                    and call_path_str(node.value.func) == "cute.make_rmem_tensor"
                )
            ):
                self.registers |= names
            else:
                others |= names
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                if node.value is not None:
                    values.append((names, node.value))
            elif not (
                isinstance(node, ast.For)
                and isinstance(node.iter, ast.Call)
                and call_path_str(node.iter.func)
                in ("range", "cutlass.range", "cutlass.range_constexpr")
            ):
                self.changing |= names
        self.registers -= others
        # (one the body binds again may hold anything)
        self.tensors = {
            each for each in self.tensors if self.spelled((each,)).isdisjoint(bound)
        }
        found = -1
        while found != len(self.changing):
            found = len(self.changing)
            for names, value in values:
                if not names <= self.changing and not self.is_fixed(value):
                    self.changing |= names

    def spelled(self, names: Iterable[str]) -> set[str]:
        """``names`` as the final rename spells them."""
        return {self.renames.get(name, name) for name in names}

    def is_fixed(self, node: ast.expr) -> bool:
        """Whether ``node`` computes a number or a pointer from such values: not
        a list, a register fragment or a view of memory, which may change
        without a store that names it, nor an element of one."""
        if isinstance(node, ast.Name):
            return not self.spelled((node.id,)) & self.changing
        if isinstance(node, ast.Attribute):
            if node.attr == "iterator":
                # (of a register fragment it points to what may change)
                return ast.unparse(node.value) in self.tensors
            # A name bound again has another number, an element has not.
            root = (call_path_str(node) or "").split(".")[0]
            return root in _MODULES or bool(root) and node.attr in _FIELDS
        if isinstance(node, ast.Subscript):
            return _reads_fixed(node) and self.is_fixed(node.slice)
        if isinstance(node, _OPERATIONS):
            parts = [
                each
                for each in ast.iter_child_nodes(node)
                if isinstance(each, ast.expr)
            ]
        elif isinstance(node, ast.Call):
            if not (
                call_path_str(node.func) == PERSISTENT_BRANCH_VEC_LOAD
                or is_store_call(node)
                or _is_proven_relocatable_call(
                    node, allow_load=True, allow_reduction=True
                )
            ):
                return False
            parts = [*node.args, *(keyword.value for keyword in node.keywords)]
            if isinstance(node.func, ast.Attribute):
                parts.append(node.func if self.is_fixed(node.func) else node.func.value)
        else:
            return isinstance(node, ast.Constant)
        return all(map(self.is_fixed, parts))

    def stores_fixed(self, stmt: ast.stmt) -> bool:
        """Whether the store ``stmt``, or one under a guard (``if mask:
        <store>``), reads such values alone."""
        if isinstance(stmt, ast.If):
            return self.is_fixed(stmt.test) and all(
                map(self.stores_fixed, (*stmt.body, *stmt.orelse))
            )
        return isinstance(stmt, ast.Pass) or (
            isinstance(stmt, ast.Expr) and self.is_fixed(stmt.value)
        )

    def is_value(self, stmt: ast.stmt) -> bool:
        """A name bound to a load or to a pure value (``is_fixed``)."""
        return (
            assigned_name(stmt) is not None
            and all(
                call_path_str(call.func) == PERSISTENT_BRANCH_VEC_LOAD
                or _is_proven_relocatable_call(call, allow_load=True)
                for call in _calls(stmt)
            )
            and self.is_fixed(cast("ast.Assign", stmt).value)
        )

    def _in_registers(self, container: ast.expr) -> bool:
        return isinstance(container, ast.Name) and bool(
            self.spelled((container.id,)) & self.registers
        )

    def _address(self, pointer: ast.AST) -> _Roots:
        return _address_roots(pointer, self.tensors)

    def _loaded(self, call: ast.Call) -> _Roots:
        path = call_path_str(call.func)
        if path == PERSISTENT_BRANCH_VEC_LOAD:
            return self._address(call.args[4])
        if path == _FOLD_DOT_HELPER:
            # (its two operands, each a pointer and a step)
            left, right = self._address(call.args[0]), self._address(call.args[2])
            return None if left is None or right is None else left | right
        access = match_packet_access(call)
        return None if access is None else self._address(access.pointer)

    def loads(self, stmt: ast.stmt) -> list[_Roots]:
        """The tensors ``stmt`` loads, a store's operands included, None for any
        (a pointer or a view held in a name)."""
        found = [
            self._loaded(call)
            for call in _calls(stmt)
            if not is_store_call(call) and _is_load(call)
        ]
        views = itertools.filterfalse(self._in_registers, _read_containers(stmt))
        return [*found, *(None for _ in views)]

    def writes(self, stmt: ast.stmt) -> list[_Roots]:
        """The tensors ``stmt`` writes, None for any."""
        found = [
            roots
            for call in _calls(stmt)
            if (roots := call_write_roots(call, self._address)) != frozenset()
        ]
        views = itertools.filterfalse(self._in_registers, _written_containers(stmt))
        return [*found, *(None for _ in views)]

    def may_alias(self, left: _Roots, right: _Roots) -> bool:
        return tensor_roots_may_alias(left, right, self.disjoint)

    def lanes_apart(self, sweep: ast.For, stmt: ast.stmt, load: _Roots) -> bool:
        """Whether no store of ``sweep`` reaches what ``stmt`` loads in a later
        lane: ``x = <load p + lane>;  <store p + lane>`` updates in place."""
        return self._fuser._consumer_store_preserves_snapshot(
            sweep, sweep.body, sweep.body.index(stmt), cast("ast.Assign", stmt), load
        )


class _Numbering:
    """Numbers for the values of names, in statement order: one number, one
    value in the same lane.  Names the final rename merges are one name."""

    def __init__(self, memory: _Memory) -> None:
        self.memory = memory
        self.spelled = memory.spelled
        self.env: dict[str, int] = {}
        self.writes: list[_Roots] = []
        self._numbers: dict[object, int] = {}
        # The numbers whose value may differ between the lanes.
        self._varying: set[int] = set()

    def _number(self, key: object, *, varying: bool) -> int:
        number = self._numbers.setdefault(key, len(self._numbers))
        if varying:
            self._varying.add(number)
        return number

    def forget(self, names: Iterable[str], *, varying: bool) -> None:
        for name in self.spelled(names):
            self.env[name] = self._number(object(), varying=varying)

    def enter(self, sweep: ast.For, carried: Iterable[str]) -> None:
        self.env[cast("ast.Name", sweep.target).id] = self._number("lane", varying=True)
        self.forget(carried, varying=True)

    def leave(self, bound: Iterable[str]) -> None:
        """After a sweep a name it binds holds the last lane's value, which is
        every lane's only where the lanes agree."""
        self.forget(
            (name for name in self.spelled(bound) if self.env[name] in self._varying),
            varying=False,
        )

    def run(
        self,
        stmt: ast.stmt,
        sweep: ast.For | None = None,
        stored: Collection[_Roots] = (),
    ) -> int | None:
        """The number ``stmt``, of the body of ``sweep``, which writes
        ``stored``, or around the sweeps, binds to its name, None where it is
        no value."""
        writes = self.memory.writes(stmt)
        if writes or not self.memory.is_value(stmt):
            self.writes.extend(writes)
            self.forget(bound_names(stmt), varying=sweep is not None)
            return None
        assert isinstance(stmt, ast.Assign)
        loads = self.memory.loads(stmt)
        # Loads of what the lanes before this one stored.
        crossed = {
            load
            for load in loads
            if any(self.memory.may_alias(write, load) for write in stored)
        }
        if crossed and not (
            sweep is not None
            and len(crossed) == 1
            # (that proof is about the stores whose tensor is known)
            and None not in stored
            and self.memory.lanes_apart(sweep, stmt, *crossed)
        ):
            self.forget(bound_names(stmt), varying=True)
            return self._number(object(), varying=True)
        # A load reads memory as the writes before it left it.
        epochs = tuple(
            sum(self.memory.may_alias(write, load) for write in self.writes)
            for load in loads
        )
        operands = tuple(
            (name, self.env.get(name, name))
            for name in sorted(self.spelled(names_read(stmt.value)))
        )
        number = self._number(
            (ast.unparse(stmt.value), operands, epochs),
            varying=any(each in self._varying for _, each in operands),
        )
        for name in self.spelled(bound_names(stmt)):
            self.env[name] = number
        return number


class _Statement(NamedTuple):
    """A sweep's statement, the name it binds and what it reads.  ``value``:
    the name holds one value throughout the sweeps."""

    node: ast.stmt
    name: str | None
    reads: frozenset[str]
    value: bool


class _Store(NamedTuple):
    """A store the last sweep may give up: the statements of that sweep it
    needs, itself last, the names it reads through them, and the first sweep
    that has those."""

    statements: list[_Statement]
    reads: frozenset[str]
    first: int


class _Row:
    """The sweeps ``stmts[i] for i in at`` over one row, ``lanes`` elements of
    a thread each."""

    def __init__(
        self,
        stmts: list[ast.stmt],
        at: Sequence[int],
        memory: _Memory,
        lanes: int,
    ) -> None:
        self.stmts = stmts
        self.at = at
        self.memory = memory
        self.lanes = lanes
        self.region = stmts[at[0] : at[-1] + 1]
        self.loops = [stmt for i in at if isinstance(stmt := stmts[i], ast.For)]
        self.bound = {
            name
            for loop in self.loops
            for inner in loop.body
            for name in bound_names(inner)
        }
        # Where the statements around the sweeps bind each name, and the names
        # they read that hold what they held ahead of the row.
        self.around: dict[str, list[int]] = {}
        self.outer: set[str] = set()
        self.sweeps = self._sweeps()
        self.addresses = self._addresses()
        self.packed = set().union(*map(_packs_elements, self.loops))
        # The sweeps that hand nothing on.
        self.keeps = [
            _merges_loads(loop)
            or any(
                stmt.name is not None and id(stmt.node) in self.packed for stmt in each
            )
            for loop, each in zip(self.loops, self.sweeps, strict=True)
        ]
        # The first sweep that computes each value, of those that hand any on.
        self.homes: dict[str, int] = {}
        self.bodies = [
            [
                stmt
                for stmt in sweep
                if not stmt.value
                or stmt.name in self.addresses
                or (self.keeps[index] and stmt.name not in self.homes)
                or self.homes.setdefault(stmt.name or "", index) == index
            ]
            for index, sweep in enumerate(self.sweeps)
        ]

    def _sweeps(self) -> list[list[_Statement]]:
        numbering = _Numbering(self.memory)
        numbers: dict[str, set[int | None]] = {}
        for position in range(self.at[0], self.at[-1] + 1):
            stmt = self.stmts[position]
            if position not in self.at:
                self.outer |= numbering.spelled(names_read(stmt)) - numbering.env.keys()
                number = numbering.run(stmt)
                for name in numbering.spelled(bound_names(stmt)):
                    numbers.setdefault(name, set()).add(number)
                    self.around.setdefault(name, []).append(position)
                continue
            assert isinstance(stmt, ast.For)
            # What a lane finds in the names it reads first: what the lane
            # before left (``s = s + x``), or a sweep or a statement before.
            found: set[str] = set()
            bound = {cast("ast.Name", stmt.target).id}
            for inner in stmt.body:
                found |= numbering.spelled(names_read(inner)) - bound
                bound |= bound_names(inner)
            numbering.enter(stmt, found & bound)
            for name in found & self.bound:
                numbers.setdefault(name, set()).add(numbering.env.get(name))
            stored = {
                roots for inner in stmt.body for roots in self.memory.writes(inner)
            }
            seen: set[str] = set()
            for inner in stmt.body:
                number = numbering.run(inner, stmt, stored)
                for name in bound_names(inner):
                    value = None if name in seen else number
                    numbers.setdefault(name, set()).add(value)
                    seen.add(name)
            numbering.leave(bound)
        return [
            [
                _Statement(
                    inner,
                    name := assigned_name(inner),
                    frozenset(numbering.spelled(names_read(inner))),
                    name is not None
                    and None not in numbers[name]
                    and len(numbers[name]) == 1,
                )
                for inner in loop.body
            ]
            for loop in self.loops
        ]

    def _addresses(self) -> set[str]:
        """The names of constants and of what addresses and masks compute."""
        found: set[str] = set()
        needed: set[str] = set()
        for stmt in reversed([stmt for sweep in self.sweeps for stmt in sweep]):
            if stmt.name is None:
                if isinstance(stmt.node, ast.If):
                    needed |= names_read(stmt.node.test)
                for call in _calls(stmt.node):
                    if is_store_call(call) and (pointer := store_pointer(call)):
                        needed |= names_read(pointer)
                continue
            assert isinstance(stmt.node, ast.Assign)
            if any(map(_is_load, _calls(stmt.node))):
                needed |= stmt.reads
            elif stmt.name in needed or isinstance(stmt.node.value, ast.Constant):
                found.add(stmt.name)
                needed |= stmt.reads
        return found

    def move_stores(self) -> None:
        """Move the last sweep's stores to ``_store_sweeps``.  What a store
        computes for itself moves with it, in the last sweep's order, and a
        statement left behind that reads it too takes it from the list of its
        new sweep, which must hand values on.  An address is computed again
        in the new sweep, after the values it reads:

            i = <load p>;  j = i + base;  <store b at j>

        Nothing moves where the last sweep would still take nearly as many values
        from the others (``_MIN_FREED_REGISTERS``): with ``d = a * a;  <store d +
        b>;  c = d - a`` there, ``b`` leaves its lists and ``d`` comes in its
        place."""
        final = len(self.at) - 1
        stores = self._stores()
        levels = _store_sweeps(stores, self._lives(stores), final)
        levels = [final if self.keeps[level] else level for level in levels]
        if min(levels, default=final) == final:
            return
        before = self.homes, self.bodies
        taken = len(self._plan()[final][0])
        self.homes, self.bodies = dict(self.homes), list(map(list, self.bodies))
        sweep = {id(stmt.node): final for stmt in self.bodies[final]}
        copies: dict[int, set[int]] = {}
        for store, level in zip(stores, levels, strict=True):
            for stmt in store.statements:
                if stmt.name not in self.addresses:
                    sweep[id(stmt.node)] = min(sweep[id(stmt.node)], level)
                elif level < final:
                    copies.setdefault(id(stmt.node), set()).add(level)
        last, self.bodies[final] = self.bodies[final], []
        for stmt in last:
            for level in copies.get(id(stmt.node), ()):
                if all(each.name != stmt.name for each in self.bodies[level]):
                    copy = stmt._replace(node=deep_clone(stmt.node))
                    self.bodies[level].append(copy)
            level = sweep[id(stmt.node)]
            self.bodies[level].append(stmt)
            if stmt.name in self.homes:
                self.homes[stmt.name] = min(self.homes[stmt.name], level)
        freed = taken - len(self._plan()[final][0])
        if freed * self.lanes < _MIN_FREED_REGISTERS:
            self.homes, self.bodies = before

    def _stores(self) -> list[_Store]:
        final = len(self.at) - 1
        body = self.bodies[final]
        if any(
            call_path_str(call.func) == "cute.arch.sync_threads"
            for stmt in self.region
            for call in _calls(stmt)
        ):
            return []
        loads = [roots for stmt in self.region for roots in self.memory.loads(stmt)]
        writes = [roots for stmt in self.region for roots in self.memory.writes(stmt)]
        defined = {stmt.name for stmt in body}
        stores: list[_Store] = []
        for stmt in body:
            written = self.memory.writes(stmt.node)
            if (
                stmt.name is not None
                or len(written) != 1
                or bound_names(stmt.node)
                or not self.memory.stores_fixed(stmt.node)
                or id(stmt.node) in self.packed
            ):
                continue
            needs = _closure(body, [stmt])
            statements = [each for each in body if id(each.node) in needs]
            reads = {name for each in statements for name in each.reads} - defined
            if (
                all(
                    each.value
                    and (each.name in self.homes or each.name in self.addresses)
                    and each.name not in self.outer
                    for each in statements
                    if each is not stmt
                )
                and not any(self.memory.may_alias(written[0], load) for load in loads)
                # Its own write alone.
                and sum(self.memory.may_alias(written[0], other) for other in writes)
                == 1
                and not any(
                    self.memory.may_alias(load, write)
                    for each in statements
                    for load in self.memory.loads(each.node)
                    for write in writes
                )
                and (first := self._first_sweep(reads)) is not None
                and first < final
            ):
                stores.append(_Store(statements, frozenset(reads), first))
        return stores

    def _first_sweep(self, names: Iterable[str]) -> int | None:
        """The first sweep that may read ``names``; None where a name does
        not hold one value from there to the last sweep."""
        first = 0
        for name in names:
            around = self.around.get(name, [])
            if name in self.homes:
                first = max(first, self.homes[name])
            elif len(around) + (name in self.bound) > 1:
                return None
            elif around:
                first = max(first, sum(each < around[0] for each in self.at))
            elif name in self.bound:
                return None
        return first

    def _lives(self, stores: list[_Store]) -> dict[str, int]:
        """For each name, the last sweep in which a statement reads it that does
        not move with ``stores``, one for the code after the row included.  Of a
        value that moves, the last sweep reads the list alone, not what the value
        is computed from."""
        final = len(self.at) - 1
        moving = {
            id(stmt.node)
            for store in stores
            for stmt in store.statements
            # (an address is computed in both sweeps)
            if stmt.name not in self.addresses
        }
        staying = [stmt for stmt in self.bodies[final] if id(stmt.node) not in moving]
        read = _closure(staying, self._kept(staying))
        return {
            name: index
            for index, body in enumerate(self.bodies)
            for stmt in body
            if index < final or id(stmt.node) in read
            for name in stmt.reads
        }

    def _kept(self, body: list[_Statement]) -> list[_Statement]:
        """The statements of a sweep but the addresses, which it computes only
        for others."""
        return [
            stmt for stmt in body if not stmt.value or stmt.name not in self.addresses
        ]

    def _plan(self) -> list[tuple[list[str], list[_Statement]]]:
        """What ``write`` makes of each sweep: the values it takes from the lists
        of earlier ones, and its statements."""
        plan: list[tuple[list[str], list[_Statement]]] = []
        written: set[str | None] = set()
        for index, body in enumerate(self.bodies):
            used = _closure(body, self._kept(body))
            # Not an address the sweep no longer computes with, whose name an
            # earlier sweep left as this one would.
            kept = [
                stmt
                for stmt in body
                if id(stmt.node) in used or stmt.name not in written
            ]
            written |= {stmt.name for stmt in kept} & self.addresses
            reads = {name for stmt in kept for name in stmt.reads}
            bound = {stmt.name for stmt in self.sweeps[index]}
            fetches = [
                name
                for name, home in self.homes.items()
                if name in reads
                and home < index
                and (
                    name in bound
                    or min(self.around.get(name, self.at[-1:])) >= self.at[index]
                )
            ]
            plan.append((fetches, kept))
        return plan

    def changed(self) -> bool:
        """Whether a sweep takes a value of another one, or a store moved."""
        return any(
            [stmt.node for stmt in body] != [stmt.node for stmt in sweep]
            for body, sweep in zip(self.bodies, self.sweeps, strict=True)
        )

    def write(self, taken: set[str]) -> None:
        """Write the sweeps back, a list for each value of another sweep."""
        plan = self._plan()
        lists: dict[str, str] = {}
        for name in dict.fromkeys(name for fetches, _ in plan for name in fetches):
            fresh = f"{SWEEP_LIST_PREFIX}{name}"
            while fresh in taken:
                fresh += "_"
            taken.add(fresh)
            self.memory.changing.add(fresh)
            self.memory.registers.add(fresh)
            lists[name] = fresh
        starts: list[list[ast.stmt]] = []
        for index, (loop, (fetches, body)) in enumerate(
            zip(self.loops, plan, strict=True)
        ):
            assert isinstance(loop.target, ast.Name)
            loop.body = [
                statement_from_string(f"{name} = {lists[name]}[{loop.target.id}]")
                for name in fetches
            ]
            starts.append([])
            for stmt in body:
                loop.body.append(stmt.node)
                if stmt.name in lists and self.homes[stmt.name] == index:
                    name = lists[stmt.name]
                    loop.body.append(
                        statement_from_string(f"{name}.append({stmt.name})")
                    )
                    starts[-1].append(statement_from_string(f"{name} = []"))
        for position, start in reversed(list(zip(self.at, starts, strict=True))):
            loop = self.stmts[position]
            assert isinstance(loop, ast.For)
            self.stmts[position : position + 1] = [*start, *([loop] * bool(loop.body))]


def _closure(body: list[_Statement], roots: list[_Statement]) -> set[int]:
    """``roots`` and the statements of ``body`` they need, by node id."""
    defined = {stmt.name: stmt for stmt in body if stmt.name is not None}
    found: set[int] = set()
    stack = list(roots)
    while stack:
        stmt = stack.pop()
        if id(stmt.node) not in found:
            found.add(id(stmt.node))
            stack.extend(defined[name] for name in stmt.reads if name in defined)
    return found


def _store_sweeps(stores: list[_Store], lives: dict[str, int], final: int) -> list[int]:
    """The sweep of each store: the first that has its operands, or a later
    one until which each of its operands lives anyway, for another reader
    (``lives``) or for another store.  (The operands of a value that two stores
    need count for both, although only the earlier sweep computes it.)"""
    levels = [store.first for store in stores]
    changed = True
    while changed:
        changed = False
        for index, store in enumerate(stores):
            others = [
                dict.fromkeys(other.reads, levels[each])
                for each, other in enumerate(stores)
                if each != index
            ]
            level = min(
                (
                    max(live.get(name, 0) for live in (lives, *others))
                    for name in store.reads
                    if name in lives or any(name in other for other in others)
                ),
                default=store.first,
            )
            if min(level, final) > levels[index]:
                levels[index] = min(level, final)
                changed = True
    return levels


def carry_unrolled_sweeps(
    body: list[ast.stmt],
    *,
    held: Callable[[ast.For], bool],
    tensors: Collection[str],
    disjoint: Collection[frozenset[str]],
    strides: Mapping[tuple[str, int], int],
    renames: Mapping[str, str],
) -> None:
    """Rewrite, in place, the sweeps of ``body`` over the rows that ``held``
    keeps in registers (the module docstring).  ``disjoint`` holds the pairs
    of ``tensors`` proven apart and ``strides`` their known strides; a row with
    a sweep that binds a name the final rename merges with another
    (``renames``) stays as it is."""
    memory = _Memory(body, tensors, disjoint, strides, renames)
    merged = nontrivial_rename_names(renames)
    taken = set(tensors) | {
        node.id
        for stmt in body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name)
    }
    for stmts in statement_lists(body):
        rows: dict[tuple[str, int], list[ast.For]] = {}
        for stmt in stmts:
            # From lane 0 up in steps of one, as the lists are filled and read.
            extent = loop_extent(stmt, kinds=("constexpr",))
            if extent is not None and held(cast("ast.For", stmt)):
                loop = cast("ast.For", stmt)
                key = (cast("ast.Name", loop.target).id, extent)
                rows.setdefault(key, []).append(loop)
        for (_, lanes), loops in rows.items():
            if (
                len(loops) < 2
                or any(
                    isinstance(node, (ast.For, ast.While, ast.Break, ast.Continue))
                    for loop in loops
                    for inner in loop.body
                    for node in ast.walk(inner)
                )
                or any(bound_names(loop) & merged for loop in loops)
            ):
                continue
            # (a row before this one moved the statements)
            where = {id(stmt): index for index, stmt in enumerate(stmts)}
            row = _Row(stmts, [where[id(loop)] for loop in loops], memory, lanes)
            row.move_stores()
            if row.changed():
                row.write(taken)
