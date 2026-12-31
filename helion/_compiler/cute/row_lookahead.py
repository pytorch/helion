"""Staged lookahead of a kernel's row loop (``cute_row_lookahead_stages``).

Role: kernel-definition pass under ``cute_row_lookahead_stages=1`` (absent or
0: the pass does not run), after every pass that rewrites a load and before
the backend's shared-memory check (``KERNEL_DEF_PASSES``).

A persistent kernel whose program walks rows in a loop of its own
(``for visit in hl.grid(visits)`` inside the tile loop) reads each row's
packets at the top of the trip and then waits for them: nothing it reads for
the next row is in flight while it reduces and stores this one.  Under the
key each thread copies the next trip's packets into shared memory while it
works on this trip, one stage ahead, as a hand-written persistent kernel
does with ``cp.async``::

    _row_lookahead_smem = cute.arch.alloc_smem(cutlass.Uint8, 57344, alignment=16)
    _row_lookahead_slots = cutlass.Int32(_row_lookahead_smem.toint()) + (
        TID
    ) * cutlass.Int32(16)
    _cute_row_slot_copy16_evict_first(
        _row_lookahead_slots + cutlass.Int32(0), ADDR_0(start)
    )
    ...  # one copy per staged packet
    cute.arch.cp_async_commit_group()
    for v in range(cutlass.Int32(start), cutlass.Int32(stop)):
        cute.arch.cp_async_wait_group(0)
        ...
        x_0 = _cute_row_slot_load16(_row_lookahead_slots + cutlass.Int32(0), VT)
        ...  # each packet load reads its slot
        if cutlass.Int32(v) + cutlass.Int32(step) < cutlass.Int32(stop):
            _cute_row_slot_copy16_evict_first(
                _row_lookahead_slots + cutlass.Int32(0), ADDR_0(v + step)
            )
            ...
        cute.arch.cp_async_commit_group()
        ...  # the rest of the trip, unchanged

``TID`` is the thread's linear index in its CTA (``T`` threads): slot ``j``
of thread ``t`` is the 16 bytes at ``(j * T + t) * 16`` of the buffer, so a
warp's copies and reads of one slot are 512 contiguous bytes.  ``ADDR_j(e)``
is the address of the ``j``-th staged load with the loop index replaced by
``e`` (the loop body's own definitions of the names it reads inlined).

A copy (``cp.async.cg``) bypasses L1 and takes the L2 policy of the load it
replaces, as the staged loads' table has it (``STAGED_LOAD_L2_HINTS``):
evict-first for a ``nc_l2_first``, ``l1_l2_first`` or streaming packet,
evict-last for an ``l2_last`` or ``l1_l2_last`` one, none for a packet with
an L1 priority alone or no hint.  The policy rides the fixed descriptors
where they are validated (SM103 with CUDA 13) and the launcher can verify
the hinted ``cp.async`` encoding (``cutedsl_compat.hinted_cp_async_available``;
the kernel then declares the ``hinted_cp_async`` SASS check); elsewhere the
copy is plain.  A hint changes no value.

Soundness: the rewritten loop reads, in every trip, exactly the bytes the
original loads read.

* Each thread copies only into its own slots and reads only its own slots:
  no thread touches another thread's bytes, so no barrier is needed and the
  CTA-wide code around the loop (block reductions, their barriers) is
  unaffected.  Nothing else reads or writes the buffer: it is a fresh
  allocation named nowhere else.
* Write after read: in trip ``i`` the thread reads slot ``j`` before it
  issues, later in its program order, the copy of trip ``i + 1`` into slot
  ``j``.  Both are inline assembly with side effects, which the compiler
  keeps in program order.
* Read after write: the copies of trip ``i + 1`` are committed in trip ``i``
  (those of the first trip before the loop), and trip ``i + 1`` starts with
  ``cp.async.wait_group 0``, which returns once every committed group of the
  thread has landed in shared memory, before any read of a slot.
* The value: the copy of trip ``i + 1`` reads the address the load of trip
  ``i + 1`` would read, computed from the same loop index and from values
  that the loop never changes.  The source tensors are read-only for the
  kernel's whole life (no store or atomic of the kernel may write them or a
  tensor that may share memory with them), so the bytes at that address are
  the same when the copy reads them as when the load would have: the staged
  value is bit-identical to the direct load's.
* No new access: a copy is issued only for a trip the loop runs (the first
  trip's before the loop, which runs at least once, and trip ``i + 1``'s
  under ``i + step < stop``); the loop leaves nothing in flight (its last
  trip waits for the last copies and issues none), and the code after the
  loop, a tail visit of separately built views among it, keeps its loads.

What the pass requires, each refusal an ``InvalidConfig`` that names it (the
key's config-level conditions, a target with ``cp.async``, no matmul, a flat
``pid_type``, no explicit ``hl.pdl_*`` marker and a launch bound of at least
two CTAs per SM, are checked when the config is normalized,
``row_lookahead_config.row_lookahead_config_refusal``):

* the loop: exactly one top-level ``for`` statement of the kernel that reads
  a packet at an address that changes from trip to trip, over
  ``range(start, stop[, step])`` with static integer bounds of the ``Int32``
  type the next trip's index is computed in, a positive step, at least one
  trip and a last trip whose sum with the step still fits ``Int32`` (the
  guard of the next trip's copies adds them), without ``break``,
  ``continue`` or ``return``, in a kernel with
  no programmatic-dependent-launch wait (``cute_pdl``), no other
  ``cp.async`` and a launch block of known size;
* each such packet: a 16-byte packet load (``cute.arch.load`` with no
  keyword but a cache hint, or the L2-policy and noncoherent helpers) that
  is the value of an
  unconditional statement of the loop body (no masked packet, no packet in a
  branch or a nested loop), at ``T.iterator`` plus terms that are affine in
  the loop index: integer literals, constexpr names, the kernel's scalar
  arguments, the thread and block indices, ``T``'s layout strides and
  extents, names bound once to such expressions before the loop or, in the
  loop body, before the load, and sums, differences and products of these
  in which no product multiplies two terms that depend on the loop index
  (divisions and remainders only of terms that do not).  A value loaded from
  memory, a carried value, or a name bound twice is none of these;
* the tensors: read-only for the whole kernel (above), which the effects
  proof shows only when every call and subscript store of the kernel names
  the tensors it may write;
* the buffer (packets x threads x 16 bytes): it must fit beside what the
  kernel already allocates in one CTA (``smem_footprint``'s upper bound and
  its padding, against the per-block maximum), and the declared CTAs per SM
  (``cute_min_blocks_per_mp``) must still fit an SM with that footprint, the
  system's reservation per CTA and the slack the spread pad keeps for the
  allocations the footprint does not model, so the buffer never lowers the
  occupancy the config asked for.

The loop's other loads stay as they are: element loads, and packets at an
address the loop does not change (an operand every trip reads again).

One stage: each thread holds one trip's packets in shared memory.  A second
stage would double the buffer (28 packets a thread on 128 threads would take
114,688 bytes per CTA, and two such CTAs no longer fit an SM beside their
other allocations) and needs a ring of slot sets with a wait depth per trip,
so it is not offered.
"""

from __future__ import annotations

import ast
import dataclasses
from typing import TYPE_CHECKING
from typing import NoReturn
from typing import cast

from ... import exc
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..source_location import SyntheticLocation
from ._ast_pass_utils import call_path
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import name_assignment
from ._ast_pass_utils import tensor_roots_may_alias
from .autotune.config_keys import ROW_LOOKAHEAD_KEY
from .cache_hint_forms import STAGED_LOAD_L2_HINTS
from .cache_policy_loads import PACKET_LOAD_HELPERS
from .one_trip_packets import _stored_names
from .one_trip_packets import _writes
from .packet_access import match_packet_access
from .pdl_release import SMEM_RESERVED_PER_CTA
from .pdl_release import SPREAD_SLACK_PER_CTA
from .share_row_invariant_operands import _REGISTER_CALLS
from .smem_footprint import _CUTLASS_TYPE_BYTES
from .thread_budget import linear_thread_index

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping


# The bytes of one slot: one ``cp.async.cg`` copy, one ``ld.shared.v4.b32``.
SLOT_BYTES = 16
SMEM_NAME = "_row_lookahead_smem"
SLOTS_NAME = "_row_lookahead_slots"
# The largest ``Int32``: the next trip's index and its guard are ``Int32``.
_INT32_MAX = 2**31 - 1
# The device helpers (``row_lookahead_runtime``) by generated-code name.
SLOT_LOAD = "_cute_row_slot_load16"
SLOT_COPY = "_cute_row_slot_copy16"
SLOT_COPY_BY_POLICY = {
    "evict_first": "_cute_row_slot_copy16_evict_first",
    "evict_last": "_cute_row_slot_copy16_evict_last",
}
# The 16-byte L2-policy and noncoherent packet helpers, by generated-code name,
# with the L2 policy their copy takes.
_HINTED_POLICIES = {
    helper.name: STAGED_LOAD_L2_HINTS[helper.family]
    for helper in PACKET_LOAD_HELPERS
    if helper.packet_bytes == SLOT_BYTES and helper.family in STAGED_LOAD_L2_HINTS
}
# Calls that write no memory besides those ``call_write_roots`` clears: the
# packed calls of paired lanes and every load helper generated code binds (the
# element-load hints and predicated loads read memory only).
_NO_WRITE_CALLS = _REGISTER_CALLS | frozenset(
    helper.name for helper in PACKET_LOAD_HELPERS
)
_INTEGER_CASTS = frozenset(
    {
        ("cutlass", "Int32"),
        ("cutlass", "Int64"),
        ("cutlass", "Uint32"),
        ("cutlass", "Uint64"),
    }
)
_LAUNCH_COORDINATES = frozenset(
    {("cute", "arch", "thread_idx"), ("cute", "arch", "block_idx")}
)
# Operators an index may apply to terms that do not depend on the loop index
# (the program-id decomposition divides the block index); a term that does
# takes sums, differences and products by such terms only.
_INVARIANT_OPERATORS = (
    ast.FloorDiv,
    ast.Mod,
    ast.LShift,
    ast.RShift,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
)
_DYNAMIC_RANGES = frozenset({("range",), ("cutlass", "range")})


def _refuse(requirement: str) -> NoReturn:
    raise exc.InvalidConfig(f"{ROW_LOOKAHEAD_KEY}=1 requires {requirement}")


class _NotAffine(Exception):
    """An index term outside the affine grammar (the message says which)."""


@dataclasses.dataclass(frozen=True)
class _Staged:
    """One packet load of the loop that reads its slot instead."""

    index: int  # position of its statement in the loop body
    statement: ast.Assign
    pointer: ast.expr
    vector_type: ast.expr
    policy: str | None  # the L2 policy of its copy ("evict_first" / "evict_last")


def _strip_casts(node: ast.expr) -> ast.expr:
    while (
        isinstance(node, ast.Call)
        and call_path(node.func) in _INTEGER_CASTS
        and len(node.args) == 1
        and not node.keywords
    ):
        node = node.args[0]
    return node


def _static_int(node: ast.expr, constexpr_values: Mapping[str, int]) -> int | None:
    node = _strip_casts(node)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and (value := _static_int(node.operand, constexpr_values)) is not None
    ):
        return -value
    if isinstance(node, ast.Name):
        return constexpr_values.get(node.id)
    return None


def _int32_bound(node: ast.expr) -> bool:
    """Whether a loop bound is a bare integer or ``cutlass.Int32`` of one: the
    loop index is then an ``Int32``, the type the next trip's index and its
    guard are computed in, so a copy's address takes the arithmetic of the
    load it replaces at that trip."""
    while (
        isinstance(node, ast.Call)
        and call_path(node.func) == ("cutlass", "Int32")
        and len(node.args) == 1
        and not node.keywords
    ):
        node = node.args[0]
    return not isinstance(node, ast.Call)


def _static_range(
    loop: ast.For, constexpr_values: Mapping[str, int]
) -> tuple[int, int, int] | None:
    """``(start, stop, step)`` of ``for v in range(...)`` (or ``cutlass.range``)
    with static ``Int32`` integer bounds, else None."""
    call = loop.iter
    if (
        not isinstance(call, ast.Call)
        or call_path(call.func) not in _DYNAMIC_RANGES
        or call.keywords
        or not 1 <= len(call.args) <= 3
        or not all(_int32_bound(arg) for arg in call.args)
    ):
        return None
    values = [_static_int(arg, constexpr_values) for arg in call.args]
    if any(value is None for value in values):
        return None
    bounds = [value for value in values if value is not None]
    if len(bounds) == 1:
        return 0, bounds[0], 1
    if len(bounds) == 2:
        return bounds[0], bounds[1], 1
    return bounds[0], bounds[1], bounds[2]


def _launch_coordinate(node: ast.AST) -> bool:
    """``cute.arch.thread_idx()[k]`` or ``cute.arch.block_idx()[k]``."""
    return (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Call)
        and call_path(node.value.func) in _LAUNCH_COORDINATES
        and not node.value.args
        and not node.value.keywords
        and isinstance(node.slice, ast.Constant)
        and node.slice.value in (0, 1, 2)
    )


def _layout_extent(node: ast.AST, tensors: Collection[str]) -> bool:
    """``T.layout.stride[k]`` or ``T.layout.shape[k]`` of a tensor argument."""
    return (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and type(node.slice.value) is int
        and isinstance(node.value, ast.Attribute)
        and node.value.attr in ("stride", "shape")
        and isinstance(node.value.value, ast.Attribute)
        and node.value.value.attr == "layout"
        and isinstance(node.value.value.value, ast.Name)
        and node.value.value.value.id in tensors
    )


def _terms(node: ast.expr) -> list[ast.expr]:
    """The operands of a chain of additions."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [*_terms(node.left), *_terms(node.right)]
    return [node]


class _Index:
    """The affine grammar of a staged packet's address terms, and their
    rewrite at another trip.

    ``loop_definitions`` maps the names the loop body binds once, at its top
    level, to ``(position, value)``; ``outer_definitions`` the names the
    kernel binds once outside the loop to their values.  A name the loop
    body binds any other way, or reads before binding, is no index."""

    def __init__(
        self,
        *,
        loop_var: str,
        loop_definitions: Mapping[str, tuple[int, ast.expr]],
        outer_definitions: Mapping[str, ast.expr],
        fixed_names: Collection[str],
        tensors: Collection[str],
    ) -> None:
        self.loop_var = loop_var
        self.loop_definitions = loop_definitions
        self.outer_definitions = outer_definitions
        self.fixed_names = fixed_names
        self.tensors = tensors

    def varies(
        self, node: ast.expr, before: int, seen: frozenset[str] = frozenset()
    ) -> bool:
        """Whether ``node``, read at position ``before`` of the loop body,
        depends on the loop index; raises ``_NotAffine`` outside the grammar."""
        node = _strip_casts(node)
        if isinstance(node, ast.Constant):
            if type(node.value) is not int:
                raise _NotAffine(f"the constant {ast.unparse(node)}")
            return False
        if isinstance(node, ast.Name):
            name = node.id
            if name in seen:
                raise _NotAffine(f"the recursive definition of {name}")
            if name == self.loop_var:
                return True
            if name in self.loop_definitions:
                position, value = self.loop_definitions[name]
                if position >= before:
                    raise _NotAffine(f"{name}, bound in the loop after its use")
                return self.varies(value, position, seen | {name})
            if name in self.outer_definitions:
                # Bound before the loop, so fixed over it; its value has to be
                # a term of the grammar too (a loaded value is refused).
                if self.varies(self.outer_definitions[name], -1, seen | {name}):
                    raise _NotAffine(f"{name}, which reads the loop index")
                return False
            if name in self.fixed_names:
                return False
            raise _NotAffine(f"{name}, which is not an index fixed over the loop")
        if _launch_coordinate(node) or _layout_extent(node, self.tensors):
            return False
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return self.varies(node.operand, before, seen)
        if isinstance(node, ast.BinOp):
            left = self.varies(node.left, before, seen)
            right = self.varies(node.right, before, seen)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                return left or right
            if isinstance(node.op, ast.Mult):
                if left and right:
                    raise _NotAffine(f"the product {ast.unparse(node)}")
                return left or right
            if isinstance(node.op, _INVARIANT_OPERATORS):
                if left or right:
                    raise _NotAffine(f"{ast.unparse(node)} of the loop index")
                return False
        raise _NotAffine(f"the term {ast.unparse(node)}")

    def at(self, node: ast.expr, trip: ast.expr) -> ast.expr:
        """A copy of ``node`` with the loop index replaced by ``trip`` and the
        loop body's definitions inlined."""
        loop_var = self.loop_var
        definitions = self.loop_definitions

        class Inline(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.AST:
                if node.id == loop_var:
                    return deep_clone(trip)
                if node.id in definitions:
                    return self.visit(deep_clone(definitions[node.id][1]))
                return node

        return Inline().visit(deep_clone(node))


def _loop_packets(loop: ast.For) -> list[ast.Call]:
    """Every packet load call in the loop body, at any depth."""
    return [
        node
        for statement in loop.body
        for node in ast.walk(statement)
        if isinstance(node, ast.Call)
        and (access := match_packet_access(node)) is not None
        and access.is_vector
    ]


def _reads_loop_state(node: ast.AST, loop_names: Collection[str]) -> bool:
    return any(
        isinstance(child, ast.Name)
        and isinstance(child.ctx, ast.Load)
        and child.id in loop_names
        for child in ast.walk(node)
    )


def _loop_index(
    body: list[ast.stmt],
    position: int,
    stored: Mapping[str, int],
    fixed_names: Collection[str],
    tensors: Collection[str],
) -> _Index | None:
    """The address grammar of the loop at ``body[position]`` (None: its
    target is not a name): the loop body's names bound once, before their
    use, and the kernel's names bound once before the loop."""
    loop = body[position]
    assert isinstance(loop, ast.For)
    if not isinstance(loop.target, ast.Name):
        return None
    loop_stored = _stored_names(loop.body)
    loop_definitions = {}
    for i, statement in enumerate(loop.body):
        if (assignment := name_assignment(statement)) is not None:
            name, value = assignment
            if loop_stored[name] == 1 and stored[name] == 1:
                loop_definitions[name] = (i, value)
    outer_definitions = {}
    for statement in body[:position]:
        if (assignment := name_assignment(statement)) is not None:
            name, value = assignment
            if stored[name] == 1:
                outer_definitions[name] = value
    return _Index(
        loop_var=loop.target.id,
        loop_definitions=loop_definitions,
        outer_definitions=outer_definitions,
        fixed_names=fixed_names,
        tensors=tensors,
    )


def _packet_statement(call: ast.Call, loop: ast.For) -> ast.Assign | None:
    """The statement of the loop body (not of a branch or a nested loop)
    that binds one name to the packet ``call``, or None."""
    return next(
        (
            statement
            for statement in loop.body
            if isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and statement.value is call
        ),
        None,
    )


def _iterator_terms(terms: list[ast.expr], tensors: Collection[str]) -> list[ast.expr]:
    """The ``T.iterator`` terms of an address's ``terms``, of the tensors
    ``tensors``."""
    return [
        term
        for term in terms
        if isinstance(term, ast.Attribute)
        and term.attr == "iterator"
        and isinstance(term.value, ast.Name)
        and term.value.id in tensors
    ]


def _changes_address(call: ast.Call, loop: ast.For, index: _Index | None) -> bool:
    """Whether the packet ``call`` of ``loop`` may read another address in
    another trip: its address depends on the loop index, or the grammar
    cannot tell (a packet that is not the value of a top-level statement of
    the loop body, or an address outside the grammar), which the checks of
    the staged packets then refuse."""
    access = match_packet_access(call)
    statement = _packet_statement(call, loop)
    if index is None or access is None or statement is None:
        return True
    position = loop.body.index(statement)
    terms = _terms(access.pointer)
    bases = _iterator_terms(terms, index.tensors)
    if len(bases) != 1:
        return True
    try:
        return any(
            index.varies(term, position) for term in terms if term is not bases[0]
        )
    except _NotAffine:
        return True


def stage_row_lookahead(
    definition: ast.FunctionDef,
    *,
    thread_block_dims: tuple[int, int, int] | None,
    tensors: Collection[str],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    constexpr_values: Mapping[str, int],
    uniform_names: Collection[str],
    footprint: Callable[[ast.FunctionDef], tuple[int | None, int]],
    smem_budget: int,
    smem_per_sm: int,
    declared_blocks: int,
    hinted_copies: bool,
) -> bool:
    """Rewrite ``definition`` in place (see the module docstring) or raise
    ``InvalidConfig``; returns whether a copy carries an L2 policy (the
    kernel must then declare the hinted ``cp.async`` SASS check).

    ``tensors`` are the kernel's tensor arguments,
    ``proven_disjoint_tensor_pairs`` the pairs of them proven not to share
    memory, ``uniform_names`` its scalar arguments, ``footprint`` the upper
    bound (or None) and the alignment padding of the shared memory a kernel
    definition allocates, ``smem_budget`` the per-block maximum,
    ``smem_per_sm`` the shared memory of one SM, ``declared_blocks`` the
    config's ``cute_min_blocks_per_mp``, and ``hinted_copies`` whether a copy
    may carry the L2 policy of its load (validated descriptors and a SASS
    check the launcher can run)."""
    body = definition.body
    if thread_block_dims is None:
        _refuse(
            "a launch block of known size: each thread owns the slots at its "
            "linear index"
        )
    stored = _stored_names(body)
    fixed_names = {
        name for name in (*constexpr_values, *uniform_names) if stored[name] == 0
    }
    fixed_tensors = {tensor for tensor in tensors if stored[tensor] == 0}
    candidates = []
    for position, statement in enumerate(body):
        if not isinstance(statement, ast.For):
            continue
        loop_names = set(_stored_names(statement.body)) | (
            {statement.target.id} if isinstance(statement.target, ast.Name) else set()
        )
        loop_index = _loop_index(body, position, stored, fixed_names, fixed_tensors)
        # A packet whose address names the loop's state but not, through
        # it, the loop index reads one address in every trip: it stays a
        # load, as one whose address names nothing of the loop.
        varying = [
            call
            for call in _loop_packets(statement)
            if _reads_loop_state(call, loop_names)
            and _changes_address(call, statement, loop_index)
        ]
        if varying:
            candidates.append((position, statement, varying, loop_index))
    if not candidates:
        _refuse(
            "a top-level loop of the kernel that reads a 16-byte packet at an "
            "address that changes from trip to trip"
        )
    if len(candidates) > 1:
        _refuse(
            "exactly one top-level loop that reads packets at addresses that "
            f"change from trip to trip, not {len(candidates)}"
        )
    loop_position, loop, varying, loop_index = candidates[0]
    bounds = _static_range(loop, constexpr_values)
    if (
        not isinstance(loop.target, ast.Name)
        or loop_index is None
        or bounds is None
        or loop.orelse
    ):
        _refuse(
            "a runtime loop over range(start, stop[, step]) (or cutlass.range) "
            "with static integer bounds, bare or cutlass.Int32: the next trip's "
            "index is computed as an Int32"
        )
    start, stop, step = bounds
    loop_var = loop.target.id
    if step <= 0 or len(trips := range(start, stop, step)) < 1:
        _refuse("a loop with a positive step and at least one trip")
    if trips[-1] + step > _INT32_MAX:
        # A loop of one trip may end there (the CuTe loop drops its counter);
        # the guard would wrap and copy for a trip the loop does not run.
        _refuse(
            "a loop whose last trip plus its step fits an Int32: the guard of "
            f"the next trip's copies computes {trips[-1]} + {step} as an Int32"
        )
    for node in ast.walk(ast.Module(body=loop.body, type_ignores=[])):
        if isinstance(node, (ast.Break, ast.Continue, ast.Return)):
            _refuse(
                "a loop without early exits (break, continue or return): every "
                "trip reads its slots and issues the next trip's copies"
            )
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            _refuse("a loop without nested functions")
        if (
            isinstance(node, ast.Call)
            and (name := call_path_str(node.func)) is not None
            and "griddepcontrol_wait" in name
        ):
            _refuse(
                "a loop without a programmatic-dependent-launch wait: the "
                "first trip's copies are issued ahead of the loop"
            )
    for node in ast.walk(definition):
        if not isinstance(node, ast.Call) or (name := call_path_str(node.func)) is None:
            continue
        if "cp_async" in name or "copy_async" in name:
            _refuse(
                "a kernel without other cp.async copies: the wait at the top of "
                "each trip waits for every copy group of the thread"
            )
        if "griddepcontrol_wait" in name:
            # ``cute_pdl``'s wait at the kernel's entry: the effects proof
            # below takes it for a call that may write memory, and the spread
            # pad that comes with it is sized after the occupancy check.
            _refuse(
                "a kernel without a programmatic-dependent-launch wait "
                "(cute_pdl): the read-only proof takes no such wait, and a "
                "dependent launch's spread pad is sized after the occupancy check"
            )
    loop_stored = _stored_names(loop.body)
    if loop_stored[loop_var] or stored[loop_var] != 1:
        _refuse("a loop whose index the kernel binds only as the loop's target")
    index = loop_index
    top_level = {id(statement): i for i, statement in enumerate(loop.body)}
    staged: list[_Staged] = []
    for call in varying:
        access = match_packet_access(call)
        assert access is not None
        statement = _packet_statement(call, loop)
        if access.kind == "masked_packet":
            _refuse(
                "unmasked packets: a masked packet "
                f"({ast.unparse(call)[:120]}) may read nothing in some trips"
            )
        if statement is None:
            _refuse(
                "each packet the loop reads at a changing address to be the "
                "value of an unconditional statement of the loop body, not in a "
                f"branch or a nested loop ({ast.unparse(call)[:120]})"
            )
        carrier_bytes = _CUTLASS_TYPE_BYTES.get(access.carrier or "")
        policy: str | None = None
        if access.kind == "packet":
            hint = access.cache_policy()
            if hint is None:
                _refuse(
                    "packets whose keywords are cache hints "
                    f"({ast.unparse(call)[:120]})"
                )
            # A copy bypasses L1: an L1 priority leaves a plain copy, the
            # streaming operator an evict-first one (``STAGED_LOAD_L2_HINTS``).
            if hint.streaming:
                policy = STAGED_LOAD_L2_HINTS["streaming"]
        elif access.kind == "hinted_packet" and access.helper in _HINTED_POLICIES:
            policy = _HINTED_POLICIES[access.helper]
        else:
            _refuse(
                "16-byte packet loads (cute.arch.load or the L2-policy and "
                f"noncoherent helpers), not {ast.unparse(call.func)}"
            )
        if (
            access.width is None
            or carrier_bytes is None
            or access.width * carrier_bytes != SLOT_BYTES
        ):
            _refuse(
                f"{SLOT_BYTES}-byte packets: one cp.async.cg copy per packet "
                f"({ast.unparse(call)[:120]})"
            )
        terms = _terms(access.pointer)
        bases = _iterator_terms(terms, index.tensors)
        try:
            if len(bases) != 1:
                raise _NotAffine(
                    "an address that is not one tensor's iterator plus terms"
                )
            for term in terms:
                if term is not bases[0]:
                    index.varies(term, top_level[id(statement)])
        except _NotAffine as reason:
            _refuse(
                "each staged packet's address to be its tensor's iterator plus "
                "terms affine in the loop index and of values fixed over the loop "
                "(integer literals, constexpr names, scalar arguments, thread and "
                "block indices, layout strides and extents, and names bound once "
                f"to such terms); {ast.unparse(statement.targets[0])} reads {reason}"
            )
        vector_type = access.vector_type
        assert vector_type is not None
        staged.append(
            _Staged(
                top_level[id(statement)],
                statement,
                access.pointer,
                deep_clone(vector_type),
                policy,
            )
        )
    staged.sort(key=lambda item: item.index)
    # Read-only sources: every write of the kernel names what it writes
    # (``one_trip_packets._writes``: a generated store's address, a subscript
    # store into a kernel tensor; a call that may write memory it does not
    # name ends the proof), and none may reach a staged tensor.
    sources = frozenset(
        term.value.id
        for item in staged
        for term in _terms(item.pointer)
        if isinstance(term, ast.Attribute)
        and term.attr == "iterator"
        and isinstance(term.value, ast.Name)
    )
    writes = _writes(body, set(tensors), register_calls=_NO_WRITE_CALLS)
    if writes is None:
        _refuse(
            "the tensors of the staged packets to be read-only for the whole "
            "kernel, which the effects proof shows only when every call and "
            "subscript store of the kernel names the tensors it may write: one "
            "may write memory it does not name"
        )
    if any(
        tensor_roots_may_alias(sources, write.roots, proven_disjoint_tensor_pairs)
        for write in writes
    ):
        _refuse(
            "the tensors of the staged packets to be read-only for the whole "
            "kernel: no store or atomic of the kernel may write them or a "
            "tensor that may share memory with them"
        )
    threads = thread_block_dims[0] * thread_block_dims[1] * thread_block_dims[2]
    buffer_bytes = len(staged) * threads * SLOT_BYTES
    hinted = hinted_copies and any(item.policy is not None for item in staged)
    taken = {node.id for node in ast.walk(definition) if isinstance(node, ast.Name)}

    def fresh(name: str) -> str:
        while name in taken:
            name += "_"
        taken.add(name)
        return name

    smem_name = fresh(SMEM_NAME)
    slots_name = fresh(SLOTS_NAME)

    def slot(number: int) -> str:
        return f"{slots_name} + cutlass.Int32({number * threads * SLOT_BYTES})"

    def copies(trip: str) -> list[ast.stmt]:
        result = []
        for number, item in enumerate(staged):
            helper = (
                SLOT_COPY_BY_POLICY[item.policy]
                if hinted_copies and item.policy is not None
                else SLOT_COPY
            )
            result.append(
                statement_from_string(
                    f"{helper}({slot(number)}, {{pointer}})",
                    pointer=index.at(
                        item.pointer, cast("ast.expr", expr_from_string(trip))
                    ),
                )
            )
        return result

    thread_index = linear_thread_index(
        {axis: size for axis, size in enumerate(thread_block_dims) if size > 1},
        lambda text: f"cutlass.Int32({text})",
    )
    # Compiler-synthesized: the statements carry no source comment.
    with SyntheticLocation():
        prologue = [
            statement_from_string(
                f"{smem_name} = cute.arch.alloc_smem(cutlass.Uint8, {buffer_bytes}, "
                f"alignment={SLOT_BYTES})"
            ),
            statement_from_string(
                f"{slots_name} = cutlass.Int32({smem_name}.toint()) + "
                f"({thread_index}) * cutlass.Int32({SLOT_BYTES})"
            ),
            *copies(f"cutlass.Int32({start})"),
            statement_from_string("cute.arch.cp_async_commit_group()"),
        ]
        next_copies = copies(f"cutlass.Int32({loop_var}) + cutlass.Int32({step})")
        after_reads = [
            statement_from_string(
                f"if cutlass.Int32({loop_var}) + cutlass.Int32({step}) < "
                f"cutlass.Int32({stop}):\n"
                + "\n".join(f"    {{copy_{i}}}" for i in range(len(next_copies))),
                **{f"copy_{i}": copy for i, copy in enumerate(next_copies)},
            ),
            statement_from_string("cute.arch.cp_async_commit_group()"),
        ]
        wait = statement_from_string("cute.arch.cp_async_wait_group(0)")
        for number, item in enumerate(staged):
            item.statement.value = cast(
                "ast.expr",
                expr_from_string(
                    f"{SLOT_LOAD}({slot(number)}, {{vector}})", vector=item.vector_type
                ),
            )
    last = staged[-1].index
    loop.body[last + 1 : last + 1] = after_reads
    loop.body.insert(0, wait)
    body[loop_position:loop_position] = prologue
    # The rewritten kernel's shared memory; a refusal here leaves the render
    # to the ``InvalidConfig`` it raises.
    high, padding = footprint(definition)
    total = None if high is None else high + padding
    if total is None or total > smem_budget:
        _refuse(
            f"the slot buffer ({buffer_bytes} bytes) to fit beside the shared "
            f"memory the kernel already allocates within the per-block maximum "
            f"({smem_budget} bytes): "
            + ("the footprint is unknown" if total is None else f"{total} bytes")
        )
    # Each resident CTA also holds the system's reservation and the slack
    # the spread pad keeps for the helpers' allocations the footprint does
    # not model (``pdl_release``).
    per_cta = total + SMEM_RESERVED_PER_CTA + SPREAD_SLACK_PER_CTA
    if declared_blocks * per_cta > smem_per_sm:
        _refuse(
            f"the declared {declared_blocks} CTAs per SM (cute_min_blocks_per_mp) "
            f"to fit an SM's shared memory ({smem_per_sm} bytes) beside the slot "
            f"buffer ({buffer_bytes} bytes): {total} bytes per CTA, "
            f"{SMEM_RESERVED_PER_CTA} reserved and {SPREAD_SLACK_PER_CTA} of slack"
        )
    return hinted
