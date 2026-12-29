"""Stage the packets that the sweeps of a reduction read again in shared memory.

Role: device-body pass.

A rolled reduction sweeps its slice of a row several times (RMSNorm,
LayerNorm, a multi-pass softmax: reduce, then consume), and under
``cute_reduction_reloads`` ``"gmem"`` every sweep loads the slice from global
memory with synchronous packet loads, each waiting for its packet before the
thread goes on.  Under ``"smem"`` this pass reads the slice once::

    for OFFSET in RANGE:                  # the issue loop: every packet of
        for LANE in range(K):             # the thread, before the first use
            cp.async [STAGE + SLOT], [PTR], 16
    cp_async_commit_group()
    <"smem_prefetch": the later sweeps' other packets, into registers>
    cp_async_wait_group(0)
    for OFFSET in RANGE:                  # first sweep
        for LANE in range(K):
            NAME1 = load(STAGE + SLOT)
            ...
    ...
    for OFFSET in RANGE:                  # later sweep
        for LANE in range(K):
            NAME2 = load(STAGE + SLOT)
            ...

The copies of all of a thread's packets are in flight together, the first
sweep reads them from shared memory, and the later sweeps read shared memory
instead of global memory.  ``"smem_prefetch"`` also issues the loads of the
packets that only the later sweeps read (the weight of a normalization)
while the copies are in flight, and keeps them in a register fragment; the
later sweeps then wait for no memory but the stage.

The stage holds one slot per thread, sweep iteration and staged load, so a
thread reads only the slots it filled, after its own wait: no barrier is
needed.  A sweep the pass cannot match keeps its global loads, which read
the same values: the staged tensor is one that no statement of the kernel
may write (``call_write_roots``).  The stage is what the kernel's block can
hold (``smem_capacity_bytes``) besides the most its other allocations may
take, their alignment padding included (``smem_footprint``'s ``high`` and
``padding``: every allocation that may be traced, whichever root, branch or
loop holds it): a slice that does not fit, or one beside allocations without
a bound, keeps the global loads of ``"gmem"``.  The bound is of the body as
this pass reads it; the per-block check of the finished kernel
(``check_smem_budget``) stands for what later passes allocate.

Packets.  A staged load is a plain or L2-hinted packet of whole 16-byte
units whose address is an index expression of the loop indices, the launch
coordinates and names the region does not write.  Its address is aligned to
its own size (the emitters admit a packet only at its natural alignment,
``memory_ops.cute_reduction_vector_layout_aligned``, as the packet's own
load instruction needs), which is what ``cp.async`` of 16 bytes requires of
its source; the stage is allocated at a multiple of it (``_STAGE_ALIGNMENT``).
"""

from __future__ import annotations

import ast
import dataclasses
import os
from typing import TYPE_CHECKING
from typing import cast

from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..ast_read_writes import binding_names
from ..ast_read_writes import binding_targets
from ._ast_pass_utils import _canonical_name
from ._ast_pass_utils import assigned_name
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import names_read
from ._ast_pass_utils import tensor_roots_may_alias
from .fuse_two_pass_loads import _CuteFuseTwoPassLoads
from .fuse_two_pass_loads import _exits_early
from .fuse_two_pass_loads import _nested_lane_loop
from .fuse_two_pass_loads import _pure_scalar_definition
from .fuse_two_pass_loads import _range_bounds
from .fuse_two_pass_loads import _rebinds_index
from .fuse_two_pass_loads import _rewrite_vec_extract
from .fuse_two_pass_loads import _tensor_arg_roots
from .fuse_two_pass_loads import _trip_count_for
from .packet_access import call_write_roots
from .packet_access import match_packet_access
from .packet_access import vector_type_source
from .prefetch_reduction_packets import _containers
from .prefetch_reduction_packets import _index_expression
from .smem_footprint import _CUTLASS_TYPE_BYTES
from .smem_footprint import smem_footprint
from .sweep_values import bound_names

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator

STAGE_MODES = ("smem", "smem_prefetch")
# The prefix of the names this pass declares: the stages, the issue loops'
# indices and the register fragments of prefetched packets.
STAGE_PREFIX = "_cute_stage_"
CP_ASYNC_HELPER = "_cute_stage_cp_async_16"
_UNIT_BYTES = 16
# The alignment of a stage in the block's shared memory.  A warp's copies of
# one sweep iteration fill consecutive slots, and a stage that starts off a
# 64-byte boundary (behind the reduce buffers, say) splits them across the
# units shared memory is written in: measured on GB300 (sm_103), RMSNorm
# 16384 x 131072 bf16 with 128 threads and a 32 KiB stage per CTA runs in
# 1.248 ms with the stage 144 bytes into shared memory and in 1.192 to 1.200
# ms with it on a 64-, 128- or 512-byte boundary.
_STAGE_ALIGNMENT = 128
# The 32-bit register slots of the packets ``"smem_prefetch"`` holds for
# the later sweeps, with the kernel's other register fragments
# (``prefetch_reduction_packets._CACHE_SLOTS``: a cache policy, not an
# occupancy guarantee).
_PREFETCH_SLOTS = 128
_MAX_TRIPS = 2048


@dataclasses.dataclass
class _Sweep:
    """One sweep loop of a group: its load container
    (``_resolve_load_container``), the slot index of an iteration in the
    sweep's own names, and its lane loop's index."""

    index: int
    loop: ast.For
    container: list[ast.stmt]
    slot: str
    lane: str | None


@dataclasses.dataclass
class _Packet:
    """A packet load of a sweep: ``NAME = <load>(POINTER, <vector type>)``
    with ``pointer`` its address in the first sweep's indices, every name
    the sweep defines inlined."""

    sweep: _Sweep
    statement: ast.Assign
    name: str
    pointer: ast.expr
    width: int
    carrier: str
    root: str

    @property
    def key(self) -> str:
        return f"{self.width}:{self.carrier}:{ast.unparse(self.pointer)}"

    @property
    def nbytes(self) -> int:
        return self.width * _CUTLASS_TYPE_BYTES[self.carrier]


class _Inliner:
    """Spell a sweep statement's address in the sweep's indices and the names
    the region leaves alone.

    A name the sweep assigns is replaced by its definition when that is the
    name's only binding in the sweep, an index expression, and ahead of its
    use (``scope`` lists the sweep loop's statements before the lane loop,
    then the container's): the definition then holds the value the statement
    reads in every iteration.  Any other name must be one the region never
    binds.
    """

    def __init__(
        self,
        sweep: _Sweep,
        *,
        tensors: set[str],
        merged: set[str],
        region_bound: set[str],
        induction: set[str],
        canonical: dict[str, str],
    ) -> None:
        lane = _nested_lane_loop(sweep.loop)
        prefix: list[ast.stmt] = []
        if lane is not None:
            prefix = sweep.loop.body[: sweep.loop.body.index(lane)]
        self.scope = [*prefix, *sweep.container]
        self.offset = len(prefix)
        self.tensors = tensors
        self.merged = merged
        self.region_bound = region_bound
        self.induction = induction
        self.canonical = canonical
        counts: dict[str, int] = {}
        for name in _all_bindings(sweep.loop):
            counts[name] = counts.get(name, 0) + 1
        self.counts = counts
        self.definitions = {
            name: position
            for position, statement in enumerate(self.scope)
            if (name := assigned_name(statement)) is not None
        }

    def inline(self, expression: ast.expr, position: int) -> ast.expr | None:
        """``expression`` as read by container statement ``position``."""
        return self._inline(expression, self.offset + position, frozenset())

    def _inline(
        self, expression: ast.expr, before: int, resolving: frozenset[str]
    ) -> ast.expr | None:
        replacements: dict[str, ast.expr] = {}
        for name in names_read(expression):
            if name in self.induction:
                continue
            if name in self.merged or name in resolving:
                return None
            position = self.definitions.get(name)
            if position is None:
                if _canonical_name(name, self.canonical) in self.region_bound:
                    return None
                continue
            value = cast("ast.Assign", self.scope[position]).value
            if (
                position >= before
                or self.counts.get(name) != 1
                or not _index_expression(value, self.tensors)
            ):
                return None
            inlined = self._inline(value, position, resolving | {name})
            if inlined is None:
                return None
            replacements[name] = inlined
        if not replacements:
            return expression

        class _Substitute(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.AST:
                replacement = replacements.get(node.id)
                if replacement is None or not isinstance(node.ctx, ast.Load):
                    return node
                return ast.parse(ast.unparse(replacement), mode="eval").body

        result = _Substitute().visit(ast.parse(ast.unparse(expression), mode="eval"))
        assert isinstance(result, ast.Expression)
        return result.body


def _binding_nodes(node: ast.AST) -> Iterator[ast.Name]:
    """Every name node that binds its name under ``node``, each once: by its
    context, and by its place as a target of a statement, a loop or a
    comprehension (``binding_targets``).  A generated target may carry no
    Store context."""
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
            yield child
        for target in binding_targets(child):
            if isinstance(target, ast.Name) and not isinstance(
                target.ctx, (ast.Store, ast.Del)
            ):
                yield target


def _all_bindings(node: ast.AST) -> Iterator[str]:
    for name in _binding_nodes(node):
        yield name.id


def _rename(expression: ast.expr, renames: dict[str, str]) -> ast.expr:
    """A copy of ``expression`` with its names renamed."""

    class _Rename(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            return ast.Name(id=renames.get(node.id, node.id), ctx=node.ctx)

    result = _Rename().visit(ast.parse(ast.unparse(expression), mode="eval"))
    assert isinstance(result, ast.Expression)
    return result.body


_GRID_WAIT = "cute.arch.griddepcontrol_wait"
_MAKE_TENSOR = "cute.make_tensor"


def _walk_outside(body: list[ast.stmt], own: set[int]) -> Iterator[ast.AST]:
    """Every node under ``body`` but those of the statements ``own`` (by
    ``id``) and what they hold."""
    pending: list[ast.AST] = list(body)
    while pending:
        node = pending.pop()
        if id(node) in own:
            continue
        yield node
        pending.extend(ast.iter_child_nodes(node))


def _never_written(
    body: list[ast.stmt],
    ahead: int,
    root: str,
    tensors: set[str],
    private: set[str],
    disjoint: set[frozenset[str]],
    own: set[int],
    integers: set[str],
    rename_groups: dict[str, str],
) -> bool:
    """Whether no statement of the kernel may write the tensor ``root``: its
    values are then those the stage holds, whichever sweep reads them and
    whenever another block's writes become visible.  The wait for the grids
    before this one makes their writes visible, so it must be one of the
    ``ahead`` statements of the body before the issue, which then copies
    what the sweeps would load.  ``own`` are the statements this pass put
    there for the groups staged so far (their issue loops, commits, side
    loads and waits), which write their stages and register fragments
    alone.  A store whose address reads a name that is none of
    ``integers``, or an attribute or a call the pass does not know, may
    write anywhere (``_address_roots``)."""
    source = frozenset({root})
    waits = {
        id(statement.value)
        for statement in body[:ahead]
        if isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and call_path_str(statement.value.func) == _GRID_WAIT
        and not statement.value.args
        and not statement.value.keywords
    }
    # The targets of the statements read so far, by their place: a generated
    # ``x[i] = v`` may carry no Store context.  A statement is read before
    # what it holds.
    stored: set[int] = set()
    for node in _walk_outside(body, own):
        stored.update(id(target) for target in binding_targets(node))
        if isinstance(node, ast.Call):
            if id(node) in waits:
                continue
            written = call_write_roots(
                node,
                lambda pointer: _address_roots(
                    pointer, tensors, integers, rename_groups
                ),
            )
            if written is None or (
                written and tensor_roots_may_alias(source, written, disjoint)
            ):
                return False
        elif isinstance(node, ast.Subscript) and (
            isinstance(node.ctx, (ast.Store, ast.Del)) or id(node) in stored
        ):
            if not isinstance(node.value, ast.Name):
                return False
            name = node.value.id
            if name not in private and (
                name not in tensors
                or tensor_roots_may_alias(source, frozenset({name}), disjoint)
            ):
                return False
        elif isinstance(node, ast.Attribute) and (
            isinstance(node.ctx, (ast.Store, ast.Del)) or id(node) in stored
        ):
            return False
    return True


def _private_by_place(
    module: ast.Module, private: set[str], merged: set[str], context: _Context
) -> set[str]:
    """The containers of ``private`` that are one name of the kernel, bound
    once by the place of its target and by nothing else, as is the
    shared-memory pointer a ``cute.make_tensor`` wraps.
    ``prefetch_reduction_packets._containers`` counts a name's bindings by
    their context and in no order, so a fragment that a target without
    Store context binds again (``alias = x``) is private to it, and a store
    through it may write a tensor of the kernel; so may one through a name
    the final rename merges with another (``merged``), and one through a
    parameter of the kernel, or a name the rename gives a parameter's,
    which holds what the launch gave it ahead of its binding."""
    counts: dict[str, int] = {}
    for name in _all_bindings(module):
        counts[name] = counts.get(name, 0) + 1
    parameters = context.canonical(context.parameters)

    def once(name: str) -> bool:
        return (
            counts.get(name) == 1
            and name not in merged
            and _canonical_name(name, context.rename_groups) not in parameters
        )

    kept: set[str] = set()
    for node in ast.walk(module):
        name = assigned_name(node)
        if name is None or name not in private or not once(name):
            continue
        value = cast("ast.Assign", node).value
        if isinstance(value, ast.Call) and call_path_str(value.func) == _MAKE_TENSOR:
            pointer = value.args[0] if value.args else None
            if not isinstance(pointer, ast.Name) or not once(pointer.id):
                continue
        kept.add(name)
    return kept


def _thread_index(dims: tuple[int, int, int]) -> str:
    """The linear index of a thread in its block."""
    terms = ["cutlass.Int32(cute.arch.thread_idx()[0])"]
    scale = dims[0]
    for axis in (1, 2):
        if dims[axis] > 1:
            terms.append(f"cutlass.Int32(cute.arch.thread_idx()[{axis}]) * {scale}")
        scale *= dims[axis]
    return " + ".join(terms)


_INTEGER_RANGES = frozenset({"range", "cutlass.range", "cutlass.range_constexpr"})


def _operand_names(node: ast.AST) -> set[str]:
    """The names ``node`` reads as values: every name in Load context but
    the roots of attribute chains and of call paths (``x`` in ``x.iterator``
    and ``x.layout.stride[0]``, ``cutlass`` in ``cutlass.Int64(...)``, the
    helper a call names)."""

    def chain_root(attribute: ast.expr) -> ast.expr:
        while isinstance(attribute, ast.Attribute):
            attribute = attribute.value
        return attribute

    names: set[str] = set()
    pending: list[ast.AST] = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, ast.Name):
            if isinstance(current.ctx, ast.Load):
                names.add(current.id)
        elif isinstance(current, ast.Attribute):
            root = chain_root(current)
            if not isinstance(root, ast.Name):
                pending.append(root)
        elif isinstance(current, ast.Call):
            root = chain_root(current.func)
            if not isinstance(root, ast.Name):
                pending.append(root)
            pending.extend(current.args)
            pending.extend(keyword.value for keyword in current.keywords)
        else:
            pending.extend(ast.iter_child_nodes(current))
    return names


def _integer_names(
    module: ast.Module,
    tensors: set[str],
    scalars: set[str],
    parameters: set[str],
    rename_groups: dict[str, str],
) -> set[str]:
    """The names an address may read, as the final rename spells them
    (``rename_groups``): those that hold an integer wherever the kernel
    binds them.

    A name the kernel never binds holds one when it is in ``scalars``: a
    scalar argument of the kernel or a constexpr.  A name it binds holds
    one when each of its bindings is the index of a ``range`` loop or
    assigns an index expression (``_index_expression``) that reads no
    tensor's ``iterator`` and only such names.  The names the final rename
    merges are one name with the bindings of them all.  Any other name may
    hold a pointer (``p = out.iterator``, what ``cute.recast_ptr`` returns,
    an element of a tuple of pointers, a pointer the launch passes beside
    the tensors): an address that reads it may be in a tensor it does not
    spell.  A parameter of the kernel (``parameters``) that is no scalar
    holds what the launch gave it, whatever the body binds it to again
    (``p = p + 16``), and so does a name the rename merges with it.
    """

    def canonical(name: str) -> str:
        return _canonical_name(name, rename_groups)

    values: dict[str, list[ast.expr]] = {}
    indices: set[str] = set()
    read: set[int] = set()

    def bind(target: ast.expr, value: ast.expr) -> None:
        if isinstance(target, ast.Name):
            read.add(id(target))
            values.setdefault(canonical(target.id), []).append(value)

    for node in ast.walk(module):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                bind(target, node.value)
        elif isinstance(node, (ast.AugAssign, ast.NamedExpr)):
            bind(node.target, node.value)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:
                bind(node.target, node.value)
        elif (
            isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and isinstance(node.iter, ast.Call)
            and call_path_str(node.iter.func) in _INTEGER_RANGES
        ):
            read.add(id(node.target))
            indices.add(canonical(node.target.id))
    # Any other binding (an unpacking, a loop over something else, a
    # ``with`` or comprehension target) is one this pass does not read.
    opaque = {
        canonical(name.id) for name in _binding_nodes(module) if id(name) not in read
    }
    integers = (
        ({canonical(name) for name in scalars} | indices | set(values))
        - opaque
        - {canonical(tensor) for tensor in tensors}
        - {canonical(name) for name in parameters - scalars}
    )
    changed = True
    while changed:
        changed = False
        for name, bound in values.items():
            if name in integers and not all(
                _integer_expression(value, tensors, integers, rename_groups)
                for value in bound
            ):
                integers.discard(name)
                changed = True
    return integers


def _reads_integers(
    node: ast.AST, integers: set[str], rename_groups: dict[str, str]
) -> bool:
    """Whether every name ``node`` reads as a value is one of ``integers``."""
    return all(
        _canonical_name(name, rename_groups) in integers
        for name in _operand_names(node)
    )


def _integer_expression(
    node: ast.expr,
    tensors: set[str],
    integers: set[str],
    rename_groups: dict[str, str],
) -> bool:
    """Whether ``node`` is an index expression of integers: no tensor's
    ``iterator`` in it, and no name but those of ``integers``."""
    return (
        _index_expression(node, tensors)
        and not any(
            isinstance(child, ast.Attribute) and child.attr == "iterator"
            for child in ast.walk(node)
        )
        and _reads_integers(node, integers, rename_groups)
    )


# The calls an address may hold: the integer casts and launch coordinates of
# an index expression (``prefetch_reduction_packets._index_expression``).
_ADDRESS_CALLS = frozenset(
    {"cutlass.Int32", "cutlass.Int64", "cute.arch.thread_idx", "cute.arch.block_idx"}
)


def _address_spelled(pointer: ast.expr, tensors: set[str]) -> bool:
    """Whether every attribute and call of ``pointer`` is one the pass
    knows: a tensor's ``iterator``, its layout metadata, an integer cast or
    a launch coordinate.  Any other (a tensor's ``_iterator``, a field of an
    object, a method that returns a pointer) may reach a tensor that
    ``_tensor_arg_roots`` does not see."""
    inner = {
        id(node.value) for node in ast.walk(pointer) if isinstance(node, ast.Attribute)
    }
    callees: set[int] = set()
    for node in ast.walk(pointer):
        if isinstance(node, ast.Call):
            if call_path_str(node.func) not in _ADDRESS_CALLS:
                return False
            callees.add(id(node.func))
    for node in ast.walk(pointer):
        if (
            not isinstance(node, ast.Attribute)
            or id(node) in inner
            or id(node) in callees
        ):
            continue
        path: list[str] = []
        root: ast.expr = node
        while isinstance(root, ast.Attribute):
            path.append(root.attr)
            root = root.value
        if (
            not isinstance(root, ast.Name)
            or root.id not in tensors
            or (path != ["iterator"] and path[-1] != "layout")
        ):
            return False
    return True


def _address_roots(
    pointer: ast.expr,
    tensors: set[str],
    integers: set[str],
    rename_groups: dict[str, str],
) -> frozenset[str] | None:
    """The tensors ``pointer`` addresses (``_tensor_arg_roots``), None when
    it reads a name that may hold a pointer itself, or an attribute or a
    call the pass does not know: such an address may be anywhere."""
    if not _reads_integers(pointer, integers, rename_groups) or not _address_spelled(
        pointer, tensors
    ):
        return None
    return _tensor_arg_roots(pointer, tensors)


def _leaves_early(statement: ast.stmt) -> bool:
    """Whether ``statement`` may end the statement list it is in before the
    statements after it run: a ``return`` in it, or a ``break`` or
    ``continue`` of a loop around it."""

    def leaves(node: ast.AST, in_loop: bool) -> bool:
        if isinstance(node, ast.Return):
            return True
        if isinstance(node, (ast.Break, ast.Continue)):
            return not in_loop
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            # A loop's ``else`` runs after it, in the enclosing loop.
            return any(leaves(child, True) for child in node.body) or any(
                leaves(child, in_loop) for child in node.orelse
            )
        return any(leaves(child, in_loop) for child in ast.iter_child_nodes(node))

    return leaves(statement, False)


def _sweep_packets(
    sweep: _Sweep,
    inliner: _Inliner,
    tensors: set[str],
    renames: dict[str, str],
    integers: set[str],
) -> list[_Packet]:
    """The packet loads of ``sweep``'s container that the pass can read:
    each at an address in one tensor, whose other names hold integers
    (``_integer_names``)."""
    packets = []
    for position, statement in enumerate(sweep.container):
        name = assigned_name(statement)
        if name is None or name in inliner.merged:
            continue
        assert isinstance(statement, ast.Assign)
        access = match_packet_access(statement.value)
        if (
            access is None
            or access.kind not in ("packet", "hinted_packet")
            or access.width is None
            or access.carrier not in _CUTLASS_TYPE_BYTES
            or access.cache_policy() is None
            or inliner.counts.get(name) != 1
        ):
            continue
        assert access.carrier is not None
        pointer = inliner.inline(access.pointer, position)
        if pointer is None or not _index_expression(pointer, tensors):
            continue
        # The tensors of the address as inlined: a name of the sweep may
        # stand for another tensor's pointer, and so may one bound outside
        # it that is no integer.
        roots = _address_roots(pointer, tensors, integers, inliner.canonical)
        if roots is None or len(roots) != 1:
            continue
        packets.append(
            _Packet(
                sweep,
                statement,
                name,
                _rename(pointer, renames),
                access.width,
                access.carrier,
                next(iter(roots)),
            )
        )
    return packets


def _only_lane_reads(module: ast.Module, packet: _Packet) -> bool:
    """Whether ``packet``'s name is read only as ``NAME[lane]`` after its
    load in its container: the reads a register fragment can serve."""
    container = packet.sweep.container
    after = container[container.index(packet.statement) + 1 :]
    allowed = {id(packet.statement.targets[0])}
    for node in ast.walk(ast.Module(body=after, type_ignores=[])):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Load)
            and isinstance(node.value, ast.Name)
            and node.value.id == packet.name
        ):
            allowed.add(id(node.value))
    return all(
        id(node) in allowed
        for node in ast.walk(module)
        if isinstance(node, ast.Name) and node.id == packet.name
    )


def stage_sweep_packets(
    body: list[ast.stmt],
    *,
    constexpr_values: dict[str, int],
    thread_block_dims: tuple[int, int, int],
    tensor_dtypes: dict[str, str],
    stage_modes: dict[int, str],
    argument_names: set[str],
    scalar_argument_names: set[str],
    parameter_names: set[str],
    proven_disjoint_tensor_pairs: set[frozenset[str]],
    smem_capacity_bytes: int,
    rename_groups: dict[str, str] | None = None,
) -> list[ast.stmt]:
    """Stage the packets of every sweep group whose reduction block
    ``stage_modes`` names (``"smem"`` / ``"smem_prefetch"``).

    ``scalar_argument_names`` are the kernel's arguments that hold a number
    (its scalars, sizes and strides): with the constexpr names, the names an
    address may read without the kernel binding them.  ``parameter_names``
    is every parameter of the kernel's signature: one that is no scalar is
    never such a name.
    ``rename_groups`` maps each name to the name the final rename gives it:
    the checks compare names through it.  ``smem_capacity_bytes`` is the
    shared memory one block may allocate.
    """
    if not stage_modes or os.environ.get("HELION_FUSER_MODE") is not None:
        return body
    context = _Context(
        constexpr_values=constexpr_values,
        thread_block_dims=thread_block_dims,
        tensors=set(tensor_dtypes),
        stage_modes=stage_modes,
        scalars=set(scalar_argument_names) | set(constexpr_values),
        parameters=set(parameter_names) | set(argument_names),
        disjoint=proven_disjoint_tensor_pairs,
        smem_capacity_bytes=smem_capacity_bytes,
        rename_groups=rename_groups or {},
        helper=_CuteFuseTwoPassLoads(
            constexpr_values,
            thread_block_dims,
            tensor_dtypes,
            {},
            proven_disjoint_tensor_pairs,
            rename_groups=rename_groups or {},
        ),
    )
    # The ids of the first sweeps handled so far, staged or not.
    done: set[int] = set()
    while True:
        declarations = _stage_one_group(body, done, context, argument_names)
        if declarations is None:
            return body
        body = [*declarations, *body]


@dataclasses.dataclass
class _Context:
    """What the pass reads besides the body."""

    constexpr_values: dict[str, int]
    thread_block_dims: tuple[int, int, int]
    tensors: set[str]
    stage_modes: dict[int, str]
    scalars: set[str]
    parameters: set[str]
    disjoint: set[frozenset[str]]
    smem_capacity_bytes: int
    rename_groups: dict[str, str]
    helper: _CuteFuseTwoPassLoads
    # The statements (by ``id``) this pass put into the body for the groups
    # staged so far, which ``_never_written`` reads past.
    own: set[int] = dataclasses.field(default_factory=set)

    @property
    def threads(self) -> int:
        dims = self.thread_block_dims
        return dims[0] * dims[1] * dims[2]

    def canonical(self, names: Iterable[str]) -> set[str]:
        return {_canonical_name(name, self.rename_groups) for name in names}


def _statement_lists(body: list[ast.stmt]) -> Iterator[tuple[list[ast.stmt], int]]:
    """Every statement list of the kernel that may hold sibling sweeps: the
    body and the bodies of its loops and branches, each with the number of
    body statements that run ahead of it."""
    yield body, -1
    for position, statement in enumerate(body):
        pending: list[ast.AST] = [statement]
        while pending:
            node = pending.pop()
            if not isinstance(node, (ast.For, ast.While, ast.If, ast.With)):
                continue
            for statements in (node.body, getattr(node, "orelse", [])):
                if statements:
                    yield statements, position
                    pending.extend(statements)


def _stage_one_group(
    body: list[ast.stmt],
    done: set[int],
    context: _Context,
    argument_names: set[str],
) -> list[ast.stmt] | None:
    """Stage the first sweep group of ``body`` that can be staged and is not
    in ``done``, in place: the declarations to put ahead of the body, or
    None when there is no such group."""
    module = ast.Module(body=body, type_ignores=[])
    bindings = set(_all_bindings(module))
    reserved = {"cute", "cutlass", "ir", "range", CP_ASYNC_HELPER}
    # The final rename makes a store of a name it merges into one of these a
    # store of that name.
    if argument_names & reserved or context.canonical(bindings) & context.canonical(
        reserved | context.tensors | set(context.constexpr_values)
    ):
        return None
    classified = _containers(body, context.constexpr_values)
    if classified is None:
        return None
    private, _lists, used_slots = classified
    # Names the final rename merges with another name of the body: the pass
    # reads and renames statements by spelling.
    spellings: dict[str, set[str]] = {}
    for node in ast.walk(module):
        if isinstance(node, ast.Name):
            spellings.setdefault(
                _canonical_name(node.id, context.rename_groups), set()
            ).add(node.id)
    merged = {name for names in spellings.values() if len(names) > 1 for name in names}
    kernel = _Kernel(
        body=body,
        module=module,
        occupied=names_read(module) | bindings,
        private=_private_by_place(module, private, merged, context),
        merged=merged,
        used_slots=used_slots,
        integers=_integer_names(
            module,
            context.tensors,
            context.scalars,
            context.parameters,
            context.rename_groups,
        ),
    )
    for statements, ahead in _statement_lists(body):
        groups: dict[tuple[str, str], list[tuple[int, ast.For]]] = {}
        for index, statement in enumerate(statements):
            if (
                isinstance(statement, ast.For)
                and not statement.orelse
                and isinstance(statement.target, ast.Name)
            ):
                groups.setdefault(
                    (statement.target.id, ast.unparse(statement.iter)), []
                ).append((index, statement))
        for group in groups.values():
            first_index, first = group[0]
            block_id = context.helper._reduction_block_id(first)
            if len(group) < 2 or id(first) in done or block_id is None:
                continue
            mode = context.stage_modes.get(block_id)
            if mode not in STAGE_MODES:
                continue
            done.add(id(first))
            declarations = _stage_group(
                kernel,
                context,
                statements,
                group,
                first_index if ahead < 0 else ahead,
                prefetch=mode == "smem_prefetch",
            )
            if declarations is not None:
                return declarations
    return None


@dataclasses.dataclass
class _Kernel:
    """The kernel body and what one walk of it gives: every name it reads or
    binds, its private register and shared-memory containers
    (``prefetch_reduction_packets._containers``, those of them that
    ``_private_by_place`` keeps), the names the final rename merges, the
    register slots its fragments hold, and the names an address may read
    (``_integer_names``)."""

    body: list[ast.stmt]
    module: ast.Module
    occupied: set[str]
    private: set[str]
    merged: set[str]
    used_slots: int
    integers: set[str]


def _stage_group(
    kernel: _Kernel,
    context: _Context,
    statements: list[ast.stmt],
    group: list[tuple[int, ast.For]],
    ahead: int,
    *,
    prefetch: bool,
) -> list[ast.stmt] | None:
    """Stage the sweeps ``group`` (index and loop, in order) of the statement
    list ``statements`` in place, with ``ahead`` statements of the kernel
    body before the issue.  The stage's declarations, or None when the
    group is left alone."""
    first_index, first = group[0]
    helper = context.helper
    bounds = _range_bounds(first.iter)
    if bounds is None:
        return None
    start, stop, step = bounds
    trip = _trip_count_for(
        start, stop, step, context.constexpr_values, allow_dynamic_base=True
    )
    if trip is None or not 1 <= trip <= _MAX_TRIPS:
        return None
    first_resolved = helper._resolve_load_container(first, start, step, trip)
    if first_resolved is None:
        return None
    slots = first_resolved[2]
    first_lane = _nested_lane_loop(first)
    sweeps: list[_Sweep] = []
    for index, loop in group:
        resolved = (
            first_resolved
            if loop is first
            else helper._resolve_load_container(loop, start, step, trip)
        )
        lane = _nested_lane_loop(loop)
        # A sweep runs the first one's iterations, each of them whole, when
        # nothing ends one early or binds an index again and its lane loop
        # has the first one's range.
        if (
            resolved is None
            or resolved[2] != slots
            or _exits_early(loop)
            or _rebinds_index(loop, helper._canonical)
            or (lane is None) != (first_lane is None)
            or (
                lane is not None
                and first_lane is not None
                and ast.unparse(lane.iter) != ast.unparse(first_lane.iter)
            )
        ):
            continue
        sweeps.append(
            _Sweep(
                index,
                loop,
                resolved[0],
                resolved[1],
                cast("ast.Name", lane.target).id if lane is not None else None,
            )
        )
    if len(sweeps) < 2 or sweeps[0].loop is not first:
        return None
    first_sweep = sweeps[0]
    region = statements[first_index : sweeps[-1].index + 1]
    # (``binding_names``: also the targets that carry no Store context)
    region_bound = context.canonical(
        name
        for statement in region
        for name in bound_names(statement) | binding_names(statement)
    )
    # Equal range text runs the same iterations only while the names it reads
    # keep their values through the last sweep.
    range_names = set(names_read(first.iter))
    if first_lane is not None:
        range_names |= names_read(first_lane.iter)
    outer = cast("ast.Name", first.target).id
    induction_names = {outer} | {
        sweep.lane for sweep in sweeps if sweep.lane is not None
    }
    if context.canonical(range_names - induction_names) & region_bound:
        return None
    # The loop indices are bound by the sweeps' loops alone.
    targets = {id(sweep.loop.target) for sweep in sweeps}
    for sweep in sweeps:
        lane = _nested_lane_loop(sweep.loop)
        if lane is not None:
            targets.add(id(lane.target))
    canonical_induction = context.canonical(induction_names)
    if any(
        _canonical_name(node.id, context.rename_groups) in canonical_induction
        and id(node) not in targets
        for statement in region
        for node in _binding_nodes(statement)
    ):
        return None
    packets: list[list[_Packet]] = []
    for sweep in sweeps:
        induction = {outer} | ({sweep.lane} if sweep.lane is not None else set())
        renames = (
            {sweep.lane: first_sweep.lane}
            if sweep.lane is not None and first_sweep.lane is not None
            else {}
        )
        packets.append(
            _sweep_packets(
                sweep,
                _Inliner(
                    sweep,
                    tensors=context.tensors,
                    merged=kernel.merged,
                    region_bound=region_bound - context.canonical(induction),
                    induction=induction,
                    canonical=context.rename_groups,
                ),
                context.tensors,
                renames,
                kernel.integers,
            )
        )
    read_only: dict[str, bool] = {}

    def is_read_only(root: str) -> bool:
        if root not in read_only:
            read_only[root] = _never_written(
                kernel.body,
                ahead,
                root,
                context.tensors,
                kernel.private,
                context.disjoint,
                context.own,
                kernel.integers,
                context.rename_groups,
            )
        return read_only[root]

    # A site: a packet of the first sweep that a later sweep loads again.
    later_keys = {packet.key for sweep in packets[1:] for packet in sweep}
    sites: dict[str, _Packet] = {}
    for packet in packets[0]:
        if (
            packet.key in later_keys
            and packet.key not in sites
            and packet.nbytes % _UNIT_BYTES == 0
            and is_read_only(packet.root)
        ):
            sites[packet.key] = packet
    if not sites:
        return None
    serial = 0
    while any(name.startswith(f"{STAGE_PREFIX}{serial}_") for name in kernel.occupied):
        serial += 1
    prefix = f"{STAGE_PREFIX}{serial}_"
    issue_renames = {outer: f"{prefix}offset"}
    if first_sweep.lane is not None:
        issue_renames[first_sweep.lane] = f"{prefix}lane"
    threads = context.threads
    tid = _thread_index(context.thread_block_dims)

    def stage_offset(slot: str, width: int) -> str:
        return f"(({slot}) * {threads} + {tid}) * {width}"

    declarations: list[ast.stmt] = []
    issue: list[str] = []
    stage_names: dict[str, str] = {}
    stage_bytes = 0
    issue_slot = ast.unparse(
        _rename(cast("ast.expr", expr_from_string(first_sweep.slot)), issue_renames)
    )
    for number, (key, site) in enumerate(sites.items()):
        stage = stage_names[key] = f"{prefix}{number}"
        stage_bytes += site.nbytes * slots * threads + _STAGE_ALIGNMENT
        declarations.append(
            statement_from_string(
                f"{stage} = cute.arch.alloc_smem({site.carrier}, "
                f"{slots * threads * site.width}, alignment={_STAGE_ALIGNMENT})"
            )
        )
        target = f"({stage} + {stage_offset(issue_slot, site.width)}).toint()"
        source = f"({ast.unparse(_rename(site.pointer, issue_renames))}).toint()"
        for unit in range(site.nbytes // _UNIT_BYTES):
            shift = f" + {unit * _UNIT_BYTES}" if unit else ""
            issue.append(
                f"{CP_ASYNC_HELPER}(cutlass.Int32({target}{shift}), "
                f"cutlass.Int64({source}{shift}))"
            )
    # The stage is what the block can hold with the most its other
    # allocations may take: every one that may be traced, padded to its
    # alignment, so no root, branch or loop the final per-block check counts
    # (``check_smem_budget``) is left out.
    others = smem_footprint(kernel.body, context.constexpr_values)
    if (
        others.high is None
        or stage_bytes + others.high + others.padding > context.smem_capacity_bytes
    ):
        return None
    staged_reads = [
        packet for sweep in packets for packet in sweep if packet.key in sites
    ]
    # The later sweeps' other packets, while the copies are in flight.  A
    # statement between the sweeps that may leave them early (a guard's
    # ``continue`` in the row loop around them) keeps those loads behind it:
    # ahead of it they would read what the kernel never reads.
    loops = {id(sweep.loop) for sweep in sweeps}
    if any(
        _leaves_early(statement) for statement in region if id(statement) not in loops
    ):
        prefetch = False
    side: list[_Packet] = []
    if prefetch:
        taken = {id(packet.statement) for packet in staged_reads}
        budget = _PREFETCH_SLOTS - kernel.used_slots
        for sweep_packets in packets[1:]:
            for packet in sweep_packets:
                cost = slots * packet.width
                if (
                    id(packet.statement) not in taken
                    and cost <= budget
                    and is_read_only(packet.root)
                    and _only_lane_reads(kernel.module, packet)
                ):
                    budget -= cost
                    side.append(packet)
    loads: list[str] = []
    for number, packet in enumerate(side):
        fragment = f"{prefix}side_{number}"
        declarations.append(
            statement_from_string(
                f"{fragment} = cute.make_rmem_tensor({slots * packet.width}, "
                f"{packet.carrier})"
            )
        )
        call = cast("ast.Call", packet.statement.value)
        load = ast.Call(
            func=call.func,
            args=[_rename(packet.pointer, issue_renames), *call.args[1:]],
            keywords=call.keywords,
        )
        loads.append(f"{fragment}_packet = {ast.unparse(load)}")
        loads.extend(
            f"{fragment}[({issue_slot}) * {packet.width} + {lane}] = "
            f"{fragment}_packet[{lane}]"
            for lane in range(packet.width)
        )

    def loop_nest(lines: list[str]) -> ast.stmt:
        indent = "    "
        text = [f"for {issue_renames[outer]} in {ast.unparse(first.iter)}:"]
        if first_lane is not None and first_sweep.lane is not None:
            text.append(
                f"{indent}for {issue_renames[first_sweep.lane]} in "
                f"{ast.unparse(first_lane.iter)}:"
            )
            indent += "    "
        text.extend(indent + line for line in lines)
        return statement_from_string("\n".join(text))

    block = [
        loop_nest(issue),
        statement_from_string("cute.arch.cp_async_commit_group()"),
    ]
    if loads:
        block.append(loop_nest(loads))
    block.append(statement_from_string("cute.arch.cp_async_wait_group(0)"))
    # Ahead of the plain assignments before the first sweep (its
    # accumulators' initial values), which the passes that match a sweep with
    # the statement before it still find there: the block reads none of their
    # names and binds only its own.
    block_reads = context.canonical(
        name for statement in block for name in names_read(statement)
    )
    position = first_index
    while (
        position > 0
        and (name := assigned_name(statements[position - 1])) is not None
        and _canonical_name(name, context.rename_groups) not in block_reads
        and _pure_scalar_definition(statements[position - 1]) is not None
    ):
        position -= 1
    for packet in staged_reads:
        packet.statement.value = cast(
            "ast.expr",
            expr_from_string(
                f"cute.arch.load({stage_names[packet.key]} + "
                f"{stage_offset(packet.sweep.slot, packet.width)}, "
                f"{vector_type_source(packet.width, packet.carrier)})"
            ),
        )
    for number, packet in enumerate(side):
        packet.sweep.container.remove(packet.statement)
        _rewrite_vec_extract(
            packet.sweep.loop,
            packet.name,
            f"{prefix}side_{number}",
            packet.sweep.slot,
            packet.width,
        )
    statements[position:position] = block
    context.own.update(id(statement) for statement in block)
    return declarations
