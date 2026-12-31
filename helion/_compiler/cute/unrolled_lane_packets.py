"""Load the lanes that the lane unroll issues first as packets
(``cute_unrolled_lane_packets``).

``unroll_lane_loads`` issues the loads of the lanes it unrolls ahead of
their compute, in a trace-time loop of its own (its load phase)::

    _lane_unroll_loads_0 = []
    for lane_1 in cutlass.range_constexpr(16):
        indices_1 = (
            tile_offset_1
            + cutlass.Int32(cute.arch.thread_idx()[0]) * 16
            + cutlass.Int32(lane_1)
        )
        mask_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0]) * 16 < 25088
        v_2 = indices_1 // 196
        v_9 = _cute_python_mod(cutlass.Int32(indices_1), cutlass.Int32(196))
        v_10 = v_2 * 200704 + indices_0 * 196 + v_9
        load_1 = (
            (
                x.iterator + cutlass.Int32(v_10) * cutlass.Int32(x.layout.stride[0])
            ).load()
            if mask_1
            else cutlass.BFloat16(0)
        )
        _lane_unroll_loads_0.append(load_1)
    for lane_1 in cutlass.range_constexpr(16):
        ...
        load_1 = _lane_unroll_loads_0[lane_1]

Each lane is one element load with index arithmetic of its own.  Where the
lanes of a thread are neighbours in memory (a flat tile over the ``(n, h,
w)`` elements of an NCHW channel, gathered through ``i // HW`` and ``i %
HW``: runs of four while 4 divides ``HW``; a tile along a contiguous dim),
a run of ``V`` of them is one packet, which a warp loads with one
instruction over ``V`` times the bytes::

    _lane_unroll_loads_0 = []
    for lane_1_run in cutlass.range_constexpr(4):
        lane_1 = lane_1_run * 4
        indices_1 = ...
        ...
        lane_1_packet = _cute_load_v8b_if(
            x.iterator + cutlass.Int32(v_10) * cutlass.Int32(x.layout.stride[0]),
            mask_1,
            ir.VectorType.get([4], cutlass.Uint16.mlir_type),
        )
        for lane_1_element in cutlass.range_constexpr(4):
            _lane_unroll_loads_0.append(
                cutlass.Uint16(lane_1_packet[lane_1_element]).bitcast(cutlass.BFloat16)
            )

The statements are the load phase's own, run for the first lane of each
run; the packet loads at that lane's address under that lane's guard
(``masked_packet_load``: zeros and no memory access where it is false), or
plainly where the element load has none, with the hint of the tensor's
packets (``element_packet_policy``).  The compute phase is untouched: it
reads the same values from the same list, so the kernel computes the same
bits.

A load phase is taken whole or not at all, at the widest ``V`` (16 bytes
at most) that every load of it proves:

- The loop is a load phase as the unroll writes it: bindings of single
  names (each bound once) and appends of loaded names to
  ``_lane_unroll_loads_*`` lists, every load an element load of a bf16 or
  32-bit tensor argument (``PTR.load()``, alone or selected against the
  type's zero), read by its append alone; and the loop behind it (the
  compute phase) binds every name of the load phase again before it reads
  it, a load from its list and any other name by the load phase's own
  statement, so that the values the load phase leaves in them are read by
  nobody.  No name the loop binds is one the final rename merges with
  another.
- With the lanes split into runs (``lane = run * V + v``),
  ``lane_invariant_division`` proves what the run shares: quotients by
  multiples of ``V`` divide the run's first lane, remainders are the first
  lane's plus ``v``, and a comparison of a lane offset with a multiple of
  ``V`` compares the first lane (``lane_run_facts``; integer identities,
  proved on a copy).  In that form the guard must read no value that
  varies with ``v``, and the address must be the tensor's base plus
  offsets in elements, one for each addition to the pointer (CuTe adds
  each to the pointer on its own, sign-extended: ``_pointer_terms``), of
  which one is affine with coefficient one in ``v`` and none reads
  another value that varies with it (``_offset_affine_form`` with the
  proven strides).  An offset is integer arithmetic of names the proof
  knows to hold integers, read through the loop's own bindings (each
  once; the form visits ``_MAX_FORM_NODES`` nodes of it at most), and so
  is every term the form leaves of it: the form reads
  through integer casts, and ``cutlass.Int32(shift * 4)`` of a float
  ``shift`` is no multiple of four, whatever cancels it in the form and
  whatever name the product is bound to.  It is of one index width, sums
  and products of ``Int32`` values (``affine_vector_io._i32_offset``),
  modulo which its form holds: an ``Int32`` sum that wraps and is widened
  behind the wrap (``cutlass.Int64(cutlass.Int32(i + 2147483647)) +
  cutlass.Int64(2147483649)``) reads as ``i + 2**32`` in the form and
  puts lane 0 that far from lane 1.
- Each offset at ``v = 0`` is a multiple of ``V`` (the factors the proof
  holds at the end of the loop) and the tensor's base is proven aligned to
  the packet's bytes (``tensor_proven_base_alignment``): the packet is
  aligned, and the offset that walks the lanes does not wrap within a
  run.  (Offsets that only sum to a multiple could: the forms of
  ``x.iterator + cutlass.Int32(2147483647) + cutlass.Int32(2) +
  cutlass.Int32(i + 2147483647)`` sum to ``i + 2**32``, and its last
  offset wraps between lane 0 and lane 1.)
- A static value is taken for a name the kernel neither binds nor takes as
  a parameter (a module constant): ``constexpr_values`` holds the host's
  last literal for a name, which is not what the launch passes for a
  parameter the host binds again (a literal behind the launch).
- A predicated packet evaluates its address whatever its guard says,
  where the element load's conditional skips it.  So the address of a
  guarded load is one that is defined whatever its names hold
  (``unroll_lane_loads._defined_everywhere``: no quotient but by a
  positive constant, integer conversions of integer arithmetic alone), and
  neither the address nor the guard of any load holds a load of its own.

So where the guard holds, the packet reads the ``V`` elements that the
lanes of the run read, and where it does not, neither reads.  A kernel
without such a load phase renders the same with the knob on.
"""

from __future__ import annotations

import ast
import dataclasses
import math
from typing import TYPE_CHECKING

import torch

from ...language.memory_ops import load as load_op
from ..ast_extension import statement_from_string
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import loop_extent
from ._ast_pass_utils import loop_target_names
from ._ast_pass_utils import merged_names
from ._ast_pass_utils import names_read
from ._ast_pass_utils import names_stored_or_deleted
from ._ast_pass_utils import statement_lists
from .affine_vector_io import _i32_offset
from .affine_vector_io import _offset_affine_form
from .cache_policy_loads import MASKED_PACKET_LOAD_HELPERS
from .cache_policy_loads import element_packet_policy
from .guarded_lanes import _has_tensor_coordinate
from .lane_invariant_division import lane_run_facts
from .packet_access import match_packet_access
from .packet_access import render_masked_packet_load
from .packet_access import render_packet_load
from .persistent_branch_vec import _DTYPE_INFO
from .persistent_branch_vec import _single_tensor_iterator_root
from .unroll_lane_loads import _LIST_PREFIX
from .unroll_lane_loads import _defined_everywhere
from .unroll_lane_loads import _is_load_call

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping

    from ..device_ir import DeviceIR
    from .cache_policy_loads import CachePolicy
    from .lane_invariant_division import LaunchExtents

# The element types whose lanes a predicated packet carries
# (``unroll_lane_loads._PREDICATED_CARRIERS``; ptxas misreads an fp16 lane
# of a predicated packet).
_ELEMENTS = ("cutlass.BFloat16", "cutlass.Float32", "cutlass.Int32", "cutlass.Uint32")
_ELEMENT_DTYPES = (torch.bfloat16, torch.float32, torch.int32, torch.uint32)
# One packet: the widest load of the predicated and the plain forms alike.
_MAX_PACKET_BYTES = 16
# The nodes that the affine form visits of an offset (it reads a binding
# again at every read of its name): a longer offset keeps its element loads.
_MAX_FORM_NODES = 4096


def has_unrolled_lane_packet_sites(device_ir: DeviceIR) -> bool:
    """Whether the kernel loads a bf16 or 32-bit tensor through a coordinate
    computed from tile indices or gathered from a tensor, or under an
    ``extra_mask``: the loads that stay element loads where a plain tile
    load takes the packets of its vector width
    (``guarded_lanes.has_guarded_lane_sites``, of the element types a packet
    carries).  What offers ``cute_unrolled_lane_packets`` to the autotuner;
    structure only: the pass proves each run on the generated code, and a
    kernel without one renders the same either way."""
    for info in device_ir.graphs:
        for node in info.graph.find_nodes(op="call_function", target=load_op):
            tensor = node.args[0] if node.args else None
            value = (
                tensor.meta.get("val") if isinstance(tensor, torch.fx.Node) else None
            )
            if not (isinstance(value, torch.Tensor) and value.dtype in _ELEMENT_DTYPES):
                continue
            if (len(node.args) > 2 and node.args[2] is not None) or (
                _has_tensor_coordinate(node)
            ):
                return True
    return False


@dataclasses.dataclass(frozen=True)
class PacketTensors:
    """What the pass knows of the kernel's tensor arguments
    (``affine_vector_io.packet_tensor_facts`` and the packets' hints)."""

    strides: Mapping[tuple[str, int], int]
    alignments: Mapping[str, int]
    dtypes: Mapping[str, str]
    policies: Mapping[str, CachePolicy | None]


@dataclasses.dataclass(eq=False)
class _Load:
    """One element load of a load phase: ``statement`` binds its name, which
    ``append`` appends to ``collector``."""

    statement: ast.Assign
    append: ast.Expr
    collector: str
    tensor: str
    dtype: str
    guarded: bool


@dataclasses.dataclass(eq=False)
class _Phase:
    """A load phase: ``loop``, of ``lanes`` lanes, a statement of ``block``
    (``placed`` while the proof or the packets stand in its place)."""

    block: list[ast.stmt]
    loop: ast.For
    lanes: int
    loads: list[_Load]
    placed: ast.stmt | None = None

    def place(self, statement: ast.stmt) -> None:
        """Put ``statement`` where the phase stands in its block."""
        current = self.placed or self.loop
        index = next(i for i, s in enumerate(self.block) if s is current)
        self.block[index] = self.placed = statement


def _element_load(value: ast.expr) -> tuple[ast.expr, ast.expr | None] | None:
    """``(pointer, guard)`` of ``PTR.load()`` or ``PTR.load() if GUARD else
    T(0)``, the two forms of an element load; else None."""
    guard = None
    zero = None
    if isinstance(value, ast.IfExp):
        guard, zero, value = value.test, value.orelse, value.body
    access = match_packet_access(value)
    if access is None or access.kind != "load":
        return None
    if zero is not None and not (
        isinstance(zero, ast.Call)
        and call_path_str(zero.func) in _ELEMENTS
        and len(zero.args) == 1
        and not zero.keywords
        and isinstance(zero.args[0], ast.Constant)
        and type(zero.args[0].value) in (int, float)
        and zero.args[0].value == 0
    ):
        return None
    return access.pointer, guard


def _append(statement: ast.stmt) -> tuple[str, str] | None:
    """``(collector, name)`` of ``collector.append(name)`` on a list of the
    lane unroll."""
    if not (
        isinstance(statement, ast.Expr)
        and isinstance(call := statement.value, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "append"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id.startswith(_LIST_PREFIX)
        and len(call.args) == 1
        and not call.keywords
        and isinstance(call.args[0], ast.Name)
    ):
        return None
    return call.func.value.id, call.args[0].id


def _bindings(body: list[ast.stmt]) -> dict[str, ast.Assign] | None:
    """The statements of ``body`` that bind a name, by name, when ``body``
    holds nothing but such bindings (each name once) and appends."""
    found: dict[str, ast.Assign] = {}
    for statement in body:
        if _append(statement) is not None:
            continue
        if not (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(target := statement.targets[0], ast.Name)
            and target.id not in found
        ):
            return None
        found[target.id] = statement
    return found


def _phase(
    block: list[ast.stmt],
    index: int,
    tensors: PacketTensors,
    renamed: frozenset[str],
) -> _Phase | None:
    """``block[index]`` as a load phase the pass may take (the module
    docstring's first item), else None."""
    loop = block[index]
    lanes = loop_extent(loop, kinds=("constexpr",), minimum=2)
    if lanes is None or index + 1 >= len(block):
        return None
    assert isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)
    bindings = _bindings(loop.body)
    if bindings is None or loop.target.id in bindings:
        return None
    if renamed & {loop.target.id, *bindings}:
        return None
    loads: list[_Load] = []
    for position, statement in enumerate(loop.body):
        found = _append(statement)
        if found is None:
            continue
        collector, name = found
        bound = bindings.get(name)
        if bound is None or loop.body.index(bound) > position:
            return None
        element = _element_load(bound.value)
        if element is None:
            return None
        pointer, guard = element
        tensor = _single_tensor_iterator_root(pointer)
        dtype = tensors.dtypes.get(tensor or "")
        if tensor is None or dtype not in _ELEMENTS:
            return None
        # The packet's address is evaluated whatever its guard says: no
        # memory access of its own in it (nor in the guard, which is read
        # for the run's first lane alone).
        if any(
            isinstance(node, ast.Call) and _is_load_call(node)
            for part in (pointer, guard)
            if part is not None
            for node in ast.walk(part)
        ):
            return None
        assert isinstance(statement, ast.Expr)
        loads.append(
            _Load(bound, statement, collector, tensor, dtype, guard is not None)
        )
    if not loads or len({id(load.statement) for load in loads}) != len(loads):
        return None
    loaded = {id(load.statement) for load in loads}
    names = {load.statement.targets[0].id for load in loads}  # type: ignore[attr-defined]
    for statement in loop.body:
        if _append(statement) is not None:
            continue
        # A load is read by its append alone, and every load is one of them.
        if names & names_read(statement):
            return None
        if id(statement) not in loaded and any(
            isinstance(node, ast.Call) and _is_load_call(node)
            for node in ast.walk(statement)
        ):
            return None
    # The compute phase binds every name of the load phase again before it
    # reads it, a load from its list and any other name by the load phase's
    # own statement: nobody reads what the load phase leaves in them.
    compute = block[index + 1]
    if not (
        isinstance(compute, ast.For)
        and isinstance(compute.target, ast.Name)
        and compute.target.id == loop.target.id
        and loop_extent(compute, kinds=("constexpr",), minimum=2) == lanes
    ):
        return None
    collectors = {
        load.statement.targets[0].id: load.collector  # type: ignore[attr-defined]
        for load in loads
    }
    for name, statement in bindings.items():
        first = next(
            (
                later
                for later in compute.body
                if any(
                    isinstance(node, ast.Name) and node.id == name
                    for node in ast.walk(later)
                )
            ),
            None,
        )
        if not (
            isinstance(first, ast.Assign)
            and len(first.targets) == 1
            and isinstance(target := first.targets[0], ast.Name)
            and target.id == name
            and name not in names_read(first.value)
        ):
            return None
        collector = collectors.get(name)
        if collector is None:
            if ast.unparse(first) != ast.unparse(statement):
                return None
        elif not (
            isinstance(first.value, ast.Subscript)
            and isinstance(first.value.value, ast.Name)
            and first.value.value.id == collector
        ):
            return None
    return _Phase(block, loop, lanes, loads)


def _widths(phase: _Phase, tensors: PacketTensors) -> list[int]:
    """The run lengths one packet of every load of ``phase`` can hold,
    widest first: powers of two that divide the lanes, within one packet
    that has a predicated form and that each tensor's base is aligned to."""
    found = []
    width = 2
    while width <= phase.lanes:
        if phase.lanes % width == 0 and all(
            (size := width * _DTYPE_INFO[load.dtype][1]) <= _MAX_PACKET_BYTES
            and size in MASKED_PACKET_LOAD_HELPERS
            and (aligned := tensors.alignments.get(load.tensor, 0)) >= size
            and aligned % size == 0
            for load in phase.loads
        ):
            found.append(width)
        width *= 2
    return found[::-1]


def _split(phase: _Phase, width: int, run: str, lane: str) -> ast.For:
    """The load phase with its lanes in runs of ``width``, for the proof:
    ``for run: for lane: target = run * width + lane; <the phase's body>``
    (the statements themselves, which the proof reads on a copy)."""
    assert isinstance(phase.loop.target, ast.Name)
    outer = statement_from_string(
        f"for {run} in cutlass.range_constexpr({phase.lanes // width}):\n"
        f"    for {lane} in cutlass.range_constexpr({width}):\n"
        f"        {phase.loop.target.id} = {run} * {width} + {lane}"
    )
    assert isinstance(outer, ast.For) and isinstance(outer.body[0], ast.For)
    outer.body[0].body.extend(phase.loop.body)
    return outer


def _pointer_terms(pointer: ast.expr, tensor: str) -> list[ast.expr] | None:
    """The offsets that ``pointer`` adds to ``tensor.iterator``, one for
    each addition, in their order (``x.iterator + A + B``: CuTe adds each
    to the pointer on its own, sign-extended, so a sum of two Int32 offsets
    does not wrap where one Int32 offset of their sum would); None for a
    pointer of another shape."""
    terms: list[ast.expr] = []
    node = pointer
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        terms.append(node.right)
        node = node.left
    if not (
        isinstance(node, ast.Attribute)
        and node.attr == "iterator"
        and isinstance(node.value, ast.Name)
        and node.value.id == tensor
    ) or any(
        isinstance(sub, ast.Attribute) and sub.attr == "iterator"
        for term in terms
        for sub in ast.walk(term)
    ):
        return None
    return terms[::-1]


def _run_proved(
    phase: _Phase,
    proved: ast.For,
    width: int,
    factor_of: Callable[[ast.expr], int],
    is_integer: Callable[[ast.expr], bool],
    integers: frozenset[str],
    tensors: PacketTensors,
    constexpr_values: Mapping[str, int],
) -> bool:
    """Whether the loads of ``phase`` are one aligned packet a run, by
    ``proved``, the proof's form of the run's lane loop (the module
    docstring's items on a run's guard and offsets, on their multiples and
    on a guarded address); ``factor_of``, ``is_integer`` and
    ``integers`` (the names that hold integers) are the proof's
    (``lane_run_facts``)."""
    assert isinstance(proved.target, ast.Name)
    lane = proved.target.id
    # ``proved.body`` is the binding of the phase's lane and then the copies
    # of the phase's statements, in their order.
    statements = proved.body[1:]
    if len(statements) != len(phase.loop.body):
        return False
    definitions: dict[str, ast.expr] = {}
    for statement in proved.body:
        if isinstance(statement, ast.Assign) and isinstance(
            target := statement.targets[0], ast.Name
        ):
            definitions[target.id] = statement.value
    varying: dict[str, bool] = {lane: True}

    def varies(node: ast.AST) -> bool:
        """Whether ``node`` reads the run's lane, itself or through the
        names the loop binds."""
        for name in names_read(node):
            if name not in varying:
                # (a name being resolved does not vary by itself)
                varying[name] = False
                value = definitions.get(name)
                varying[name] = value is not None and varies(value)
            if varying[name]:
                return True
        return False

    integral: dict[str, bool] = {}

    def integer_through(node: ast.expr) -> bool:
        """Whether ``node`` is integer arithmetic, and so is what each name
        of the loop that it reads was bound to.  Each name is judged once:
        an expression expanded through its bindings grows with every read
        of a name."""
        if not is_integer(node):
            return False
        for name in names_read(node):
            value = definitions.get(name)
            if value is None:
                continue
            if name not in integral:
                # (a name being resolved is no integer by itself)
                integral[name] = False
                integral[name] = integer_through(value)
            if not integral[name]:
                return False
        return True

    sizes: dict[str, int] = {}

    def form_nodes(node: ast.expr) -> int:
        """The nodes that ``_offset_affine_form`` visits of ``node``, up to
        the limit: it reads a binding again at every read of its name, and
        through integer casts, sums, differences and products alone."""
        if isinstance(node, ast.Name):
            if node.id not in definitions:
                return 1
            # (a name read ahead of its binding counts as too long)
            return min(1 + sizes.get(node.id, _MAX_FORM_NODES), _MAX_FORM_NODES + 1)
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult)
        ):
            operands = [node.left, node.right]
        elif isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.UAdd, ast.USub)
        ):
            operands = [node.operand]
        elif (
            isinstance(node, ast.Call)
            and call_path_str(node.func) in ("cutlass.Int32", "cutlass.Int64")
            and len(node.args) == 1
            and not node.keywords
        ):
            operands = [node.args[0]]
        else:
            return 1
        total = 1 + sum(form_nodes(operand) for operand in operands)
        return min(total, _MAX_FORM_NODES + 1)

    for name, value in definitions.items():
        sizes[name] = form_nodes(value)

    copies = {
        id(original): copy
        for original, copy in zip(phase.loop.body, statements, strict=True)
    }
    for load in phase.loads:
        copy = copies[id(load.statement)]
        if not isinstance(copy, ast.Assign):
            return False
        element = _element_load(copy.value)
        if element is None:
            return False
        pointer, guard = element
        if (guard is not None) != load.guarded or (guard is not None and varies(guard)):
            return False
        # The packet evaluates its address for a lane whose guard is false.
        if guard is not None and not _defined_everywhere(pointer, integers):
            return False
        terms = _pointer_terms(pointer, load.tensor)
        if terms is None:
            return False
        moving = 0
        for term in terms:
            # An offset is integer arithmetic, through the loop's bindings
            # (the integer cast of a name is an integer whatever the name
            # holds): the affine form below reads through integer casts,
            # where terms of a float under one can cancel.  And it is of
            # one index width, Int32, modulo which the form holds: a sum
            # that wraps in Int32 and is widened behind the wrap is no
            # neighbour of the lane before it.
            if (
                not integer_through(term)
                or not _i32_offset(term)
                or form_nodes(term) > _MAX_FORM_NODES
            ):
                return False
            form = _offset_affine_form(
                term, definitions, dict(tensors.strides), dict(constexpr_values)
            )
            if form is None:
                return False
            linear, constant = form
            step = linear.pop(lane, 0)
            if step not in (0, 1):
                return False
            moving += step
            # The offset of the run's first lane: a multiple of the run
            # (each by itself: the one that walks the lanes then stays
            # within Int32 over a run).
            factor = abs(constant)
            for text, coefficient in linear.items():
                try:
                    leaf = ast.parse(text, mode="eval").body
                except SyntaxError:
                    return False
                # The form reads through integer casts, so a term's
                # coefficient divides it only where the term is integer
                # arithmetic.
                if varies(leaf) or not is_integer(leaf):
                    return False
                factor = math.gcd(factor, coefficient * factor_of(leaf))
            if factor % width:
                return False
        # One offset walks the run's lanes, an element a lane.
        if moving != 1:
            return False
    return True


def _packets(
    phase: _Phase,
    width: int,
    tensors: PacketTensors,
    new_var: Callable[[str], str],
) -> ast.For:
    """The load phase with a packet a run (the module docstring's second
    listing): the phase's statements for each run's first lane, each load a
    packet at that lane's address and its append the packet's lanes."""
    assert isinstance(phase.loop.target, ast.Name)
    target = phase.loop.target.id
    run = new_var(f"{target}_run")
    element_var = new_var(f"{target}_element")
    loop = statement_from_string(
        f"for {run} in cutlass.range_constexpr({phase.lanes // width}):\n"
        f"    {target} = {run} * {width}"
    )
    assert isinstance(loop, ast.For)
    loads = {id(load.statement): load for load in phase.loads}
    appends = {id(load.append): load for load in phase.loads}
    packets: dict[int, str] = {}
    for statement in phase.loop.body:
        load = loads.get(id(statement))
        if load is not None:
            element = _element_load(load.statement.value)
            assert element is not None
            pointer, guard = element
            carrier, itemsize, _flush = _DTYPE_INFO[load.dtype]
            policy = element_packet_policy(tensors.policies, load.tensor)
            source = (
                render_packet_load(
                    ast.unparse(pointer),
                    width,
                    carrier,
                    helper=policy.vector_helper(width * itemsize),
                    kwargs=policy.load_kwargs,
                )
                if guard is None
                else render_masked_packet_load(
                    MASKED_PACKET_LOAD_HELPERS[width * itemsize],
                    ast.unparse(pointer),
                    ast.unparse(guard),
                    width,
                    carrier,
                    policy.masked_priority,
                )
            )
            packet = packets[id(load)] = new_var(f"{target}_packet")
            loop.body.append(statement_from_string(f"{packet} = {source}"))
            continue
        load = appends.get(id(statement))
        if load is not None:
            carrier = _DTYPE_INFO[load.dtype][0]
            loop.body.append(
                statement_from_string(
                    f"for {element_var} in cutlass.range_constexpr({width}):\n"
                    f"    {load.collector}.append({carrier}"
                    f"({packets[id(load)]}[{element_var}]).bitcast({load.dtype}))"
                )
            )
            continue
        loop.body.append(statement)
    return loop


def _proved_phases(
    body: list[ast.stmt],
    split: Mapping[int, tuple[_Phase, int]],
    tensors: PacketTensors,
    *,
    constexpr_values: Mapping[str, int],
    rename_groups: Mapping[str, str] | None,
    launch: LaunchExtents | None,
) -> set[int]:
    """The phases (by ``id``) whose runs one proof over ``body`` takes:
    ``split`` maps the ``id`` of each run's lane loop, which stands in
    ``body`` for its phase, to the phase and the run's length."""
    proved: set[int] = set()

    def inspect(
        loop: ast.For,
        copy: ast.For,
        factor_of: Callable[[ast.expr], int],
        is_integer: Callable[[ast.expr], bool],
        integers: frozenset[str],
    ) -> None:
        found = split.get(id(loop))
        if found is not None and _run_proved(
            found[0],
            copy,
            found[1],
            factor_of,
            is_integer,
            integers,
            tensors,
            constexpr_values,
        ):
            proved.add(id(found[0]))

    lane_run_facts(
        body,
        constexpr_values=constexpr_values,
        rename_groups=rename_groups,
        launch=launch,
        inspect=inspect,
    )
    return proved


def pack_unrolled_lane_loads(
    body: list[ast.stmt],
    new_var: Callable[[str], str],
    tensors: PacketTensors,
    *,
    constexpr_values: Mapping[str, int],
    rename_groups: Mapping[str, str] | None = None,
    launch: LaunchExtents | None = None,
) -> list[ast.stmt]:
    """Load the lanes of each load phase of ``body`` as packets where a run
    of them is proven one (the module docstring); in place.

    ``new_var`` names the loops and packets the pass adds;
    ``rename_groups`` and ``launch`` are those of ``divide_vector_bases``,
    whose proof this is, and ``constexpr_values`` its static values without
    the kernel's parameters (the module docstring's item on static values;
    the names ``body`` binds are dropped here)."""
    renamed = frozenset(merged_names(rename_groups or {}))
    # A name the kernel binds holds what the kernel bound, whatever literal
    # the host has for a name spelled the same.
    bound = {
        name
        for statement in body
        for name in names_stored_or_deleted(statement)
        | {target.id for target in loop_target_names(statement)}
    }
    constexpr_values = {
        name: value for name, value in constexpr_values.items() if name not in bound
    }
    pending = [
        (phase, _widths(phase, tensors))
        for block in statement_lists(body)
        for index in range(len(block))
        if (phase := _phase(block, index, tensors, renamed)) is not None
    ]
    if not pending:
        return body
    # The names of the proof's loops; they leave with the proof.
    run, lane = new_var("lane_run"), new_var("lane_run_lane")
    while pending := [(phase, widths) for phase, widths in pending if widths]:
        # One proof over the kernel for every phase's widest run left.
        split: dict[int, tuple[_Phase, int]] = {}
        for phase, widths in pending:
            width = widths.pop(0)
            outer = _split(phase, width, run, lane)
            phase.place(outer)
            split[id(outer.body[0])] = (phase, width)
        proved = _proved_phases(
            body,
            split,
            tensors,
            constexpr_values=constexpr_values,
            rename_groups=rename_groups,
            launch=launch,
        )
        for phase, width in split.values():
            phase.place(
                _packets(phase, width, tensors, new_var)
                if id(phase) in proved
                else phase.loop
            )
        pending = [
            (phase, widths) for phase, widths in pending if id(phase) not in proved
        ]
    return body
