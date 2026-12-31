"""Widen the bf16 lanes that feed packed fp32 pairs from their packet's
32-bit words, bit for bit.

A bf16 packet loads as a vector of 16-bit carriers, and a lane the kernel
computes on in fp32 is widened where it is read::

    packet = cute.arch.load(ptr, ir.VectorType.get([4], cutlass.Uint16.mlir_type))
    for v_pair in cutlass.range_constexpr(2):
        load = cutlass.Uint16(packet[2 * v_pair]).bitcast(cutlass.BFloat16)
        x = cutlass.Float32(load)
        load_b = cutlass.Uint16(packet[2 * v_pair + 1]).bitcast(cutlass.BFloat16)
        x_b = cutlass.Float32(load_b)
        y, y_b = cute.arch.fma_packed_f32x2((x, x_b), ...)

The load fills 32-bit registers, two lanes to a word.  ptxas splits each
word into its halves (a byte permute for the upper one) and widens each half
with a shift, three instructions a word, and NVVM turns any integer spelling
of a 16-bit lane's widening back into that conversion.  A bf16 value is the
upper half of the fp32 with the same value, so the two lanes of a word are
``word << 16`` and ``word & 0xFFFF0000``: two instructions a word, once the
packet loads as words and the lanes are taken from them::

    packet = cute.arch.load(ptr, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
    for v_pair in cutlass.range_constexpr(2):
        load = (cutlass.Uint32(packet[v_pair]) << cutlass.Uint32(16)).bitcast(
            cutlass.Float32
        )
        x = cutlass.Float32(load)
        load_b = (cutlass.Uint32(packet[v_pair]) & cutlass.Uint32(4294901760)).bitcast(
            cutlass.Float32
        )
        x_b = cutlass.Float32(load_b)

The lanes hold the bits the conversion gives them (it is that shift, for
every bf16 value, the NaNs and subnormals included), so every result stays
bit for bit.  A register cache that an earlier sweep fills with a packet's
lanes for a later one (``fuse_two_pass_loads``) then holds the widened
lanes, in the same slots.

Only lanes that packed fp32 pairs read are rewritten, and only whole
packets.  A packed operation needs both lanes in full registers, so the
rewrite saves an instruction a word there.  A scalar sum or difference
reads the bf16 half of a register directly (``FHADD.BF16``, why
``pair_lane_math`` leaves those scalar), and a lane with any other reader
keeps the 16-bit carrier it is spelled on, as does the packet it comes from
and every cache that packet fills.  The rules, each over the whole kernel:

- a lane name is bound once, to ``cutlass.Uint16(source).bitcast(
  cutlass.BFloat16)`` or to that under a select whose other arm is
  ``cutlass.BFloat16(0)``, and read only as ``cutlass.Float32(lane)``, an
  operand of a packed pair or the value of a name read only as such
  operands;
- its source is a lane ``packet[k]`` of a packet of an even number (at
  least four) of 16-bit carriers, ``k`` spelled ``2 * e``, ``2 * e + 1`` or
  as a constant, or an element of a 16-bit register cache;
- a packet is bound once, to a packet load, and read only as such lane
  sources and as the values ``cache[i] = packet[k]`` stores;
- a cache is allocated once and otherwise only written by such stores and
  read as such lane sources.

The pass runs last, under ``cute_pair_lane_math`` (the pairs are its), so
no pass that matches a packet's lanes sees the rewritten ones.  It does not
run in a CTA whose row-invariant operands ``share_row_invariant_operands``
is to stage (``passes.pipeline._widen_lane_words_on``): that pass copies an
operand's packets of 16-bit carriers into its image.
"""

from __future__ import annotations

import ast
import dataclasses
from typing import TYPE_CHECKING
from typing import TypeGuard

from ..ast_extension import expr_from_string
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import deep_clone
from .packet_access import match_packet_access
from .packet_access import vector_type_source
from .pair_lane_math import _PACKED_ARITHMETIC
from .pair_lane_math import EXP_PAIR_HELPER

if TYPE_CHECKING:
    from .packet_access import PacketAccess

_UINT16 = "cutlass.Uint16"
_UINT32 = "cutlass.Uint32"
_BF16 = "cutlass.BFloat16"
_FP32 = "cutlass.Float32"
_RMEM_TENSOR = "cute.make_rmem_tensor"
# The packed operations whose operands are pairs of lanes, each pair a tuple.
_PAIR_TUPLE_CALLS = frozenset(_PACKED_ARITHMETIC.values())
# The pair helpers that take the two lanes as plain arguments.
_PAIR_ARGUMENT_CALLS = frozenset({EXP_PAIR_HELPER})
_MIN_PACKET_LANES = 4


@dataclasses.dataclass(eq=False)
class _Lane:
    """One bf16 lane binding: ``name = cast [if mask else cutlass.BFloat16(0)]``
    where ``cast`` is ``cutlass.Uint16(source).bitcast(cutlass.BFloat16)`` and
    ``source`` subscripts ``root`` (a packet or a cache)."""

    name: str
    root: str
    source: ast.Subscript
    cast: ast.Call
    select: ast.IfExp | None
    assign: ast.Assign


@dataclasses.dataclass(eq=False)
class _Copy:
    """``cache[i] = packet[k]``."""

    cache: str
    packet: str
    source: ast.Subscript
    assign: ast.Assign


class _Kernel:
    """The names of one kernel body: their bindings, their reads and the
    parent of every node."""

    def __init__(self, body: list[ast.stmt]) -> None:
        self.parents: dict[int, ast.AST] = {}
        self.reads: dict[str, list[ast.Name]] = {}
        self.stores: dict[str, list[ast.Name]] = {}
        for statement in body:
            for parent in ast.walk(statement):
                for child in ast.iter_child_nodes(parent):
                    self.parents[id(child)] = parent
                if isinstance(parent, ast.Name):
                    table = (
                        self.reads if isinstance(parent.ctx, ast.Load) else self.stores
                    )
                    table.setdefault(parent.id, []).append(parent)

    def parent(self, node: ast.AST) -> ast.AST | None:
        return self.parents.get(id(node))

    def binding(self, name: str) -> ast.Assign | None:
        """The assignment that alone binds ``name``, when it is ``name = value``."""
        stores = self.stores.get(name, [])
        if len(stores) != 1:
            return None
        assign = self.parent(stores[0])
        if isinstance(assign, ast.Assign) and assign.targets == [stores[0]]:
            return assign
        return None


def _expr(template: str, **placeholders: ast.AST) -> ast.expr:
    expr = expr_from_string(template, **placeholders)
    assert isinstance(expr, ast.expr)
    return expr


def _is_call(node: ast.AST | None, path: str, arity: int) -> TypeGuard[ast.Call]:
    return (
        isinstance(node, ast.Call)
        and call_path_str(node.func) == path
        and len(node.args) == arity
        and not node.keywords
    )


def _word_and_half(index: ast.expr) -> tuple[ast.expr, int] | None:
    """``(word, half)`` of the lane ``index`` of a packet: lane ``2 * e`` is
    the lower half of word ``e`` and lane ``2 * e + 1`` its upper half."""
    if isinstance(index, ast.Constant):
        if type(index.value) is not int or index.value < 0:
            return None
        return ast.Constant(value=index.value // 2), index.value % 2
    half = 0
    if (
        isinstance(index, ast.BinOp)
        and isinstance(index.op, ast.Add)
        and isinstance(index.right, ast.Constant)
        and type(index.right.value) is int
        and index.right.value == 1
    ):
        half = 1
        index = index.left
    if (
        isinstance(index, ast.BinOp)
        and isinstance(index.op, ast.Mult)
        and isinstance(index.left, ast.Constant)
        and type(index.left.value) is int
        and index.left.value == 2
    ):
        return index.right, half
    return None


def _lane(kernel: _Kernel, source: ast.Subscript, root: str) -> _Lane | None:
    """The lane binding whose bf16 value is the bitcast of ``source``."""
    carrier = kernel.parent(source)
    if not (_is_call(carrier, _UINT16, 1) and carrier.args[0] is source):
        return None
    bitcast = kernel.parent(carrier)
    if not (
        isinstance(bitcast, ast.Attribute)
        and bitcast.attr == "bitcast"
        and bitcast.value is carrier
    ):
        return None
    cast = kernel.parent(bitcast)
    if not (
        isinstance(cast, ast.Call)
        and cast.func is bitcast
        and len(cast.args) == 1
        and not cast.keywords
        and call_path_str(cast.args[0]) == _BF16
    ):
        return None
    value: ast.AST = cast
    select = kernel.parent(cast)
    if isinstance(select, ast.IfExp):
        zero = select.orelse
        if not (
            select.body is cast
            and _is_call(zero, _BF16, 1)
            and isinstance(zero.args[0], ast.Constant)
            and type(zero.args[0].value) is int
            and zero.args[0].value == 0
        ):
            return None
        value = select
    else:
        select = None
    assign = kernel.parent(value)
    if not (
        isinstance(assign, ast.Assign)
        and assign.value is value
        and len(assign.targets) == 1
        and isinstance(target := assign.targets[0], ast.Name)
        and kernel.binding(target.id) is assign
    ):
        return None
    return _Lane(target.id, root, source, cast, select, assign)


def _pair_operand(kernel: _Kernel, node: ast.expr) -> bool:
    """Whether ``node`` (or ``cutlass.Float32(node)``) is one lane of an
    operand of a packed pair."""
    parent = kernel.parent(node)
    if _is_call(parent, _FP32, 1):
        assert isinstance(parent, ast.Call)
        node = parent
        parent = kernel.parent(node)
    if isinstance(parent, ast.Call):
        return (
            call_path_str(parent.func) in _PAIR_ARGUMENT_CALLS
            and not parent.keywords
            and any(argument is node for argument in parent.args)
        )
    if not (isinstance(parent, ast.Tuple) and len(parent.elts) == 2):
        return False
    call = kernel.parent(parent)
    return (
        isinstance(call, ast.Call)
        and call_path_str(call.func) in _PAIR_TUPLE_CALLS
        and not call.keywords
        and any(argument is parent for argument in call.args)
    )


def _feeds_pairs_only(kernel: _Kernel, lane: str) -> bool:
    """Whether every read of the bf16 ``lane`` widens it for a packed pair:
    as its operand, or as the one value of a name read only as operands."""
    reads = kernel.reads.get(lane, [])
    if not reads:
        return False
    for read in reads:
        widened = kernel.parent(read)
        if not (_is_call(widened, _FP32, 1)):
            return False
        assert isinstance(widened, ast.Call)
        assign = kernel.parent(widened)
        if isinstance(assign, ast.Assign) and assign.value is widened:
            if not (
                len(assign.targets) == 1
                and isinstance(target := assign.targets[0], ast.Name)
                and kernel.binding(target.id) is assign
            ):
                return False
            uses = kernel.reads.get(target.id, [])
            if not uses or not all(_pair_operand(kernel, use) for use in uses):
                return False
        elif not _pair_operand(kernel, widened):
            return False
    return True


def _packets(kernel: _Kernel) -> dict[str, PacketAccess]:
    """The names bound once to a load of an even number, at least four, of
    16-bit carriers."""
    result: dict[str, PacketAccess] = {}
    for name in kernel.stores:
        assign = kernel.binding(name)
        if assign is None:
            continue
        access = match_packet_access(assign.value)
        if (
            access is not None
            and access.is_vector
            and access.carrier == _UINT16
            and access.width is not None
            and access.width >= _MIN_PACKET_LANES
            and access.width % 2 == 0
        ):
            result[name] = access
    return result


def _caches(kernel: _Kernel) -> dict[str, ast.Call]:
    """The names bound once to a register fragment of 16-bit carriers."""
    result: dict[str, ast.Call] = {}
    for name in kernel.stores:
        assign = kernel.binding(name)
        if assign is None:
            continue
        value = assign.value
        if _is_call(value, _RMEM_TENSOR, 2) and call_path_str(value.args[1]) == _UINT16:
            assert isinstance(value, ast.Call)
            result[name] = value
    return result


def _copy(
    kernel: _Kernel, source: ast.Subscript, packet: str, caches: dict[str, ast.Call]
) -> _Copy | None:
    """The store ``cache[i] = source`` of a packet's lane into a cache."""
    assign = kernel.parent(source)
    if not (
        isinstance(assign, ast.Assign)
        and assign.value is source
        and len(assign.targets) == 1
        and isinstance(target := assign.targets[0], ast.Subscript)
        and isinstance(target.value, ast.Name)
        and target.value.id in caches
    ):
        return None
    return _Copy(target.value.id, packet, source, assign)


def _widened(source: ast.Subscript) -> ast.expr:
    """The fp32 value of the bf16 lane ``source`` (``packet[k]``) of a packet
    that loads as 32-bit words."""
    parts = _word_and_half(source.slice)
    assert parts is not None and isinstance(source.value, ast.Name)
    word, half = parts
    operation = "& cutlass.Uint32(0xFFFF0000)" if half else "<< cutlass.Uint32(16)"
    return _expr(
        f"({_UINT32}({source.value.id}[{{word}}]) {operation}).bitcast({_FP32})",
        word=deep_clone(word),
    )


def widen_lane_words(
    body: list[ast.stmt], *, target_device_capability: tuple[int, int] | None
) -> list[ast.stmt]:
    """``body`` with the qualifying bf16 packets loaded as 32-bit words and
    their lanes widened from the words (module docstring).  In place."""
    if target_device_capability is None or target_device_capability < (10, 0):
        # The packed fp32 pairs are sm_100's.
        return body
    kernel = _Kernel(body)
    packets = _packets(kernel)
    if not packets:
        return body
    caches = _caches(kernel)
    roots = (*packets, *caches)
    lanes: dict[str, list[_Lane]] = {root: [] for root in roots}
    copies: dict[str, list[_Copy]] = {root: [] for root in roots}
    stores: dict[str, list[ast.Assign]] = {root: [] for root in roots}
    sound = set(roots)
    for root in roots:
        for read in kernel.reads.get(root, []):
            element = kernel.parent(read)
            if not (
                isinstance(element, ast.Subscript)
                and element.value is read
                and not isinstance(element.slice, (ast.Slice, ast.Tuple))
            ):
                # Passed on whole, sliced or aliased.
                sound.discard(root)
                continue
            if not isinstance(element.ctx, ast.Load):
                assign = kernel.parent(element)
                if (
                    root in caches
                    and isinstance(assign, ast.Assign)
                    and assign.targets == [element]
                ):
                    stores[root].append(assign)
                else:
                    sound.discard(root)
                continue
            if root in packets:
                width = packets[root].width
                assert width is not None
                parts = _word_and_half(element.slice)
                if parts is None or (
                    isinstance(element.slice, ast.Constant)
                    and type(element.slice.value) is int
                    and element.slice.value >= width
                ):
                    sound.discard(root)
                    continue
                copy = _copy(kernel, element, root, caches)
                if copy is not None:
                    copies[root].append(copy)
                    copies[copy.cache].append(copy)
                    continue
            lane = _lane(kernel, element, root)
            if lane is None or not _feeds_pairs_only(kernel, lane.name):
                sound.discard(root)
            else:
                lanes[root].append(lane)
    for cache in caches:
        # Only lanes of packets are stored into a cache.
        copied = {id(copy.assign) for copy in copies[cache]}
        if any(id(assign) not in copied for assign in stores[cache]):
            sound.discard(cache)
    # A packet and the caches it fills, and a cache and the packets that
    # fill it, are rewritten together or not at all.
    changed = True
    while changed:
        changed = False
        for root in sorted(sound):
            if any(
                copy.cache not in sound or copy.packet not in sound
                for copy in copies[root]
            ):
                sound.discard(root)
                changed = True
    for root in roots:
        if root not in sound:
            continue
        if root in packets:
            access = packets[root]
            vector_type = access.vector_type
            assert vector_type is not None and access.width is not None
            # The vector type is the operand behind the pointer (and behind
            # the predicate of a predicated load): replaced, not edited, so
            # that no other call sharing the node changes with it.
            arguments = access.call.args
            position = next(
                index
                for index, argument in enumerate(arguments)
                if argument is vector_type
            )
            arguments[position] = _expr(vector_type_source(access.width // 2, _UINT32))
            for copy in copies[root]:
                copy.assign.value = _widened(copy.source)
        else:
            caches[root].args[1] = _expr(_FP32)
        for lane in lanes[root]:
            widened = (
                _widened(lane.source)
                if root in packets
                else _expr(f"{_FP32}({{element}})", element=lane.source)
            )
            if lane.select is None:
                lane.assign.value = widened
            else:
                lane.select.body = widened
                lane.select.orelse = _expr(f"{_FP32}(0)")
    return body
