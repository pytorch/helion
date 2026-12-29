"""Multiply int8 matrices on the BF16 tensor cores, exactly.

The tensor cores of sm_100 and sm_103 multiply BF16 about twelve times as fast as
int8.  BF16 holds every int8 value, and fp32 adds integers exactly while no partial
sum passes 2**24 in magnitude.  So ``hl.dot`` of two int8 operands can convert them to
BF16 and accumulate in fp32, and give the int32 result bit for bit, where the bounds
of the operands and the length of K say that much.

:class:`~.narrow_int64_casts._Ranges` bounds the operands: an int8 activation by 128,
the weights that a kernel unpacks from 4-bit or 2-bit codes by the range of the codes.
A sum starts at an int32 zero, runs through the products and the K loops that carry
it, and is converted to int32 where anything but a float conversion reads it.

Two rewrites of the int32 program come first.  Both keep its result, which wraps
around in whatever order it is added up:

* A K loop that adds several products to one sum, as one over packed weights does for
  the codes of a byte, becomes one loop for each product.  The tensor-core lowerings
  take a loop that holds a single product.
* A sum that can pass 2**24 is cut: K into ranges, and the sum into one per range,
  added up in int32.  1,024 products of full-range int8 values fit.  A tile of K then
  lies in one range, in a provided config too.

A sum that would need more than 16 loops stays in int8: one product of full-range
operands with a K above 16,384 does.

A kernel that the MMA dataflow programs take (``cute_mma_dag``: groups of codes with a
scale each) stays in int8, which they multiply with a tile of K in registers.  Their
matcher needs prepared graphs, so the rewrite follows the lowerings and prepares the
nodes that it adds.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
import operator
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import torch

from ...language import _tracing_ops
from ...language import creation_ops
from ...language import matmul_ops
from ...language import tile_ops
from ..compile_environment import CompileEnvironment
from ..compile_environment import FixedBlockSizeSource
from ..device_ir import ForLoopGraphInfo
from ..device_ir import merge_equal_values
from ..fx_side_effects import is_impure_node
from ..inductor_lowering import prepare_added_node_lowering
from .narrow_int64_casts import _Ranges

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.fx import Node

    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..host_function import HostFunction

_EXACT = 1 << 24
_TARGETS = ((10, 0), (10, 3))
# More loops than this for one sum cost more to compile than they save.
_MOST_LOOPS = 16
_CONVERT = torch.ops.prims.convert_element_type.default
_FLOATS = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_CARRIES = (_tracing_ops._new_var, _tracing_ops._phi)
_ADDED = "exact_int8_products_added"


def _placeholders(info: GraphInfo) -> list[Node]:
    return list(info.graph.find_nodes(op="placeholder"))


def _outputs(info: GraphInfo) -> list[object]:
    (output,) = info.graph.find_nodes(op="output")
    (values,) = output.args
    return list(values) if isinstance(values, (list, tuple)) else [values]


def _unmasked(side: object) -> Node:
    """An operand without the mask that zeroes the lanes past the end of K."""
    node = cast("Node", side)
    while node.target is _tracing_ops._mask_to and node.args[1] == 0:
        node = cast("Node", node.args[0])
    return node


@dataclass
class _Sum:
    """The nodes that hold one running sum, from its zero to its last value."""

    zero: Node
    members: dict[Node, None] = field(default_factory=dict)
    products: list[Node] = field(default_factory=list)
    readers: list[tuple[Node, Node]] = field(default_factory=list)


class _Loop(NamedTuple):
    """A K loop that adds products to a sum: its call and the phi of its result."""

    call: Node
    phi: Node
    info: ForLoopGraphInfo
    products: list[Node]
    begin: int
    end: int


class _Sums:
    def __init__(self, device_ir: DeviceIR) -> None:
        self.device_ir = device_ir
        self.facts = CompileEnvironment.current().config_spec.matmul_facts
        self.info = {info.graph: info for info in device_ir.graphs}
        self.ranges: dict[torch.fx.Graph, _Ranges] = {}
        # The one call of each loop graph; None for a graph called twice.
        self.calls: dict[int, Node | None] = {}
        for info in device_ir.graphs:
            for node in info.graph.nodes:
                if _tracing_ops.is_for_loop_target(node.target):
                    graph_id = cast("int", node.args[0])
                    self.calls[graph_id] = None if graph_id in self.calls else node

    def find(self) -> list[_Sum]:
        found = [
            self._follow(node)
            for info in self.device_ir.graphs
            for node in info.graph.nodes
            if node.target is creation_ops.full
            and node.meta["val"].dtype == torch.int32
            and node.args[1] == 0
        ]
        return [total for total in found if total is not None and total.products]

    def _follow(self, zero: Node) -> _Sum | None:
        """The sum that starts at ``zero``, or None where it is no plain sum of int8
        products in ``for`` loops."""
        total = _Sum(zero)
        pending = [zero]
        while pending:
            node = pending.pop()
            if node in total.members:
                continue
            total.members[node] = None
            for user in node.users:
                following = self._next(total, node, user)
                if following is None:
                    return None
                pending += following
        return total if all(self._made_of(total, m) for m in total.members) else None

    def _next(self, total: _Sum, node: Node, user: Node) -> list[Node] | None:
        """The members that ``user`` makes of the member ``node``; None to give up."""
        if user.target in _CARRIES:
            return [user]
        if user.target is matmul_ops.dot:
            lhs, rhs, acc, out_dtype = user.args
            fact_id = user.meta.get(matmul_ops.MATMUL_FACT_ID_META)
            if (
                acc is not node
                or node in (lhs, rhs)
                or out_dtype not in (None, torch.int32)
                or cast("Node", lhs).meta["val"].dtype != torch.int8
                or cast("Node", rhs).meta["val"].dtype != torch.int8
                or not isinstance(fact_id, int)
            ):
                return None
            total.products.append(user)
            return [user]
        if user.target is _tracing_ops._for_loop:
            info = self.device_ir.graphs[cast("int", user.args[0])]
            args = cast("list[object]", user.args[3])
            inner = _placeholders(info)
            return [inner[i] for i, arg in enumerate(args) if arg is node]
        if user.op == "output":
            info = self.info[user.graph]
            call = self.calls.get(info.graph_id)
            if not isinstance(info, ForLoopGraphInfo) or call is None:
                return None
            positions = [i for i, out in enumerate(_outputs(info)) if out is node]
            return [
                item
                for item in call.users
                if item.target is operator.getitem and item.args[1] in positions
            ]
        if user.target is not torch.ops.aten.sym_size.int:
            total.readers.append((user, node))
        return []

    def _made_of(self, total: _Sum, member: Node) -> bool:
        """Whether ``member`` gets its value from members alone."""
        if member is total.zero or member in total.products:
            return True
        if member.op == "placeholder":
            info = self.info[member.graph]
            return (
                isinstance(info, ForLoopGraphInfo)
                and info.placeholder_to_outer_arg(member) in total.members
            )
        if member.target is operator.getitem:
            call = cast("Node", member.args[0])
            inner = self.device_ir.graphs[cast("int", call.args[0])]
            return _outputs(inner)[cast("int", member.args[1])] in total.members
        return all(source in total.members for source in member.all_input_nodes)

    def weight(self, product: Node) -> int:
        """The greatest magnitude of one element of A times one of B."""
        if product.graph not in self.ranges:
            self.ranges[product.graph] = _Ranges(product.graph, self.device_ir)
        weight = 1
        for side in product.args[:2]:
            # (An int8 value has the range of its dtype at least.)
            bounds = self.ranges[product.graph].of(_unmasked(side))
            low, high = cast("tuple[int, int]", bounds)
            weight *= max(-low, high)
        return weight

    def loops(self, total: _Sum) -> list[_Loop] | None:
        """The K loops of ``total`` in order; None where it has another form.

        Each is one loop over a K of known length that carries the sum alone, in the
        graph of the zero, and nothing else reads the sum before the last has run."""
        found = []
        value = total.zero
        members = total.members
        while calls := [
            user for user in value.users if user.target is _tracing_ops._for_loop
        ]:
            call = calls[0]
            info = self.device_ir.graphs[cast("int", call.args[0])]
            phis = [user for user in value.users if user.target is _tracing_ops._phi]
            begins, ends = (cast("list[object]", call.args[i]) for i in (1, 2))
            if (
                len(calls) != 1
                or len(phis) != 1
                or not isinstance(info, ForLoopGraphInfo)
                or self.calls[info.graph_id] is not call
                or len(_placeholders(info)) != 1
                or _outputs(info) != [out for out in _outputs(info) if out in members]
                or len(_outputs(info)) != 1
                or not len(begins) == len(ends) == len(info.block_ids) == 1
                or type(begins[0]) is not int
                or type(ends[0]) is not int
                or any(
                    is_impure_node(node)
                    for node in info.graph.nodes
                    if node.op == "call_function"
                )
            ):
                return None
            products = [node for node in info.graph.nodes if node in total.products]
            facts = [
                self.facts[product.meta[matmul_ops.MATMUL_FACT_ID_META]]
                for product in products
            ]
            if not products or any(
                fact.k_block_id != info.block_ids[0] for fact in facts
            ):
                return None
            found.append(_Loop(call, phis[0], info, products, begins[0], ends[0]))
            value = phis[0]
        in_loops = sum(len(loop.products) for loop in found)
        last = [value] * len(total.readers)
        if in_loops != len(total.products) or [m for _, m in total.readers] != last:
            return None
        return found


class _Part(NamedTuple):
    """A product over a range of K, which gets a loop of its own, and the greatest
    magnitude of its sum."""

    loop: _Loop
    product: Node
    begin: int
    end: int
    bound: int


def _parts(sums: _Sums, loops: list[_Loop]) -> list[_Part] | None:
    """Each product over the longest ranges of K whose sums fp32 holds; None where
    they are too many."""
    parts: list[_Part] = []
    for loop in loops:
        for product in loop.products:
            weight = sums.weight(product)
            length = step = loop.end - loop.begin
            if length * weight > _EXACT:
                step = 1 << (_EXACT // weight).bit_length() - 1
            if len(parts) + -(-length // step) > _MOST_LOOPS:
                return None
            for begin in range(loop.begin, loop.end, step):
                end = min(begin + step, loop.end)
                parts.append(_Part(loop, product, begin, end, (end - begin) * weight))
    return parts


def _segments(parts: list[_Part]) -> list[list[_Part]]:
    """Runs of loops that fp32 can add to one sum."""
    found: list[list[_Part]] = []
    bound = _EXACT
    for part in parts:
        bound += part.bound
        if bound > _EXACT or not found:
            found.append([])
            bound = part.bound
        found[-1].append(part)
    return found


def _fit_tiles(device_ir: DeviceIR, parts: list[_Part]) -> bool:
    """Keep every tile of K inside one range, for every config.  False where a fixed
    or a registered tile is too long for that, or where the kernel reads what the cut
    changes: how many tiles a loop has, and of a tile that a config sizes, which may
    get shorter in every loop that shares its size, the number and the bounds.  The
    size of every other tile has to be a constant or a config's own then, or it may
    be computed from that one's."""
    env = CompileEnvironment.current()
    offsets: dict[int, set[int]] = {}
    for part in parts:
        if part.begin != part.loop.begin:
            (block_id,) = part.loop.info.block_ids
            offsets.setdefault(block_id, set()).add(part.begin - part.loop.begin)
    if not offsets:
        return True
    read = _tile_facts(device_ir)
    computes_a_size = any(
        isinstance(source := block.block_size_source, FixedBlockSizeSource)
        and type(source.value) is not int
        for block in env.block_sizes
    )
    specs = []
    for block_id, starts in offsets.items():
        source = env.block_sizes[block_id].block_size_source
        if (block_id, tile_ops.tile_count) in read:
            return False
        if isinstance(source, FixedBlockSizeSource):
            size = source.value
            if type(size) is not int or any(start % size for start in starts):
                return False
            continue
        if computes_a_size or any(of == block_id for of, _ in read):
            return False
        spec = env.config_spec.block_sizes.block_id_lookup(block_id)
        # (The ranges are powers of two: a tile that fits the shortest divides all.)
        if spec.min_size > min(starts):
            return False
        specs.append((spec, min(starts)))
    for spec, longest in specs:
        spec.cap(longest)
    device_ir.noncanonical_task_origin_block_ids.update(offsets)
    return True


def _tile_facts(device_ir: DeviceIR) -> set[tuple[int | None, object]]:
    """The blocks whose tiles the kernel counts, numbers or bounds, each with the
    function that does."""
    facts = {
        tile_ops.tile_count,
        tile_ops.tile_id,
        tile_ops.tile_begin,
        tile_ops.tile_end,
    }
    env = CompileEnvironment.current()
    return {
        (env.get_block_id(cast("Node", node.args[0]).meta["val"]), node.target)
        for info in device_ir.graphs
        for node in info.graph.nodes
        if node.target in facts
    }


def _like(
    model: Node,
    target: Callable[..., object],
    args: tuple,
    before: Node,
    name: str | None = None,
    **meta: object,
) -> Node:
    """``target(*args)`` ahead of ``before``, with the source of ``model``."""
    with before.graph.inserting_before(before):
        made = before.graph.create_node("call_function", target, args, name=name)
    made.meta = {
        **{k: model.meta[k] for k in ("location", "stack_trace") if k in model.meta},
        **meta,
        _ADDED: True,
    }
    return made


def _converted(value: Node, dtype: torch.dtype, before: Node) -> Node:
    val = value.meta["val"].to(dtype)
    return _like(value, _CONVERT, (value, dtype), before, val=val)


def _operand(side: Node, before: Node) -> Node:
    """``side`` in BF16, converted inside its mask as a kernel would write it."""
    if side.target is not _tracing_ops._mask_to:
        return _converted(side, torch.bfloat16, before)
    inner = _operand(cast("Node", side.args[0]), before)
    val = side.meta["val"].to(torch.bfloat16)
    return _like(side, _tracing_ops._mask_to, (inner, *side.args[1:]), before, val=val)


def _body(sums: _Sums, total: _Sum, part: _Part, name: str) -> ForLoopGraphInfo:
    """The body of the loop of ``part``: one BF16 product, summed in fp32 as ``name``."""
    loop = part.loop
    copy = cast("ForLoopGraphInfo", loop.info.copy())
    nodes = dict(zip(loop.info.graph.nodes, copy.graph.nodes, strict=True))
    for member in total.members:
        if member in nodes:
            nodes[member].meta["val"] = member.meta["val"].to(torch.float32)
    old = nodes[part.product]
    carried = nodes[cast("Node", loop.products[0].args[2])]
    lhs, rhs = (_operand(cast("Node", side), old) for side in old.args[:2])
    args = (lhs, rhs, carried, None)
    product = _like(old, matmul_ops.dot, args, old, name=name, **old.meta)
    fact_id = part.product.meta[matmul_ops.MATMUL_FACT_ID_META]
    fact = sums.facts[fact_id]._replace(
        static_k=part.end - part.begin,
        lhs_dtype=torch.bfloat16,
        rhs_dtype=torch.bfloat16,
    )
    if part.begin == loop.begin:
        sums.facts[fact_id] = fact
    else:
        product.meta[matmul_ops.MATMUL_FACT_ID_META] = len(sums.facts)
        sums.facts.append(fact)
    (output,) = copy.graph.find_nodes(op="output")
    output.args = ([product],)
    copy.graph.eliminate_dead_code(is_impure_node=is_impure_node)
    return copy


def _prepare(device_ir: DeviceIR) -> None:
    """Lower the nodes that the rewrite added, in the order they run."""
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.meta.pop(_ADDED, False):
                prepare_added_node_lowering(info.graph, node)


def _mma_dag_takes(func: HostFunction, device_ir: DeviceIR) -> bool:
    """Whether the kernel is an MMA dataflow program, by a trial of its matcher
    that leaves the binding's guards and keys alone."""
    from .cute_mma_dag import match_mma_dag

    env = CompileEnvironment.current()
    facts = env.codegen_facts()
    try:
        with func, func.lent_device_ir(device_ir), env.shape_env.suppress_guards():
            return match_mma_dag(device_ir.graphs) is not None
    finally:
        env.restore_codegen_facts(facts)


def _rewrite(sums: _Sums, total: _Sum, parts: list[_Part]) -> dict[Node, Node]:
    """Run ``parts`` in place of the loops of ``total``.  Returns what replaced the
    nodes that a nested graph can name as an argument."""
    device_ir = sums.device_ir
    zero = total.zero
    segments = _segments(parts)
    # The lane loops know a carried sum by the name that its values share, up to a
    # number at the end.
    names = [f"{zero.name}_part{index}" for index in range(len(segments))]
    bodies = [
        _body(sums, total, part, name)
        for name, segment in zip(names, segments, strict=True)
        for part in segment
    ]
    # The first part of a loop takes the place of its graph, the others get their own.
    taken: set[int] = set()
    running: Node | None = None
    value = zero
    for name, segment in zip(names, segments, strict=True):
        value = _like(
            zero,
            creation_ops.full,
            (zero.args[0], 0.0, torch.float32, *zero.args[3:]),
            segment[0].loop.call,
            name=name,
            val=zero.meta["val"].to(torch.float32),
        )
        for part in segment:
            loop, body = part.loop, bodies.pop(0)
            graph_id = loop.info.graph_id
            if graph_id in taken:
                graph_id = device_ir.add_graph(
                    body.graph,
                    ForLoopGraphInfo,
                    node_args=[value],
                    block_ids=[*loop.info.block_ids],
                )
            else:
                taken.add(graph_id)
                loop.info.graph = body.graph
                loop.info.node_args = [value]
            args = (graph_id, [part.begin], [part.end], [value])
            call = _like(loop.call, _tracing_ops._for_loop, args, loop.call)
            call.meta |= {
                k: v
                for k, v in loop.call.meta.items()
                if k not in call.meta and k != "lowering"
            }
            item = _like(loop.call, operator.getitem, (call, 0), loop.call)
            phi = _like(loop.phi, _tracing_ops._phi, (value, item), loop.call)
            item.meta["val"] = phi.meta["val"] = value.meta["val"]
            value = phi
        if len(segments) > 1:
            last = segment[-1].loop.call
            whole = _converted(value, torch.int32, last)
            running = (
                whole
                if running is None
                else _like(
                    zero,
                    torch.ops.aten.add.Tensor,
                    (running, whole),
                    last,
                    val=whole.meta["val"],
                )
            )
    end = parts[-1].loop.call
    replaced: dict[Node, Node] = {}
    for reader, member in total.readers:
        if len(segments) == 1 and _is_float_conversion(reader):
            # A float holds the same number whichever of the two it comes from.
            reader.replace_input_with(member, value)
            continue
        if running is None:
            running = _converted(value, torch.int32, end)
        reader.replace_input_with(member, running)
        replaced[member] = running
    for reader, _ in total.readers:
        if reader.target is _CONVERT and reader.args == (value, torch.float32):
            merge_equal_values(value, reader, device_ir.graphs.__getitem__)
            replaced[reader] = value
    for node in reversed(list(zero.graph.nodes)):
        if node in total.members or any(node is part.loop.call for part in parts):
            zero.graph.erase_node(node)
    return replaced


def _is_float_conversion(node: Node) -> bool:
    return node.target is _CONVERT and node.args[1] in _FLOATS


def multiply_int8_in_bf16(func: HostFunction, device_ir: DeviceIR) -> dict[Node, Node]:
    """Rewrite the int32 sums of int8 products that fp32 can hold, whole or in parts.

    Returns the values that it replaced, each with its replacement."""
    replaced: dict[Node, Node] = {}
    spec = CompileEnvironment.current().config_spec
    if spec.target_device_capability not in _TARGETS:
        return replaced
    sums = _Sums(device_ir)
    found = [
        (total, parts)
        for total in sums.find()
        if (loops := sums.loops(total))
        and all(loop.begin < loop.end for loop in loops)
        and (parts := _parts(sums, loops)) is not None
    ]
    if not found or _mma_dag_takes(func, device_ir):
        return replaced
    for total, parts in found:
        if _fit_tiles(device_ir, parts):
            replaced |= _rewrite(sums, total, parts)
    _prepare(device_ir)
    return replaced
