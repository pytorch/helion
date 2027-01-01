"""Whether a kernel with an argmax computes the same values in one block of its rdim as in
loops over tile_r (``block_products``)."""

from __future__ import annotations

import dataclasses
import enum
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch
from torch._inductor.codegen.simd_kernel_features import DisableReduction
from torch._inductor.codegen.simd_kernel_features import EnableReduction
from torch._inductor.ir import ComputedBuffer
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from ..._compiler.inductor_lowering_extra import _EXACT_STEPS

if TYPE_CHECKING:
    from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
    from torch._inductor.loop_body import LoopBody

ARG_REDUCTIONS = OrderedSet(["argmax", "argmin"])

# The ops of a loop body whose result no sum can fuse: those that round nothing (a random
# draw ends in a product), sums themselves, and reductions.
UNFUSED_OPS = (_EXACT_STEPS - {"rand", "randn"}) | {"add", "sub", "fma", "reduction"}


class Rounding(enum.IntEnum):
    """Whether one block computes a value with the bits that the loops over tile_r compute,
    and what may read it where it might not."""

    SAME = 0
    # The exp of an OPEN value, its products, its quotients and its sum over the rdim.
    SOFT = 1
    # A sum whose product the max that it subtracts reads, too: t - t.amax(-1, True) with
    # t = x * 0.7. A loop fuses the product, and one block rounds it (hl._mul_rn()).
    OPEN = 2
    # Another sum whose product has two readers: a loop rounds it, a pass may fuse it.
    SHARED = 3


@dataclasses.dataclass
class LoopValue:
    """A value of a kernel's loop bodies: the same op of the same values is one value, in
    whichever bodies Inductor writes it."""

    nodes: list[torch.fx.Node]
    target: str
    operands: tuple[int, ...]
    reduction: str | None
    single: bool  # an rdim has one of it
    after: frozenset[int]  # the reductions it depends on
    product: int | None = None  # the product or function it is, maybe negated or cast
    readers: set[int] = dataclasses.field(default_factory=set)  # those of a product
    # It with the places of its loads: x[1:] and x[:-1] are one value at two places.
    places: set[int] = dataclasses.field(default_factory=set)
    branch: bool = False  # a pad or a cat computes it in a branch


def is_sign(op: object) -> bool:
    """Whether `op` is 1 or -1, a factor that rounds nothing. The softmax of x * s with a
    tensor s multiplies x by where(s >= 0, 1.0, -1.0), too, and that of x * 0.7 by 1.0."""
    if not isinstance(op, torch.fx.Node):
        return op in (1, -1)
    if op.target == "where":
        return all(map(is_sign, op.args[2:]))
    return op.target == "constant" and is_sign(op.args[1])


def block_products(features: SIMDKernelFeatures) -> set[torch.fx.Node] | None:
    """The products that a kernel with an argmax has to round explicitly in one block of its
    rdim. None if one block may rank or decide by other values than loops over tile_r. With
    z = x * 0.7 stored and t = z + y,

        out0[tile_x, :] = tmp2
        tmp4 = tmp2 + tmp3
        tmp5 = torch.amax(tmp4, -1)

    a loop rounds the product tmp2, as it has two readers. In one block each reduction is a
    pass of its own, where the compiler fuses tmp2 into tmp4. Then the argmax of t may miss
    the first of two equal elements, and t == t.amax(-1, True) the max. A sum computes the
    same bits in every pass only if nothing else in the kernel reads its product, whichever
    pass that is in: the compiler can unroll two passes together.

    So any other sum of a product may only go into another sum and the kernel's output, as
    in one_hot - p + p. A softmax may read one and give its output to an argmax, if each pass
    rounds the product: equal elements get equal probabilities (Rounding.OPEN). And no later
    loop may load a bf16 or fp16 value that an earlier one stored: the block goes on with the
    FP32 one."""
    values: list[LoopValue] = []
    numbers: dict[tuple[object, ...], int] = {}
    places: dict[tuple[object, ...], int] = {}
    # By buffer of the kernel: its value and place, and the loop that stores it. None for the
    # result of a reduction and a value between two loops, which stay in registers.
    buffers: dict[str, tuple[int, int, int | None]] = {}
    # The values that the kernel stores, and those that an indirect load takes for an index.
    shown: set[int] = set()
    loop: int | None = 0
    ended = 0
    rounded = False

    def follow(body: LoopBody, graph: torch.fx.Graph) -> tuple[int, int] | None:
        """Number the values of `graph`, and return the one that it stores or returns."""
        nonlocal rounded
        found: dict[torch.fx.Node, tuple[int, int]] = {}
        axes = [*body.iter_vars, *body.reduce_vars]
        names = {axis: sympy.Symbol(f"axis{i}") for i, axis in enumerate(axes)}
        # The axes of the rdim: those that a reduction reduces, and the last ones of another
        # node, unless it runs between two loops.
        rdim = list(body.reduce_vars)
        size = sympy.S.One
        for axis in reversed(body.iter_vars if loop is not None and not rdim else ()):
            if V.graph.sizevars.statically_known_geq(size, features.reduction_numel):
                break
            rdim.append(axis)
            size *= body.var_ranges[axis]
        result = None
        for op in graph.nodes:
            target = str(op.target)
            operands = [found[each] for each in op.all_input_nodes if each in found]
            if target in ("store", "store_reduction", "output"):
                result = operands[0] if operands else result
                continue
            if target.startswith("set_indirect"):  # an index, which its load only names
                index = target.removeprefix("set_")
                for value, place in operands:
                    shown.add(value)
                    indirect[index] = value, place
                continue
            if op.op == "placeholder" or target.startswith("get_index"):
                continue
            if target == "load" and op.args[1] in buffers:
                name = cast("str", op.args[1])
                value, place, stored = buffers[name]
                found[op] = value, place
                if stored not in (None, loop):
                    dtype = V.graph.get_dtype(name)
                    rounded |= dtype in (torch.bfloat16, torch.float16)
                continue
            if target in body.subblocks:  # what ops.masked() computes
                inner = follow(body, body.subblocks[target].graph)
                operands += [] if inner is None else [inner]
            if target == "to_dtype" and not op.args[2].is_floating_point:
                target = "to_integer"
            reduction = cast("str", op.args[3]) if target == "reduction" else None
            rest: list[str] = []
            at: list[str] = []
            single = True
            for each in op.args:
                if isinstance(each, torch.fx.Node) and str(each.target) == "get_index":
                    index = sympy.sympify(
                        body.indexing_exprs[cast("str", each.args[0])]
                    )
                    at.append(str(index.xreplace(names)))
                    single &= index.free_symbols.isdisjoint(rdim)
                    for name in sorted(str(symbol) for symbol in index.free_symbols):
                        if name in indirect:
                            value, place = indirect[name]
                            at.append(str(place))
                            single &= values[value].single
                elif each not in found:
                    rest.append(str(each))
            reads = tuple(value for value, _ in operands)
            single &= reduction is not None or all(values[v].single for v in reads)
            value = numbers.setdefault((target, single, *reads, *rest), len(numbers))
            key = (target, *(place for _, place in operands), *rest, *at)
            found[op] = value, places.setdefault(key, len(places))
            if value == len(values):
                after = frozenset().union(
                    *({v} if values[v].reduction else values[v].after for v in reads)
                )
                values.append(LoopValue([], target, reads, reduction, single, after))
            this = values[value]
            this.nodes.append(op)
            this.places.add(found[op][1])
            this.branch |= graph is not body.root_block.graph
            exact = target in ("neg", "to_dtype") or (
                target == "mul" and any(map(is_sign, op.all_input_nodes))
            )
            if exact:
                found_products = [values[each].product for each in reads]
                this.product = next((p for p in found_products if p is not None), None)
                continue
            if op.op == "call_method" and target not in UNFUSED_OPS:
                this.product = value
            for each in reads:
                if (product := values[each].product) is not None:
                    values[product].readers.add(value)
        return result

    indirect: dict[str, tuple[int, int]] = {}
    for node in features.node_schedule:
        if node is DisableReduction:
            loop, ended = None, ended + 1
        elif node is EnableReduction:
            loop = ended
        elif (
            isinstance(node, SchedulerNode)
            and isinstance(node.node, ComputedBuffer)
            and node._body is not None
        ):
            body = cast("LoopBody", node._body)
            result = follow(body, body.root_block.graph)
            if result is not None:
                stored_by = None if node.is_reduction() else loop
                names = node.get_buffer_names()
                buffers.update(dict.fromkeys(names, (*result, stored_by)))
                if not node.is_reduction():
                    shown.add(result[0])
    if rounded:
        return None

    stored = frozenset(shown)
    stored_products = {values[value].product for value in stored}
    pending = [*stored]
    shown.clear()
    while pending:
        value = pending.pop()
        if value not in shown and not values[value].reduction:
            shown.add(value)
            pending += values[value].operands

    rounds: set[torch.fx.Node] = set()

    def product_rounding(value: int, number: int) -> Rounding:
        """What a sum with this product is."""
        this, product = values[value], values[number]
        others = product.readers - {value}
        # (A product that an rdim has once can be computed ahead of a loop.)
        hoisted = product.single and not this.single
        shared = (
            hoisted or this.branch or len(this.places) > 1 or number in stored_products
        )
        if not others and not shared:
            return Rounding.SAME
        peaks = {each for each in others if values[each].reduction}
        if (
            shared
            or product.target not in ("mul", "truediv")
            or not others.isdisjoint(shown)
            or not (peaks and peaks <= this.after)
        ):
            return Rounding.SHARED
        rounds.update(product.nodes)
        return Rounding.OPEN

    # (An op follows its operands.)
    rounding: list[Rounding] = []
    for value, this in enumerate(values):
        read = [rounding[each] for each in this.operands]
        worst = max(read, default=Rounding.SAME)
        target = this.target
        if target in ("add", "sub"):
            for number in (values[each].product for each in this.operands):
                if number is not None:
                    worst = max(worst, product_rounding(value, number))
            if worst is Rounding.SOFT:  # exp(t - t.amax(-1, True)) - 1 can be 0
                worst = Rounding.OPEN
        elif worst is Rounding.SAME or target in ("neg", "to_dtype"):
            pass
        elif worst is Rounding.SHARED:
            return None
        elif target == "exp":
            worst = Rounding.SOFT
        elif target == "where":
            pass
        elif worst is Rounding.OPEN:
            return None
        elif this.reduction in ARG_REDUCTIONS:
            worst = Rounding.SAME
        elif target == "truediv":
            # (The sum of a softmax is far from 0. An exp itself can be 0.)
            divisor = values[this.operands[-1]]
            if read[-1] is not Rounding.SAME and not (
                divisor.reduction == "sum" and divisor.operands == this.operands[:1]
            ):
                return None
        elif target != "mul" and this.reduction != "sum":
            return None
        rounding.append(worst)
    return rounds
