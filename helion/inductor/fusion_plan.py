"""Choose among the fusions of a graph whose split sums read what it computes.

Inductor fuses pairs in the order of their scores, and an early pair can rule out a
better one: a split sum (choices.is_split()) and another reader can both want the
node that computes y. After Inductor's own fusion, LeastTraffic runs it once more for
each order in which the splits can take their producers (choices.ProducerOrder),
counts what the kernels of each plan load and store, and keeps the plan with the
fewest bytes, if it improves on Inductor's (Traffic.improves_on()): by more than a
hundredth of the bytes or by a launch, with no more launches, and with no mean and
variance taken out of a loop over the rows.

Further runs let two reductions share a kernel that loop over the dims of x in two orders
(choices.match_loop_order()).

Sums over x can also run in the loop of a sum over r (mix_order). One more run shows which
loops can form. Then each is tried by itself in the plan as it is by then: only the
kernels that have some of its nodes fuse again. It stays if it pays (_Cost.pays()).

Each run asks which nodes can fuse, which takes most of its time. The runs share the
pairs that cannot (refusals).

Only for kernels that are searched. Without a search the time of a kernel depends on
the backend's default at least as much as on its loads and stores."""

from __future__ import annotations

import collections
from copy import copy
import dataclasses
import itertools
import operator
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import sympy
import torch
from torch._inductor import config as inductor_config
from torch._inductor import ir
from torch._inductor.codegen.simd import SIMDScheduling
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.custom_graph_pass import CustomSchedulerPass
from torch._inductor.custom_graph_pass import get_hash_for_files
from torch._inductor.dependencies import Dep
from torch._inductor.dependencies import MemoryDep
from torch._inductor.dependencies import WeakDep
from torch._inductor.ir import ComputedBuffer
from torch._inductor.scheduler import BaseSchedulerNode
from torch._inductor.scheduler import ForeachKernelSchedulerNode
from torch._inductor.scheduler import FusedMixOrderReductions
from torch._inductor.scheduler import FusedSchedulerNode
from torch._inductor.scheduler import GroupedSchedulerNode
from torch._inductor.scheduler import MixOrderReduction
from torch._inductor.scheduler import NopKernelSchedulerNode
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.scheduler import refresh_group_node_dependencies
from torch._inductor.utils import sympy_product
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from .._compiler.inductor_lowering_extra import _EXACT_STEPS
from . import config
from .choices import OrderedFusion
from .choices import ProducerOrder
from .choices import is_split
from .choices import save_unfused_reindexes
from .codegen.kernel import cast_of_sum
from .codegen.kernel import ends_with_others
from .codegen.kernel import result_of
from .codegen.scheduling import GroupForeach
from .codegen.scheduling import HelionScheduling
from .codegen.scheduling import foreach_groups
from .codegen.scheduling import with_merged_loops
from .codegen.tiling import UNROLLED_RDIM_MAX
from .mix_order import in_order
from .mix_order import join_sums_over_x
from .mix_order import loop_term
from .mix_order import sums_over_x
from .refusals import Refusals
from .support import MIX_ORDER_FINISHES
from .support import mix_order_split
from .support import splits_partials_sum
from .support import uses_fast_math

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from torch._inductor.scheduler import Scheduler


def _copied(value: object) -> object:
    """A container that changes to the original do not reach."""
    if type(value) is OrderedSet:
        return value.copy()
    if type(value) in (dict, list, set, collections.defaultdict):
        return copy(value)
    return value


class SchedulerState:
    """The scheduler, its nodes and its buffers before or after a run of the fusion.

    A run changes loops, dependencies, users and the maps from names to groups.
    Unpacking its groups is not enough to run it again. Once a write that has to wait
    for a reader depends on the reader's kernel in another way too, Inductor drops the
    dependency that made it wait."""

    def __init__(
        self, scheduler: Scheduler, nodes: Sequence[BaseSchedulerNode]
    ) -> None:
        self.scheduler = scheduler
        self.nodes = list(nodes)
        members: dict[int, object] = {id(scheduler): scheduler}
        pending = list(nodes)
        while pending:
            node = pending.pop()
            if id(node) not in members:
                members[id(node)] = node
                members |= {id(buf): buf for buf in node.get_outputs()}
                pending += getattr(node, "snodes", ())
        self.attributes = {
            key: (
                member,
                {name: _copied(value) for name, value in vars(member).items()},
            )
            for key, member in members.items()
        }
        self.put_back_reindex = save_unfused_reindexes(members.values())

    def restore(self) -> list[BaseSchedulerNode]:
        self._put_back(self.attributes)
        self.scheduler.nodes = list(self.nodes)
        return list(self.nodes)

    def take_apart(
        self, kernels: Iterable[BaseSchedulerNode]
    ) -> list[BaseSchedulerNode]:
        """The nodes of `kernels`, which the fusion made of this state, as they are here.
        All other kernels stay."""
        members = {node.get_name() for kernel in kernels for node in kernel.get_nodes()}
        nodes = [node for node in self.nodes if node.get_name() in members]
        self._put_back(map(id, nodes))
        for node in nodes:
            self.scheduler.name_to_fused_node[node.get_name()] = node
        return nodes

    def _put_back(self, members: Iterable[int]) -> None:
        for member, attributes in map(self.attributes.__getitem__, members):
            state = vars(member)
            if member is not self.scheduler:
                state.clear()
            state.update({name: _copied(value) for name, value in attributes.items()})
            self.put_back_reindex(member)
        # Kept by node, whatever its loops are.
        SIMDScheduling.candidate_tilings.cache_clear()


def _hint(expr: object) -> int:
    return int(V.graph.sizevars.optimization_hint(cast("sympy.Expr", expr), fallback=0))


class _Gather(NamedTuple):
    """What a node loads from an array, or stores in it, by an index that is loaded
    itself, t[i]."""

    node: str
    array: str
    kernel: str
    num_bytes: int


class _Mean(NamedTuple):
    """The kernel in which a node takes a mean and variance: its nodes, and whether it
    reads each row in a loop or as one block (None if that is not known here)."""

    nodes: frozenset[str]
    loops: bool | None


@dataclasses.dataclass(frozen=True, order=True)
class Traffic:
    """What the kernels of a plan load and store besides their gathers, and how many
    launches they take."""

    num_bytes: int = 0
    launches: int = 0
    gathers: tuple[_Gather, ...] = dataclasses.field(default=(), compare=False)
    # By node. Without those of a mixed pair, whose kernel reads each row as one block.
    means: dict[str, _Mean] = dataclasses.field(default_factory=dict, compare=False)

    def __add__(self, other: Traffic) -> Traffic:
        return Traffic(
            self.num_bytes + other.num_bytes,
            self.launches + other.launches,
            self.gathers + other.gathers,
            self.means | other.means,
        )

    def in_place_of(self, own: Traffic) -> Traffic:
        """This plan's, to compare with that of Inductor's `own`.

        Both have the same gathers. A kernel loads t[i] once for two nodes that read it,
        and t[i] and t[j] both. Which of the two it is is not known here. So this plan
        pays for the nodes that are in one kernel of `own` and apart in its own kernels,
        as if they shared all that they gather."""
        kernels = {(g.node, g.array): g.kernel for g in self.gathers}
        parts: dict[tuple[str, str], collections.Counter[str]] = (
            collections.defaultdict(collections.Counter)
        )
        for g in own.gathers:
            kernel = kernels.get((g.node, g.array), g.node)
            parts[g.kernel, g.array][kernel] += g.num_bytes
        lost = sum(p.total() - max(p.values()) for p in parts.values())
        return dataclasses.replace(self, num_bytes=self.num_bytes + lost)

    def improves_on(self, own: Traffic) -> bool:
        """Whether the plan saves more than a hundredth of the bytes of Inductor's
        `own`, or a launch, and adds none of either. A plan that loads w, of 384
        elements, once less beside arrays of 100 MB is another fusion for nothing, and
        its kernels can be the slower ones.

        Nor does it take a mean and variance out of a loop, whose blocks of B elements
        add x / B and whose merges are corrected. A kernel that reads a row as one block
        adds x: the mean of a constant float32 row can be inexact then, and that of 2048
        values of 2.0**120 is infinite."""
        total = own.num_bytes + sum(gather.num_bytes for gather in own.gathers)
        saved = own.num_bytes - self.num_bytes
        return (
            saved >= 0
            and self.launches <= own.launches
            and (self.launches < own.launches or saved > 0.01 * total)
            and self.keeps_means_of(own)
        )

    def keeps_means_of(self, own: Traffic) -> bool:
        return all(itertools.starmap(self._keeps, own.means.items()))

    def _keeps(self, name: str, mean: _Mean) -> bool:
        """Whether node `name` stays in its loop, if `mean` of Inductor's plan has one."""
        if mean.loops is False:
            return True
        ours = self.means.get(name)
        return ours is not None and (ours.nodes == mean.nodes or ours.loops is True)


def _elements(deps: Iterable[MemoryDep], size: int) -> int:
    """The elements of an array of `size` that a kernel's loops pass over, once for each
    order in which they do: the kernel gets a view of the array for each and loads both.
    Slices in one order that reach into each other are no more than what lies between
    their first and last element: x[1:] and x[:-1] are x, and so are those of
    x.chunk(3, -1). (Windows over some columns, x[:, 1:385] and x[:, :384], count as 768.)
    A split passes over the rows that fill its last chunk too, but masks them out:
    x[:65488] of a longer x has 400 chunks of 164 rows, 112 rows more."""
    orders: dict[tuple[sympy.Expr, tuple[sympy.Expr, ...]], dict[int, MemoryDep]] = {}
    for dep in map(MemoryDep.normalize, deps):
        offset, index = sympy.expand(dep.index).as_coeff_Add()
        orders.setdefault((index, dep.size), {})[_hint(offset)] = dep
    total = 0
    for (index, lengths), slices in orders.items():
        dep = next(iter(slices.values()))
        strides = [index.coeff(var) for var in dep.var_names]
        # How far the last element of a slice is from its first one
        reach = size
        if index == sum(map(operator.mul, strides, dep.var_names)):
            reach = sum(
                abs(_hint(stride)) * max(_hint(length) - 1, 0)
                for stride, length in zip(strides, lengths, strict=True)
            )
        runs: list[list[int]] = []
        for start in sorted(slices):
            if runs and start <= runs[-1][-1] + reach:
                runs[-1].append(start)
            else:
                runs.append([start])
        numel = _hint(dep.get_numel())
        total += min(
            size,
            sum(min(len(run) * numel, run[-1] - run[0] + reach + 1) for run in runs),
        )
    return total


def _moved(
    nodes: Sequence[BaseSchedulerNode], terms: Sequence[SchedulerNode] = ()
) -> Traffic:
    """What the kernel of `nodes` loads and stores, and loads for `terms`. It does not
    load what it computes, nor store what no other kernel reads. (The results of a
    @helion.kernel are nodes that are no SchedulerNode.)

    A kernel with two loops over a row loads the row in both, and it counts once. For
        s = x + a; y = s - torch.var_mean(s, -1, keepdim=True)[1]; return y, y.sum(0)
    of [16384, 2048] that takes the plan which computes y in the kernel of the mean: 68 us
    on Triton, and 95 us in Inductor's plan (GB300)."""
    scheduler = nodes[0].scheduler
    members = [*nodes, *terms]
    names = OrderedSet(name for node in members for name in node.get_operation_names())
    computed = OrderedSet(name for node in members for name in node.get_buffer_names())
    loaded: dict[str, list[tuple[BaseSchedulerNode, MemoryDep]]] = {}
    stored: dict[str, list[tuple[BaseSchedulerNode, MemoryDep]]] = {}
    for i, node in enumerate(members):
        for arrays, deps in (
            (loaded, node.read_writes.reads),
            (stored, node.read_writes.writes if i < len(nodes) else ()),
        ):
            for dep in deps:
                # Most others are no loads: a write in place waits for the kernels that
                # read or wrote its array before. The edges that bucketize searches are
                # loads, but few. A @helion.kernel has nodes for its results. Its own
                # buffer has no dtype. Only the check of a device assertion reads it.
                if isinstance(dep, MemoryDep) and not isinstance(
                    V.graph.get_buffer(dep.name).maybe_get_output_spec(),
                    ir.MultiOutputLayout,
                ):
                    arrays.setdefault(dep.name, []).append((node, dep))
    num_bytes, gathers = 0, []
    for name, accesses in (
        *((name, loads) for name, loads in loaded.items() if name not in computed),
        *(
            (name, stores)
            for name, stores in stored.items()
            if not scheduler.can_buffer_be_removed_through_fusion(name, names)
        ),
    ):
        # Of the array, not of the kernel that wrote it in place last
        numel = _hint(V.graph.get_numel(scheduler.mutation_real_name.get(name, name)))
        itemsize = V.graph.get_dtype(name).itemsize
        direct = [dep for _, dep in accesses if not dep.is_indirect()]
        num_bytes += _elements(direct, numel) * itemsize
        for node, dep in accesses:
            if dep.is_indirect():
                # At most one element in each iteration
                ranges = cast("SchedulerNode", node).get_ranges()
                count = _hint(sympy_product(itertools.chain(*ranges)))
                moved = min(numel, count) * itemsize
                gather = _Gather(node.get_name(), name, members[0].get_name(), moved)
                gathers.append(gather)
    return Traffic(num_bytes, 1, tuple(gathers))


def _ends_of_sums(
    sums: Sequence[SchedulerNode], splits: int, r: int, finished: set[str]
) -> Traffic:
    """What the launches behind a mixed pair load and store that add up the partials of its
    `sums` over x, [splits, r] in float32 for each. One launch takes all sums that can end
    together, with their casts (HelionKernel.partial_reductions()). Another sum has one of
    its own. Many partials of few columns take two launches, as these are faster than one
    (splits_partials_sum()). They count as one, or the plan would be turned down for it.
    Adds the nodes that have no kernel any more to `finished`."""
    device = cast("torch.device", sums[0].get_device())
    alone = not MIX_ORDER_FINISHES or splits_partials_sum(splits, r, device)
    num_bytes, launches, together = 0, 0, 0
    # Which types a cast goes through depends on the backend of the device.
    with V.graph.set_current_device(device):
        for node in sums:
            total = result_of(node)
            if is_split(node):
                finished.add(total.defining_op_name())
            if alone or not ends_with_others(node, r):
                launches += 1
            else:
                together = 1
                if is_split(node) and (found := cast_of_sum(total, r)):
                    user, _ = found
                    finished.add(user.get_name())
                    (total,) = user.get_outputs()
            num_bytes += r * (
                splits * torch.float32.itemsize + total.node.get_dtype().itemsize
            )
    return Traffic(num_bytes, launches + together)


def _mixed_launches(
    pair: FusedMixOrderReductions, finished: set[str]
) -> Iterator[Traffic]:
    """Of a mixed pair, the sums of [x, r] over r and over x, step by step as
    SIMDScheduling._codegen_mix_order_reduction() emits it. Adds to `finished` the last
    kernels of split sums, which it does not emit."""
    rows = cast("Sequence[SchedulerNode]", pair.node1.get_nodes())
    others = cast("Sequence[SchedulerNode]", pair.node2.get_nodes())
    sums = [node for node in others if node.is_reduction()]
    readers = [node for node in others if not node.is_reduction()]
    x, r = map(_hint, MixOrderReduction.get_numel_rnumel(pair.node1))
    split = mix_order_split(x, cast("torch.device", pair.get_device()))
    splits = (x + split - 1) // split
    # One loop runs both, and stores float32 partials of each sum over x: a row for each
    # split of x.
    loop = _moved(rows, [loop_term(node) for node in sums])
    yield loop + Traffic(splits * r * torch.float32.itemsize * len(sums))
    yield _ends_of_sums(sums, splits, r, finished)
    if readers:
        yield _moved(readers)


def _means(
    group: BaseSchedulerNode, nodes: Sequence[BaseSchedulerNode]
) -> dict[str, _Mean]:
    """The means and variances that the kernel of `nodes` takes, those of `group` that it
    computes. It reads a row in a loop or as one block by the rule of
    HelionKernel.should_use_persistent_reduction(). A block of more than
    UNROLLED_RDIM_MAX elements becomes a loop after all if no input names the row
    (HelionScheduling.create_kernel_choices()), which is not known here. (A row of 9, say,
    is a loop in every plan, though this says a block: factory_names_rdim().)"""
    names = [
        node.get_name()
        for node in nodes
        if isinstance(node, SchedulerNode)
        and isinstance(node.node, ComputedBuffer)
        and node.node.get_reduction_type() == "welford_reduce"
    ]
    if not names:
        return {}
    scheduling = group.scheduler.get_backend(group.get_device())
    if not isinstance(scheduling, HelionScheduling):
        return {}
    kernel = with_merged_loops(nodes)
    analysis = (
        kernel.get_coalesce_analysis()
        if inductor_config.triton.coalesce_tiling_analysis
        else None
    )
    numel, rnumel = cast("tuple[sympy.Expr, sympy.Expr]", group.group[1])
    schedule = scheduling.generate_node_schedule(kernel.get_nodes(), numel, rnumel)
    _, scores = scheduling.get_tiling_and_scores(schedule, numel, rnumel, analysis)
    features = SIMDKernelFeatures(schedule, numel, rnumel).with_tiling_scores(scores)
    loops: bool | None = True
    if V.choices.should_use_persistent_reduction(features, False):
        loops = None if _hint(rnumel) > UNROLLED_RDIM_MAX else False
    mean = _Mean(frozenset(node.get_name() for node in nodes), loops)
    return dict.fromkeys(names, mean)


def _launches(groups: Sequence[BaseSchedulerNode]) -> Iterator[Traffic]:
    """Of each launch. A matmul whose product is summed counts as one, though a second
    launch can add up the partials of that sum."""
    finished: set[str] = set()
    for group in groups:
        if isinstance(group, FusedMixOrderReductions):
            yield from _mixed_launches(group, finished)
    for group in groups:
        if isinstance(group, FusedMixOrderReductions):
            continue
        nodes = [node for node in group.get_nodes() if node.get_name() not in finished]
        if group.is_extern():
            # An aten kernel, or a user's Triton kernel, also with a pointwise node in
            # it: what it loads has no index. Inductor's estimate has the same error in
            # every plan, and moves only the hundredth of improves_on().
            accesses = group.get_read_write_buffer_accesses(True, True)
            yield Traffic(sum(accesses.values()), 1)
        elif nodes:
            yield _moved(nodes) + Traffic(means=_means(group, nodes))


def traffic(nodes: list[BaseSchedulerNode]) -> Traffic:
    """Of the groups that one run of the fusion left. The loops of a list share a
    launch (GroupForeach)."""
    groups = [
        group
        for node in nodes
        for group in (node.snodes if isinstance(node, GroupedSchedulerNode) else [node])
        if not isinstance(group, NopKernelSchedulerNode)
    ]
    # It can put a node's loops back in order. SchedulerState saves them, too.
    joined = sum(len(loops) - 1 for loops in foreach_groups(nodes))
    return sum(_launches(groups), Traffic(launches=-joined))


# The ops of a node whose value has the same bits wherever it is computed: under fast_math
# those that round nothing (a random draw ends in a product), and otherwise sums, too, as
# there is no product that the compiler could fuse into one.
EXACT = (_EXACT_STEPS - {"rand", "randn"}) | {
    "get_index",
    "store",
    "reduction",
    "store_reduction",
    "output",
}
SAME_BITS = EXACT | {"add", "sub"}

# What a loop that also sums over x has to save. It takes the rows of a split one after
# another, and a second launch adds up what the splits leave. The bytes that it saves have
# to pay for that. In a graph of Longformer's training, the backward of a LayerNorm and of
# the dropout before it for 8192 rows of 768 values, the loop takes 17.5 us, and the kernel
# that has each row by itself 13.3 (GB300). All that the loop saves is a load of 13 MB,
# which takes 2.9 us.
# More sums in a loop that is there anyway hardly cost time, but save little: fifteen
# such programs that save 9 to 25 MiB ran at 0.97x to 1.18x, 1.02x in the geometric mean.
# So one number holds for both. It is fitted to the times of 66 programs, not derived
# (GB300, CuTe, quick searches). With it and MIN_SAVED_A_VALUE, 39 timed programs put more
# sums into loops: 1.23x in the geometric mean, 0.93x at worst. The 44 that it sends back
# ran at 0.98x, 0.83x to 1.18x.
MIN_SAVED_IN_LOOP = 28 * 2**20

# Under CuTe, a loop over rows of up to SHORT_ROW values has to save this many bytes for
# each value, too, as it costs time for every value that it takes. For 262144 rows of 80
# bf16 values the loop takes 38 us, and the two kernels in its place 25 (GB300). It saves
# one load of these rows, 2 bytes a value.
# Fitted as well. Of eleven programs with such rows that save MIN_SAVED_IN_LOOP, the three
# that save 1.9 to 2.0 bytes a value ran at 0.76x to 0.84x, and the eight that save 3.7
# to 11.8 at 1.00x to 1.80x. Longer rows need no such limit: eight programs that save
# less than 3 run at 1.06x to 1.29x.
SHORT_ROW = 128
MIN_SAVED_A_VALUE = 3


def _loops(kernels: Iterable[BaseSchedulerNode]) -> list[FusedMixOrderReductions]:
    return [kernel for kernel in kernels if isinstance(kernel, FusedMixOrderReductions)]


class _Cost(NamedTuple):
    """Of some kernels of a plan. To be counted before their nodes fuse again."""

    traffic: Traffic
    # How many values their loops that also sum over x take in rows of up to SHORT_ROW
    values: int

    @classmethod
    def of(cls, kernels: Sequence[BaseSchedulerNode]) -> _Cost:
        sizes = [
            map(_hint, MixOrderReduction.get_numel_rnumel(loop.node1))
            for loop in _loops(kernels)
        ]
        values = sum(x * r for x, r in sizes if r <= SHORT_ROW)
        return cls(sum(_launches(kernels), Traffic()), values)

    def pays(self, old: _Cost) -> bool:
        """Whether these kernels save enough in place of the `old` ones for the loop that
        they have more, or for the sums over x that they add to one of them. As in any
        other plan, they take no more launches, and no mean and variance leaves a loop over
        the rows. (Not counted: loops of a list behind them that shared a launch, as of
        torch._foreach_add, can need one each once they wait for other kernels.)"""
        found = self.traffic.in_place_of(old.traffic)
        price = MIN_SAVED_IN_LOOP
        if config.backend == "cute":
            price = max(price, MIN_SAVED_A_VALUE * (self.values - old.values))
        return (
            old.traffic.num_bytes - found.num_bytes >= price
            and found.launches <= old.traffic.launches
            and found.keeps_means_of(old.traffic)
        )


def _stores_out_of_order(loop: FusedMixOrderReductions) -> bool:
    """Whether `loop` stores an array other than row after row: a value of [x, r] at
    S * x + r, one for each row at S * x. For a y of [3000, 64, 256]
        g = y * y.sum(-1, True)
        return g, g.mT.contiguous(), g.permute(1, 0, 2).contiguous(), g.sum((0, 1))
    it would store the second array by columns, and put the rows of the third elsewhere:
        for tile_x in hl.tile(128):
            out1[64*hl.arange(rdim) + 16384*(tile_x.index // 64) + ...] = tmp3
            out2[3000*(tile_x.index % 64) + tile_x.index // 64 + ..., :] = tmp3
    CuTe refuses most configs of such a loop, and a search can end without one, as with
    the second array here. Where it found one (GB300), three programs with the second
    array ran at 0.32x to 0.41x, as each value of a row goes to a packet of its own, and
    five with the third at 0.57x to 1.29x.

    Triton has the same rule, though it can cost speed there: three programs with the
    second array ran at 1.39x to 1.46x in the loop, and two with the third at 0.78x and
    1.09x."""
    x, r = MixOrderReduction.get_numel_rnumel(loop.node1)
    names = loop.get_operation_names()

    def in_order(dep: Dep) -> bool:
        # What only the loop reads is not stored, and may lie in any order.
        if loop.scheduler.can_buffer_be_removed_through_fusion(dep.name, names):
            return True
        if not isinstance(dep, MemoryDep):
            return False
        # At a loaded index there is a rule of its own (choices.stores_at_loaded_index()).
        # And on Triton an add is an atomic for each value in any kernel, also where all
        # rows go to one, as in the gradient of an embedding with one entry.
        if dep.is_indirect() or (dep.mode is not None and config.backend != "cute"):
            return True
        # One loop over all values, if nothing lies between two rows.
        dep = dep.normalize()
        steps = sympy.expand(dep.index).as_coefficients_dict()
        # Else the index has a // or % of x.
        return {term for term in steps if term.free_symbols} == {*dep.var_names} and (
            dep.size == (x,)
            or (
                dep.size in ((sympy.Mul(x, r),), (x, r))
                and steps[dep.var_names[-1]] == 1
            )
        )

    return not all(
        in_order(dep)
        for node in loop.node1.get_nodes()
        for dep in node.read_writes.writes
    )


def _wait_again(
    kernels: Iterable[BaseSchedulerNode],
    made: Iterable[BaseSchedulerNode],
    waits: dict[str, OrderedSet[Dep]],
) -> None:
    """Let the updates in place in `kernels` wait for the nodes of `made` that read the
    array before, as in `waits`, by the name of the update. Inductor drops that for a kernel
    that the update needs anyway. Once that kernel is taken apart, the update may need only
    a part of it."""
    computed = {name for kernel in made for name in kernel.get_buffer_names()}
    for kernel in kernels:
        for node in kernel.get_nodes():
            lost = OrderedSet(
                dep for dep in waits.get(node.get_name(), ()) if dep.name in computed
            )
            if lost:
                node.set_read_writes(node.read_writes.with_read(lost))
                if isinstance(kernel, FusedSchedulerNode):
                    refresh_group_node_dependencies(kernel)


def _kernels_with(
    names: Iterable[str], kernels: Sequence[BaseSchedulerNode]
) -> list[BaseSchedulerNode]:
    """Those of `kernels` that have one of the nodes `names`, or the last step of a split
    sum in one of them: a loop finishes its sums itself."""
    last = {*names}
    found: set[str] = set()
    held: list[BaseSchedulerNode] = []
    while not last <= found:
        found |= last
        held = [k for k in kernels if not found.isdisjoint(k.get_operation_names())]
        last = {
            cast("BaseSchedulerNode", node.get_outputs()[0].users[0].node).get_name()
            for kernel in held
            for node in kernel.get_nodes()
            if isinstance(node, SchedulerNode) and is_split(node)
        }
    return held


def _fused(
    scheduler: Scheduler,
    nodes: list[BaseSchedulerNode],
    run: OrderedFusion,
    sums: Sequence[SchedulerNode] = (),
) -> list[BaseSchedulerNode]:
    """What `nodes` fuse to in one `run`, in which `sums` over x wait for a loop that can
    run them."""
    run.sums = frozenset(node.get_name() for node in sums)
    run.waiting = bool(sums)
    backends = _backends(scheduler)
    for backend in backends:
        backend.ordered_fusion = run
    try:
        nodes = scheduler.fuse_nodes(nodes)
        if sums:
            run.waiting, run.joining = False, True
            nodes = join_sums_over_x(scheduler, nodes, sums)
            run.joining = False
            nodes = scheduler.fuse_nodes(nodes)
    finally:
        for backend in backends:
            backend.ordered_fusion = None
    for node in nodes:
        # When Inductor drops a dependency of a kernel, it fills in all others again, also
        # those on what the kernel computes itself, as y for y.sum(0) in the loop of y:
        #     AssertionError: Topological sort failed!
        computed = node.get_buffer_names()
        node.unmet_dependencies = OrderedSet(
            dep for dep in node.unmet_dependencies if dep.name not in computed
        )
    return nodes


def _backends(scheduler: Scheduler) -> list[HelionScheduling]:
    return [
        backend
        for device, backend in scheduler.backends.items()
        if device.type == "cuda" and isinstance(backend, HelionScheduling)
    ]


def _splits_have_producers(nodes: Sequence[BaseSchedulerNode]) -> bool:
    """Whether a split sums what a pointwise node of the graph computes."""
    members = [
        node
        for group in nodes
        for node in group.get_nodes()
        if isinstance(node, SchedulerNode)
    ]
    pointwise = OrderedSet(
        node.get_name() for node in members if not node.is_reduction()
    )
    return any(is_split(node) and node.ancestors & pointwise for node in members)


def _reductions_in_two_orders(nodes: Sequence[BaseSchedulerNode]) -> bool:
    """Whether two reductions can have the same loops in two orders
    (choices.match_loop_order()): over [B, T] and [T, B], or both over [B, B]. Neither has
    to need the other: in
        p = a.sum(-1); q = (a.permute(1, 0, 2) * b).sum(-1); return a * (p + q.t())[..., None]
    the kernel of one sum takes the product, which needs both."""
    if not inductor_config.loop_ordering_after_fusion:
        return False
    orders = collections.defaultdict(list)
    for group in nodes:
        for node in group.get_nodes():
            if isinstance(node, SchedulerNode) and node.is_reduction():
                x, r = node._sizes
                lengths = frozenset(collections.Counter(x).items())
                orders[lengths, tuple(r)].append(tuple(x))
    return any(
        len(set(found)) > 1 or (len(found) > 1 and len(set(found[0])) < len(found[0]))
        for found in orders.values()
    )


def _kernel_of_each(kernels: Iterable[BaseSchedulerNode]) -> dict[str, frozenset[str]]:
    """By the name of each node, the names of all in its kernel."""
    found: dict[str, frozenset[str]] = {}
    for kernel in kernels:
        members = frozenset(kernel.get_operation_names())
        found |= dict.fromkeys(members, members)
    return found


def _joined_reads(
    kernels: Iterable[BaseSchedulerNode], own: dict[str, frozenset[str]]
) -> Iterator[tuple[str, str]]:
    """What the nodes of `kernels` read from another node there, and load from memory in
    Inductor's `own` kernels (_kernel_of_each()): the name of the node, and the buffer
    under the name that it loads."""
    for kernel in kernels:
        # (A node behind an update in place depends on the update's own buffer, and loads
        # the one that it updates.)
        loaded = kernel.scheduler.mutation_real_name
        writers = {
            buffer.get_name(): node
            for node in kernel.get_nodes()
            for buffer in node.get_outputs()
        }
        for node in kernel.get_nodes():
            if not isinstance(node, SchedulerNode):
                continue
            for dep in node.read_writes.reads:
                writer = writers.get(dep.name)
                if (
                    writer is not None
                    and writer is not node
                    and writer.get_name() not in own[node.get_name()]
                    # (Only an order of the two)
                    and not isinstance(dep, WeakDep)
                ):
                    yield node.get_name(), loaded.get(dep.name, dep.name)


def _can_miss_own_max(
    kernels: Sequence[BaseSchedulerNode], own: dict[str, frozenset[str]]
) -> bool:
    """Whether a value and its own max or min can differ in other elements than with
    Inductor's `own` kernels (_kernel_of_each()). For
        z = x * x.mean(-1, True); t = z.permute(1, 0, 2) + 1.5; return z, t == t.amax(-1, True)
    both the max and the comparison load z there. In one kernel the compiler can fuse the
    product into one of the two sums, and no element may equal the max (KNOWN_GAPS.md,
    inductor-value-compared-with-its-own-max).

    What is done with the two is not asked: the root of max - t has the same defect as the
    comparison. Nor whether the value is the one that the max is of: it can come from a
    buffer in between, as z.double(). So no node may need a max and also, not only through
    it, what the max is computed from, if one of `kernels` that Inductor does not have
    computes a product for either. An argmax compares by itself."""
    members = _kernel_of_each(kernels)
    nodes = sorted(
        (node for kernel in kernels for node in kernel.get_nodes()),
        key=lambda node: node.min_order,
    )
    same_bits = EXACT if uses_fast_math() else SAME_BITS
    products = {
        node.get_name()
        for node in nodes
        if isinstance(node, SchedulerNode)
        and members[node.get_name()] != own[node.get_name()]
        and (
            # (A @helion.kernel of the program has no body: it can compute anything.)
            node._body is None
            or any(
                count and op not in same_bits
                for op, count in node._body.op_counts.items()
            )
        )
    }
    # What another reduction computes is one value for all who read it.
    passed_on = products - {node.get_name() for node in nodes if node.is_reduction()}
    reads = {
        node.get_name(): {
            dep.name for dep in node.read_writes.reads if not isinstance(dep, WeakDep)
        }
        for node in nodes
    }
    for node in nodes if products else ():
        name = node.get_name()
        kind = str(
            node.node.get_reduction_type()
            if isinstance(node.node, ComputedBuffer)
            else None
        )
        if kind.startswith(("argmax", "argmin")):
            if name in products or passed_on & members[name] & node.ancestors:
                return True
            continue
        if kind not in ("max", "min", "fmax", "online_softmax_reduce"):
            continue
        sources = reads[name].union(
            *(reads[other] for other in node.ancestors if other in reads)
        )
        of_max = products & {name} | passed_on & node.ancestors
        # The nodes that need a source other than through the max, and their buffers. A
        # product elsewhere, as in the s of b - b.amax(-1, True) + s, does not count.
        around: set[str] = set()
        buffers: set[str] = set()
        for other in nodes:
            read = reads[other.get_name()]
            if other is node or (sources.isdisjoint(read) and buffers.isdisjoint(read)):
                continue
            around.add(other.get_name())
            buffers |= other.get_buffer_names()
            if name in other.ancestors and (
                of_max
                or other.get_name() in products
                or around & passed_on & other.ancestors
            ):
                return True
    return False


def _with_conditionals_as_in(
    own: Sequence[BaseSchedulerNode], unfused: SchedulerState
) -> SchedulerState:
    """`unfused`, with the conditionals in the order that they have in `own`, Inductor's
    plan. They can run collectives, which hang if two ranks start them in another order.
    In
        y = x.relu()
        first, second = torch.cond(p, *fns, (y,)), torch.cond(p, *fns, (u,))
        return first, second, y.sum(-1), (y * x + second).sum(0)
    a kernel for y and the last sum moves the least, but runs `second` first. Which plan
    that is depends on the sizes, and these can differ between the ranks. The order of a
    conditional and a collective outside of it is not fixed, as in Inductor."""
    conditionals = [node for node in own if isinstance(node.node, ir.Switch)]
    if not conditionals[1:]:
        return unfused
    nodes, scheduler = unfused.restore(), unfused.scheduler
    scheduler.nodes = conditionals
    scheduler._enforce_switch_ordering()
    scheduler.nodes = scheduler.topological_sort_schedule(nodes)
    # The fusion looks there for cycles.
    scheduler.compute_ancestors()
    return SchedulerState(scheduler, scheduler.nodes)


def _has_orders(nodes: Sequence[BaseSchedulerNode]) -> bool:
    """Whether there is another order to try, for the producers of a split, for the loops
    of two reductions (choices.match_loop_order()) or for sums in the loop of another
    reduction (mix_order), and the order of the fusion is what
    decides the kernels. Without a search it is not, and with these options of Inductor
    the fusion times kernels of its own.

    A graph with a list on the CPU, as of torch._foreach_add, that PyTorch's Triton backend
    compiles (`cpu_backend`) keeps Inductor's plan. Such a list is one node by now, called
    op3_op4. A new loop, and a graph with two conditionals, would need the ancestors of op3
    and op4:
        KeyError: 'op3'
    The orders for the producers would not, but are left out with them."""
    if (
        any(isinstance(node, ForeachKernelSchedulerNode) for node in nodes)
        or inductor_config.cuda_backend != "helion"
        or config.autotune_effort == "none"
        or inductor_config.max_autotune
        or inductor_config.max_autotune_gemm
        or inductor_config.benchmark_kernel
        or inductor_config.benchmark_fusion
    ):
        return False
    return (
        _splits_have_producers(nodes)
        or _reductions_in_two_orders(nodes)
        or bool(sums_over_x(nodes))
    )


class _FusionPass(CustomSchedulerPass):
    def uuid(self) -> object:
        # With a key Inductor still caches the graphs.
        return get_hash_for_files((__file__,))


class RecordNodes(_FusionPass):
    """The pass before the fusion: what LeastTraffic needs to run it again."""

    def __call__(self, nodes: list[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
        # A pass that the user has set takes the place of LeastTraffic.
        after = inductor_config._post_fusion_custom_pass
        if isinstance(after, LeastTraffic) and _has_orders(nodes):
            scheduler = nodes[0].scheduler
            # None for the MPS device.
            if backends := _backends(scheduler):
                unfused = SchedulerState(scheduler, nodes), Refusals(scheduler)
                for backend in backends:
                    backend.unfused = unfused
        return nodes


class LeastTraffic(_FusionPass):
    """The pass after the fusion: of the fusions with an order for the splits, and with
    loops over x in another order, the one that loads and stores the least. Then
    GroupForeach, as the option holds a single pass."""

    def __repr__(self) -> str:
        # PyTorch writes its config into the scripts that reproduce a failed compile:
        #     torch._inductor.config._post_fusion_custom_pass = <repr>
        return f"__import__({__name__!r}, fromlist=['_']).{type(self).__name__}()"

    def __call__(self, nodes: list[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
        recorded = None
        if nodes:
            for backend in _backends(nodes[0].scheduler):
                recorded, backend.unfused = backend.unfused, None
        if recorded is not None:
            unfused, refusals = recorded
            nodes = self.fuse(nodes[0].scheduler, unfused, nodes)
            refusals.remove()
        return GroupForeach()(nodes)

    def fuse(
        self,
        scheduler: Scheduler,
        unfused: SchedulerState,
        nodes: list[BaseSchedulerNode],
    ) -> list[BaseSchedulerNode]:
        # Inductor does this after the pass. Its estimate for a conditional counts the
        # one before as loaded then, so that all plans need it to compare.
        scheduler.nodes = nodes
        scheduler._enforce_switch_ordering()
        best = SchedulerState(scheduler, nodes)
        least = own = traffic(nodes)
        kernels = _kernel_of_each(nodes)
        unfused = _with_conditionals_as_in(nodes, unfused)
        before = unfused.restore()
        sums = sums_over_x(before)
        orders = [*ProducerOrder] if _splits_have_producers(before) else []
        candidates = [OrderedFusion(order) for order in orders]
        if _reductions_in_two_orders(before):
            candidates += [
                OrderedFusion(order, reorders=True) for order in (None, *orders)
            ]
        for run in candidates:
            nodes = _fused(scheduler, unfused.restore(), run)
            if run.reorders and not run.reordered:
                continue
            found = traffic(nodes).in_place_of(own)
            if (
                found.improves_on(own)
                and found < least
                and not (run.reordered and _can_miss_own_max(nodes, kernels))
            ):
                best, least = SchedulerState(scheduler, nodes), found
        nodes = best.restore()
        if sums:
            nodes = self._join_sums(scheduler, unfused, nodes, sums)
        # What a node loads from memory in Inductor's kernels it gets as the buffer holds it.
        loads = frozenset(_joined_reads(nodes, kernels))
        for backend in _backends(scheduler):
            backend.rounded_loads = loads
        return nodes

    def _join_sums(
        self,
        scheduler: Scheduler,
        unfused: SchedulerState,
        plan: list[BaseSchedulerNode],
        sums: Sequence[SchedulerNode],
    ) -> list[BaseSchedulerNode]:
        """`plan` with the `sums` over x in the loops of other reductions where that pays."""
        best = SchedulerState(scheduler, plan)
        # Only to see which nodes a loop can have. The plan itself is no candidate, as it can
        # lose a loop of Inductor's for no loop. For
        #     return x.bfloat16(), x.amax(-1), x.sum(0)
        # that loop has both reductions. While x.sum(0) waits, x.amax(-1) takes the cast,
        # and x.sum(0) ends up alone. The plan counts fewer bytes, but of 22 such programs
        # on a GB300 5 got slower, one from 255 to 367 us, and 17 faster.
        # In a try, too, a sum over x can leave such a loop, but only for another loop
        # that pays.
        loops = [
            (loop.get_operation_names(), [n for n in sums if n in loop.get_nodes()])
            for loop in _loops(
                _fused(scheduler, unfused.restore(), OrderedFusion(None), sums)
            )
        ]
        nodes = unfused.restore()
        waits: dict[str, OrderedSet[Dep]] = {
            node.get_name(): OrderedSet(
                dep for dep in node.read_writes.reads if isinstance(dep, WeakDep)
            )
            for node in nodes
        }
        ancestors = {node.get_name(): node.ancestors for node in nodes}
        nodes = best.restore()
        for kernel in nodes:
            # In Inductor's own plan these are from before the second conditional had to
            # wait for the first. The kernel of y could then take the sum over r in
            #     y = x * c
            #     first, second = torch.cond(p, *fns, (y,)), torch.cond(p, *fns, (u,))
            #     return first, second, y, (y + second).sum(1), y.sum(0)
            # and would need `second`, which waits for `first`, which needs y:
            #     RuntimeError: Cycle detected in memory planning graph
            needed = OrderedSet.union(
                *(ancestors[node.get_name()] for node in kernel.get_nodes())
            )
            kernel.ancestors |= needed - kernel.get_operation_names()
        for names, joined in loops:
            opened = _kernels_with(names, nodes)
            # Without sums that waited it is a loop of Inductor's own. A user's Triton
            # kernel that took a pointwise node stays as it is.
            if not joined or any(kernel.is_extern() for kernel in opened):
                continue
            state, old = SchedulerState(scheduler, opened), _Cost.of(opened)
            made = _fused(
                scheduler, unfused.take_apart(opened), OrderedFusion(None), joined
            )
            if not _Cost.of(made).pays(old) or any(
                map(_stores_out_of_order, _loops(made))
            ):
                state.restore()
                continue
            nodes = [kernel for kernel in nodes if kernel not in opened]
            _wait_again(nodes, made, waits)
            nodes += made
        return in_order(scheduler, nodes)


def register_fusion_plan() -> None:
    """Set both passes, unless there is one already: an option holds a single pass, and
    one that the user has set stays."""
    if (
        inductor_config._pre_fusion_custom_pass is None
        and inductor_config._post_fusion_custom_pass is None
    ):
        inductor_config._pre_fusion_custom_pass = RecordNodes()
        inductor_config._post_fusion_custom_pass = LeastTraffic()
