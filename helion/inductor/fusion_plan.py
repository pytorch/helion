"""Choose among the fusions of a graph whose split sums read what it computes.

Inductor fuses pairs in the order of their scores, and an early pair can rule out a
better one: a split sum (choices.is_split()) and another reader can both want the
node that computes y. After Inductor's own fusion, LeastTraffic runs it once more for
each order in which the splits can take their producers (choices.ProducerOrder),
counts what the kernels of each plan load and store, and keeps the plan with the
fewest bytes, if it improves on Inductor's (Traffic.improves_on()): by more than a
hundredth of the bytes or by a launch, with no more launches, and with no mean and
variance taken out of a loop over the rows.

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
from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import ComputedBuffer
from torch._inductor.scheduler import BaseSchedulerNode
from torch._inductor.scheduler import FusedMixOrderReductions
from torch._inductor.scheduler import FusedSchedulerNode
from torch._inductor.scheduler import GroupedSchedulerNode
from torch._inductor.scheduler import MixOrderReduction
from torch._inductor.scheduler import NopKernelSchedulerNode
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import sympy_product
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from . import config
from .choices import OrderedFusion
from .choices import ProducerOrder
from .choices import is_split
from .choices import save_unfused_reindexes
from .codegen.scheduling import GroupForeach
from .codegen.scheduling import HelionScheduling
from .codegen.scheduling import foreach_groups
from .codegen.tiling import UNROLLED_RDIM_MAX
from .support import mix_order_split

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
                pending += getattr(node, "snodes", ())
        members |= {id(buf): buf for buf in scheduler.name_to_buf.values()}
        self.attributes = [
            (member, {name: _copied(value) for name, value in vars(member).items()})
            for member in members.values()
        ]
        self.put_back_reindexes = save_unfused_reindexes(members.values())

    def restore(self) -> list[BaseSchedulerNode]:
        for member, attributes in self.attributes:
            state = vars(member)
            if member is not self.scheduler:
                state.clear()
            state.update({name: _copied(value) for name, value in attributes.items()})
        self.put_back_reindexes()
        self.scheduler.nodes = list(self.nodes)
        # Kept by node, whatever its loops are.
        SIMDScheduling.candidate_tilings.cache_clear()
        return list(self.nodes)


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
            and all(itertools.starmap(self._keeps, own.means.items()))
        )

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


def _loop_term(node: SchedulerNode) -> SchedulerNode:
    """The pointwise node that SIMDScheduling._codegen_mix_order_reduction() makes of
    `node`, a sum over x, for the loop over [x, r]."""
    term = copy(node)
    term.node = copy(node.node)
    term.cancel_reduction_split()
    # In a body of its own: the next step changes the body in place.
    term.apply_new_loop_order(range(len(term.get_ranges()[0])))
    term.extract_pw_from_reduction()
    term.swap_pw_red_dimension()
    return term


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
    assert split is not None
    row = torch.float32.itemsize * r
    partials = row * (x // split)
    # One loop runs both, and stores float32 partials of each sum over x: a row for each
    # split of x.
    loop = _moved(rows, [_loop_term(node) for node in sums])
    yield loop + Traffic(partials * len(sums))
    for node in sums:
        if is_split(node):
            (total,) = node.get_outputs()
            finished.add(cast("BaseSchedulerNode", total.users[0].node).get_name())
        # A launch adds the partials up. Many partials of few columns take two launches,
        # as these are faster than one (splits_partials_sum()). They count as one, or the
        # plan would be turned down for it. (Nor counted: a short launch that converts the
        # float32 sum to another dtype, or copies it into a cat.)
        yield Traffic(partials + row, 1)
    if readers:
        yield _moved(readers)


def _with_merged_loops(nodes: Sequence[BaseSchedulerNode]) -> BaseSchedulerNode:
    """The kernel of `nodes` as it is generated: after the fusion, Scheduler.merge_loops()
    merges the loops of each of them."""
    merged = []
    for node in nodes:
        if (
            inductor_config.loop_ordering_after_fusion
            and isinstance(node, SchedulerNode)
            and not node.is_template()
        ):
            node = copy(node)
            node.merge_loops()
        merged.append(node)
    if len(merged) == 1:
        return merged[0]
    return FusedSchedulerNode(merged[0].scheduler, merged)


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
    kernel = _with_merged_loops(nodes)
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


def _backends(scheduler: Scheduler) -> list[HelionScheduling]:
    return [
        backend
        for device, backend in scheduler.backends.items()
        if device.type == "cuda" and isinstance(backend, HelionScheduling)
    ]


def _has_orders(nodes: Sequence[BaseSchedulerNode]) -> bool:
    """Whether a split sums what a pointwise node of the graph computes, and the order
    of the fusion is what decides its kernels. Without a search it is not, and with
    these options of Inductor the fusion times kernels of its own."""
    if (
        inductor_config.cuda_backend != "helion"
        or config.autotune_effort == "none"
        or inductor_config.max_autotune
        or inductor_config.max_autotune_gemm
        or inductor_config.benchmark_kernel
        or inductor_config.benchmark_fusion
    ):
        return False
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
            unfused = SchedulerState(scheduler, nodes)
            for backend in _backends(scheduler):
                backend.unfused = unfused
        return nodes


class LeastTraffic(_FusionPass):
    """The pass after the fusion: the fusion with the order for the splits that loads
    and stores the least. Then GroupForeach, as the option holds a single pass."""

    def __repr__(self) -> str:
        # PyTorch writes its config into the scripts that reproduce a failed compile:
        #     torch._inductor.config._post_fusion_custom_pass = <repr>
        return f"__import__({__name__!r}, fromlist=['_']).{type(self).__name__}()"

    def __call__(self, nodes: list[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
        unfused = None
        if nodes:
            for backend in _backends(nodes[0].scheduler):
                unfused, backend.unfused = backend.unfused, None
        if unfused is not None:
            nodes = self.fuse(nodes[0].scheduler, unfused, nodes)
        return GroupForeach()(nodes)

    def fuse(
        self,
        scheduler: Scheduler,
        unfused: SchedulerState,
        nodes: list[BaseSchedulerNode],
    ) -> list[BaseSchedulerNode]:
        backends = _backends(scheduler)
        # Inductor does this after the pass. Its estimate for a conditional counts the
        # one before as loaded then, so that all plans need it to compare.
        scheduler.nodes = nodes
        scheduler._enforce_switch_ordering()
        best = SchedulerState(scheduler, nodes)
        least = own = traffic(nodes)
        unfused = _with_conditionals_as_in(nodes, unfused)
        for order in ProducerOrder:
            before = unfused.restore()
            for backend in backends:
                backend.ordered_fusion = OrderedFusion(order)
            try:
                nodes = scheduler.fuse_nodes(before)
            finally:
                for backend in backends:
                    backend.ordered_fusion = None
            found = traffic(nodes).in_place_of(own)
            if found.improves_on(own) and found < least:
                best, least = SchedulerState(scheduler, nodes), found
        return best.restore()


def register_fusion_plan() -> None:
    """Set both passes, unless there is one already: an option holds a single pass, and
    one that the user has set stays."""
    if (
        inductor_config._pre_fusion_custom_pass is None
        and inductor_config._post_fusion_custom_pass is None
    ):
        inductor_config._pre_fusion_custom_pass = RecordNodes()
        inductor_config._post_fusion_custom_pass = LeastTraffic()
