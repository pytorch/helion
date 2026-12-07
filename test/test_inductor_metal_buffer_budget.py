"""Metal's fusion budget of direct buffer slots, with no device or shader
compiler: HelionScheduling's fusion hooks over mock scheduler nodes, through
SIMDScheduling.can_fuse()."""

from __future__ import annotations

import functools
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import sympy
import torch
from torch._inductor.dependencies import WeakDep
from torch._inductor.scheduler import Scheduler

from helion._compat import requires_torch_version
from helion._testing import skipUnlessBackends

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

if not requires_torch_version("2.16"):
    pytest.skip("helion.inductor needs torch 2.16", allow_module_level=True)

from helion.inductor import config  # noqa: E402
from helion.inductor.codegen.scheduling import HelionScheduling  # noqa: E402

DEVICE = torch.device("mps")


class Graph:
    """Mock scheduler nodes of 4 x-indices (by `rnumel` for a reduction),
    over named buffers whose users the Scheduler's
    can_buffer_be_removed_through_fusion() reads."""

    def __init__(self) -> None:
        self.buffers: dict[str, SimpleNamespace] = {}
        self.scheduler = Mock(spec=Scheduler)
        self.scheduler.name_to_buf = self.buffers
        self.scheduler.mutation_renames = {}
        self.scheduler.mutation_real_name = {}
        self.scheduler.can_buffer_be_removed_through_fusion = functools.partial(
            Scheduler.can_buffer_be_removed_through_fusion, self.scheduler
        )

    def use(self, buffer: str, user: str) -> None:
        self.buffers.setdefault(buffer, SimpleNamespace(users=[])).users.append(
            SimpleNamespace(is_weak=False, get_name=lambda: user)
        )

    def node(
        self, name: str, reads: list[str | WeakDep], writes: list[str], rnumel: int = 1
    ) -> Mock:
        for read in reads:
            if not isinstance(read, WeakDep):
                self.use(read, name)
        for write in writes:
            self.buffers.setdefault(write, SimpleNamespace(users=[]))
        return self.group(
            name,
            [],
            [r if isinstance(r, WeakDep) else SimpleNamespace(name=r) for r in reads],
            [SimpleNamespace(name=w) for w in writes],
            rnumel,
        )

    def fused(self, *nodes: Mock) -> Mock:
        """A FusedSchedulerNode of `nodes`, whose reads leave out its writes."""
        writes = [dep for node in nodes for dep in node.read_writes.writes]
        written = {dep.name for dep in writes}
        reads = [
            dep
            for node in nodes
            for dep in node.read_writes.reads
            if dep.name not in written
        ]
        return self.group("_".join(n.get_name() for n in nodes), nodes, reads, writes)

    def group(
        self,
        name: str,
        nodes: tuple[Mock, ...] | list[Mock],
        reads: list[object],
        writes: list[object],
        rnumel: int = 1,
    ) -> Mock:
        node = Mock()
        node.scheduler = self.scheduler
        node.get_name.return_value = name
        node.get_nodes.return_value = list(nodes) or [node]
        node.get_device.return_value = DEVICE
        node.is_reduction.return_value = rnumel != 1
        node.is_split_scan.return_value = False
        node.is_template.return_value = False
        node.group = (DEVICE, (sympy.Integer(4), sympy.Integer(rnumel)))
        node.read_writes = SimpleNamespace(reads=reads, writes=writes)
        return node

    def returns(self, buffer: str) -> None:
        self.use(buffer, "OUTPUT")


def scheduling(graph: Graph, monkeypatch: pytest.MonkeyPatch) -> HelionScheduling:
    result = HelionScheduling(graph.scheduler)
    # A pointwise pair's tilings, which SIMDScheduling.can_fuse() computes and
    # HelionScheduling.can_fuse() does not compare.
    monkeypatch.setattr(result, "select_tiling", lambda *args: {})
    return result


def inputs(count: int) -> list[str | WeakDep]:
    return [f"in{i}" for i in range(count)]


@pytest.fixture(params=["metal", "triton"])
def backend(request: pytest.FixtureRequest) -> Iterator[str]:
    """helion.inductor's backend, set through config.patch(): undoing a
    monkeypatch.setattr() of a torch config module can delete the key."""
    with config.patch(backend=request.param):
        yield request.param


def test_reduction_epilogue_counts_in_either_order(monkeypatch, backend):
    # A sum over 30 inputs and its epilogue bind the 30 and the epilogue's
    # output, 31 slots: the sum stays in the kernel. SIMDScheduling.can_fuse()
    # asks about the pair the other way around too, epilogue first.
    for count, fits in ((30, True), (31, False)):
        graph = Graph()
        reduction = graph.node("reduction", inputs(count), ["sum"], rnumel=8)
        epilogue = graph.node("epilogue", ["sum"], ["out"])
        graph.returns("out")
        hooks = scheduling(graph, monkeypatch)
        assert hooks.can_fuse_vertical(reduction, epilogue) is (
            fits or backend != "metal"
        )


def test_fused_consumer_keeps_its_buffers_inside(monkeypatch, backend):
    # A producer of 29 inputs fused into a consumer that is already two nodes:
    # the 29, the consumer's other input and its output, 31 slots. The
    # producer's p and the consumer's own t stay in the kernel, and a WeakDep,
    # which only orders the consumer after a reader of another buffer, binds
    # nothing.
    for count, fits in ((29, True), (30, False)):
        graph = Graph()
        producer = graph.node("producer", inputs(count), ["p"])
        first = graph.node("first", ["p"], ["t"])
        second = graph.node("second", ["t", "extra", WeakDep("other", "out")], ["out"])
        graph.returns("out")
        consumer = graph.fused(first, second)
        hooks = scheduling(graph, monkeypatch)
        assert hooks.can_fuse_vertical(producer, consumer) is (
            fits or backend != "metal"
        )


def test_siblings_bind_both_outputs(monkeypatch, backend):
    # Two pointwise siblings over 29 inputs, 15 and 14 of them, bind those and
    # both outputs: 31 slots.
    for count, fits in ((29, True), (30, False)):
        graph = Graph()
        names = inputs(count)
        left = graph.node("left", names[:15], ["a"])
        right = graph.node("right", names[15:], ["b"])
        graph.returns("a")
        graph.returns("b")
        hooks = scheduling(graph, monkeypatch)
        assert hooks.can_fuse_horizontal(left, right) is (fits or backend != "metal")
