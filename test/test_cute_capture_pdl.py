from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import replace
import threading
from types import SimpleNamespace

import pytest
import torch

from helion.runtime.cute import capture_pdl_cuda
from helion.runtime.cute import capture_pdl_launch
from helion.runtime.cute.capture_pdl import WAIT_MODE_HEAD_START_LIMIT
from helion.runtime.cute.capture_pdl import WAIT_MODE_HEAD_START_SHIFT
from helion.runtime.cute.capture_pdl import CaptureGuard
from helion.runtime.cute.capture_pdl import CaptureKey
from helion.runtime.cute.capture_pdl import Dependency
from helion.runtime.cute.capture_pdl import DetachPlan
from helion.runtime.cute.capture_pdl import Launch
from helion.runtime.cute.capture_pdl import LaunchEffects
from helion.runtime.cute.capture_pdl import StorageRange
from helion.runtime.cute.capture_pdl import WaitMode
from helion.runtime.cute.capture_pdl import storage_union
from helion.runtime.cute.capture_pdl import wait_mode_argument
from helion.runtime.cute.capture_pdl_cuda import CaptureSnapshot
from helion.runtime.cute.capture_pdl_cuda import CudaCaptureDriver
from helion.runtime.cute.capture_pdl_cuda import DetachedLaunch
from helion.runtime.cute.capture_pdl_cuda import _Edge
from helion.runtime.cute.capture_pdl_cuda import _KernelParams
from helion.runtime.cute.capture_pdl_cuda import begin_detached_launch
from helion.runtime.cute.capture_pdl_cuda import finish_capture_launch
from helion.runtime.cute.capture_pdl_cuda import finish_detached_launch
from helion.runtime.cute.capture_pdl_cuda import head_start

pytestmark = pytest.mark.cpu_only
KEY = CaptureKey(context=1, thread=2, stream=3, capture_id=4, graph=5)
X = StorageRange(0, 100, 200)
Y = StorageRange(0, 300, 400)
Z = StorageRange(0, 500, 600)


def launch(guard, node, predecessor, reads=(), writes=(), key=KEY):
    decision = guard.decide(
        key,
        node,
        () if predecessor is None else (Dependency(predecessor, 1, 0, 1),),
        LaunchEffects(reads, writes),
    )
    guard.record(key, node, decision)
    return decision


def test_pending_union_catches_non_immediate_producer_and_resets_at_anchor():
    guard = CaptureGuard()
    assert launch(guard, 1, None, writes=(X,)).mode == WaitMode.EARLY
    assert launch(guard, 2, 1, writes=(Y,)).mode == WaitMode.BEFORE_WRITES
    assert launch(guard, 3, 2, reads=(X,), writes=(Z,)).mode == WaitMode.EARLY
    # Node 3 waited for both older writers before triggering its successors.
    assert launch(guard, 4, 3, reads=(X, Y)).mode == WaitMode.BEFORE_WRITES


def test_unknown_intervening_node_and_multiple_dependencies_create_early_anchor():
    guard = CaptureGuard()
    launch(guard, 1, None, writes=(X,))
    for node, dependencies in (
        (3, (Dependency(2),)),
        (4, (Dependency(1), Dependency(2))),
    ):
        decision = guard.decide(KEY, node, dependencies, LaunchEffects((), (Y,)))
        assert decision.mode == WaitMode.EARLY
        guard.record(KEY, node, decision)
        assert launch(guard, node + 10, node, reads=(X,)).mode == WaitMode.BEFORE_WRITES


@pytest.mark.parametrize(
    "dependency",
    (
        Dependency(1, 2, 0, 1),
        Dependency(1, 1, 0, 0),
        Dependency(1, 1, 1, 1),
        Dependency(1, reserved=b"\1\0\0\0\0"),
    ),
)
def test_unknown_and_launch_order_edges_are_untrackable(dependency):
    guard = CaptureGuard()
    launch(guard, 1, None)
    decision = guard.decide(KEY, 2, (dependency,), LaunchEffects((), ()))
    assert decision.mode == WaitMode.EARLY
    assert not decision.trackable


@pytest.mark.parametrize(
    "field", ("context", "thread", "stream", "capture_id", "graph")
)
def test_capture_identity_components_never_share_pending_state(field):
    guard = CaptureGuard()
    launch(guard, 1, None)
    other = replace(KEY, **{field: getattr(KEY, field) + 10})
    assert launch(guard, 2, 1, key=other).mode == WaitMode.EARLY


def test_aliases_use_allocation_intervals_not_tensor_identity_or_data_pointer():
    guard = CaptureGuard()
    launch(guard, 1, None, writes=(X,))
    assert (
        launch(guard, 2, 1, reads=(StorageRange(0, 199, 205),)).mode == WaitMode.EARLY
    )
    # Adjacent ranges and a distinct device cannot alias.
    assert (
        launch(guard, 3, 1, reads=(StorageRange(0, 200, 210),)).mode
        == WaitMode.BEFORE_WRITES
    )
    assert (
        launch(guard, 4, 1, reads=(StorageRange(1, 100, 200),)).mode
        == WaitMode.BEFORE_WRITES
    )


def test_unknown_effects_and_noncapture_never_create_a_proof():
    guard = CaptureGuard()
    for key, effects in ((None, LaunchEffects((), ())), (KEY, None)):
        decision = guard.decide(key, 1, (), effects)
        assert decision.mode == WaitMode.EARLY
        assert not decision.trackable


def test_failed_mode_patch_is_not_recorded_as_a_late_node():
    guard = CaptureGuard()
    launch(guard, 1, None, writes=(X,))
    selected = guard.decide(KEY, 2, (Dependency(1),), LaunchEffects((), (Y,)))
    assert selected.mode == WaitMode.BEFORE_WRITES
    # The adapter did not successfully install this choice: no record call.
    assert launch(guard, 3, 2, reads=(X,)).mode == WaitMode.EARLY


def test_bounded_eviction_and_capture_release_only_lose_overlap():
    guard = CaptureGuard(max_captures=1, max_nodes=2, max_ranges=1)
    launch(guard, 1, None, writes=(X,))
    # Disjoint writes exceed the bounded pending set and force a fresh anchor.
    assert launch(guard, 2, 1, writes=(Y,)).mode == WaitMode.EARLY
    launch(guard, 3, 2)
    assert launch(guard, 4, 1).mode == WaitMode.EARLY
    other = replace(KEY, capture_id=44)
    launch(guard, 1, None, key=other)
    assert KEY not in guard.captures
    guard.release(other)
    assert not guard.captures


def test_union_preserves_device_and_empty_range_semantics():
    assert storage_union(
        (
            StorageRange(0, 150, 300),
            X,
            StorageRange(0, 300, 300),
            StorageRange(1, 100, 200),
        )
    ) == (StorageRange(0, 100, 300), StorageRange(1, 100, 200))
    assert not StorageRange(0, 150, 150).overlaps(X)


class FakeCaptureDriver:
    def __init__(self, after, dependencies=(), *, patch_succeeds=True):
        self.after = after
        self.dependencies = dependencies
        self.patch_succeeds = patch_succeeds
        self.patches = []

    def snapshot(self, stream):
        assert stream == KEY.stream
        return self.after

    def kernel_dependencies(self, node):
        return self.dependencies

    def set_wait_mode(self, node, mode, parameter_sizes):
        assert parameter_sizes[-1] == 4
        self.patches.append((node, mode))
        return self.patch_succeeds


def test_the_wait_mode_argument_holds_a_head_start_above_the_mode():
    # The mode alone is the argument every kernel got before, and an early
    # launch, which overlaps nothing, never has a head start.
    assert wait_mode_argument(WaitMode.EARLY) == 0
    assert wait_mode_argument(WaitMode.EARLY, 20) == 0
    assert wait_mode_argument(WaitMode.BEFORE_WRITES) == 1
    assert wait_mode_argument(WaitMode.BEFORE_WRITES, 20) == 1 | 20 << 8
    # Any argument but zero is BEFORE_WRITES to a kernel that tests the mode.
    assert WAIT_MODE_HEAD_START_SHIFT == 8
    for count in (-3, 0):
        assert wait_mode_argument(WaitMode.BEFORE_WRITES, count) == 1
    largest = wait_mode_argument(WaitMode.BEFORE_WRITES, 2**40)
    assert largest == 1 | (WAIT_MODE_HEAD_START_LIMIT - 1) << 8 < 2**31


class LaunchingCaptureDriver(FakeCaptureDriver):
    """A capture whose kernel nodes report a function and a grid."""

    def __init__(self, after, dependencies, launches):
        super().__init__(after, dependencies)
        self.launches = launches

    def kernel_launch(self, node):
        return self.launches.get(node)


# One predecessor each: the same kernel on 128, 148 and 200 CTAs, another
# kernel, and a node whose launch cannot be read.
@pytest.mark.parametrize(
    "ahead,expected",
    [((7, 128), 20), ((7, 148), 0), ((7, 200), 0), ((9, 128), 0), (None, 0)],
)
def test_a_head_start_is_what_a_launch_of_the_same_kernel_left_idle(ahead, expected):
    driver = LaunchingCaptureDriver(None, (), {1: ahead, 2: (7, 128)})
    assert head_start(driver, 2, 1, 148) == expected
    # The launch's own grid does not matter: its first CTAs take what is idle.
    driver.launches[2] = (7, 100)
    assert head_start(driver, 2, 1, 148) == expected
    driver.launches[2] = None
    assert head_start(driver, 2, 1, 148) == 0


@pytest.mark.parametrize("sms", [0, 148])
def test_the_head_start_is_installed_only_for_a_kernel_that_reads_it(sms):
    guard = CaptureGuard()
    launch(guard, 1, None, writes=(X,))
    driver = LaunchingCaptureDriver(
        CaptureSnapshot(KEY, frozenset((1, 2))),
        (Dependency(1, 1, 0, 1),),
        {1: (7, 128), 2: (7, 128)},
    )
    options = {"head_start_sms": sms} if sms else {}
    mode = finish_capture_launch(
        driver,
        guard,
        CaptureSnapshot(KEY, frozenset((1,))),
        LaunchEffects((), (Y,)),
        (8, 4),
        **options,
    )
    # The mode, and with it the proof state, is the same either way.
    assert mode == WaitMode.BEFORE_WRITES
    assert driver.patches == [(2, 1 | 20 << 8 if sms else 1)]
    assert guard.captures[KEY][2] == (X, Y)
    # A launch that keeps the early wait gets no argument at all.
    early = LaunchingCaptureDriver(
        CaptureSnapshot(KEY, frozenset((1, 2, 3))), (), {3: (7, 128)}
    )
    assert (
        finish_capture_launch(
            early,
            guard,
            CaptureSnapshot(KEY, frozenset((1, 2))),
            LaunchEffects((), (Y,)),
            (8, 4),
            **options,
        )
        == WaitMode.EARLY
    )
    assert not early.patches


def test_a_kernel_nodes_launch_is_its_function_and_grid():
    nodes = {
        7: _KernelParams(func=55, grid_x=128, grid_y=1, grid_z=1),
        8: _KernelParams(func=0, kernel=66, grid_x=4, grid_y=3, grid_z=2),
        9: _KernelParams(func=0, kernel=0, grid_x=1, grid_y=1, grid_z=1),
    }

    def node_type(node, output):
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = 0 if node in nodes else 1
        return 0

    def get_params(node, output):
        if node == 10:
            return 1
        ctypes.memmove(output, ctypes.byref(nodes[node]), ctypes.sizeof(_KernelParams))
        return 0

    driver = object.__new__(CudaCaptureDriver)
    driver.library = SimpleNamespace(
        cuGraphNodeGetType=node_type, cuGraphKernelNodeGetParams_v2=get_params
    )
    assert driver.kernel_launch(7) == (55, 128)
    assert driver.kernel_launch(8) == (66, 24)
    # No function to compare, a node that is no kernel, a failed query.
    assert driver.kernel_launch(9) is None
    assert driver.kernel_launch(11) is None
    nodes[10] = nodes[7]
    assert driver.kernel_launch(10) is None


def test_post_capture_proof_patches_the_unique_actual_node():
    guard = CaptureGuard()
    launch(guard, 1, None, writes=(X,))
    driver = FakeCaptureDriver(
        CaptureSnapshot(KEY, frozenset((1, 2))), (Dependency(1, 1, 0, 1),)
    )
    assert (
        finish_capture_launch(
            driver,
            guard,
            CaptureSnapshot(KEY, frozenset((1,))),
            LaunchEffects((), (Y,)),
            (8, 4),
        )
        == WaitMode.BEFORE_WRITES
    )
    assert driver.patches == [(2, WaitMode.BEFORE_WRITES)]
    assert guard.captures[KEY][2] == (X, Y)


@pytest.mark.parametrize(
    "after",
    (
        None,
        CaptureSnapshot(replace(KEY, capture_id=100), frozenset((1, 2))),
        CaptureSnapshot(KEY, frozenset((2,))),  # Removed old node: graph surgery.
        CaptureSnapshot(KEY, frozenset((1,))),  # No enqueue.
        CaptureSnapshot(KEY, frozenset((1, 2, 3))),  # Extra/interleaved enqueue.
    ),
)
def test_changed_or_ambiguous_capture_keeps_original_safe_mode(after):
    guard = CaptureGuard()
    launch(guard, 1, None)
    driver = FakeCaptureDriver(after)
    assert (
        finish_capture_launch(
            driver,
            guard,
            CaptureSnapshot(KEY, frozenset((1,))),
            LaunchEffects((), ()),
            (8, 4),
        )
        == WaitMode.EARLY
    )
    assert not driver.patches
    assert list(guard.captures[KEY]) == [1]


def test_actual_unknown_incoming_edge_cannot_use_stale_pre_enqueue_tail():
    guard = CaptureGuard()
    launch(guard, 1, None)
    driver = FakeCaptureDriver(
        CaptureSnapshot(KEY, frozenset((1, 2, 3))), (Dependency(2, 1, 0, 1),)
    )
    # Node 2 was present before our enqueue but is an unknown external producer.
    assert (
        finish_capture_launch(
            driver,
            guard,
            CaptureSnapshot(KEY, frozenset((1, 2))),
            LaunchEffects((X,), ()),
            (8, 4),
        )
        == WaitMode.EARLY
    )
    assert not driver.patches


def test_failed_native_argument_patch_does_not_publish_pending_state():
    guard = CaptureGuard()
    launch(guard, 1, None)
    driver = FakeCaptureDriver(
        CaptureSnapshot(KEY, frozenset((1, 2))), (Dependency(1),), patch_succeeds=False
    )
    assert (
        finish_capture_launch(
            driver,
            guard,
            CaptureSnapshot(KEY, frozenset((1,))),
            LaunchEffects((), (X,)),
            (8, 4),
        )
        == WaitMode.EARLY
    )
    assert 2 not in guard.captures[KEY]


def test_empty_capture_and_root_dependencies_do_not_issue_zero_capacity_queries():
    def context(out):
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = 11
        return 0

    def capture(stream, status, capture_id, graph, dependencies, edges, count):
        # (the snapshot asks for the capture's identity alone)
        assert (dependencies, edges, count) == (None, None, None)
        ctypes.cast(status, ctypes.POINTER(ctypes.c_int))[0] = 1
        ctypes.cast(capture_id, ctypes.POINTER(ctypes.c_uint64))[0] = 12
        ctypes.cast(graph, ctypes.POINTER(ctypes.c_void_p))[0] = 13
        return 0

    def nodes(graph, output, count):
        assert output is None, "a zero-capacity output array is not a count query"
        ctypes.cast(count, ctypes.POINTER(ctypes.c_size_t))[0] = 0
        return 0

    def node_type(node, output):
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = 0
        return 0

    def dependencies(node, output, edges, count):
        assert output is None and edges is None
        ctypes.cast(count, ctypes.POINTER(ctypes.c_size_t))[0] = 0
        return 0

    driver = object.__new__(CudaCaptureDriver)
    driver.library = SimpleNamespace(
        cuCtxGetCurrent=context,
        cuStreamGetCaptureInfo_v3=capture,
        cuGraphGetNodes=nodes,
        cuGraphNodeGetType=node_type,
        cuGraphNodeGetDependencies_v2=dependencies,
    )
    snapshot = driver.snapshot(10)
    assert snapshot is not None and not snapshot.nodes
    assert driver.kernel_dependencies(14) == ()


def test_the_snapshot_and_a_graph_lease_ask_for_the_captures_identity_alone():
    """The guard's snapshot and a lease on the captured graph
    (``graph_lease``) read a stream's capture through one query, which
    asks for no dependency array: the driver lends those only until the
    next call on the stream, which another thread may make. A stream of the
    adapter's own is asked for them, with their edge data
    (``stream_capture``). There is no capture on a stream that captures
    nothing."""
    # node, (from_port, to_port, kind): a dependent launch's edge, a plain
    # one and CUDA's launch-order port, which is not an edge of the proof.
    pending = [(21, (1, 0, 1)), (22, (0, 0, 0)), (23, (2, 0, 1))]
    capturing = [1]
    lent = []
    asked = []

    def context(out):
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = 11
        return 0

    def capture(stream, status, capture_id, graph, dependencies, edges, count):
        assert stream == 10
        asked.append(dependencies is not None)
        ctypes.cast(status, ctypes.POINTER(ctypes.c_int))[0] = capturing[0]
        ctypes.cast(capture_id, ctypes.POINTER(ctypes.c_uint64))[0] = 12
        ctypes.cast(graph, ctypes.POINTER(ctypes.c_void_p))[0] = 13
        if dependencies is None:
            assert edges is None and count is None
            return 0
        nodes = (ctypes.c_void_p * len(pending))(*(node for node, _ports in pending))
        data = (_Edge * len(pending))()
        for edge, (_node, ports) in zip(data, pending, strict=True):
            edge.from_port, edge.to_port, edge.kind = ports
        lent[:] = [nodes, data]
        ctypes.cast(dependencies, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[
            0
        ] = ctypes.cast(nodes, ctypes.POINTER(ctypes.c_void_p))
        ctypes.cast(edges, ctypes.POINTER(ctypes.POINTER(_Edge)))[0] = ctypes.cast(
            data, ctypes.POINTER(_Edge)
        )
        ctypes.cast(count, ctypes.POINTER(ctypes.c_size_t))[0] = len(pending)
        return 0

    def nodes(graph, output, count):
        assert graph == 13 and output is None
        ctypes.cast(count, ctypes.POINTER(ctypes.c_size_t))[0] = 0
        return 0

    driver = object.__new__(CudaCaptureDriver)
    driver.library = SimpleNamespace(
        cuCtxGetCurrent=context,
        cuStreamGetCaptureInfo_v3=capture,
        cuGraphGetNodes=nodes,
    )
    assert driver.capture_identity(10) == (12, 13)
    snapshot = driver.snapshot(10)
    assert snapshot is not None
    assert (snapshot.key.capture_id, snapshot.key.graph) == (12, 13)
    # Neither asked for the arrays; whatever edges the stream's next node
    # would get, a launch is judged by the edges its own node has.
    assert asked == [False, False]
    assert driver.stream_capture(10) == (
        12,
        13,
        (Dependency(21, 1, 0, 1), Dependency(22), Dependency(23, 2, 0, 1)),
    )
    assert driver.stream_dependencies(10, snapshot.key) is not None
    assert driver.stream_dependencies(10, replace(snapshot.key, graph=14)) is None
    capturing[0] = 0
    assert driver.capture_identity(10) is None and driver.snapshot(10) is None
    assert driver.stream_capture(10) is None


def _node_driver(
    kept: tuple[int, ...], *, end: int = 1, fail_update: bool = False
) -> tuple[
    CudaCaptureDriver, list[ctypes.Array[ctypes.c_char]], list[tuple[bytes, ...]]
]:
    """A driver whose node launches a kernel that takes the parameters
    ``kept``, the node's argument values, and the updates it is given.

    ``end`` is the status for an index past them, 1 (CUDA_ERROR_INVALID_VALUE)
    from CUDA itself.
    """
    values = [
        ctypes.create_string_buffer(
            bytes((index + byte) % 256 for byte in range(size)), size
        )
        for index, size in enumerate(kept[:-1])
    ] + [ctypes.create_string_buffer(size) for size in kept[-1:]]
    pointers = (ctypes.c_void_p * len(values))(
        *(ctypes.addressof(value) for value in values)
    )
    captured = _KernelParams(func=55, parameters=pointers)
    updated: list[tuple[bytes, ...]] = []

    def get_params(node, output):
        ctypes.memmove(output, ctypes.byref(captured), ctypes.sizeof(captured))
        return 0

    def parameter(function, index, offset, size):
        assert index <= len(kept), "one query past the end tells where the end is"
        if index == len(kept):
            return end
        ctypes.cast(offset, ctypes.POINTER(ctypes.c_size_t))[0] = index * 128
        ctypes.cast(size, ctypes.POINTER(ctypes.c_size_t))[0] = kept[index]
        return 0

    def set_params(node, address):
        params = ctypes.cast(address, ctypes.POINTER(_KernelParams)).contents
        # Emulate invalidation of the node-owned argument bytes on replacement.
        for value in values:
            ctypes.memset(value, 255, ctypes.sizeof(value))
        updated.append(
            tuple(
                ctypes.string_at(params.parameters[i], size)
                for i, size in enumerate(kept)
            )
        )
        return 1 if fail_update else 0

    driver = object.__new__(CudaCaptureDriver)
    driver.library = SimpleNamespace(
        cuGraphKernelNodeGetParams_v2=get_params,
        cuFuncGetParamInfo=parameter,
        cuGraphKernelNodeSetParams_v2=set_params,
    )
    return driver, values, updated


# Nine tensors or integers, one float, five TensorMaps and the wait mode.
_DECLARED = (8,) * 9 + (4,) + (128,) * 5 + (4,)
_FOUR_MAPS = (8,) * 9 + (4,) + (128,) * 4 + (4,)


@pytest.mark.parametrize(
    ("kept", "declared"),
    [
        # CuTe DSL 4.8.1: every declared parameter, with the fifth TensorMap
        # and in a kernel that has four.
        (_DECLARED, _DECLARED),
        (_FOUR_MAPS, _FOUR_MAPS),
        # 4.9.0: a kernel without the arguments that it does not read, which
        # may be tensors, a float scalar or a TensorMap.
        ((8,) * 9 + (128,) * 5 + (4,), _DECLARED),
        ((8,) * 4 + (4,) + (128,) * 5 + (4,), _DECLARED),
        ((8,) * 4 + (128,) * 5 + (4,), _DECLARED),
        (_FOUR_MAPS, _DECLARED),
    ],
)
def test_native_mode_patch_copies_argument_values_and_changes_only_the_mode(
    kept, declared
):
    driver, values, updated = _node_driver(kept)
    original = tuple(value.raw for value in values)
    assert driver.set_wait_mode(7, WaitMode.BEFORE_WRITES, declared)
    assert updated == [(*original[:-1], b"\1\0\0\0")]


@pytest.mark.parametrize(
    "kept",
    [
        # A parameter that was not declared, last, in the middle or by size.
        (8,) * 9 + (4,) + (128,) * 5 + (4, 4),
        (8,) * 9 + (4,) + (128,) * 6 + (4,),
        (8,) * 8 + (1,) + (128,) * 5 + (4,),
        # No wait mode: the last 4-byte parameter is the float scalar.
        (8,) * 9 + (4,),
        (8,) * 9 + (4,) + (128,) * 5,
        (4,),
        (),
    ],
)
def test_native_mode_patch_leaves_a_node_of_another_kernel(kept):
    driver, values, updated = _node_driver(kept)
    original = tuple(value.raw for value in values)
    assert not driver.set_wait_mode(7, WaitMode.BEFORE_WRITES, _DECLARED)
    assert updated == []
    assert tuple(value.raw for value in values) == original


def test_native_mode_patch_of_an_8_byte_mode_needs_every_declared_parameter():
    """The mode of a deferred wait is the Int64 that a launch passes a Python
    integer as, the size of a pointer: it is patched in a kernel that kept
    every declared parameter, and not in one that lost one."""
    declared = (8, 8, 8)
    driver, values, updated = _node_driver(declared)
    original = tuple(value.raw for value in values)
    assert driver.set_wait_mode(7, WaitMode.BEFORE_WRITES, declared)
    assert updated == [(*original[:-1], b"\1" + b"\0" * 7)]
    driver, values, updated = _node_driver((8, 8))
    original = tuple(value.raw for value in values)
    assert not driver.set_wait_mode(7, WaitMode.BEFORE_WRITES, declared)
    assert updated == []
    assert tuple(value.raw for value in values) == original


def test_native_mode_patch_needs_the_end_of_the_parameters():
    """A query that fails for another reason does not tell where the list ends."""
    for end in (999, 700):  # CUDA_ERROR_UNKNOWN, CUDA_ERROR_ILLEGAL_ADDRESS
        driver, values, updated = _node_driver(_DECLARED, end=end)
        original = tuple(value.raw for value in values)
        assert not driver.set_wait_mode(7, WaitMode.BEFORE_WRITES, _DECLARED)
        assert updated == []
        assert tuple(value.raw for value in values) == original


def test_native_mode_patch_reports_a_failed_update():
    driver, values, updated = _node_driver(_DECLARED, fail_update=True)
    original = tuple(value.raw for value in values)
    with pytest.raises(RuntimeError, match="wait-mode update failed"):
        driver.set_wait_mode(7, WaitMode.BEFORE_WRITES, _DECLARED)
    assert updated == [(*original[:-1], b"\1\0\0\0")]


# --------------------------------------------------------------------------
# A launch that leaves the launches it is independent of (cute_pdl_detach)
# --------------------------------------------------------------------------
# A port's tensors: an input, what its first kernel writes, two small outputs,
# what its second large kernel writes, and that kernel's column sums.
INPUT = StorageRange(0, 1000, 1100)
SUMS = StorageRange(0, 1200, 1300)
FIRST = StorageRange(0, 1400, 1500)
SECOND = StorageRange(0, 1600, 1700)
OUTPUT = StorageRange(0, 1800, 1900)
COLUMNS = StorageRange(0, 2000, 2100)
PROGRAMMATIC = (1, 0, 1)
COMPLETION = (0, 0, 0)


def recorded(guard, node, parents, reads=(), writes=(), *, edge=PROGRAMMATIC):
    """Record ``node`` as a launch behind ``parents`` that a later launch may
    leave: what ``finish_capture_launch`` does for a kernel with the
    deferred wait's contract."""
    effects = LaunchEffects(reads, writes)
    dependencies = tuple(Dependency(parent, *edge) for parent in parents)
    decision = guard.decide(KEY, node, dependencies, effects)
    guard.record(KEY, node, decision, Launch.of(effects, dependencies))
    return dependencies


def ahead(*nodes, edge=PROGRAMMATIC):
    return tuple(Dependency(node, *edge) for node in nodes)


def test_a_launch_leaves_the_launches_it_is_independent_of():
    # A producer, two small kernels that each sum a part of what it wrote,
    # and a kernel that reads the producer's other output: the stream orders
    # each behind the one before it.
    guard = CaptureGuard()
    recorded(guard, 1, (9,), reads=(INPUT,), writes=(SUMS,), edge=COMPLETION)
    recorded(guard, 2, (1,), reads=(SUMS,), writes=(FIRST,))
    # The second small kernel reads what the first one reads and nothing it
    # writes: it leaves it for the producer.
    effects = LaunchEffects((SUMS,), (SECOND,))
    plan = guard.detach_plan(KEY, ahead(2), effects)
    assert plan == DetachPlan((2,), (2,), (1,), frozenset((1,)))
    recorded(guard, 3, (1,), reads=(SUMS,), writes=(SECOND,))
    # The stream then depends on the two small kernels, and the large kernel
    # behind them leaves both for the producer.
    large = LaunchEffects((INPUT, SUMS), (OUTPUT,))
    plan = guard.detach_plan(KEY, ahead(3, 2), large)
    assert plan == DetachPlan((3, 2), (3, 2), (1,), frozenset((1,)))
    recorded(guard, 4, (1,), reads=(INPUT, SUMS), writes=(OUTPUT,))
    # A kernel that reads the large kernel's output keeps that edge and
    # leaves the small kernels. What they follow (the producer, and the
    # unrecorded node 9 ahead of it) is ahead of the edge it keeps already,
    # so it follows nothing new.
    plan = guard.detach_plan(KEY, ahead(4, 3, 2), LaunchEffects((OUTPUT,), (COLUMNS,)))
    assert plan == DetachPlan((4, 3, 2), (3, 2), (), frozenset())
    # A kernel that touches nothing of the port follows only the node the
    # guard has no record of: what that node does is unknown.
    plan = guard.detach_plan(KEY, ahead(4), LaunchEffects((Z,), (Y,)))
    assert plan == DetachPlan((4,), (4,), (9,), frozenset())
    # ... and one behind a root it is independent of follows nothing.
    recorded(guard, 20, (), reads=(INPUT,), writes=(X,))
    plan = guard.detach_plan(KEY, ahead(20), LaunchEffects((Z,), (Y,)))
    assert plan == DetachPlan((20,), (20,), (), frozenset())


@pytest.mark.parametrize(
    "reads,writes",
    [
        # reads what the launch ahead writes
        ((FIRST,), (Y,)),
        # writes what it reads (the launch ahead may still be reading it)
        ((), (SUMS,)),
        # writes what it writes
        ((), (FIRST,)),
        # (a part of the allocation is the allocation)
        ((StorageRange(0, 1499, 1501),), (Y,)),
    ],
)
def test_a_launch_stays_behind_a_launch_it_shares_a_written_storage_with(reads, writes):
    guard = CaptureGuard()
    recorded(guard, 1, (9,), reads=(INPUT,), writes=(SUMS,), edge=COMPLETION)
    recorded(guard, 2, (1,), reads=(SUMS,), writes=(FIRST,))
    assert guard.detach_plan(KEY, ahead(2), LaunchEffects(reads, writes)) is None


def test_a_launch_follows_every_conflict_above_the_launches_it_leaves():
    # Two producers on two branches, a launch that is independent of the
    # leaves of both: it follows both producers.
    guard = CaptureGuard()
    recorded(guard, 1, (9,), writes=(X,), edge=COMPLETION)
    recorded(guard, 2, (9,), writes=(Y,), edge=COMPLETION)
    recorded(guard, 3, (1,), reads=(X,), writes=(FIRST,))
    recorded(guard, 4, (2,), reads=(Y,), writes=(SECOND,))
    plan = guard.detach_plan(KEY, ahead(3, 4), LaunchEffects((X, Y), (Z,)))
    assert plan is not None and plan.left == (3, 4)
    assert set(plan.followed) == {1, 2} and plan.recorded == {1, 2}
    # One of them is ahead of the other: only the nearer one is followed.
    guard = CaptureGuard()
    recorded(guard, 1, (9,), writes=(X,), edge=COMPLETION)
    recorded(guard, 2, (1,), reads=(X,), writes=(Y,))
    recorded(guard, 3, (1,), reads=(X,), writes=(FIRST,))
    recorded(guard, 4, (2,), reads=(Y,), writes=(SECOND,))
    plan = guard.detach_plan(KEY, ahead(3, 4), LaunchEffects((X, Y), (Z,)))
    assert plan == DetachPlan((3, 4), (3, 4), (2,), frozenset((2,)))


def test_a_plan_holds_for_the_edges_it_was_made_on():
    plan = DetachPlan((4, 3, 2), (3, 2), (1, 9), frozenset((1,)))
    # The launch loses the edges from the nodes it leaves; a recorded kernel
    # it follows gets the kind of edge those were, any other node an edge
    # on its completion.
    captured = ahead(4, 3, 2)
    assert plan.edges(captured) == (
        captured[1:],
        (Dependency(1, *PROGRAMMATIC), Dependency(9, *COMPLETION)),
    )
    # Edges of two kinds from the nodes it leaves: completion edges.
    mixed = (*ahead(4, 3), Dependency(2, *COMPLETION))
    assert plan.edges(mixed) == (
        mixed[1:],
        (Dependency(1, *COMPLETION), Dependency(9, *COMPLETION)),
    )
    # Captured behind other nodes than the plan was made on (another thread
    # captured a node on the stream in between), behind fewer or more, or
    # with an edge of a kind the guard does not handle: no change.
    for other in (
        ahead(7),
        ahead(4, 3),
        ahead(4, 3, 2, 7),
        ahead(4, 3, 3),
        (*ahead(4, 3), Dependency(2, 2, 0, 1)),
    ):
        assert plan.edges(other) is None


def test_a_launch_that_cannot_be_judged_leaves_nothing():
    guard = CaptureGuard(max_detached=2, max_walk=3)
    recorded(guard, 1, (9,), writes=(X,), edge=COMPLETION)
    recorded(guard, 2, (1,), reads=(X,), writes=(FIRST,))
    effects = LaunchEffects((X,), (Z,))
    assert guard.detach_plan(KEY, ahead(2), effects) is not None
    # No capture, no effects, no dependency, an edge of a kind the guard
    # does not know, a node named twice.
    other = replace(KEY, capture_id=KEY.capture_id + 1)
    for key, dependencies, known in (
        (None, ahead(2), effects),
        (other, ahead(2), effects),
        (KEY, ahead(2), None),
        (KEY, (), effects),
        (KEY, (Dependency(2, 2, 0, 1),), effects),
        (KEY, ahead(2, 2), effects),
    ):
        assert guard.detach_plan(key, dependencies, known) is None
    # A launch that only the wait's proof recorded (no ``Launch``: a paired
    # kernel, a kernel whose effects are not loads and stores alone) is one
    # the guard cannot pass.
    decision = guard.decide(KEY, 4, ahead(2), LaunchEffects((), (Y,)))
    guard.record(KEY, 4, decision)
    assert 4 in guard.captures[KEY] and 4 not in guard.launches[KEY]
    assert guard.detach_plan(KEY, ahead(4), effects) is None
    # More dependencies than ``max_detached``: the launch follows them all.
    recorded(guard, 6, (1,), reads=(X,), writes=(SECOND,))
    recorded(guard, 7, (1,), reads=(X,), writes=(COLUMNS,))
    assert guard.detach_plan(KEY, ahead(2, 6, 7), effects) is None
    assert guard.detach_plan(KEY, ahead(2, 6), effects) is not None
    # A walk past ``max_walk`` nodes: a chain of launches it is independent of.
    for node in range(10, 15):
        recorded(guard, node, (node - 1 if node > 10 else 1,), writes=(Y,))
    assert guard.detach_plan(KEY, ahead(14), effects) is None
    assert guard.detach_plan(KEY, ahead(11), effects) is not None
    # Eviction and release lose the launches with the nodes: an unrecorded
    # node is one a launch has to follow.
    small = CaptureGuard(max_nodes=2)
    recorded(small, 1, (9,), writes=(X,), edge=COMPLETION)
    recorded(small, 2, (1,), reads=(X,), writes=(FIRST,))
    recorded(small, 3, (2,), reads=(X,), writes=(SECOND,))
    assert list(small.launches[KEY]) == [2, 3]
    plan = small.detach_plan(KEY, ahead(3), effects)
    assert plan == DetachPlan((3,), (3,), (1,), frozenset())
    small.release(KEY)
    assert KEY not in small.launches
    assert small.detach_plan(KEY, ahead(3), effects) is None
    # A capture whose nodes were released from outside (with its graph) is
    # dropped with the next launch the guard records.
    recorded(small, 1, (9,), writes=(X,), edge=COMPLETION)
    del small.captures[KEY]
    decision = small.decide(other, 1, (), LaunchEffects((), (X,)))
    small.record(other, 1, decision, Launch.of(LaunchEffects((), (X,)), ()))
    assert list(small.launches) == [other]


class Capture:
    """A model of one captured graph and its streams, as far as a detached
    launch touches the driver: nodes with their incoming edges, each
    stream's capture dependencies, events, and the adapter's side stream.

    ``at`` maps a point of a detached launch to what another thread does
    there (a callable given the capture): "begun" (the side stream has
    joined and the plan is made), "probed" (the capturing stream's
    dependencies were read behind the enqueue: the edges are moved or the
    launch is ordered behind them), "joined" (the capturing stream depends
    on the launch)."""

    SIDE = 77

    def __init__(self, edges, *, at=None, refuse=()):
        self.edges = {node: list(incoming) for node, incoming in edges.items()}
        self.streams = {KEY.stream: [], self.SIDE: None}
        self.kernels = set(edges)
        self.at = at or {}
        self.refuse = set(refuse)
        self.calls = []
        self.next_node = 100

    # ---- what a thread does to a stream of the capture
    def capture(self, stream, *, kernel=True):
        """Capture a node on ``stream`` behind what it depends on (a
        dependent launch: programmatic edges from kernels)."""
        node = self.next_node
        self.next_node += 1
        self.edges[node] = [
            Dependency(
                d.node, *(PROGRAMMATIC if d.node in self.kernels else COMPLETION)
            )
            for d in self.streams[stream]
        ]
        if kernel:
            self.kernels.add(node)
        self.streams[stream] = [Dependency(node)]
        return node

    def event(self, stream):
        """An event recorded on ``stream``: the nodes it holds."""
        return [d.node for d in self.streams[stream]]

    def wait(self, stream, event):
        pending = self.streams[stream] or []
        self.streams[stream] = [
            *pending,
            *(Dependency(n) for n in event if n not in {d.node for d in pending}),
        ]

    def ancestors(self, nodes):
        seen, pending = set(), list(nodes)
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(d.node for d in self.edges.get(node, ()))
        return seen

    def hook(self, point):
        self.calls.append(point)
        action = self.at.get(point)
        if action is not None:
            action(self)

    # ---- the driver the adapter talks to
    def snapshot(self, stream):
        assert stream == KEY.stream
        return CaptureSnapshot(KEY, frozenset(self.edges))

    def stream_dependencies(self, stream, key):
        assert key == KEY and stream == self.SIDE
        pending = self.streams[stream]
        return None if pending is None or "side" in self.refuse else tuple(pending)

    def frontier(self, key):
        assert key == KEY
        probes = self.calls.count("probed") + self.calls.count("checked")
        if "frontier" in self.refuse or ("check" in self.refuse and probes):
            return None
        nodes = tuple(self.event(KEY.stream))
        self.hook("checked" if "joined" in self.calls else "probed")
        return nodes

    def kernel_dependencies(self, node):
        return tuple(self.edges[node]) if node in self.kernels else None

    def add_edges(self, graph, node, edges):
        assert graph == KEY.graph
        if "add" in self.refuse:
            return False
        self.edges[node].extend(edges)
        return True

    def remove_edges(self, graph, node, edges):
        if "remove" in self.refuse:
            return False
        for edge in edges:
            self.edges[node].remove(edge)
        return True

    def side_begin(self, key):
        if "begin" in self.refuse:
            return None
        self.streams[self.SIDE] = []
        self.wait(self.SIDE, self.event(KEY.stream))
        self.calls.append("followed")
        return self.SIDE, tuple(self.streams[self.SIDE])

    def side_end(self, key, *, reusable=True):
        assert key == KEY
        self.streams[self.SIDE] = []
        self.calls.append("ended" if reusable else "dropped")

    def side_join(self, key, side):
        assert side == self.SIDE
        if "join" in self.refuse:
            return False
        self.wait(KEY.stream, self.event(side))
        self.streams[side] = []
        self.hook("joined")
        return True

    def set_wait_mode(self, node, mode, sizes):
        return True

    def kernel_launch(self, node):
        return None


def port_capture(**options):
    """A capture of a producer (1, behind the unrecorded node 9) and a small
    kernel that sums what it wrote (2), with the guard's record of both."""
    capture = Capture(
        {9: [], 1: [Dependency(9)], 2: [Dependency(1, *PROGRAMMATIC)]}, **options
    )
    capture.streams[KEY.stream] = [Dependency(2)]
    guard = CaptureGuard()
    recorded(guard, 1, (9,), reads=(INPUT,), writes=(SUMS, FIRST), edge=COMPLETION)
    recorded(guard, 2, (1,), reads=(SUMS,), writes=(SECOND,))
    return capture, guard


# The large kernel of that port: it reads the producer's other output.
LARGE = LaunchEffects((INPUT, FIRST), (OUTPUT,))


def detached_launch(capture, guard, effects=LARGE):
    """One launch through the adapter up to its enqueue: the side stream
    and the plan, then the launch on that stream."""
    before = capture.snapshot(KEY.stream)
    detached = begin_detached_launch(capture, guard, before, effects)
    if detached is None:
        return before, None, None
    capture.hook("begun")
    node = capture.capture(detached.side)
    return before, detached, node


def test_a_detached_launch_follows_what_it_depends_on_and_the_stream_follows_both():
    capture, guard = port_capture()
    before, detached, node = detached_launch(capture, guard)
    assert detached == DetachedLaunch(
        DetachPlan((2,), (2,), (1,), frozenset((1,))), Capture.SIDE
    )
    # Enqueued on the side stream, behind what the capturing stream depends
    # on, which is untouched.
    assert capture.edges[node] == [Dependency(2, *PROGRAMMATIC)]
    assert capture.streams[KEY.stream] == [Dependency(2)]
    mode = finish_capture_launch(
        capture, guard, before, LARGE, (8, 4), detached=detached, detachable=True
    )
    # The launch follows the producer, as a dependent launch, and waits for
    # it at entry (it reads what the producer writes); the stream depends
    # on the small kernel and on the launch; the side stream on nothing.
    assert mode == WaitMode.EARLY
    assert capture.edges[node] == [Dependency(1, *PROGRAMMATIC)]
    assert capture.streams[KEY.stream] == [Dependency(2), Dependency(node)]
    assert capture.streams[Capture.SIDE] == []
    assert capture.calls == [
        "followed",
        "begun",
        "probed",
        "joined",
        "checked",
        "ended",
    ]
    assert guard.launches[KEY][node] == Launch((INPUT, FIRST, OUTPUT), (OUTPUT,), (1,))
    # The next launch is planned on those two nodes: one that reads the
    # large kernel's output and nothing else leaves the small kernel.
    begun = capture.side_begin(KEY)
    assert begun is not None
    plan = guard.detach_plan(KEY, begun[1], LaunchEffects((OUTPUT,), (Z,)))
    assert plan == DetachPlan((2, node), (2,), (), frozenset())


def test_a_launch_that_is_independent_of_the_producer_follows_what_is_ahead_of_it():
    # It leaves the small kernel and the producer for the node ahead of
    # them that the guard has no record of, on its completion.
    capture, guard = port_capture()
    effects = LaunchEffects((INPUT,), (OUTPUT,))
    before, detached, node = detached_launch(capture, guard, effects)
    mode = finish_capture_launch(
        capture, guard, before, effects, (8, 4), detached=detached, detachable=True
    )
    assert capture.edges[node] == [Dependency(9, *COMPLETION)]
    assert mode == WaitMode.EARLY
    assert guard.launches[KEY][node].parents == (9,)
    # A kernel that is recorded for the wait's proof alone is not one a
    # later launch may leave, and one that does more than load and store is
    # not recorded at all: the launch behind it waits for it at entry.
    capture, guard = port_capture()
    before, detached, node = detached_launch(capture, guard, effects)
    finish_capture_launch(capture, guard, before, effects, (8, 4), detached=detached)
    assert node in guard.captures[KEY] and node not in guard.launches[KEY]
    capture, guard = port_capture()
    before, detached, node = detached_launch(capture, guard, effects)
    finish_capture_launch(
        capture, guard, before, effects, (8, 4), detached=detached, anchors=False
    )
    assert node not in guard.captures[KEY]
    behind = guard.decide(KEY, node + 1, ahead(node), LaunchEffects((Z,), (Y,)))
    assert behind.mode == WaitMode.EARLY


def test_a_launch_with_nothing_to_leave_stays_on_the_capturing_stream():
    # It reads what the small kernel ahead of it writes: the side stream
    # that was asked about the nodes ahead is released again.
    capture, guard = port_capture()
    before = capture.snapshot(KEY.stream)
    reads_sums = LaunchEffects((SECOND,), (OUTPUT,))
    assert begin_detached_launch(capture, guard, before, reads_sums) is None
    assert capture.calls == ["followed", "ended"]
    assert capture.streams[Capture.SIDE] == []
    # No side stream: nothing to release.
    capture, guard = port_capture(refuse=("begin",))
    assert begin_detached_launch(capture, guard, before, LARGE) is None
    assert capture.calls == []


@pytest.mark.parametrize("point", ["begun", "probed", "joined", "checked"])
def test_an_event_another_thread_records_covers_everything_submitted_until_then(point):
    # Whenever another thread records an event on the capturing stream, a
    # consumer of the event follows every node that was submitted to the
    # stream before: the small kernel the launch leaves, and from the join
    # on the launch.
    events = []
    capture, guard = port_capture(
        at={point: lambda capture: events.append(capture.event(KEY.stream))}
    )
    before, detached, node = detached_launch(capture, guard)
    assert finish_detached_launch(capture, before, detached) == node
    (event,) = events
    covered = capture.ancestors(event)
    assert {9, 1, 2} <= covered
    assert (node in covered) == (point in ("joined", "checked"))


def test_a_launch_follows_what_another_thread_submitted_while_it_was_enqueued():
    # Another thread captures a node on the capturing stream while the
    # launch is enqueued on its side stream: the launch keeps the edge it
    # was captured with and follows that node, as a launch submitted behind
    # it would. The stream's next node follows them all.
    foreign = []
    capture, guard = port_capture(
        at={"begun": lambda capture: foreign.append(capture.capture(KEY.stream))}
    )
    before, detached, node = detached_launch(capture, guard)
    assert finish_detached_launch(capture, before, detached) == node
    (other,) = foreign
    assert capture.edges[node] == [Dependency(2, *PROGRAMMATIC), Dependency(other)]
    assert capture.streams[KEY.stream] == [Dependency(other), Dependency(node)]
    # It makes the stream wait on an event of a node that was in the graph
    # already (a producer on another stream) and records an event behind
    # that: the launch follows the producer, and the event, which was
    # recorded before the launch joined the stream, need not hold it.
    events = []

    def wait_and_record(capture):
        capture.wait(KEY.stream, [8])
        events.append(capture.event(KEY.stream))

    capture, guard = port_capture(at={"begun": wait_and_record})
    capture.edges[8] = []
    before, detached, node = detached_launch(capture, guard)
    assert finish_detached_launch(capture, before, detached) == node
    assert capture.edges[node] == [Dependency(2, *PROGRAMMATIC), Dependency(8)]
    assert events == [[2, 8]]
    assert capture.streams[KEY.stream] == [
        Dependency(2),
        Dependency(8),
        Dependency(node),
    ]
    # A stream that came to depend on a node the launch was captured behind
    # anyway needs no edge.
    capture, guard = port_capture(
        at={"begun": lambda capture: capture.wait(KEY.stream, [1])}
    )
    before, detached, node = detached_launch(capture, guard)
    assert finish_detached_launch(capture, before, detached) == node
    assert capture.edges[node] == [Dependency(2, *PROGRAMMATIC), Dependency(1)]


@pytest.mark.parametrize("point", ["probed", "joined"])
@pytest.mark.parametrize("change", ["capture", "wait"])
def test_a_stream_that_changes_while_the_launch_joins_it_is_no_capture_to_replay(
    point, change
):
    # Between the reading of the capturing stream ahead of the join and
    # the one behind it, a node that another thread captures on the stream
    # or an event wait it adds raises (an event it records there does not:
    # the test above): what it submitted ahead of the join is not ordered
    # with the launch, and behind the join a node it captured follows the
    # launch, but an event wait cannot be told from one ahead of the join,
    # so the check behind the join takes neither.
    def submit(capture):
        if change == "capture":
            capture.capture(KEY.stream)
        else:
            capture.wait(KEY.stream, [8])

    capture, guard = port_capture(at={point: submit})
    capture.edges[8] = []
    before, detached, node = detached_launch(capture, guard)
    with pytest.raises(RuntimeError, match="another thread changed the capturing"):
        finish_detached_launch(capture, before, detached)
    # (the launch was joined all the same)
    assert node in capture.ancestors(capture.event(KEY.stream))


def test_a_step_that_fails_leaves_a_detached_launch_behind_more_or_aborts():
    # No edge added: the launch keeps what it was captured behind.
    capture, guard = port_capture(refuse=("add",))
    before, detached, node = detached_launch(capture, guard)
    assert finish_detached_launch(capture, before, detached) == node
    assert capture.edges[node] == [Dependency(2, *PROGRAMMATIC)]
    assert capture.streams[KEY.stream] == [Dependency(2), Dependency(node)]
    # No edge removed: it follows the producer and the small kernel.
    capture, guard = port_capture(refuse=("remove",))
    before, detached, node = detached_launch(capture, guard)
    assert finish_detached_launch(capture, before, detached) == node
    assert capture.edges[node] == [*ahead(2), *ahead(1)]
    # An enqueue that raised (``leave`` off) keeps every edge too.
    capture, guard = port_capture()
    before, detached, node = detached_launch(capture, guard)
    assert finish_detached_launch(capture, before, detached, leave=False) == node
    assert capture.edges[node] == [Dependency(2, *PROGRAMMATIC)]
    # A stream that cannot be joined, a side stream or a capturing stream
    # that cannot be read, a launch that cannot be ordered behind what
    # another thread submitted: the capture is no graph to replay. The side
    # stream is joined wherever it can be.
    beside = {"begun": lambda capture: capture.capture(KEY.stream)}
    for options, joined in (
        ({"refuse": ("join",)}, False),
        ({"refuse": ("side",)}, True),
        ({"refuse": ("frontier",)}, True),
        ({"refuse": ("check",)}, True),
        ({"refuse": ("add",), "at": beside}, True),
    ):
        capture, guard = port_capture(at=options.get("at"))
        before, detached, node = detached_launch(capture, guard)
        capture.refuse = set(options["refuse"])
        with pytest.raises(RuntimeError, match="capture must be discarded"):
            finish_detached_launch(capture, before, detached)
        assert ("joined" in capture.calls) is joined, options
        # (the side of a capture that raised does not go back to its pool)
        assert capture.calls[-1] == "dropped" and "ended" not in capture.calls
    # The side stream captured nothing (it is joined all the same): no
    # launch to judge.
    capture, guard = port_capture()
    before = capture.snapshot(KEY.stream)
    detached = begin_detached_launch(capture, guard, before, LARGE)
    assert finish_detached_launch(capture, before, detached) is None
    assert capture.calls[-2:] == ["joined", "ended"]
    capture, guard = port_capture()
    recorded_before = {key: dict(nodes) for key, nodes in guard.launches.items()}
    detached = begin_detached_launch(capture, guard, before, LARGE)
    mode = finish_capture_launch(
        capture, guard, before, LARGE, (8, 4), detached=detached
    )
    assert mode == WaitMode.EARLY and guard.launches == recorded_before
    # ... also when another thread captured a kernel on the capturing
    # stream just before the side stream joined: that node is the stream's,
    # not the launch's, and keeps its edges.
    capture, guard = port_capture()
    capture.streams[KEY.stream] = [Dependency(2)]
    other = capture.capture(KEY.stream)
    recorded(guard, other, (2,), reads=(SECOND,), writes=(COLUMNS,))
    before = CaptureSnapshot(KEY, frozenset((9, 1, 2)))
    detached = begin_detached_launch(capture, guard, before, LaunchEffects((Z,), (Y,)))
    assert detached is not None and detached.plan.ahead == (other,)
    assert finish_detached_launch(capture, before, detached) is None
    assert capture.edges[other] == [Dependency(2, *PROGRAMMATIC)]
    # More than the one kernel on the side stream: a capture to discard.
    capture, guard = port_capture()
    before, detached, node = detached_launch(capture, guard)
    capture.kernels.discard(node)
    with pytest.raises(RuntimeError, match="other than one kernel node"):
        finish_detached_launch(capture, before, detached)


def test_a_dependency_the_driver_drops_as_implied_is_no_change_of_the_stream():
    # The launch keeps its edge from the small kernel (no edge could be
    # added), and the driver, joining the stream behind the launch, drops
    # the small kernel from what the stream depends on: the launch implies
    # it.
    capture, guard = port_capture(refuse=("add",))
    before, detached, node = detached_launch(capture, guard)
    join = capture.side_join

    def pruning_join(key, side):
        joined = join(key, side)
        capture.streams[KEY.stream] = [Dependency(node)]
        return joined

    capture.side_join = pruning_join
    assert finish_detached_launch(capture, before, detached) == node
    # A dependency that goes without the launch following it is a change.
    capture, guard = port_capture()
    before, detached, node = detached_launch(capture, guard)
    join = capture.side_join
    capture.side_join = pruning_join
    with pytest.raises(RuntimeError, match="another thread changed the capturing"):
        finish_detached_launch(capture, before, detached)


CONTEXT_ID = 4242


def _native_side(*, capturing=None, refuse=(), priority=0, context=KEY.context):
    """A driver over a fake libcuda with streams, events and one graph's
    edges: ``capturing`` maps a stream to the (capture id, graph) it
    captures into and ``state.pending`` each stream to the nodes it
    depends on; ``refuse`` names entry points that fail; ``priority`` and
    ``context`` are the capturing stream's. ``state.adapter()`` is another
    thread's driver over the same library."""
    state = SimpleNamespace(
        capturing=dict(capturing or {}),
        pending={KEY.stream: [2]},
        events={},
        edges={},
        calls=[],
        made=[],
        destroyed=[],
        retained=[],
        priority=priority,
        handles=iter(range(1000, 2000)),
    )

    def entry(name):
        def decorate(function):
            def call(*args):
                state.calls.append(name)
                return 1 if name in refuse else function(*args)

            return call

        return decorate

    def make(handle, *what):
        handle._obj.value = next(state.handles)
        state.made.append((handle._obj.value, *what))
        return 0

    @entry("cuCtxGetId")
    def context_id(asked, out):
        assert asked == KEY.context
        out._obj.value = CONTEXT_ID
        return 0

    @entry("cuStreamGetCtx")
    def stream_context(stream, out):
        out._obj.value = context
        return 0

    @entry("cuStreamGetPriority")
    def stream_priority(stream, out):
        out._obj.value = state.priority
        return 0

    @entry("cuStreamCreateWithPriority")
    def stream_create_with_priority(handle, flags, stream_priority):
        assert flags == 1
        return make(handle, "stream", stream_priority)

    @entry("cuStreamCreate")
    def stream_create(handle, flags):
        assert flags == 1
        return make(handle, "stream", None)

    @entry("cuEventCreate")
    def event_create(handle, flags):
        assert flags == 2
        return make(handle, "event")

    @entry("cuStreamDestroy_v2")
    def stream_destroy(stream):
        state.destroyed.append(stream)
        return 0

    @entry("cuEventDestroy_v2")
    def event_destroy(event):
        state.destroyed.append(event)
        return 0

    @entry("cuStreamGetCaptureInfo_v3")
    def capture_info(stream, status, capture_id, graph, nodes, kinds, count):
        capture = state.capturing.get(stream)
        if capture is None:
            status._obj.value = 0
            return 0
        status._obj.value = capture[2] if len(capture) > 2 else 1
        capture_id._obj.value, graph._obj.value = capture[:2]
        if nodes is not None:
            pending = state.pending.get(stream, [])
            state.arrays = (
                (ctypes.c_void_p * len(pending))(*pending),
                (_Edge * len(pending))(),
            )
            nodes._obj.contents = state.arrays[0]
            kinds._obj.contents = state.arrays[1]
            count._obj.value = len(pending)
        return 0

    @entry("cuStreamUpdateCaptureDependencies_v2")
    def update(stream, nodes, kinds, count, flags):
        assert (nodes, kinds, count, flags) == (None, None, 0, 1)
        if state.capturing.get(stream) is None:
            # CUDA_ERROR_ILLEGAL_STATE: the stream is not capturing
            return 401
        state.pending[stream] = []
        return 0

    @entry("cuEventRecord")
    def record(event, stream):
        state.events[event] = (state.capturing.get(stream), list(state.pending[stream]))
        return 0

    @entry("cuStreamWaitEvent")
    def wait(stream, event, flags):
        assert flags == 0
        capture, nodes = state.events[event]
        state.capturing[stream] = capture
        pending = state.pending.setdefault(stream, [])
        pending.extend(node for node in nodes if node not in pending)
        return 0

    @entry("cuGraphRetainUserObject")
    def retain(graph, holder, count, flags):
        assert (count, flags) == (1, 1)
        state.retained.append((graph, holder.value))
        return 0

    def edit(name):
        @entry(name)
        def call(graph, sources, targets, kinds, count):
            assert graph == KEY.graph
            for index in range(count):
                edge = (
                    sources[index],
                    (kinds[index].from_port, kinds[index].to_port, kinds[index].kind),
                )
                incoming = state.edges.setdefault(targets[index], [])
                incoming.append(edge) if "Add" in name else incoming.remove(edge)
            return 0

        return call

    library = SimpleNamespace(
        cuCtxGetId=context_id,
        cuStreamGetCtx=stream_context,
        cuStreamGetPriority=stream_priority,
        cuStreamCreateWithPriority=stream_create_with_priority,
        cuStreamCreate=stream_create,
        cuEventCreate=event_create,
        cuStreamDestroy_v2=stream_destroy,
        cuEventDestroy_v2=event_destroy,
        cuStreamGetCaptureInfo_v3=capture_info,
        cuStreamUpdateCaptureDependencies_v2=update,
        cuEventRecord=record,
        cuStreamWaitEvent=wait,
        cuGraphRetainUserObject=retain,
        cuGraphAddDependencies_v2=edit("cuGraphAddDependencies_v2"),
        cuGraphRemoveDependencies_v2=edit("cuGraphRemoveDependencies_v2"),
    )

    def adapter():
        driver = object.__new__(CudaCaptureDriver)
        driver.sides = {}
        driver.library = library
        return driver

    state.adapter = adapter
    return adapter(), state


CAPTURE = (KEY.capture_id, KEY.graph)
SLOT = (KEY.context, KEY.stream)


@pytest.fixture(autouse=True)
def own_sides(monkeypatch):
    """The pool of sides is the process's: every test has one of its own."""
    monkeypatch.setattr(capture_pdl_cuda, "_SIDES", {})
    monkeypatch.setattr(capture_pdl_cuda, "_SIDES_MADE", [0])
    monkeypatch.setattr(capture_pdl_cuda, "_SIDES_DROPPED", [0])


def test_the_side_stream_joins_a_capture_through_events_and_leaves_it_empty():
    driver, state = _native_side(capturing={KEY.stream: CAPTURE}, priority=-3)
    pool = (CONTEXT_ID, -3)
    # Two streams and two events, made once: the launch stream with the
    # capturing stream's priority (a node keeps the priority of the stream
    # it was captured on). The launch stream waits on an event of the
    # capturing stream and is in its capture, behind the nodes that stream
    # depends on, which are read from the launch stream.
    begun = driver.side_begin(KEY)
    assert state.made == [
        (1000, "stream", -3),
        (1001, "stream", None),
        (1002, "event"),
        (1003, "event"),
    ]
    side = driver.sides[SLOT]
    assert side == capture_pdl_cuda._Side(pool, 1000, 1001, 1002, 1003)
    assert begun == (1000, (Dependency(2),))
    assert state.capturing[1000] == CAPTURE and state.pending[1000] == [2]
    assert state.calls[-3:] == [
        "cuEventRecord",
        "cuStreamWaitEvent",
        "cuStreamGetCaptureInfo_v3",
    ]
    # What the capturing stream depends on is read the same way, through
    # the probe stream, which is left with nothing to depend on.
    state.pending[KEY.stream] = [2, 7]
    assert driver.frontier(KEY) == (2, 7)
    assert state.capturing[1001] == CAPTURE and state.pending[1001] == []
    assert driver.frontier(KEY) == (2, 7)
    # The launch: the side stream depends on it alone. The capturing stream
    # then waits on an event of the side stream, which is left with nothing
    # to depend on.
    state.pending[1000] = [5]
    del state.calls[:]
    assert driver.side_join(KEY, 1000)
    assert state.calls == [
        "cuEventRecord",
        "cuStreamWaitEvent",
        "cuStreamUpdateCaptureDependencies_v2",
    ]
    assert state.pending[KEY.stream] == [2, 7, 5] and state.pending[1000] == []
    # Only the stream this thread's launch holds is joined or read through.
    assert not driver.side_join(KEY, 12345)
    assert not driver.side_join(replace(KEY, context=7), 1000)
    assert driver.frontier(replace(KEY, stream=9)) is None
    # The side goes back to its pool, and the next launch of the capture
    # takes it again, as does a launch on another capturing stream of the
    # context at that priority.
    driver.side_end(KEY)
    assert not driver.sides and {pool: [side]} == capture_pdl_cuda._SIDES
    assert driver.side_begin(KEY) == (
        1000,
        (Dependency(2), Dependency(7), Dependency(5)),
    )
    assert not capture_pdl_cuda._SIDES[pool]
    driver.side_end(KEY)
    other = replace(KEY, stream=KEY.stream + 1)
    state.capturing[other.stream], state.pending[other.stream] = CAPTURE, [2]
    assert driver.side_begin(other) == (1000, (Dependency(2),))
    assert len(state.made) == 4 and not state.destroyed


def test_a_side_serves_one_launch_at_a_time_and_any_thread():
    first, state = _native_side(capturing={KEY.stream: CAPTURE})
    second = state.adapter()
    # Two threads detach a launch at once: each has a side of its own.
    assert first.side_begin(KEY) is not None
    assert second.side_begin(KEY) is not None
    assert first.sides[SLOT].launch != second.sides[SLOT].launch
    assert len(state.made) == 8
    # The thread that ends first leaves its side for whoever asks next,
    # itself or another thread; nothing is destroyed when a thread goes.
    held = first.sides[SLOT]
    first.side_end(KEY)
    second.side_end(KEY)
    third = state.adapter()
    assert third.side_begin(KEY) is not None
    assert third.sides[SLOT].launch in (held.launch, 1004)
    assert len(state.made) == 8 and not state.destroyed
    # A stream of another priority has a pool of its own.
    state.priority = -2
    assert first.side_begin(KEY) is not None
    assert first.sides[SLOT].pool == (CONTEXT_ID, -2)
    assert state.made[8] == (1008, "stream", -2)
    # The process makes ``MAX_SIDES`` at most.
    capture_pdl_cuda._SIDES_MADE[0] = CudaCaptureDriver.MAX_SIDES
    assert state.adapter().side_begin(KEY) is None


@pytest.mark.parametrize(
    "refuse,made",
    [
        ("cuStreamGetCtx", 0),
        ("cuStreamGetPriority", 0),
        ("cuCtxGetId", 0),
        ("cuStreamCreateWithPriority", 0),
        ("cuStreamCreate", 1),
        ("cuEventCreate", 2),
        ("cuEventRecord", 4),
        ("cuStreamWaitEvent", 4),
    ],
)
def test_a_side_that_cannot_be_made_or_joined_is_none(refuse, made):
    driver, state = _native_side(capturing={KEY.stream: CAPTURE}, refuse=(refuse,))
    assert driver.side_begin(KEY) is None and not driver.sides
    assert len(state.made) == made
    if made < 4:
        # What was made of a side that is not complete is destroyed.
        assert state.destroyed == [handle for handle, *_ in state.made]
        assert capture_pdl_cuda._SIDES_MADE == [0]
    else:
        # A side whose launch stream could not follow the capturing stream
        # goes back to its pool as it is found (here: not capturing).
        assert capture_pdl_cuda._SIDES_DROPPED == [0]
        assert len(capture_pdl_cuda._SIDES[CONTEXT_ID, 0]) == 1
    # A stream of another context than the current one has no side.
    driver, state = _native_side(capturing={KEY.stream: CAPTURE}, context=7)
    assert driver.side_begin(KEY) is None and not state.made
    # A join that fails says so, and so does a reading of the capturing
    # stream that cannot be made.
    driver, state = _native_side(capturing={KEY.stream: CAPTURE})
    begun = driver.side_begin(KEY)
    assert begun is not None
    driver.library.cuEventRecord = lambda event, stream: 1
    assert not driver.side_join(KEY, begun[0])
    assert driver.frontier(KEY) is None


def test_a_launch_with_nothing_to_leave_puts_its_side_back():
    # The side was asked what the capturing stream depends on (its launch
    # stream joined the capture) and no launch went to it; its probe never
    # joined, and has nothing to clear. The side goes back to its pool, in
    # this capture and in the next one, however often.
    driver, state = _native_side(capturing={KEY.stream: CAPTURE})
    for capture_id in (KEY.capture_id, KEY.capture_id + 1):
        key = replace(KEY, capture_id=capture_id)
        state.capturing = {KEY.stream: (capture_id, KEY.graph)}
        for _ in range(2 * CudaCaptureDriver.MAX_DROPPED_SIDES):
            assert driver.side_begin(key) is not None
            driver.side_end(key)
    assert capture_pdl_cuda._SIDES_DROPPED == [0]
    assert capture_pdl_cuda._SIDES_MADE == [1] and len(state.made) == 4


def test_two_open_captures_of_a_context_keep_a_side_each():
    # Two threads capture into two graphs in one context and detach
    # launches in turn. A side stays joined to the capture of its last
    # launch until that capture ends: the other capture's launch leaves it
    # in the pool and takes (or makes) another. Nothing is dropped.
    first, state = _native_side(capturing={KEY.stream: CAPTURE})
    second = state.adapter()
    other = replace(KEY, stream=KEY.stream + 1, capture_id=KEY.capture_id + 1)
    state.capturing[other.stream] = (other.capture_id, other.graph)
    state.pending[other.stream] = [3]
    for _ in range(2 * CudaCaptureDriver.MAX_DROPPED_SIDES):
        assert first.side_begin(KEY) is not None
        assert first.frontier(KEY) == (2,)
        first.side_end(KEY)
        assert second.side_begin(other) is not None
        assert second.frontier(other) == (3,)
        second.side_end(other)
    assert capture_pdl_cuda._SIDES_DROPPED == [0]
    assert capture_pdl_cuda._SIDES_MADE == [2]
    assert len(capture_pdl_cuda._SIDES[CONTEXT_ID, 0]) == 2


def test_a_side_that_cannot_come_back_is_dropped_and_replaced():
    driver, state = _native_side(capturing={KEY.stream: CAPTURE})
    assert driver.side_begin(KEY) is not None
    side = driver.sides[SLOT]
    driver.side_end(KEY)
    # A stream of the side sits in a capture that is invalidated, or
    # cannot be emptied: the side is dropped with its streams, which their
    # capture owns, and another is made.
    state.capturing[side.probe] = (*CAPTURE, 2)
    assert driver.side_begin(KEY) is not None
    assert driver.sides[SLOT] != side and not state.destroyed
    assert capture_pdl_cuda._SIDES_DROPPED == [1]
    # A launch that was not brought back (its capture raised) gives its
    # side up, and so does one whose side cannot be emptied.
    driver.side_end(KEY, reusable=False)
    assert capture_pdl_cuda._SIDES_DROPPED == [2] and not driver.sides
    assert driver.side_begin(KEY) is not None
    driver.library.cuStreamUpdateCaptureDependencies_v2 = lambda *args: 1
    driver.side_end(KEY)
    assert capture_pdl_cuda._SIDES_DROPPED == [3]
    assert not any(capture_pdl_cuda._SIDES.values())
    # After ``MAX_DROPPED_SIDES`` no side is made any more: launches stay
    # on their stream. No pool is made for a context that gets no side.
    capture_pdl_cuda._SIDES_DROPPED[0] = CudaCaptureDriver.MAX_DROPPED_SIDES
    capture_pdl_cuda._SIDES.clear()
    made = capture_pdl_cuda._SIDES_MADE[0]
    assert driver.side_begin(KEY) is None
    assert [made] == capture_pdl_cuda._SIDES_MADE and not capture_pdl_cuda._SIDES


def test_a_graph_lease_retains_its_object_under_the_graphs_lock():
    driver, state = _native_side()
    holder = ctypes.c_void_p(77)
    assert driver.retain_user_object(KEY.graph, holder)
    assert state.retained == [(KEY.graph, 77)]
    refusing, _ = _native_side(refuse=("cuGraphRetainUserObject",))
    assert not refusing.retain_user_object(KEY.graph, holder)
    # Every query and edit of a graph holds the module's lock: while the
    # driver is in the call, another thread cannot take it.
    taken = []

    def from_another_thread(*args):
        def acquire():
            lock = capture_pdl_cuda._GRAPH_LOCK
            taken.append(lock.acquire(blocking=False))
            if taken[-1]:
                lock.release()

        thread = threading.Thread(target=acquire)
        thread.start()
        thread.join()
        return 0

    driver.library.cuGraphRetainUserObject = from_another_thread
    driver.library.cuGraphAddDependencies_v2 = from_another_thread
    driver.retain_user_object(KEY.graph, holder)
    driver.add_edges(KEY.graph, 4, (Dependency(1),))
    from_another_thread()
    assert taken == [False, False, True]


def test_the_driver_edits_the_edges_of_one_node():
    driver, state = _native_side()
    edges = (Dependency(1, *PROGRAMMATIC), Dependency(9, *COMPLETION))
    assert driver.add_edges(KEY.graph, 4, edges)
    assert state.edges[4] == [(1, PROGRAMMATIC), (9, COMPLETION)]
    assert driver.remove_edges(KEY.graph, 4, edges[:1])
    assert state.edges[4] == [(9, COMPLETION)]
    # No edge is no call.
    del state.calls[:]
    assert driver.add_edges(KEY.graph, 4, ()) and not state.calls
    refusing, _ = _native_side(refuse=("cuGraphAddDependencies_v2",))
    assert not refusing.add_edges(KEY.graph, 4, edges)


class _CudaTensor(torch.Tensor):
    """A host tensor that reports a CUDA device, so the launch gates can run
    without one. Reading its storage means a gate let the launch through."""

    device = property(lambda self: torch.device("cuda", 0))
    is_cuda = property(lambda self: True)

    def get_device(self):
        return 0

    def untyped_storage(self):
        raise AssertionError("the storage walk was reached")


def _contract_kernel(suffix: object = (128, 128, 128, 128, 4)) -> SimpleNamespace:
    return SimpleNamespace(
        _helion_cute_wrapper_plans=(
            {
                "kind": "helion_paged_attention",
                "capture_pdl_contract": "paired-output-stores-v1",
                "capture_pdl_parameter_sizes": suffix,
            },
            {
                "kind": "helion_mma_dag_alias",
                "tensor_idx": [0],
                "stored": [True],
                "capture_loaded": [True],
            },
        ),
        _helion_cute_use_pdl=True,
        _helion_cute_last_launch_cache=object(),
    )


def _contract_args() -> tuple[object, ...]:
    return (torch.empty(1).as_subclass(_CudaTensor),)


@pytest.fixture
def capturing(monkeypatch):
    """Report every stream as capturing and count the launches that asked."""
    asked = []

    def stream_capturing(tensor):
        asked.append(tensor.get_device())
        return True

    monkeypatch.setattr(
        capture_pdl_launch, "_launch_stream_capturing", stream_capturing
    )
    return asked


@pytest.mark.parametrize("grid", [(0,), (1, 0, 1), (-1,), (), (1, 1, 1, 1)])
def test_empty_or_unproved_grid_never_enters_capture_tracking(grid, capturing):
    # No storage/driver access is needed: there will be no tracked enqueue
    # even if a concurrent thread adds one compatible graph node.
    kernel = _contract_kernel()
    assert (
        capture_pdl_launch.prepare_capture_launch(kernel, _contract_args(), grid)
        is None
    )
    assert capturing == [0]


def test_capture_suffix_follows_final_wrapper_signature_and_rejects_unknown_abi():
    from helion._compiler.cute.host_metadata import _capture_pdl_wrapper_parameter_sizes

    annotation = "cutlass.GridConstant[_helion_mma_dag_tc.cuda.TensorMap]"
    for count in (4, 5):
        params = [f"map{index}" for index in range(count)] + ["mode"]
        annotations = dict.fromkeys(params[:-1], annotation) | {"mode": "cutlass.Int32"}
        assert _capture_pdl_wrapper_parameter_sizes(params, annotations, "mode") == (
            (128,) * count + (4,)
        )
        for invalid_params, invalid_annotations in (
            (params[:-1], annotations),
            (["mode", *params[:-1]], annotations),
            (
                [*params[:-1], "scalar", "mode"],
                annotations | {"scalar": "cutlass.Int32"},
            ),
            (params, annotations | {"map0": "unknown.TensorMap"}),
            (params, annotations | {"mode": "cutlass.Int64"}),
            ([params[0], *params], annotations),
        ):
            assert (
                _capture_pdl_wrapper_parameter_sizes(
                    invalid_params, invalid_annotations, "mode"
                )
                is None
            )


@pytest.mark.parametrize(
    "suffix", [None, (), (4,), (128, 8), (128, 4, 128), (128.0, 4)]
)
def test_missing_or_inconsistent_wrapper_suffix_stays_early(suffix, capturing):
    # Decline before inspecting storages or graph state.
    kernel = _contract_kernel(suffix)
    assert (
        capture_pdl_launch.prepare_capture_launch(kernel, _contract_args(), (1,))
        is None
    )
    assert capturing == [0]


def test_capturing_launch_with_a_proved_grid_and_suffix_reaches_the_storage_walk(
    capturing,
):
    # The control for the two tests above: their fixtures decline at the
    # grid or suffix gate, not earlier.
    with pytest.raises(AssertionError, match="storage walk was reached"):
        capture_pdl_launch.prepare_capture_launch(
            _contract_kernel(), _contract_args(), (1,)
        )


class _StoredCudaTensor(_CudaTensor):
    """Its storage is one allocation, so the launch passes the storage walk."""

    def untyped_storage(self):
        return SimpleNamespace(data_ptr=lambda: 4096, nbytes=lambda: 64)


@pytest.mark.parametrize("asks", [False, True])
def test_only_a_kernel_that_asks_gets_the_devices_sm_count(
    asks, capturing, monkeypatch
):
    # A kernel whose plan does not ask for a head start gets the argument it
    # got before: its pending launch carries no SM count, and the device is
    # not even queried for one.
    kernel = _contract_kernel()
    kernel._helion_cute_last_launch_cache = SimpleNamespace(
        launch=SimpleNamespace(schema=[("tensor", 0, 0, 0, 0)])
    )
    if asks:
        kernel._helion_cute_wrapper_plans[0]["capture_pdl_head_start"] = True
    before = CaptureSnapshot(KEY, frozenset((1,)))
    queried = []

    @contextmanager
    def device_context(device):
        yield

    def properties(device):
        queried.append(device)
        return SimpleNamespace(multi_processor_count=148)

    monkeypatch.setattr(
        capture_pdl_launch._LOCAL,
        "driver",
        SimpleNamespace(snapshot=lambda stream: before),
        raising=False,
    )
    monkeypatch.setattr(
        capture_pdl_launch._LOCAL, "guard", CaptureGuard(), raising=False
    )
    monkeypatch.setattr(torch.cuda, "device", device_context)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=3)
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    pending = capture_pdl_launch.prepare_capture_launch(
        kernel, (torch.empty(1).as_subclass(_StoredCudaTensor),), (128,)
    )
    assert pending is not None and pending.before is before
    assert pending.parameter_sizes == (8, 128, 128, 128, 128, 4)
    assert pending.head_start_sms == (148 if asks else 0)
    assert queried == ([torch.device("cuda", 0)] if asks else [])


def test_a_captured_launch_of_a_kernel_that_is_not_plain_is_kept_out_of_the_guard(
    capturing, monkeypatch
):
    # A kernel with the deferred wait that does more than load and store
    # (its contract has no ``plain``) is not recorded by the guard, so the
    # launch behind it keeps its wait at entry.  The pending launch and
    # ``finish_capture_launch`` are tested with the flag given; this is the
    # place that sets it from the kernel's contract.
    before = CaptureSnapshot(KEY, frozenset((1,)))

    @contextmanager
    def device_context(device):
        yield

    monkeypatch.setattr(
        capture_pdl_launch._LOCAL,
        "driver",
        SimpleNamespace(snapshot=lambda stream: before),
        raising=False,
    )
    monkeypatch.setattr(
        capture_pdl_launch._LOCAL, "guard", CaptureGuard(), raising=False
    )
    monkeypatch.setattr(torch.cuda, "device", device_context)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=3)
    )

    def kernel(**more):
        tensor = ("tensor", 0, 0, 0, 0)
        return SimpleNamespace(
            _helion_cute_pdl_defer_wait={
                "mode_param": "m",
                "mode_idx": 2,
                "tensor_idx": [0, 1],
                "stored": [False, True],
                **more,
            },
            _helion_cute_use_pdl=True,
            _helion_cute_last_launch_cache=SimpleNamespace(
                launch=SimpleNamespace(schema=[tensor, tensor, ("scalar", "int")])
            ),
        )

    args = (
        torch.empty(1).as_subclass(_StoredCudaTensor),
        torch.empty(1).as_subclass(_StoredCudaTensor),
        0,
    )
    pending = capture_pdl_launch.prepare_capture_launch(kernel(), args, (128,))
    assert pending is not None and pending.before is before
    assert (pending.detached, pending.detachable, pending.anchors) == (
        None,
        False,
        False,
    )
    plain = capture_pdl_launch.prepare_capture_launch(kernel(plain=True), args, (128,))
    assert plain is not None
    assert (plain.detached, plain.detachable, plain.anchors) == (None, True, True)


def test_eager_launch_leaves_before_the_remaining_validation(monkeypatch):
    # Every eager launch of a kernel with the contract pays for this path,
    # so it ends at the capture test: neither the launch cache, the grid, the
    # wrapper suffix nor a storage is examined (a cold kernel, an empty grid
    # or an invalid suffix would otherwise decline first, and a proved launch
    # would reach the storage walk).
    asked = []

    def stream_capturing(tensor):
        asked.append(tensor.get_device())
        return False

    monkeypatch.setattr(
        capture_pdl_launch, "_launch_stream_capturing", stream_capturing
    )
    cold = _contract_kernel()
    cold._helion_cute_last_launch_cache = None
    for kernel, grid in (
        (_contract_kernel(), (1,)),
        (_contract_kernel(suffix=None), (1,)),
        (_contract_kernel(), (0,)),
        (cold, (1,)),
    ):
        assert (
            capture_pdl_launch.prepare_capture_launch(kernel, _contract_args(), grid)
            is None
        )
    assert asked == [0] * 4
    # A kernel without the contract and a host tensor never ask.
    plain = SimpleNamespace(_helion_cute_wrapper_plans=())
    for kernel, args in (
        (plain, _contract_args()),
        (_contract_kernel(), (torch.empty(1),)),
    ):
        assert capture_pdl_launch.prepare_capture_launch(kernel, args, (1,)) is None
    assert len(asked) == 4


def test_cold_or_plain_launch_kernel_declines_while_capturing(capturing):
    cold = _contract_kernel()
    cold._helion_cute_last_launch_cache = None
    plain_launch = _contract_kernel()
    plain_launch._helion_cute_use_pdl = False
    for kernel in (cold, plain_launch):
        assert (
            capture_pdl_launch.prepare_capture_launch(kernel, _contract_args(), (1,))
            is None
        )
    assert capturing == [0, 0]


@pytest.mark.parametrize("capturing_stream", [False, True])
def test_capture_test_switches_device_only_for_a_non_current_one(
    monkeypatch, capturing_stream
):
    entered = []

    @contextmanager
    def device_context(device):
        entered.append(device)
        yield

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: capturing_stream
    )
    monkeypatch.setattr(torch.cuda, "device", device_context)
    current = torch.empty(1).as_subclass(_CudaTensor)
    other = torch.empty(1).as_subclass(_CudaTensor)
    monkeypatch.setattr(other, "get_device", lambda: 1, raising=False)
    assert capture_pdl_launch._launch_stream_capturing(current) is capturing_stream
    assert entered == []
    assert capture_pdl_launch._launch_stream_capturing(other) is capturing_stream
    assert entered == [1]


def test_a_finished_launch_hands_the_guards_records_to_its_capture(monkeypatch):
    """The graph of a capture owns what the guard keeps for it, the nodes
    and the launches that a later launch may leave: both are tracked with
    the capture's id, so that the graph is found whichever thread launches."""

    @contextmanager
    def device_context(device):
        yield

    tracked = []
    monkeypatch.setattr(torch.cuda, "device", device_context)
    monkeypatch.setattr(
        capture_pdl_launch, "finish_capture_launch", lambda *args, **options: None
    )
    monkeypatch.setattr(
        capture_pdl_launch,
        "track_cuda_graph_cache_entry",
        lambda owner, attribute, key, value, tensors, capture_id: tracked.append(
            (owner, attribute, key, value, tensors, capture_id)
        ),
    )
    nodes, launches = {4: object()}, {2: object()}
    guard = SimpleNamespace(captures={KEY: nodes}, launches={KEY: launches})
    capture_pdl_launch.PendingCaptureLaunch(
        driver=object(),
        guard=guard,
        before=SimpleNamespace(key=KEY),
        effects=object(),
        parameter_sizes=(8, 128, 4),
        device=torch.device("cuda:0"),
    ).finish()
    assert tracked == [
        (guard, "captures", KEY, nodes, (), KEY.capture_id),
        (guard, "launches", KEY, launches, (), KEY.capture_id),
    ]


def test_pending_launch_restores_its_device_for_snapshot_and_mode_update(monkeypatch):
    current = [torch.device("cuda:1")]
    launch_device = torch.device("cuda:0")
    events = []

    @contextmanager
    def device_context(device):
        previous = current[0]
        current[0] = device
        try:
            yield
        finally:
            current[0] = previous

    def finish(driver, guard, before, effects, sizes, **options):
        assert current[0] == launch_device
        events.append((driver, guard, before, effects, sizes))

    monkeypatch.setattr(torch.cuda, "device", device_context)
    monkeypatch.setattr(capture_pdl_launch, "finish_capture_launch", finish)
    guard = SimpleNamespace(captures={}, launches={})
    before = SimpleNamespace(key="launch-on-device-zero")
    pending = capture_pdl_launch.PendingCaptureLaunch(
        driver=object(),
        guard=guard,
        before=before,
        effects=object(),
        parameter_sizes=(8, 128, 4),
        device=launch_device,
    )
    pending.finish()
    assert len(events) == 1
    assert current[0] == torch.device("cuda:1")
    # Every launch passes its head-start SM count (the device's for a kernel
    # that reads its head start, zero for any other) and whether it may leave
    # the launches it is independent of, or be left by a later one.
    asked = []
    monkeypatch.setattr(
        capture_pdl_launch,
        "finish_capture_launch",
        lambda *args, **options: asked.append((len(args), options)),
    )
    replace(pending, head_start_sms=148).finish()
    pending.finish()
    side = DetachedLaunch(DetachPlan((2,), (2,), (1,), frozenset((1,))), 77)
    replace(pending, detached=side, detachable=True).finish()
    replace(pending, anchors=False).finish()
    plain = {"detached": None, "detachable": False, "anchors": True}
    assert asked == [
        (5, {"head_start_sms": 148, **plain}),
        (5, {"head_start_sms": 0, **plain}),
        (5, {"head_start_sms": 0, **plain, "detached": side, "detachable": True}),
        (5, {"head_start_sms": 0, **plain, "anchors": False}),
    ]


def test_a_detached_launch_is_enqueued_on_its_side_stream_and_joined_if_that_raises(
    monkeypatch,
):
    joined = []

    def finish(driver, before, detached, *, leave):
        joined.append((before.key, detached.side, leave))

    @contextmanager
    def on_device(device):
        yield

    monkeypatch.setattr(capture_pdl_launch, "finish_detached_launch", finish)
    driver = SimpleNamespace()
    monkeypatch.setattr(torch.cuda, "device", on_device)
    pending = capture_pdl_launch.PendingCaptureLaunch(
        driver=driver,
        guard=SimpleNamespace(),
        before=SimpleNamespace(key=KEY),
        effects=object(),
        parameter_sizes=(8, 8),
        device=torch.device("cuda:0"),
    )
    # A launch on the capturing stream: the launcher samples the current one.
    with pending.enqueuing():
        assert capture_pdl_launch.side_launch_stream() is None
    detached = replace(
        pending, detached=DetachedLaunch(DetachPlan((2,), (2,), (), frozenset()), 77)
    )
    with detached.enqueuing():
        assert capture_pdl_launch.side_launch_stream() == 77
    assert capture_pdl_launch.side_launch_stream() is None and not joined
    # An enqueue that raises: the launch is brought back all the same,
    # with the edges it was captured with, so whatever the side stream
    # captured is ordered behind the stream's nodes and ahead of what it
    # captures next.
    with pytest.raises(ZeroDivisionError), detached.enqueuing():
        raise ZeroDivisionError
    assert capture_pdl_launch.side_launch_stream() is None
    assert joined == [(KEY, 77, False)]


def test_only_a_kernel_of_loads_and_stores_leaves_a_launch_or_is_left():
    contract = {"mode_param": "m", "mode_idx": 2, "tensor_idx": [0, 1]}
    contract["stored"] = [False, True]

    def kernel(**more):
        return SimpleNamespace(_helion_cute_pdl_defer_wait={**contract, **more})

    detach = capture_pdl_launch._detach_contract
    assert detach(kernel()) == (False, False)
    assert detach(kernel(plain=True)) == (False, True)
    assert detach(kernel(plain=True, detach=True)) == (True, True)
    # (the compiler sets ``detach`` only beside ``plain``)
    assert detach(kernel(detach=True)) == (False, False)
    assert detach(SimpleNamespace()) == (False, False)
