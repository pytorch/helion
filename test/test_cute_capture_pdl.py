from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from helion.runtime.cute import capture_pdl_launch
from helion.runtime.cute.capture_pdl import WAIT_MODE_HEAD_START_LIMIT
from helion.runtime.cute.capture_pdl import WAIT_MODE_HEAD_START_SHIFT
from helion.runtime.cute.capture_pdl import CaptureGuard
from helion.runtime.cute.capture_pdl import CaptureKey
from helion.runtime.cute.capture_pdl import Dependency
from helion.runtime.cute.capture_pdl import LaunchEffects
from helion.runtime.cute.capture_pdl import StorageRange
from helion.runtime.cute.capture_pdl import WaitMode
from helion.runtime.cute.capture_pdl import storage_union
from helion.runtime.cute.capture_pdl import wait_mode_argument
from helion.runtime.cute.capture_pdl_cuda import CaptureSnapshot
from helion.runtime.cute.capture_pdl_cuda import CudaCaptureDriver
from helion.runtime.cute.capture_pdl_cuda import _Edge
from helion.runtime.cute.capture_pdl_cuda import _KernelParams
from helion.runtime.cute.capture_pdl_cuda import finish_capture_launch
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
        ctypes.cast(status, ctypes.POINTER(ctypes.c_int))[0] = 1
        ctypes.cast(capture_id, ctypes.POINTER(ctypes.c_uint64))[0] = 12
        ctypes.cast(graph, ctypes.POINTER(ctypes.c_void_p))[0] = 13
        ctypes.cast(count, ctypes.POINTER(ctypes.c_size_t))[0] = 0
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


def test_one_capture_query_serves_the_snapshot_and_a_graph_lease():
    """The guard's snapshot and a lease on the captured graph
    (``graph_lease``) read a stream's capture through one query, which asks
    for the pending dependencies with their edge data and copies both out of
    the arrays CUDA lends. The snapshot declines a capture whose next node
    would get an edge the proof does not cover; the graph is the query's
    answer either way, and there is none on a stream that captures nothing."""
    # node, (from_port, to_port, kind): a dependent launch's edge and a plain one.
    pending = [(21, (1, 0, 1)), (22, (0, 0, 0))]
    capturing = [1]
    lent = []

    def context(out):
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = 11
        return 0

    def capture(stream, status, capture_id, graph, dependencies, edges, count):
        assert stream == 10
        nodes = (ctypes.c_void_p * len(pending))(*(node for node, _ports in pending))
        data = (_Edge * len(pending))()
        for edge, (_node, ports) in zip(data, pending, strict=True):
            edge.from_port, edge.to_port, edge.kind = ports
        lent[:] = [nodes, data]
        ctypes.cast(status, ctypes.POINTER(ctypes.c_int))[0] = capturing[0]
        ctypes.cast(capture_id, ctypes.POINTER(ctypes.c_uint64))[0] = 12
        ctypes.cast(graph, ctypes.POINTER(ctypes.c_void_p))[0] = 13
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
    assert driver.stream_capture(10) == (
        12,
        13,
        (Dependency(21, 1, 0, 1), Dependency(22)),
    )
    snapshot = driver.snapshot(10)
    assert snapshot is not None
    assert (snapshot.key.capture_id, snapshot.key.graph) == (12, 13)
    # CUDA's launch-order port: not an edge of the proof.
    pending[1] = (22, (2, 0, 1))
    assert driver.snapshot(10) is None
    refused = driver.stream_capture(10)
    assert refused is not None and refused[:2] == (12, 13)
    assert not refused[2][1].supported()
    capturing[0] = 0
    assert driver.stream_capture(10) is None and driver.snapshot(10) is None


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

    def finish(driver, guard, before, effects, sizes, *, head_start_sms):
        assert current[0] == launch_device
        events.append((driver, guard, before, effects, sizes))

    monkeypatch.setattr(torch.cuda, "device", device_context)
    monkeypatch.setattr(capture_pdl_launch, "finish_capture_launch", finish)
    guard = SimpleNamespace(captures={})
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
    # Every launch passes its head-start SM count: the device's for a kernel
    # that reads its head start, zero for any other.
    asked = []
    monkeypatch.setattr(
        capture_pdl_launch,
        "finish_capture_launch",
        lambda *args, **options: asked.append((len(args), options)),
    )
    replace(pending, head_start_sms=148).finish()
    pending.finish()
    assert asked == [(5, {"head_start_sms": 148}), (5, {"head_start_sms": 0})]
