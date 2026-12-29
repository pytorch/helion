"""Capture-only CUDA adapter for the audited PDL wait-mode kernel ABI.

CUDA bindings releases predating the v3 capture API omit dependency edge data,
so this adapter uses the versioned driver entry points directly. Importing it
does not load the driver or initialize CUDA. Unsupported queries leave the
captured kernel's default EARLY mode untouched.

The before/after whole-graph snapshots establish which node this launch added,
including concurrent submissions on other streams. Their aggregate capture-time
cost is quadratic in graph size, bounded by MAX_GRAPH_NODES: a graph that holds
more nodes is not snapshotted, and a launch captured into it keeps EARLY. The
cost is paid by every capturing launch of a kernel with the capture contract,
which a proved paired attention kernel has by default and not only by opting
in, and never during graph replay or eager execution; avoiding it requires
another equally strong node-identity proof.

The driver class is also the loader of a lease on the captured graph
(``graph_lease``): it carries the user-object entry points, and the lease
reads the stream's capture through the snapshot's query (``stream_capture``).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import threading
from typing import Protocol

from .capture_pdl import CaptureGuard
from .capture_pdl import CaptureKey
from .capture_pdl import Dependency
from .capture_pdl import LaunchEffects
from .capture_pdl import WaitMode
from .capture_pdl import wait_mode_argument

# The driver's status for an argument out of range.
_CUDA_ERROR_INVALID_VALUE = 1


@dataclass(frozen=True)
class CaptureSnapshot:
    key: CaptureKey
    nodes: frozenset[int]


class CaptureDriver(Protocol):
    def snapshot(self, stream: int) -> CaptureSnapshot | None: ...

    def kernel_dependencies(self, node: int) -> tuple[Dependency, ...] | None: ...

    def set_wait_mode(
        self, node: int, mode: int, parameter_sizes: tuple[int, ...]
    ) -> bool: ...

    def kernel_launch(self, node: int) -> tuple[int, int] | None: ...


def head_start(driver: CaptureDriver, node: int, predecessor: int, sms: int) -> int:
    """How many of ``node``'s first CTAs start beside ``predecessor``.

    ``node`` overlaps ``predecessor``, the one launch it depends on. Its
    kernel holds one SM per CTA and releases its dependents when every
    loader is nearly done, so a launch of the same kernel ahead of it still
    occupies one SM per CTA of its grid when this one starts: the SMs it
    left idle, of the launch device's ``sms``, take this launch's first CTAs
    at once, and every other CTA waits for an SM of the launch ahead. Any
    other predecessor may hold its SMs differently or release earlier, and
    gives no head start that could be told from here.
    """
    launched = driver.kernel_launch(node)
    ahead = driver.kernel_launch(predecessor)
    if launched is None or ahead is None or launched[0] != ahead[0]:
        return 0
    return max(0, sms - ahead[1])


def finish_capture_launch(
    driver: CaptureDriver,
    guard: CaptureGuard,
    before: CaptureSnapshot,
    effects: LaunchEffects,
    parameter_sizes: tuple[int, ...],
    *,
    head_start_sms: int = 0,
) -> WaitMode:
    """Patch only a uniquely identified new kernel; otherwise retain EARLY.

    The caller's warmed, audited wrapper enqueues exactly one kernel, with a
    final dynamic wait-mode parameter of 4 or 8 bytes (an Int32, or the
    Int64 a launch passes a Python integer as) initialized to zero. Comparing the
    whole graph's node sets also detects concurrent submissions to other streams
    in this capture. No decision relies on a pre-enqueue stream-tail snapshot.

    ``head_start_sms`` is the launch device's SM count for a kernel that
    reads its head start from the argument (``head_start``), else zero: the
    argument is then the mode alone.
    """
    after = driver.snapshot(before.key.stream)
    if after is None or after.key != before.key or not before.nodes <= after.nodes:
        return WaitMode.EARLY
    added = after.nodes - before.nodes
    if len(added) != 1:
        return WaitMode.EARLY
    (node,) = added
    dependencies = driver.kernel_dependencies(node)
    if dependencies is None:
        return WaitMode.EARLY
    decision = guard.decide(before.key, node, dependencies, effects)
    if decision.mode == WaitMode.BEFORE_WRITES:
        argument = wait_mode_argument(decision.mode)
        if head_start_sms > 0:
            # The proof took exactly one dependency, a tracked launch.
            (dependency,) = dependencies
            argument = wait_mode_argument(
                decision.mode,
                head_start(driver, node, dependency.node, head_start_sms),
            )
        if not driver.set_wait_mode(node, argument, parameter_sizes):
            # Never install proof state for a failed or unavailable ABI patch.
            return WaitMode.EARLY
    guard.record(before.key, node, decision)
    return decision.mode


class _Edge(ctypes.Structure):
    _fields_ = [
        ("from_port", ctypes.c_ubyte),
        ("to_port", ctypes.c_ubyte),
        ("kind", ctypes.c_ubyte),
        ("reserved", ctypes.c_ubyte * 5),
    ]


class _KernelParams(ctypes.Structure):
    # CUDA_KERNEL_NODE_PARAMS_v2, including the library-kernel/context fields.
    _fields_ = [
        ("func", ctypes.c_void_p),
        ("grid_x", ctypes.c_uint),
        ("grid_y", ctypes.c_uint),
        ("grid_z", ctypes.c_uint),
        ("block_x", ctypes.c_uint),
        ("block_y", ctypes.c_uint),
        ("block_z", ctypes.c_uint),
        ("shared_bytes", ctypes.c_uint),
        ("parameters", ctypes.POINTER(ctypes.c_void_p)),
        ("extra", ctypes.POINTER(ctypes.c_void_p)),
        ("kernel", ctypes.c_void_p),
        ("context", ctypes.c_void_p),
    ]


class CudaCaptureDriver:
    """Versioned CUDA calls, constructed only on an initialized CUDA path."""

    MAX_GRAPH_NODES = 4096

    def __init__(self) -> None:
        self.library = ctypes.CDLL("libcuda.so.1")
        signatures = {
            "cuCtxGetCurrent": [ctypes.POINTER(ctypes.c_void_p)],
            "cuStreamGetCaptureInfo_v3": [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)),
                ctypes.POINTER(ctypes.POINTER(_Edge)),
                ctypes.POINTER(ctypes.c_size_t),
            ],
            "cuGraphGetNodes": [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_size_t),
            ],
            "cuGraphNodeGetType": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)],
            "cuGraphNodeGetDependencies_v2": [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(_Edge),
                ctypes.POINTER(ctypes.c_size_t),
            ],
            "cuGraphKernelNodeGetParams_v2": [
                ctypes.c_void_p,
                ctypes.POINTER(_KernelParams),
            ],
            "cuGraphKernelNodeSetParams_v2": [
                ctypes.c_void_p,
                ctypes.POINTER(_KernelParams),
            ],
            "cuKernelGetFunction": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p],
            "cuFuncGetParamInfo": [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_size_t),
            ],
            # A user object and its reference on a graph (``graph_lease``).
            "cuUserObjectCreate": [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_uint,
            ],
            "cuGraphRetainUserObject": [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_uint,
            ],
            "cuUserObjectRelease": [ctypes.c_void_p, ctypes.c_uint],
            # A stream outside PyTorch's pool, and the calling thread's
            # capture interaction mode (``paged_partition``).
            "cuStreamCreate": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint],
            "cuThreadExchangeStreamCaptureMode": [ctypes.POINTER(ctypes.c_int)],
        }
        for name, arguments in signatures.items():
            function = getattr(self.library, name)
            function.argtypes = arguments
            function.restype = ctypes.c_int

    def stream_capture(
        self, stream: int
    ) -> tuple[int, int, tuple[Dependency, ...]] | None:
        """The capture ``stream`` is in: its id, the graph it captures into
        and what the next node captured on the stream will depend on. None
        when the stream captures no graph.

        The one capture query of the launch guard (``snapshot``) and of a
        lease on the graph (``graph_lease``). It takes the edge data with
        the dependencies, so it is not the lossy query the driver refuses
        when a dependency carries edge data.
        """
        status = ctypes.c_int()
        capture_id = ctypes.c_uint64()
        graph = ctypes.c_void_p()
        dependencies = ctypes.POINTER(ctypes.c_void_p)()
        edges = ctypes.POINTER(_Edge)()
        count = ctypes.c_size_t()
        result = self.library.cuStreamGetCaptureInfo_v3(
            stream,
            ctypes.byref(status),
            ctypes.byref(capture_id),
            ctypes.byref(graph),
            ctypes.byref(dependencies),
            ctypes.byref(edges),
            ctypes.byref(count),
        )
        if result or status.value != 1 or not graph.value:
            return None
        # CaptureInfo's borrowed arrays expire at the next stream API. Copy
        # them out immediately; actual-node edges are read anew after
        # enqueue, so these borrowed addresses are never retained.
        return (
            capture_id.value,
            graph.value,
            tuple(
                Dependency(
                    dependencies[index],
                    edges[index].from_port,
                    edges[index].to_port,
                    edges[index].kind,
                    bytes(edges[index].reserved),
                )
                for index in range(count.value)
            ),
        )

    def snapshot(self, stream: int) -> CaptureSnapshot | None:
        context = ctypes.c_void_p()
        if self.library.cuCtxGetCurrent(ctypes.byref(context)) or not context.value:
            return None
        capture = self.stream_capture(stream)
        if capture is None:
            return None
        capture_id, graph, pending = capture
        # The edge restrictions of the stream's pending dependencies.
        if not all(dependency.supported() for dependency in pending):
            return None
        count = ctypes.c_size_t()
        if self.library.cuGraphGetNodes(graph, None, ctypes.byref(count)):
            return None
        if count.value > self.MAX_GRAPH_NODES:
            return None
        nodes = (ctypes.c_void_p * count.value)()
        capacity = count.value
        if capacity:
            if self.library.cuGraphGetNodes(graph, nodes, ctypes.byref(count)):
                return None
            if count.value > capacity:
                return None
        return CaptureSnapshot(
            CaptureKey(
                context.value,
                threading.get_ident(),
                stream,
                capture_id,
                graph,
            ),
            frozenset(node for node in nodes[: count.value] if node is not None),
        )

    def kernel_dependencies(self, node: int) -> tuple[Dependency, ...] | None:
        kind = ctypes.c_int()
        if self.library.cuGraphNodeGetType(node, ctypes.byref(kind)) or kind.value != 0:
            return None
        count = ctypes.c_size_t()
        if self.library.cuGraphNodeGetDependencies_v2(
            node, None, None, ctypes.byref(count)
        ):
            return None
        if count.value > self.MAX_GRAPH_NODES:
            return None
        if count.value == 0:
            return ()
        dependencies = (ctypes.c_void_p * count.value)()
        edges = (_Edge * count.value)()
        capacity = count.value
        if (
            self.library.cuGraphNodeGetDependencies_v2(
                node, dependencies, edges, ctypes.byref(count)
            )
            or count.value > capacity
        ):
            return None
        return tuple(
            Dependency(
                dependencies[index],
                edges[index].from_port,
                edges[index].to_port,
                edges[index].kind,
                bytes(edges[index].reserved),
            )
            for index in range(count.value)
        )

    def kernel_launch(self, node: int) -> tuple[int, int] | None:
        """The function a kernel node launches and its grid's CTA count."""
        kind = ctypes.c_int()
        if self.library.cuGraphNodeGetType(node, ctypes.byref(kind)) or kind.value != 0:
            return None
        params = _KernelParams()
        if self.library.cuGraphKernelNodeGetParams_v2(node, ctypes.byref(params)):
            return None
        function = params.func or params.kernel
        if not function:
            return None
        return function, params.grid_x * params.grid_y * params.grid_z

    def _kept_parameter_sizes(
        self, function: ctypes.c_void_p, declared: tuple[int, ...]
    ) -> tuple[int, ...] | None:
        """The sizes of the parameters ``function`` takes, when they are the
        ``declared`` ones less some that the kernel never reads.

        CuTe DSL 4.9.0 compiles a kernel without the arguments its body does
        not read (a tensor that only its TensorMap addresses, for one) and
        keeps the others in their order; 4.8.1 keeps them all. The last
        parameter is the wait mode when it is the 4-byte one behind a
        TensorMap: no other argument follows a map. A parameter past the
        declared ones, or one out of their order, leaves no proof.

        ``cuKernelGetParamCount`` is newer than the drivers this runs on, so
        the end of the list is the first index that the driver calls invalid.
        Any other failure, such as one of earlier work that surfaces here, ends
        nothing and proves nothing. The query reads the function's own metadata
        and submits nothing: a capture that is underway stays valid.
        """
        kept: list[int] = []
        remaining = iter(declared)
        while len(kept) <= len(declared):
            offset, size = ctypes.c_size_t(), ctypes.c_size_t()
            status = self.library.cuFuncGetParamInfo(
                function, len(kept), ctypes.byref(offset), ctypes.byref(size)
            )
            if status == _CUDA_ERROR_INVALID_VALUE:
                break
            if status or size.value not in remaining:
                return None
            kept.append(size.value)
        if len(kept) < 2 or kept[-2:] != list(declared[-2:]):
            return None
        return tuple(kept)

    def set_wait_mode(
        self, node: int, mode: int, parameter_sizes: tuple[int, ...]
    ) -> bool:
        # The warmed wrapper schema and compiler's final argument contract
        # supply the declared ABI.
        # The mode is the last parameter: the paired kernel's Int32, or the
        # Int64 a launch passes a Python integer as (the wait mode of a
        # deferred dependency wait).
        if not parameter_sizes or parameter_sizes[-1] not in (4, 8):
            return False
        mode_type = ctypes.c_int32 if parameter_sizes[-1] == 4 else ctypes.c_int64
        params = _KernelParams()
        if self.library.cuGraphKernelNodeGetParams_v2(node, ctypes.byref(params)):
            return False
        function = ctypes.c_void_p(params.func)
        if not function.value:
            if not params.kernel or self.library.cuKernelGetFunction(
                ctypes.byref(function), params.kernel
            ):
                return False
        sizes = self._kept_parameter_sizes(function, parameter_sizes)
        # An 8-byte mode has the size of a pointer and of any other integer: where
        # the kernel lost a parameter, the sizes do not say that its last one is
        # the mode, and the node keeps the wait it has.
        if sizes is None or (parameter_sizes[-1] == 8 and sizes != parameter_sizes):
            return False
        mode_value = mode_type(mode)
        if params.parameters:
            pointers = tuple(params.parameters[: len(sizes)])
            if any(pointer is None for pointer in pointers) or params.extra:
                return False
            if mode_type.from_address(pointers[-1]).value != 0:
                return False
            # GetParams' arrays AND argument bytes belong to the node and expire
            # when SetParams modifies it. Copy both levels before that call.
            values = [
                ctypes.create_string_buffer(ctypes.string_at(pointer, size), size)
                for pointer, size in zip(pointers, sizes, strict=True)
            ]
            ctypes.memmove(
                values[-1], ctypes.byref(mode_value), ctypes.sizeof(mode_type)
            )
            copied = (ctypes.c_void_p * len(values))(
                *(ctypes.addressof(value) for value in values)
            )
            params.parameters = copied
            result = self.library.cuGraphKernelNodeSetParams_v2(
                node, ctypes.byref(params)
            )
            if result:
                # An actual mutation failure cannot be silently treated as a
                # proved EARLY node: abort the capture instead of replaying it.
                raise RuntimeError(f"CUDA graph wait-mode update failed: {result}")
            return True
        # This adapter declines packed launch buffers. The capture
        # remains correct with its original mode; add this ABI only with a
        # separate byte-layout proof if the installed CuTe uses it.
        return False
