"""Effect adapters for guarded capture PDL overlap: the paired attention
kernel's, and that of a kernel with a deferred dependency wait
(``cute_pdl_defer_wait``)."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import threading
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch

from .capture_pdl import CaptureGuard
from .capture_pdl import LaunchEffects
from .capture_pdl import StorageRange
from .capture_pdl_cuda import CaptureSnapshot
from .capture_pdl_cuda import CudaCaptureDriver
from .capture_pdl_cuda import DetachedLaunch
from .capture_pdl_cuda import begin_detached_launch
from .capture_pdl_cuda import finish_capture_launch
from .capture_pdl_cuda import finish_detached_launch
from .launch_caches import LAST_LAUNCH_CACHE_ATTRIBUTE
from .launch_caches import track_cuda_graph_cache_entry

if TYPE_CHECKING:
    from collections.abc import Iterator

_LOCAL = threading.local()


def side_launch_stream() -> int | None:
    """The stream the launch that this thread is enqueuing goes to instead
    of the current one: the side stream of a detached launch
    (``PendingCaptureLaunch.enqueuing``), None for every other launch."""
    return getattr(_LOCAL, "side_stream", None)


@dataclass(frozen=True)
class PendingCaptureLaunch:
    driver: CudaCaptureDriver
    guard: CaptureGuard
    before: CaptureSnapshot
    effects: LaunchEffects
    parameter_sizes: tuple[int, ...]
    device: torch.device
    # The launch device's SM count for a kernel that reads its head start
    # from the wait-mode argument, else zero.
    head_start_sms: int = 0
    # A launch that leaves the launches it is independent of
    # (``cute_pdl_detach``) is enqueued on a stream of its own
    # (``enqueuing``); and whether ``effects`` hold every storage the kernel
    # touches and it does nothing else an observer could tell the order of,
    # so that a later launch may leave this one. Without the latter (a
    # kernel with the deferred wait that does more than load and store) the
    # guard keeps no record of the launch at all, and the launch behind it
    # waits for it at entry (``anchors``).
    detached: DetachedLaunch | None = None
    detachable: bool = False
    anchors: bool = True

    @contextlib.contextmanager
    def enqueuing(self) -> Iterator[None]:
        """Around the enqueue: a detached launch goes to its side stream
        (``side_launch_stream``, which the launcher asks when it samples
        the stream of a launch). An enqueue that raises is brought back
        behind the capturing stream all the same
        (``finish_detached_launch``, with every edge it was captured with),
        so that whatever the side stream captured is ordered as on the
        capturing stream; the guard keeps no record of it."""
        if self.detached is None:
            yield
            return
        _LOCAL.side_stream = self.detached.side
        try:
            yield
        except BaseException:
            _LOCAL.side_stream = None
            with torch.cuda.device(self.device):
                finish_detached_launch(
                    self.driver, self.before, self.detached, leave=False
                )
            raise
        finally:
            _LOCAL.side_stream = None

    def finish(self) -> None:
        # Both snapshots and the parameter update must use the launch context,
        # even when the caller restored a different current device after enqueue.
        with torch.cuda.device(self.device):
            finish_capture_launch(
                self.driver,
                self.guard,
                self.before,
                self.effects,
                self.parameter_sizes,
                head_start_sms=self.head_start_sms,
                detached=self.detached,
                detachable=self.detachable,
                anchors=self.anchors,
            )
        nodes = self.guard.captures.get(self.before.key)
        if nodes is not None:
            # Owned cute_cuda_graph scopes release this metadata at graph reset.
            # Raw torch.cuda.graph scopes retain only the guard's bounded maps;
            # no tensor/descriptor allocation is kept alive by the proof state.
            key = self.before.key
            track_cuda_graph_cache_entry(
                self.guard, "captures", key, nodes, (), key.capture_id
            )
        launches = self.guard.launches.get(self.before.key)
        if launches is not None:
            # (what later launches of the capture may leave: released with it)
            track_cuda_graph_cache_entry(
                self.guard,
                "launches",
                self.before.key,
                launches,
                (),
                self.before.key.capture_id,
            )


def _launch_stream_capturing(tensor: torch.Tensor) -> bool:
    """Whether the current stream of ``tensor``'s device is capturing a CUDA
    graph.

    Query the actual stream rather than a Python capture flag: raw
    torch.cuda.graph scopes are supported, including on a non-current device.
    Only that case pays for switching the device.
    """
    index = tensor.get_device()
    if index == torch.cuda.current_device():
        return torch.cuda.is_current_stream_capturing()
    with torch.cuda.device(index):
        return torch.cuda.is_current_stream_capturing()


# The contract of a kernel with a deferred dependency wait, which the
# compiler sets on the kernel with its definition
# (``helion._compiler.cute.pdl_defer_wait.finalize``): the positions of its
# wait-mode argument and of its tensor arguments among the launch arguments,
# and which of those tensors it may write.
DEFER_WAIT_ATTRIBUTE = "_helion_cute_pdl_defer_wait"


def _paired_contract(kernel: object) -> bool:
    """Whether ``kernel``'s wrapper plans carry the paired attention
    kernel's capture PDL contract."""
    plans = getattr(cast("Any", kernel), "_helion_cute_wrapper_plans", ())
    return (
        len(plans) == 2
        and plans[0].get("kind") == "helion_paged_attention"
        and plans[0].get("capture_pdl_contract") == "paired-output-stores-v1"
        and plans[1].get("kind") == "helion_mma_dag_alias"
    )


def _deferred_wait_contract(
    kernel: object,
) -> tuple[int, tuple[int, ...], tuple[bool, ...]] | None:
    """``(mode position, tensor positions, written flags)`` of a kernel with a
    deferred dependency wait (``DEFER_WAIT_ATTRIBUTE``), None for any other
    kernel and for a contract that is not of that form."""
    contract = getattr(cast("Any", kernel), DEFER_WAIT_ATTRIBUTE, None)
    if not isinstance(contract, dict):
        return None
    mode = contract.get("mode_idx")
    tensors = contract.get("tensor_idx")
    stored = contract.get("stored")
    if (
        type(mode) is not int
        or not isinstance(tensors, list)
        or not isinstance(stored, list)
        or not tensors
        or len(tensors) != len(stored)
        or any(type(index) is not int for index in tensors)
        or any(type(flag) is not bool for flag in stored)
        or mode in tensors
    ):
        return None
    return mode, tuple(tensors), tuple(stored)


def _detach_contract(kernel: object) -> tuple[bool, bool]:
    """``(detaches, detachable)`` of a kernel with a deferred dependency
    wait: whether a captured launch of it may leave the launches it is
    independent of (``cute_pdl_detach``: the contract's ``detach``), and
    whether a later launch may leave it. Both need the contract's
    ``plain``: the kernel's only effects are loads and stores of its tensor
    arguments (``pdl_defer_wait.finalize``), so that the order of its
    writes among launches it is independent of is not observable."""
    contract = getattr(cast("Any", kernel), DEFER_WAIT_ATTRIBUTE, None)
    if not isinstance(contract, dict) or contract.get("plain") is not True:
        return False, False
    return contract.get("detach") is True, True


def has_capture_contract(kernel: object) -> bool:
    """Whether ``kernel`` carries a capture PDL contract, in its wrapper
    plans (the paired attention kernel) or as its deferred dependency wait:
    only such a kernel's launches can enter the guard
    (``prepare_capture_launch``).  Both are set once, with the kernel."""
    return _paired_contract(kernel) or _deferred_wait_contract(kernel) is not None


def _capture_driver() -> tuple[CudaCaptureDriver | None, CaptureGuard]:
    """This thread's driver adapter (None where the versioned entry points
    are missing) and its guard. Runs only on an initialized, warmed CUDA
    path."""
    if not hasattr(_LOCAL, "driver"):
        try:
            _LOCAL.driver = CudaCaptureDriver()
        except (AttributeError, OSError):
            # Older/missing versioned driver entry points cannot establish the
            # edge-data/ABI proof. They retain the ordinary early wait.
            _LOCAL.driver = None
        _LOCAL.guard = CaptureGuard()
    return _LOCAL.driver, _LOCAL.guard


def _prepare_deferred_wait_launch(
    kernel: object,
    contract: tuple[int, tuple[int, ...], tuple[bool, ...]],
    args: tuple[object, ...],
    grid: tuple[int, ...],
) -> PendingCaptureLaunch | None:
    """The pending launch of a kernel with a deferred dependency wait, None
    for a launch that keeps its wait at entry whatever precedes it: an eager
    one, a first (unwarmed) one, one whose arguments are not the contract's,
    or whose device parameters are not one pointer per tensor with the mode
    as the last of them.

    What the kernel reads ahead of the deferred wait lies in the tensors it
    never writes; the tensors it may write it first touches behind that wait
    (``pdl_defer_wait.finalize``), so they count as writes alone, as the
    paired kernel's launch workspace does (``LaunchEffects``)."""
    mode, indices, stored = contract
    if mode >= len(args) or max(indices) >= len(args):
        return None
    # Every enqueue passes the entry wait; only the proof below replaces it.
    if type(args[mode]) is not int or args[mode] != 0:
        return None
    first = args[indices[0]]
    if not isinstance(first, torch.Tensor) or not first.is_cuda:
        return None
    # Eager relaunches leave here, as the paired kernel's do.
    if not _launch_stream_capturing(first):
        return None
    if (
        getattr(cast("Any", kernel), "_helion_cute_use_pdl", False) is not True
        or getattr(cast("Any", kernel), LAST_LAUNCH_CACHE_ATTRIBUTE, None) is None
    ):
        return None
    if not 1 <= len(grid) <= 3 or any(
        type(size) is not int or size <= 0 for size in grid
    ):
        return None
    reads: list[StorageRange] = []
    writes: list[StorageRange] = []
    device: torch.device | None = None
    for index, is_store in zip(indices, stored, strict=True):
        tensor = args[index]
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda":
            return None
        if device is None:
            device = tensor.device
        elif device != tensor.device:
            return None
        storage = tensor.untyped_storage()
        begin = storage.data_ptr()
        assert device.index is not None
        interval = StorageRange(device.index, begin, begin + storage.nbytes())
        (writes if is_store else reads).append(interval)
    assert device is not None
    # One pointer per tensor (a baked layout) and the scalars, with the mode
    # as the last device parameter: only Constexpr arguments, which the
    # wrapper bakes, may follow it in the launch.
    schema = getattr(cast("Any", kernel), LAST_LAUNCH_CACHE_ATTRIBUTE).launch.schema
    if len(schema) != len(args) or schema[mode] != ("scalar", "int"):
        return None
    parameter_sizes: list[int] = []
    for position, entry in enumerate(schema):
        if entry[0] == "scalar_constexpr":
            continue
        if position > mode:
            return None
        if entry[0] == "tensor" and len(entry) in (5, 6):
            if position not in indices:
                return None
            parameter_sizes.append(8)
        elif entry[0] == "scalar" and position not in indices:
            parameter_sizes.append({"bool": 1, "int": 8, "float": 4}[entry[1]])
        else:
            return None
    driver, guard = _capture_driver()
    if driver is None:
        return None
    with torch.cuda.device(device):
        stream = int(torch.cuda.current_stream(device).cuda_stream)
        before = driver.snapshot(stream)
    if before is None:
        return None
    effects = LaunchEffects(tuple(reads), tuple(writes))
    # Every access of the kernel to global memory is through these tensors
    # (``pdl_defer_wait.written_tensor_arguments``), so a later launch can
    # tell whether it is independent of this one.
    detaches, detachable = _detach_contract(kernel)
    detached = None
    if detaches:
        with torch.cuda.device(device):
            detached = begin_detached_launch(driver, guard, before, effects)
    return PendingCaptureLaunch(
        driver,
        guard,
        before,
        effects,
        tuple(parameter_sizes),
        device,
        detached=detached,
        detachable=detachable,
        anchors=detachable,
    )


def prepare_capture_launch(
    kernel: object, args: tuple[object, ...], grid: tuple[int, ...]
) -> PendingCaptureLaunch | None:
    """Only a warmed, fully audited single-kernel wrapper may enter the guard."""
    deferred = _deferred_wait_contract(kernel)
    if deferred is not None:
        return _prepare_deferred_wait_launch(kernel, deferred, args, grid)
    if not _paired_contract(kernel):
        return None
    plans = cast("Any", kernel)._helion_cute_wrapper_plans
    indices = plans[1]["tensor_idx"]
    if not indices:
        return None
    first = args[indices[0]]
    if not isinstance(first, torch.Tensor) or not first.is_cuda:
        return None
    # Eager relaunches leave here. The complete proof is capture-only and an
    # ordinary launch retains its early wait, but every launch of a kernel
    # with the contract comes through this function, so the capture test
    # precedes the remaining validation, the storage walk and the graph
    # inspection.
    if not _launch_stream_capturing(first):
        return None
    if (
        getattr(cast("Any", kernel), "_helion_cute_use_pdl", False) is not True
        or getattr(cast("Any", kernel), LAST_LAUNCH_CACHE_ATTRIBUTE, None) is None
    ):
        return None
    # The ordinary launcher elides empty grids. Without this gate, another
    # thread's one new node could be mistaken for our nonexistent launch.
    # Decline symbolic/custom grid values rather than evaluating them twice.
    if not 1 <= len(grid) <= 3 or any(
        type(size) is not int or size <= 0 for size in grid
    ):
        return None
    suffix = plans[0].get("capture_pdl_parameter_sizes")
    if (
        not isinstance(suffix, tuple)
        or len(suffix) < 2
        or any(type(size) is not int for size in suffix)
        or suffix[-1] != 4
        or any(size != 128 for size in suffix[:-1])
    ):
        return None
    stored = plans[1]["stored"]
    loaded = plans[1]["capture_loaded"]
    if len(indices) != len(stored) or len(indices) != len(loaded):
        return None
    reads: list[StorageRange] = []
    writes: list[StorageRange] = []
    device: torch.device | None = None
    for index, is_store, is_load in zip(indices, stored, loaded, strict=True):
        tensor = args[index]
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda":
            return None
        if device is None:
            device = tensor.device
        elif device != tensor.device:
            return None
        storage = tensor.untyped_storage()
        begin = storage.data_ptr()
        assert device.index is not None
        interval = StorageRange(device.index, begin, begin + storage.nbytes())
        if is_store:
            writes.append(interval)
        if is_load:
            reads.append(interval)
    if device is None:
        return None
    # Static tensor layouts lower to one pointer argument. Unbaked layouts
    # have a structured CuTe ABI and are deliberately outside this guarded route.
    last = getattr(cast("Any", kernel), LAST_LAUNCH_CACHE_ATTRIBUTE)
    parameter_sizes: list[int] = []
    for entry in last.launch.schema:
        if entry[0] == "tensor" and len(entry) in (5, 6):
            parameter_sizes.append(8)
        elif entry[0] == "scalar":
            parameter_sizes.append({"bool": 1, "int": 8, "float": 4}[entry[1]])
        elif entry[0] != "scalar_constexpr":
            return None
    # The compiler proves this suffix from the final wrapper-only signature;
    # the CUDA adapter also checks each actual parameter size before copying.
    parameter_sizes.extend(suffix)
    # This routine only runs on an already initialized/warmed CUDA path.
    driver, guard = _capture_driver()
    if driver is None:
        return None
    with torch.cuda.device(device):
        stream = int(torch.cuda.current_stream(device).cuda_stream)
        before = driver.snapshot(stream)
    if before is None:
        return None
    head_start_sms = 0
    if plans[0].get("capture_pdl_head_start") is True:
        # The boundary prefetch of a one-wave grid: its first CTAs serve the
        # units that wait for the SMs of the launch ahead.
        head_start_sms = torch.cuda.get_device_properties(device).multi_processor_count
    return PendingCaptureLaunch(
        driver,
        guard,
        before,
        LaunchEffects(tuple(reads), tuple(writes)),
        tuple(parameter_sizes),
        device,
        head_start_sms,
    )
