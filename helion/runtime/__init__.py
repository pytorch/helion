from __future__ import annotations

import contextvars
import ctypes
import functools
import logging
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

from .. import _compat as _compat  # ensure Triton compatibility patches run
from .. import exc
from .._compiler.host_tensor_placeholders import module_globals
from .._compiler.host_tensor_placeholders import raise_unloaded_host_tensor
from .._compiler.metal.export import MetalArgument as MetalArgument
from .._compiler.metal.export import MetalLaunch as MetalLaunch
from .._compiler.metal.export import MLXKernel as MLXKernel
from .._compiler.metal.export import RuntimeSizes as RuntimeSizes
from .._compiler.metal.export import capture_metal_launches as capture_metal_launches
from .._compiler.metal.metal_launcher import (
    default_metal_launcher as default_metal_launcher,
)
from .config import Config as Config
from .cute.launcher import cute_cuda_graph as cute_cuda_graph
from .cute.launcher import default_cute_launcher as default_cute_launcher
from .cute.occupancy import get_max_active_clusters as get_max_active_clusters
from .kernel import Kernel as Kernel
from .kernel import OutputCodeOptions as OutputCodeOptions
from .kernel import kernel as kernel
from .pallas.launcher import default_pallas_launcher as _pallas_default_launcher
from .settings import is_pallas_interpret as _module_is_pallas_interpret
from .triton.launcher import CLUSTER_LAUNCH_REFUSED as _CLUSTER_LAUNCH_REFUSED
from .triton.launcher import HIP_DISPATCH_REFUSED as _HIP_DISPATCH_REFUSED
from .triton.launcher import TENSOR_MEMORY_REFUSED as _TENSOR_MEMORY_REFUSED
from .triton.launcher import check_cluster_device as _check_cluster_device
from .triton.launcher import default_launcher as _triton_default_launcher
from .triton.launcher import get_num_sm as _triton_get_num_sm
from .triton.launcher import get_num_xcd as get_num_xcd
from .triton.launcher import set_triton_allocator as set_triton_allocator
from .triton.launcher import wait_record as wait_record

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

    from .._compiler.cross_loop_timeline import TimelineMeta
    from .._compiler.flydsl.launcher import (
        default_flydsl_launcher as default_flydsl_launcher,
    )

log: logging.Logger = logging.getLogger(__name__)

# A bounded wait's site code (word 2 of its record) -> "file:line" of the peer
# load it waited on, as this process compiled it (``Settings.wait_deadline_s``).
wait_sites: dict[int, str] = {}


def _wait_record_words(device: torch.device | int | None) -> ctypes.Array:
    from .triton.launcher import WAIT_RECORD_WORDS

    host, _ = wait_record(device)
    return (ctypes.c_uint32 * WAIT_RECORD_WORDS).from_address(host)


def arm_wait_record(
    device: torch.device | int | None = None, armed: bool = True
) -> None:
    """Arm (or disarm) ``device``'s bounded waits: armed, a wait past its
    deadline writes the record and traps; unarmed, it restarts its clock.  Set
    it only while no kernel of the device runs (between graph captures and
    replays, for example)."""
    from .triton.launcher import WAIT_RECORD_ARMED

    _wait_record_words(device)[WAIT_RECORD_ARMED] = int(armed)


def read_wait_record(
    device: torch.device | int | None = None,
) -> dict[str, object] | None:
    """The record of ``device``'s timed-out bounded wait, or None.  Reads host
    memory only, so it works after the kernel's trap lost the CUDA context."""
    from .triton.launcher import WAIT_RECORD_MAGIC

    words = list(_wait_record_words(device))
    if words[0] != WAIT_RECORD_MAGIC:
        return None
    return {
        "kind": words[1],
        "site": words[2],
        "where": wait_sites.get(words[2]),
        "epoch": words[4],
        "elapsed_ms": words[5],
        "tag": words[6],
        "deadline_ms": words[7],
    }


def _grid_range_length(
    begin: int,
    end: int,
    step: int,
    *other_axes: tuple[int, int, int | None],
) -> int:
    """Count on the host before converting to a signed device argument."""
    if not step:
        raise ValueError("range() arg 3 must not be zero")
    count = max(0, -((begin - end) // step))
    if count >= 2**63:
        # Python can describe this axis, but a device counter cannot. No
        # coordinate of an empty Cartesian product ever needs that index.
        # With unknown stride direction, only equal endpoints prove emptiness.
        if any(
            lo == hi if st is None else not range(lo, hi, st)
            for lo, hi, st in other_axes
        ):
            return 0
        raise OverflowError("root grid axis length exceeds signed Int64")
    return count


def _timeline_register(meta: TimelineMeta) -> Callable[[torch.Tensor], None]:
    # Imported here: ``python -m helion.runtime.timeline`` runs the module.
    from . import timeline

    return functools.partial(timeline.register, meta=meta)


def default_launcher(
    triton_kernel: object,
    grid: tuple[int, ...],
    *args: object,
    num_warps: int,
    num_stages: int,
    _remote_copy_signal_dst: torch.Tensor | None = None,
    _remote_copy_signal_slots_per_program: int = 0,
    _remote_copy_process_group_name: str | None = None,
    _remote_barrier_signal_slots_per_program: int = 0,
    _remote_barrier_process_group_name: str | None = None,
    _remote_copy_scratch_specs: tuple[tuple[torch.Tensor, int], ...] = (),
    _persistent_state_specs: tuple[
        tuple[torch.Tensor, int, torch.dtype, bool], ...
    ] = (),
    _persistent_state_process_group_name: str | None = None,
    _persistent_state_rank_digest: str | None = None,
    _persistent_state_rank_shares: tuple[int, ...] = (),
    _wait_record: tuple[int, int] | None = None,
    _timeline: tuple[int, TimelineMeta] | None = None,
    _minimum_resident_programs: int = 0,
    _cluster_size: int = 1,
    _tensor_memory: bool = True,
    ptx_options: str | None = None,
    launch_cooperative_grid: bool = False,
    **kwargs: dict,
) -> object:
    """Thin in-process wrapper over the dependency-free
    :func:`helion.runtime.triton.launcher.default_launcher` that translates
    Triton's opaque "incompatible dimensions" error into
    :class:`helion.exc.ShapeMismatch`, the launcher's refusals into
    :class:`helion.exc.InvalidConfig`, and a failure on the placeholder of an
    unloaded host tensor into :class:`helion.exc.HostTensorDirectUsage`.
    """
    try:
        return _triton_default_launcher(
            triton_kernel,
            grid,
            *args,
            num_warps=num_warps,
            num_stages=num_stages,
            _remote_copy_signal_dst=_remote_copy_signal_dst,
            _remote_copy_signal_slots_per_program=_remote_copy_signal_slots_per_program,
            _remote_copy_process_group_name=_remote_copy_process_group_name,
            _remote_barrier_signal_slots_per_program=_remote_barrier_signal_slots_per_program,
            _remote_barrier_process_group_name=_remote_barrier_process_group_name,
            _remote_copy_scratch_specs=_remote_copy_scratch_specs,
            _persistent_state_specs=_persistent_state_specs,
            _persistent_state_process_group_name=_persistent_state_process_group_name,
            _persistent_state_rank_digest=_persistent_state_rank_digest,
            _persistent_state_rank_shares=_persistent_state_rank_shares,
            _wait_record=_wait_record,
            _timeline=_timeline,
            _timeline_register=None
            if _timeline is None
            else _timeline_register(_timeline[1]),
            _minimum_resident_programs=_minimum_resident_programs,
            _cluster_size=_cluster_size,
            _tensor_memory=_tensor_memory,
            ptx_options=ptx_options,
            launch_cooperative_grid=launch_cooperative_grid,
            **kwargs,
        )
    except Exception as error:
        # Triton compiles the kernel here: a use of an unloaded host tensor
        # that it compiles fails on the placeholder that names the tensor.
        raise_unloaded_host_tensor(
            error,
            # Triton's JITFunction and its interpreter's InterpretedFunction
            # keep the kernel's function in ``fn``.
            lambda: module_globals(triton_kernel.fn),  # pyrefly: ignore [missing-attribute]
        )
        message = str(error)
        if "Cannot make_shape_compatible: incompatible dimensions" in message:
            raise exc.ShapeMismatch("kernel operands", message) from error
        if message.startswith(
            (
                "Cross-loop scheduling requires ",
                _CLUSTER_LAUNCH_REFUSED,
                _HIP_DISPATCH_REFUSED,
                _TENSOR_MEMORY_REFUSED,
            )
        ):
            raise exc.InvalidConfig(message) from error
        raise


def default_pallas_launcher(
    pallas_kernel: object, grid: tuple[int, ...], *args: object, **kwargs: object
) -> object:
    """Thin in-process wrapper over the dependency-free
    :func:`helion.runtime.pallas.launcher.default_pallas_launcher`, where JAX
    traces the kernel: a use of an unloaded host tensor that it traces fails
    on the placeholder that names the tensor, raised again as
    :class:`helion.exc.HostTensorDirectUsage`."""
    try:
        return _pallas_default_launcher(
            pallas_kernel, grid, *args, **cast("dict[str, Any]", kwargs)
        )
    except Exception as error:
        raise_unloaded_host_tensor(error, lambda: module_globals(pallas_kernel))
        raise


#: While set, ``get_num_sm`` asks it first: a function of the device, the
#: reserved SMs and the cluster size that returns the count, or None for the
#: device's own.  Host code that runs without the device its kernels will
#: run on sets it (Metal's ``capture_metal_launches``), in its own context.
_num_sm_override: contextvars.ContextVar[
    Callable[[torch.device, int, int], int | None] | None
] = contextvars.ContextVar("helion_num_sm_override", default=None)


def get_num_sm(
    device: torch.device, *, reserved_sms: int = 0, cluster_size: int = 1
) -> int:
    """Number of SMs (persistent-kernel grid size) for any Helion device.

    Adds the CPU (Pallas-interpret) and TPU cases on top of the dependency-free
    GPU helper :func:`helion.runtime.triton.launcher.get_num_sm`. See that
    function for argument/return semantics.  ``_num_sm_override`` answers
    first while set.
    """
    override = _num_sm_override.get()
    if override is not None:
        count = override(device, reserved_sms, cluster_size)
        if count is not None:
            return count
    if device.type in ("cpu", "tpu"):
        # The GPU helper checks the cluster size on the other devices.
        _check_cluster_device(device, cluster_size)
    if device.type == "cpu":
        if not _module_is_pallas_interpret():
            raise AssertionError("TODO: implement for other devices")
        return 1
    if device.type == "tpu":
        return 1
    return _triton_get_num_sm(
        device, reserved_sms=reserved_sms, cluster_size=cluster_size
    )


if not TYPE_CHECKING:  # keep type checkers flagging typos in helion.runtime

    def __getattr__(name: str) -> object:
        # Generated FlyDSL code (and code saved since v1.5.0) imports the
        # launcher by this name; the code lives in the FlyDSL package.
        if name == "default_flydsl_launcher":
            from .._compiler.flydsl.launcher import default_flydsl_launcher

            return default_flydsl_launcher
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
