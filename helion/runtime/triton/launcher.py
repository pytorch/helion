"""Helion-dependency-free runtime launch helpers for the Triton backend.

This module holds the small set of runtime symbols that Helion's *generated*
Triton code depends on at execution time:

* :func:`default_launcher` -- invokes a compiled ``triton.jit`` kernel
  (a plain launch of a specialization seen before without
  ``JITFunction.run``: ``_CachedLaunches``).
* :func:`get_num_sm` -- persistent-kernel grid size (host statement).
* :func:`set_triton_allocator` -- installs the scratch allocator used by TMA /
  tensor-descriptor kernels (device-function prefix statement).

It depends only on ``torch`` and ``triton`` -- no other ``helion`` module -- so
the ahead-of-time precompiler can bulk-export this file verbatim into a
standalone kernel with zero Helion runtime dependency.

Helion-specific behavior that is only meaningful in-process (translating
Triton's opaque shape errors into :class:`helion.exc.ShapeMismatch`, and the
CPU/TPU cases of :func:`get_num_sm`) lives in thin wrappers in
:mod:`helion.runtime`, not here.
"""

from __future__ import annotations

import contextlib
import contextvars
import ctypes
import functools
import importlib
import math
import operator
import threading
import types
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast
import weakref

import torch

# Inline rather than helion._compat: this module must stay importable when
# exported verbatim into a standalone AOT kernel (see the module docstring).
_IS_HIP = torch.version.hip is not None

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from types import ModuleType
    from typing import Any

try:
    import triton
except ImportError:
    triton = None  # type: ignore[assignment]


# (Triton driver, device of its scratch allocations), asked once rather than at
# every kernel launch.
# Top level, so the standalone runtime shim rewrites its ``global`` to
# ``nonlocal``.
_alloc_device: tuple[object, torch.device] | None = None


if triton is not None:

    def _alloc_fn(size: int, alignment: int, stream: int | None) -> torch.Tensor:
        global _alloc_device
        driver = triton.runtime.driver.active
        cached = _alloc_device
        if cached is None or cached[0] is not driver:
            # PyTorch's name of the device ("cuda" on ROCm, too).  No device index:
            # allocate on the current device, where Triton launches.
            device: Any = driver.get_active_torch_device()
            cached = _alloc_device = (driver, torch.device(device.type))
        return torch.empty(size, device=cached[1], dtype=torch.int8)

    @functools.cache
    def _allocation() -> ModuleType | None:
        """Triton's module that holds the allocator, or None in a Triton without one."""
        try:
            return importlib.import_module("triton.runtime._allocation")
        except ImportError:
            return None

    def set_triton_allocator() -> None:
        """Give kernels that need scratch memory an allocator, unless the application has
        set one (``triton.set_allocator``).

        Triton keeps it in a context variable, so this holds for the current context.
        Another thread or asyncio task can have none: "no allocator was set".  So each
        launch asks (``default_launcher``), not only the import of the kernel's module.
        An application that has an allocator of its own sets it in each thread."""
        allocation = _allocation()
        if allocation is None:
            return
        existing = allocation._allocator
        if isinstance(existing, contextvars.ContextVar):  # (not in older Tritons)
            existing = existing.get()
        # if allocator isn't NullAllocator, we assume it is set by the user
        if isinstance(existing, allocation.NullAllocator):
            allocation.set_allocator(_alloc_fn)

else:

    def set_triton_allocator() -> None:  # type: ignore[misc]
        pass


# The SM and XCD counts of each indexed CUDA (and ROCm) device: the generated
# host code of a persistent or ``xcd_remap`` config asks on every launch, and
# reading device properties costs microseconds (reading a ``torch.device``'s
# type alone takes 0.16 us; its hash and index are cheap).  A device's counts
# do not change within a process.  Only torch's own queries are memoized: one
# patched in their place (a test faking a device) answers every time.
_CUDA_PROPERTIES = torch.cuda.get_device_properties
_CUDA_IS_AVAILABLE = torch.cuda.is_available
_CUDA_SM_COUNTS: dict[torch.device, int] = {}
_CUDA_XCD_COUNTS: dict[torch.device | int, int] = {}


def get_num_sm(
    device: torch.device, *, reserved_sms: int = 0, cluster_size: int = 1
) -> int:
    """
    Get the number of streaming multiprocessors (SMs) for the specified GPU.

    Args:
        device: Device to query. Must be a GPU device (``cuda``/``xpu``/``mps``/
            ``mtia``); CPU/TPU handling lives in :func:`helion.runtime.get_num_sm`.
        reserved_sms: Number of SMs to keep free for other work (e.g., communication
            kernels). Defaults to 0 meaning all device SMs are available to Helion.
        cluster_size: NVIDIA CUDA only: the SMs whole clusters of this many
            CTAs (one an SM) keep resident (``get_cluster_capacity``) less the
            reserved ones bound the count, rounded down to a multiple of it
            (a kernel launched in clusters).

    Returns:
        Grid size to use for a persistent kernel on the device after accounting
        for any reserved SMs. Always at least 1, and at least one whole
        cluster.
    """
    if (
        cluster_size <= 1
        and type(device) is torch.device
        and torch.cuda.get_device_properties is _CUDA_PROPERTIES
        and (memoized := _CUDA_SM_COUNTS.get(device)) is not None
    ):
        return memoized if reserved_sms <= 0 else max(memoized - reserved_sms, 1)
    available_sms: int
    device_type = device.type
    assert device_type in [
        "cuda",
        "xpu",
        "mtia",
        "mps",
    ], "TODO: implement for other devices"
    check_cluster_device(device, cluster_size)
    if device_type == "cuda":
        query = torch.cuda.get_device_properties
        available_sms = query(device.index).multi_processor_count
        if device.index is not None and query is _CUDA_PROPERTIES:
            _CUDA_SM_COUNTS[device] = available_sms
    # TODO(EikanWang): gpu_subslice_count is an out-of-date term. we change update it to XeCore number.
    elif device_type == "xpu":
        available_sms = torch.xpu.get_device_properties(device.index).gpu_subslice_count
    elif device_type == "mps":
        available_sms = torch.backends.mps.get_core_count()
    elif device_type == "mtia":
        device_props = torch.mtia.get_device_properties(device.index)
        if "max_grid_height" in device_props and "max_grid_width" in device_props:
            available_sms = (
                device_props["max_grid_height"] * device_props["max_grid_width"]
            )
        else:
            raise RuntimeError(
                f"Unable to determine SM count for MTIA device. "
                f"Available properties: {list(device_props.keys())}"
            )
    else:
        raise NotImplementedError(
            f"get_num_sm not implemented for device type: {device.type}"
        )

    sms = available_sms if reserved_sms <= 0 else max(available_sms - reserved_sms, 1)
    if cluster_size > 1:
        capacity = get_cluster_capacity(device, cluster_size)
        sms = max(
            cluster_workers(sms, capacity, cluster_size, reserved_sms), cluster_size
        )
    return sms


def cluster_workers(
    sms: int, capacity: int, cluster_size: int, reserved_sms: int
) -> int:
    """The SMs a launch in clusters of ``cluster_size`` takes: at most ``sms``
    and the ``capacity`` such clusters keep resident (``get_cluster_capacity``)
    less the reserved SMs, rounded down to whole clusters (0 when none fits).
    The host's grid (``get_num_sm``) and the compiler's static schedule
    (``dsmem_worker_count``) both take it, so they agree."""
    return min(sms, capacity - max(reserved_sms, 0)) // cluster_size * cluster_size


# CUs per XCD by base CDNA architecture.  Used to derive the live,
# partition-visible XCD count from the observed CU count (see get_num_xcd).
_CUS_PER_XCD: dict[str, int] = {
    "gfx942": 38,  # CDNA3 (MI300)
    "gfx950": 32,  # CDNA4 (MI350)
    "gfx951": 32,  # CDNA4 (MI355)
}


def get_num_xcd(device: torch.device | int | None = None) -> int:
    """Number of XCDs visible for ``device`` on AMD CDNA, else ``1``.

    Derived from the live, partition-visible compute-unit count rather than the
    architecture name, so MI300A (6 XCDs) and compute-partition modes such as CPX
    (which expose a single XCD) are handled correctly.  Returns ``1`` -- which
    disables xcd_remap -- for unknown architectures or a CU count that does not
    look like an integer number of XCDs.
    """
    # An indexed device's count, once a process (``_CUDA_XCD_COUNTS``): the
    # generated host code of an ``xcd_remap`` config asks on every launch.
    if (
        (
            type(device) is int
            or (type(device) is torch.device and device.index is not None)
        )
        and torch.cuda.get_device_properties is _CUDA_PROPERTIES
        and torch.cuda.is_available is _CUDA_IS_AVAILABLE
    ):
        num_xcd = _CUDA_XCD_COUNTS.get(device)
        if num_xcd is None:
            num_xcd = _CUDA_XCD_COUNTS[device] = _query_num_xcd(device)
        return num_xcd
    return _query_num_xcd(device)


def _query_num_xcd(device: torch.device | int | None) -> int:
    """``get_num_xcd`` of ``device``, from the device's properties."""
    if not torch.cuda.is_available():
        return 1
    try:
        props = torch.cuda.get_device_properties(
            device if device is not None else torch.cuda.current_device()
        )
    except Exception:
        return 1
    arch = getattr(props, "gcnArchName", None)
    if not arch:
        return 1
    cus_per_xcd = _CUS_PER_XCD.get(arch.split(":")[0])
    if cus_per_xcd is None:
        return 1
    cu_count = props.multi_processor_count
    num_xcd = round(cu_count / cus_per_xcd)
    # Tolerate harvested parts, but bail out (return 1) if the live CU count does
    # not look like an integer number of XCDs.
    if num_xcd < 1 or abs(num_xcd * cus_per_xcd - cu_count) > cus_per_xcd // 4:
        return 1
    return num_xcd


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
    _timeline: tuple[int, object] | None = None,
    _timeline_register: Callable[[torch.Tensor], object] | None = None,
    _minimum_resident_programs: int = 0,
    _cluster_size: int = 1,
    _tensor_memory: bool = True,
    ptx_options: str | None = None,
    launch_cooperative_grid: bool = False,
    **kwargs: dict,
) -> object:
    """Default launcher function that executes the kernel immediately."""
    # Dynamo traces this function on PyTorch builds without Helion's fusion entrypoints,
    # and cannot trace this call.
    if not torch.compiler.is_dynamo_compiling():
        set_triton_allocator()
    # Arithmetic alone on a ROCm launch: only a grid this large reads the
    # device.  Triton launches ``num_ctas`` blocks for each program.
    if torch.version.hip is not None:
        num_ctas = cast("int", kwargs.get("num_ctas", 1))
        if grid[0] * num_ctas * num_warps >= _HIP_DISPATCH_WARPS:
            _check_hip_dispatch(grid, num_ctas, num_warps)
    if _remote_copy_signal_slots_per_program:
        if _remote_copy_signal_dst is None or _remote_copy_process_group_name is None:
            raise RuntimeError(
                "remote-copy completion storage requires a symmetric destination "
                "and process group"
            )
        signal = _get_remote_copy_signal(
            triton_kernel,
            _remote_copy_signal_dst,
            _remote_copy_process_group_name,
            math.prod(grid) * _remote_copy_signal_slots_per_program,
        )
        # Allocation zeroes new pads and receive waits reset consumed slots.
        # Clearing here could erase a completion sent before this rank launches.
        args = (*args, signal)
    if _remote_barrier_signal_slots_per_program:
        if _remote_barrier_process_group_name is None:
            raise RuntimeError(
                "remote-barrier completion storage requires a process group"
            )
        signal = _get_remote_barrier_signal(
            triton_kernel,
            _remote_barrier_process_group_name,
            math.prod(grid) * _remote_barrier_signal_slots_per_program,
        )
        args = (*args, signal)
    for slot, (scratch_like, numel_per_program) in enumerate(
        _remote_copy_scratch_specs
    ):
        scratch = _get_remote_copy_scratch(
            triton_kernel,
            scratch_like,
            slot,
            math.prod(grid) * numel_per_program,
        )
        args = (*args, scratch)
    if _persistent_state_specs:
        persistent_state_namespace = (
            tuple(grid),
            num_warps,
            num_stages,
            ptx_options,
            launch_cooperative_grid,
            tuple(sorted((name, repr(value)) for name, value in kwargs.items())),
            tuple(spec[1:] for spec in _persistent_state_specs),
            # Symmetric state exchanges the namespace, so ranks compare digests.
            _persistent_state_rank_digest,
        )
        for slot, (state_like, numel, dtype, symmetric) in enumerate(
            _persistent_state_specs
        ):
            if _persistent_state_process_group_name is None:
                state_args = (
                    _get_persistent_state(
                        triton_kernel,
                        state_like,
                        persistent_state_namespace,
                        slot,
                        numel,
                        dtype,
                    ),
                )
            else:
                state_args = _get_process_group_state(
                    triton_kernel,
                    state_like,
                    persistent_state_namespace,
                    slot,
                    numel,
                    dtype,
                    symmetric=symmetric,
                    process_group_name=_persistent_state_process_group_name,
                    shares=_persistent_state_rank_shares,
                )
            # A bounded wait (``Settings.wait_deadline_s``): ``_wait_record`` is
            # (the peer state's slot, its word holding the wait record's address).
            if _wait_record is not None and slot == _wait_record[0]:
                _bind_wait_record(cast("torch.Tensor", state_args[0]), _wait_record[1])
            # A megakernel_timeline launch: ``_timeline`` is (its state slot, the
            # compiler's metadata); helion.runtime's launcher also passes
            # ``_timeline_register``, which takes the slot's buffer (standalone
            # code records no timeline).
            if (
                _timeline is not None
                and _timeline_register is not None
                and slot == _timeline[0]
            ):
                _timeline_register(cast("torch.Tensor", state_args[0]))
            args = (*args, *state_args)
    # For both CUDA and MTIA, use the same kernel execution.
    run_kwargs: dict = {
        "grid": grid,
        "warmup": False,
        "num_warps": num_warps,
        "num_stages": num_stages,
        "launch_cooperative_grid": launch_cooperative_grid,
        **kwargs,
    }
    if ptx_options is not None:
        run_kwargs["ptx_options"] = ptx_options
    # Launches whose CTAs wait on each other: a resident cohort, clusters, or
    # a cooperative grid (a grid barrier), which only tensor memory patches
    # (``_tensor_memory``: False where codegen finds the kernel takes none).
    if (
        _minimum_resident_programs
        or _cluster_size > 1
        or (launch_cooperative_grid and _tensor_memory and _has_tensor_memory())
    ):
        # Another thread's launch of the same kernel must neither see this
        # launch's metadata (its cluster size, its shared memory) nor restore
        # its own under this launch, nor compile the specialization again
        # (replacing the cached kernel this launch patched) between the patch
        # and the launch.
        with _patched_launch_lock(triton_kernel):
            # ``triton_kernel`` is a JITFunction.  Resource information belongs
            # to its exact compiled specialization, so compile (but do not
            # launch) that specialization before asking CUDA for its occupancy.
            compiled_kernel = triton_kernel.run(  # type: ignore[union-attr]
                *args,
                **{**run_kwargs, "warmup": True},
            )
            if compiled_kernel is None:
                raise RuntimeError("unable to compile the launched kernel")
            # Load the module and its function handle, which the driver
            # queries below take, without launching; a kernel that failed to
            # load raises its error again.
            compiled_kernel._init_handles()  # type: ignore[union-attr]
            metadata = compiled_kernel.packed_metadata
            try:
                if _cluster_size > 1:
                    run_kwargs["grid"] = _cluster_grid(
                        compiled_kernel, grid, _cluster_size
                    )
                # A cohort's, a cluster's or a cooperative grid's CTAs wait on
                # each other.
                _fit_tensor_memory(compiled_kernel)
                if _minimum_resident_programs or _cluster_size > 1:
                    # At least one whole cluster: a cluster the driver cannot
                    # place is refused here, not by Triton's launch.
                    _validate_resident_program_capacity(
                        compiled_kernel,
                        args,
                        required_programs=max(
                            _minimum_resident_programs, _cluster_size
                        ),
                        cluster_size=_cluster_size,
                    )
                return triton_kernel.run(  # type: ignore[union-attr]
                    *args,
                    **run_kwargs,
                )
            finally:
                # Restore what Triton compiled, which the checks above read
                # (Triton reads the metadata as it launches).
                compiled_kernel.packed_metadata = metadata  # type: ignore[union-attr]
    # Dynamo traces run itself: a launch it captures takes no cached kernel.
    # A warmup compiles and launches nothing: a cached kernel would launch.
    compiling = torch.compiler.is_compiling()
    launches = (
        None if run_kwargs["warmup"] or compiling else _cached_launches(triton_kernel)
    )
    if launches is None:
        # InterpretedFunction never takes the cached launch path. Avoid
        # importing Triton's interpreter on a native launch.
        if (
            not compiling
            and type(triton_kernel).__module__ == "triton.runtime.interpreter"
        ):
            with _interpret_bfloat16():
                return triton_kernel.run(*args, **run_kwargs)  # type: ignore[union-attr]
        return triton_kernel.run(  # type: ignore[union-attr]
            *args,
            **run_kwargs,
        )
    return launches.launch(
        triton_kernel,
        grid,
        args,
        run_kwargs,
        (num_warps, num_stages, launch_cooperative_grid, ptx_options, *kwargs.items()),
    )


@contextlib.contextmanager
def _interpret_bfloat16() -> Iterator[None]:
    """Run a grid with numerical arithmetic and casts of Triton's bf16
    storage words, and with a Python bool argument as an int1. Leave promotion
    and broadcasting to Triton's frontend."""
    from unittest.mock import patch

    import numpy as np
    import triton.language as tl
    from triton.runtime import interpreter
    from triton.runtime.interpreter import TensorHandle
    from triton.runtime.interpreter import interpreter_builder as builder

    def narrow(values: np.ndarray) -> TensorHandle:
        # The array carries integer signedness and can be bool even when
        # Triton tags a comparison result with the operand's dtype.
        with np.errstate(over="ignore", invalid="ignore"):
            single = np.asarray(values, dtype=np.float32)
        bits = single.view(np.uint32)
        # Round to nearest even and keep a NaN even if its payload is all
        # in the low half.
        high = bits >> 16
        rounded = (bits + 0x7FFF + (high & 1)) >> 16
        if values.dtype in (np.int32, np.uint32, np.int64, np.uint64, np.float64):
            # Only a midpoint could round twice. Compare it in the original
            # dtype, including for uint64 above 2**63. Mask other lanes first
            # since the nearest fp32 to an integer limit can be out of range.
            tie = (bits & 0xFFFF) == 0x8000
            exact = np.where(tie, single, 0).astype(values.dtype)
            away = (values > exact) ^ (exact < 0)
            rounded = np.where(tie & (values != exact), high + away, rounded)
        if values.dtype == np.float64:
            # A host flushing fp32 subnormals can lose the entire value.
            tiny = np.abs(values) < 2.0**-126
            units = np.rint(np.where(tiny, np.abs(values), 0) * 2.0**133)
            rounded = np.where(tiny, (high & 0x8000) | units.astype(np.uint32), rounded)
        nan = (bits & 0x7FFFFFFF) > 0x7F800000
        words = np.where(nan, high | 0x40, rounded).astype(np.uint16)
        return TensorHandle(words, tl.bfloat16)

    def widen(words: np.ndarray) -> np.ndarray:
        # The formats have the same exponent. Triton's generic conversion
        # normalizes subnormals and loses their leading significand bit.
        return (words.astype(np.uint32) << np.uint32(16)).view(np.float32)

    def numeric(words: np.ndarray) -> np.ndarray:
        # Compute in fp64, where even the least bf16 subnormal and its
        # square are normal. Decode subnormals without fp32 arithmetic.
        magnitude = words & 0x7FFF
        tiny = np.where(words >> 15, -(2.0**-133), 2.0**-133) * magnitude
        with np.errstate(invalid="ignore"):
            return np.where(magnitude < 0x80, tiny, widen(words))

    def cast_impl(
        src: TensorHandle, dst_type: tl.dtype, rounding_mode: object | None = None
    ) -> TensorHandle:
        # Newer builders route create_fp_to_fp through cast_impl. Leave
        # explicit round-toward-zero and encoded fp8 values to Triton.
        if src.dtype.scalar == tl.bfloat16 and not dst_type.scalar.is_fp8():
            if dst_type.scalar == tl.bfloat16:
                return src
            if dst_type.scalar == tl.float32:
                return TensorHandle(widen(src.data), tl.float32)
            src = TensorHandle(numeric(src.data), tl.float64)
        elif (
            dst_type.scalar == tl.bfloat16
            and not src.dtype.scalar.is_fp8()
            and rounding_mode in (None, interpreter._ir.ROUNDING_MODE.RTNE)
        ):
            return narrow(src.data)
        if rounding_mode is not None:
            return original_cast(src, dst_type, rounding_mode)
        return original_cast(src, dst_type)

    def get_bf16(value: float) -> TensorHandle:
        # Triton 3.8 and triton-xpu 3.7.2 lack this builder. 3.9 converts
        # through fp32, which can flush a subnormal on the host. Construct
        # its fp32 word in units of the least subnormal in that range.
        if 0 < abs(value) < 2.0**-126:
            bits = round(abs(value) * 2.0**149) | ((value < 0) << 31)
            return narrow(np.array([bits], dtype=np.uint32).view(np.float32))
        return cast_impl(builder.get_fp32(value), tl.bfloat16)

    def unary_op(src: TensorHandle, op: np.ufunc) -> TensorHandle:
        if src.dtype.scalar == tl.bfloat16 and op is np.negative:
            return TensorHandle(src.data ^ 0x8000, tl.bfloat16)
        return original_unary(src, op)

    def binary_op(
        lhs: TensorHandle,
        rhs: TensorHandle,
        op: np.ufunc,
        ret_type: tl.dtype | None = None,
    ) -> TensorHandle:
        if lhs.dtype.scalar == tl.bfloat16 and rhs.dtype.scalar == tl.bfloat16:
            with np.errstate(invalid="ignore"):
                result = op(numeric(lhs.data), numeric(rhs.data))
            if result.dtype == np.bool_:
                return TensorHandle(result, tl.int1)
            return narrow(result)
        # Newer builders pass tl.int1 for comparisons. Older builders,
        # including triton-xpu, accept only the three original arguments.
        if ret_type is not None:
            return original_binary(lhs, rhs, op, ret_type)
        return original_binary(lhs, rhs, op)

    # Triton implements both products directly on the arrays, bypassing binary_op.
    def create_fma(
        x: TensorHandle,
        y: TensorHandle,
        z: TensorHandle,
        rounding_mode: str | None = None,
    ) -> TensorHandle:
        if rounding_mode not in (None, "rn") or not (
            x.dtype.scalar == y.dtype.scalar == z.dtype.scalar == tl.bfloat16
        ):
            # Newer Triton passes the mode, "rn" by default. Older builders
            # accept only the three operands.
            if rounding_mode is not None:
                return original_fma(x, y, z, rounding_mode)
            return original_fma(x, y, z)
        with np.errstate(invalid="ignore"):
            product = numeric(x.data) * numeric(y.data)
            addend = numeric(z.data)
            result = np.asarray(product + addend)
            # The product is exact in fp64. If the sum loses the addend,
            # keep its direction to break a tie at a bf16 midpoint.
            np.nextafter(
                result,
                np.copysign(np.inf, addend),
                out=result,
                where=(result == product) & (addend != 0),
            )
        return narrow(result)

    def create_dot(
        a: TensorHandle, b: TensorHandle, *args: object, **kwargs: object
    ) -> TensorHandle:
        if a.dtype.scalar == b.dtype.scalar == tl.bfloat16:
            # Widen exactly and let Triton accumulate in the frontend's dtype.
            a = cast_impl(a, tl.float32)
            b = cast_impl(b, tl.float32)
        return original_dot(a, b, *args, **kwargs)

    def implicit_cvt(arg: object) -> object:
        if isinstance(arg, bool):
            # As Triton 3.8 converts it. Older interpreters give the int1
            # argument int32 data, which their handle refuses.
            handle = TensorHandle(np.array([arg], dtype=np.bool_), tl.int1)
            return tl.tensor(handle, tl.int1)
        return original_implicit_cvt(arg)

    # Standalone exports embed separate copies of this launcher, but all
    # patch the same interpreter. Serialize them through its module.
    lock = vars(interpreter).setdefault("_helion_interpreter_lock", threading.RLock())
    with lock, contextlib.ExitStack() as stack:
        original_cast: Callable[..., TensorHandle] = builder.cast_impl
        original_binary: Callable[..., TensorHandle] = builder.binary_op
        original_unary = builder.unary_op
        original_fma: Callable[..., TensorHandle] = builder.create_fma
        original_dot = builder.create_dot
        original_implicit_cvt = interpreter._implicit_cvt
        stack.enter_context(patch.object(builder, "cast_impl", cast_impl))
        stack.enter_context(patch.object(builder, "binary_op", binary_op))
        stack.enter_context(patch.object(builder, "unary_op", unary_op))
        stack.enter_context(patch.object(builder, "create_fma", create_fma))
        stack.enter_context(patch.object(builder, "create_dot", create_dot))
        stack.enter_context(patch.object(builder, "get_bf16", get_bf16, create=True))
        stack.enter_context(patch.object(interpreter, "_implicit_cvt", implicit_cvt))
        yield


# Cached plain launches.  ``JITFunction.run`` binds and specializes every
# argument of every launch (on ROCm a callback into Python reads each
# tensor's storage), which costs several times the launch itself.  The plain
# launches of a ``triton.jit`` function keep the compiled kernel each one
# selected, keyed by what run specializes it on, and launch it directly the
# next time: ``_CachedLaunches``.

# Every name ``JITFunction.run`` reads in the Triton releases whose run this
# reproduces.  A Triton whose run reads anything else (a new knob, hook or
# check) keeps launching through it.
_RUN_NAMES = frozenset(
    {
        "RuntimeError",
        "_do_compile",
        "_pack_args",
        "active",
        "add_stages_inspection_hook",
        "append",
        "callable",
        "compilation",
        "compute_cache_key",
        "debug",
        "device_caches",
        "driver",
        "fpsan_homomorphic_casts",
        "function",
        "get",
        "get_current_device",
        "get_current_stream",
        "instrumentation_mode",
        "items",
        "knobs",
        "launch_enter_hook",
        "launch_exit_hook",
        "launch_metadata",
        "len",
        "object",
        "packed_metadata",
        "pre_run_hooks",
        "run",
        "runtime",
        "str",
        "used_global_vals",
        "values",
    }
)

# The knobs that run adds to the options it keys a kernel by.
_RUN_OPTION_KNOBS = (
    "runtime.debug",
    "compilation.instrumentation_mode",
    "compilation.fpsan_homomorphic_casts",
)

# The most launch keys a function keeps for a device; past them, launches of
# keys not kept go through run.
_CACHED_LAUNCH_KEYS = 64

# The names ``HIPLauncher.__call__`` (with the functions it defines) reads in
# the Triton releases whose launcher a cached launch calls past
# (``_direct_launch``): 3.8 and 3.9 read all of them.
_HIP_LAUNCHER_NAMES = frozenset(
    {
        "_allocation",
        "_allocator",
        "_profile_allocator",
        "active",
        "allocate_default_profile_scratch",
        "arg_annotations",
        "driver",
        "get",
        "global_scratch_align",
        "global_scratch_size",
        "has_profile_allocator",
        "kernel_signature",
        "launch",
        "launch_cooperative_grid",
        "profile_scratch_align",
        "profile_scratch_size",
        "runtime",
        "triton",
        "warp_size",
    }
)

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1
_INT64_MAX = 2**63 - 1


class _LaunchRuntime(NamedTuple):
    """What the cached launches take from the installed Triton
    (``_launch_runtime``)."""

    jit_function: type
    compiled_kernel: type
    driver: object
    knobs: object
    # The values of ``_RUN_OPTION_KNOBS`` (those of this Triton), in one call.
    option_knobs: Callable[[object], object]
    # The type of the launch hooks' default (``knobs.HookChain``: a chain of
    # hooks, empty until one is added; older releases' default is None).
    hook_chain: type
    # ROCm's launcher class, where a cached launch calls past it
    # (``_direct_launch``).
    hip_launcher: type | None


def _launch_runtime() -> _LaunchRuntime | None:
    """The installed Triton's ``_LaunchRuntime``, or None where its
    ``JITFunction.run`` is not one the cached launches reproduce.

    The answer is for the run installed now (``_launch_runtime_of``): a run
    patched in for a while (a test's CPU interpreter) is answered for itself,
    and the run put back is inspected again.  A function keeps the answer of
    its first launch (``_cached_launches``)."""
    if triton is None:
        return None
    try:
        from triton.runtime.jit import JITFunction
    except ImportError:
        return None
    return _launch_runtime_of(JITFunction.run)


@functools.lru_cache(1)
def _launch_runtime_of(run: object) -> _LaunchRuntime | None:
    """``_launch_runtime`` where ``run`` is ``JITFunction.run``."""
    try:
        from triton import knobs
        from triton.compiler.compiler import CompiledKernel
        from triton.runtime.driver import driver
        from triton.runtime.jit import JITFunction
    except ImportError:
        return None
    # A run patched in may be any callable (a mock), of no code to read.
    code = getattr(run, "__code__", None)
    if code is None or not set(code.co_names) <= _RUN_NAMES:
        return None
    # On ROCm, whether a tensor is within 2 GB is part of its specialization
    # only while buffer operations are on.
    wanted = (
        *_RUN_OPTION_KNOBS,
        *(("amd.use_buffer_ops",) if torch.version.hip else ()),
    )
    names = []
    for name in wanted:
        group, knob = name.split(".")
        if hasattr(getattr(knobs, group, None), knob):
            names.append(name)
    return _LaunchRuntime(
        JITFunction,
        CompiledKernel,
        driver,
        knobs,
        operator.attrgetter(*names) if names else lambda _knobs: (),
        getattr(knobs, "HookChain", type(None)),
        _hip_launcher(),
    )


def _code_names(code: types.CodeType) -> set[str]:
    """The names ``code`` and the functions it defines read."""
    names = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _code_names(const)
    return names


def _hip_launcher() -> type | None:
    """Triton's ``HIPLauncher`` where its ``__call__`` is one that
    ``_direct_launch`` reproduces, else None."""
    if torch.version.hip is None:
        return None
    try:
        from triton.backends.amd.driver import HIPLauncher
    except ImportError:
        return None
    # All of the names and no other: an older launcher reads fewer (3.7's has
    # no global scratch, and its C launch takes other arguments).
    if _code_names(HIPLauncher.__call__.__code__) != _HIP_LAUNCHER_NAMES:
        return None
    return HIPLauncher


def _cached_launches(triton_kernel: object) -> _CachedLaunches | None:
    """The ``_CachedLaunches`` of ``triton_kernel``: None for an object other
    than a ``triton.jit`` function of a Triton they support."""
    try:
        state = triton_kernel.__dict__
    except AttributeError:
        # No triton.jit function (one of slots alone).
        return None
    launches = state.get("_helion_cached_launches", _MISSING)
    if launches is _MISSING:
        runtime = _launch_runtime()
        # A subclass's own run (if any) is not the one the launches reproduce.
        launches = (
            _CachedLaunches(runtime)
            if runtime is not None
            and isinstance(triton_kernel, runtime.jit_function)
            and type(triton_kernel).run is runtime.jit_function.run
            else None
        )
        state["_helion_cached_launches"] = launches
    return launches


class _CachedLaunches:
    """The compiled kernels of a ``triton.jit`` function's plain launches, by
    what ``JITFunction.run`` selects a compiled kernel on: the current device,
    the launch options (with the knobs and the debug flag run adds to them,
    and the pipeline hash of a stages-inspection hook, which
    ``hl.prefetch_code`` installs), and each argument's specialization.

    Run specializes a tensor on its dtype, its 16-byte alignment and, on ROCm
    with buffer operations, whether its storage is within 2 GB; an integer on
    being 1, its 16-byte divisibility and its width; a constexpr on its value;
    a float, a bool and None on their types.  The key of a launch holds all of
    these (``_arg_key_function``), so a launch of a key seen before selects
    the compiled kernel run selected then, and launches it as run does (the
    current stream, the grid, the packed metadata).  Each key is checked
    against run's own specialization of the arguments that first gave it,
    and a mismatch (a Triton that specializes on something else) leaves the
    function to run.

    Run does the work wherever a launch is not plain: a warmup (which
    launches nothing), pre-run or launch hooks installed (a profiler's), a
    global that the kernel read no longer equal to the value it was compiled
    with (rebound, or changed in place), Triton's caches of the device
    replaced (``device_caches``, which the autotuner's ephemeral cache
    clears), a grid that is not a sequence (run calls a callable one), an
    argument of another type than the first launch's, or a key not seen.
    """

    __slots__ = ("_arg_key", "_devices", "_globals", "_runtime")

    def __init__(self, runtime: _LaunchRuntime) -> None:
        self._runtime = runtime
        # ``_arg_key_function`` for the argument types of the first launch:
        # None before it, False where the cached launches cannot key them.
        # Written under ``_ARG_KEY_LOCK`` only, and once but for False: a key
        # does not hold the argument types its function guards, so the keys
        # kept are all one function's.
        self._arg_key: Any = None
        # device -> (Triton's caches of the device, {launch key: (kernel,
        # ``_direct_launch`` of it)}).
        self._devices: dict[object, tuple[object, dict[object, object]]] = {}
        # (namespace, name, value) of each global that the kernels read, with
        # the copy of its value that Triton compared at the last launch
        # through run (``used_global_vals``).
        self._globals: tuple[tuple[dict[str, object], str, object], ...] = ()

    def launch(
        self,
        triton_kernel: object,
        grid: tuple[int, ...],
        args: tuple[object, ...],
        run_kwargs: dict[str, object],
        options: tuple[object, ...],
    ) -> object:
        """``triton_kernel.run(*args, **run_kwargs)``, which returns the
        compiled kernel launched; ``options``: the launch options."""
        fn: Any = triton_kernel
        runtime = self._runtime
        knobs: Any = runtime.knobs
        arg_key = self._arg_key
        hooks = knobs.runtime
        enter = hooks.launch_enter_hook
        leave = hooks.launch_exit_hook
        chain = runtime.hook_chain
        if (
            not arg_key
            or fn.pre_run_hooks
            # A launch hook: None, or a chain (Triton's default) of none.
            or (enter is not None and (enter.__class__ is not chain or enter.calls))
            or (leave is not None and (leave.__class__ is not chain or leave.calls))
        ):
            return self._run(fn, args, run_kwargs, options)
        stages = hooks.add_stages_inspection_hook
        drivers: Any = runtime.driver
        driver = drivers.active
        device = driver.get_current_device()
        cached = self._devices.get(device)
        if cached is None or fn.device_caches.get(device) is not cached[0]:
            return self._run(fn, args, run_kwargs, options)
        try:
            # A grid of one to three dimensions (run also calls a callable).
            grid_0, grid_1, grid_2 = (*grid, 1, 1)[:3]
            key = arg_key(args)
            # Run keys a stages-inspection hook's pipeline by its hash.
            pipeline = None if stages is None else stages()[1]
            entry: Any = (
                None
                if key is None
                else cached[1].get(
                    (key, options, runtime.option_knobs(knobs), fn.debug, pipeline)
                )
            )
        except Exception:
            # Something the key cannot read or hash: run tells what it is.
            return self._run(fn, args, run_kwargs, options)
        if entry is None:
            return self._run(fn, args, run_kwargs, options)
        # As run checks them: against the copy each compile made, so that a
        # value changed in place counts as changed.
        for namespace, name, value in self._globals:
            if namespace.get(name, _MISSING) != value:
                return self._run(fn, args, run_kwargs, options)
        kernel, direct = entry
        stream = driver.get_current_stream(device)
        if direct is None:
            kernel.run(
                grid_0,
                grid_1,
                grid_2,
                stream,
                kernel.function,
                kernel.packed_metadata,
                None,
                None,
                None,
                *args,
            )
        else:
            launch, cooperative, warp_size, annotations, signature = direct
            launch(
                cooperative,
                grid_0,
                grid_1,
                grid_2,
                stream,
                kernel.function,
                None,
                None,
                kernel.packed_metadata,
                None,
                None,
                None,
                warp_size,
                annotations,
                signature,
                args,
            )
        return kernel

    def _run(
        self,
        triton_kernel: object,
        args: tuple[object, ...],
        run_kwargs: dict[str, object],
        options: tuple[object, ...],
    ) -> object:
        """Launch through run, and keep the kernel it selects where the launch
        is plain and its key gives what run specialized the arguments on."""
        fn: Any = triton_kernel
        if self._arg_key is False:
            return fn.run(*args, **run_kwargs)
        runtime = self._runtime
        knobs: Any = runtime.knobs
        hooks = knobs.runtime
        enter = hooks.launch_enter_hook
        leave = hooks.launch_exit_hook
        chain = runtime.hook_chain
        # As ``launch`` checks them; and as run finds them, before it runs: a
        # hook may change what the launch reads.
        if (
            fn.pre_run_hooks
            or (enter is not None and (enter.__class__ is not chain or enter.calls))
            or (leave is not None and (leave.__class__ is not chain or leave.calls))
        ):
            # Not plain: run alone calls a stages-inspection hook.
            return fn.run(*args, **run_kwargs)
        stages = hooks.add_stages_inspection_hook
        launch_options = (
            options,
            runtime.option_knobs(knobs),
            fn.debug,
            None if stages is None else stages()[1],
        )
        kernel = fn.run(*args, **run_kwargs)
        if type(kernel) is runtime.compiled_kernel:
            try:
                self._remember(fn, args, kernel, launch_options)
            except Exception:
                # Keeping it is optional: a launch that ran must not fail here.
                self._stop()
        return kernel

    def _stop(self) -> None:
        """Leave every later launch to run."""
        with _ARG_KEY_LOCK:
            self._arg_key = False

    def _remember(
        self,
        triton_kernel: object,
        args: tuple[object, ...],
        kernel: object,
        options: tuple[object, object, object, object],
    ) -> None:
        """Keep ``kernel``, which run launched with ``args`` and ``options``
        (the launch options, the knobs run read, the function's debug flag,
        the stages-inspection hook's pipeline hash), under their key."""
        fn: Any = triton_kernel
        runtime = self._runtime
        driver: Any = runtime.driver
        device = driver.active.get_current_device()
        # Triton 3.9's (kernels, keys, target, backend, binder); older
        # releases' lack the keys.  Those that run took ``kernel`` from: the
        # autotuner may have replaced them since, in another thread.
        triton_caches = fn.device_caches.get(device)
        if triton_caches is None:
            return
        # The globals run checked (``used_global_vals``, which Triton replaces
        # when it hashes the function again): before a kernel is kept, since a
        # launch that finds it checks them, and also once the keys are full,
        # for the launches of the keys kept.
        self._globals = tuple(
            (namespace, name, value)
            for (name, _), (value, namespace) in fn.used_global_vals.items()
        )
        cached = self._devices.get(device)
        if (
            cached is not None
            and cached[0] is triton_caches
            and len(cached[1]) >= _CACHED_LAUNCH_KEYS
        ):
            # Full: the launches of keys not kept go through run, without
            # the work of keeping them below.
            return
        hip = triton_caches[-3].backend == "hip"
        arg_key = self._arg_key
        if arg_key is None:
            made = _arg_key_function(fn, args, hip) or False
            with _ARG_KEY_LOCK:
                # Another thread's first launch may have made one first.
                arg_key = self._arg_key
                if arg_key is None:
                    arg_key = self._arg_key = made
        if arg_key is False:
            return
        # None for arguments of other types than the first launch's: no key,
        # before the scan below.
        key = arg_key(args)
        if key is None or not any(
            # A copy: another thread may be compiling into the dict.
            compiled is kernel
            for compiled in tuple(triton_caches[0].values())
        ):
            return
        knobs: Any = runtime.knobs
        buffer_ops = hip and bool(knobs.amd.use_buffer_ops)
        _bound, specialization, _options = triton_caches[-1](*args)
        if not _specialized_as_keyed(fn, args, specialization, buffer_ops):
            self._stop()
            return
        cached = self._devices.get(device)
        if cached is None or cached[0] is not triton_caches:
            cached = self._devices[device] = (triton_caches, {})
        kernels = cached[1]
        if len(kernels) < _CACHED_LAUNCH_KEYS:
            kernels[(key, *options)] = (kernel, _direct_launch(runtime, kernel))


_MISSING = object()

# Guards each write of a ``_CachedLaunches._arg_key``.
_ARG_KEY_LOCK = threading.Lock()


def _direct_launch(
    runtime: _LaunchRuntime, kernel: object
) -> tuple[object, ...] | None:
    """What a cached launch of ``kernel`` (loaded) calls in place of its
    launcher on ROCm: (the C launch, the cooperative flag, the warp size, the
    argument annotations, the signature), or None to call the launcher.

    ``HIPLauncher.__call__`` allocates a launch's global and profile scratch
    and passes them to the C launch with its own constants; a kernel that
    takes no scratch gets None for both, so the launch is that call alone
    (1.1 us of Python a launch on an MI350)."""
    launcher: Any = cast("Any", kernel).run
    if (
        runtime.hip_launcher is None
        or type(launcher) is not runtime.hip_launcher
        or launcher.global_scratch_size
        or launcher.profile_scratch_size
    ):
        return None
    return (
        launcher.launch,
        launcher.launch_cooperative_grid,
        launcher.warp_size,
        launcher.arg_annotations,
        launcher.kernel_signature,
    )


def _arg_key_function(
    triton_kernel: object, args: tuple[object, ...], hip: bool
) -> Callable[[tuple[object, ...]], object] | None:
    """A function of a launch's arguments of the types ``args`` have, which
    returns what ``JITFunction.run`` specializes ``fn`` on (``_CachedLaunches``),
    and None for arguments of other types; None where it cannot key them (an
    argument of another type, a constexpr not a scalar).  A parameter that
    Triton does not specialize (``do_not_specialize``), or not on its
    alignment (``do_not_specialize_on_alignment``), is keyed on no more:
    Helion marks its dynamic sizes so (``triton_do_not_specialize``), and
    their values would each take one of the keys a function keeps."""
    params = cast("Any", triton_kernel).params
    if len(params) != len(args):
        return None
    namespace: dict[str, object] = {}
    guards: list[str] = []
    parts: list[str] = []
    for index, (param, arg) in enumerate(zip(params, args, strict=True)):
        name = f"a{index}"
        kind = type(arg)
        namespace[f"t{index}"] = kind
        guards.append(f"type({name}) is t{index}")
        specialize = not param.do_not_specialize
        on_alignment = specialize and not param.do_not_specialize_on_alignment
        if param.is_constexpr:
            # The type guard tells 1 from True and 1.0, which hash alike.
            if kind not in (int, bool, str, type(None)):
                return None
            parts.append(name)
        elif kind is torch.Tensor or kind is torch.nn.Parameter:
            parts.append(f"{name}.dtype")
            if on_alignment:
                parts.append(f"{name}.data_ptr() % 16 == 0")
            if hip and specialize:
                parts.append(f"{name}.untyped_storage().nbytes() <= {_INT32_MAX}")
        elif kind is int:
            if specialize:
                parts.append(f"{name} == 1")
            if on_alignment:
                parts.append(f"{name} % 16 == 0")
            parts += (
                f"{_INT32_MIN} <= {name} <= {_INT32_MAX}",
                f"{name} <= {_INT64_MAX}",
            )
        elif kind not in (float, bool, type(None)):
            return None
    if args:
        names = ", ".join(f"a{index}" for index in range(len(args)))
        check = f"    {names}, = args\n    if not ({' and '.join(guards)}):\n"
    else:
        check = "    if args:\n"
    source = (
        f"def arg_key(args):\n{check}        return None\n"
        f"    return ({''.join(f'{part}, ' for part in parts)})\n"
    )
    exec(source, namespace)
    return cast("Callable[[tuple[object, ...]], object]", namespace["arg_key"])


def _specialized_as_keyed(
    triton_kernel: object,
    args: tuple[object, ...],
    specialization: object,
    buffer_ops: bool,
) -> bool:
    """Whether ``specialization``, run's of ``args``, is what the key of
    ``args`` gives (``_CachedLaunches``)."""
    if not isinstance(specialization, list) or len(specialization) != len(args):
        return False
    params = cast("Any", triton_kernel).params
    for param, arg, spec in zip(params, args, specialization, strict=True):
        kind = type(arg)
        if param.is_constexpr:
            expected: object = ("constexpr", arg)
        elif kind is torch.Tensor or kind is torch.nn.Parameter:
            tensor = cast("torch.Tensor", arg)
            if not (isinstance(spec, tuple) and len(spec) == 2):
                return False
            attributes = None
            if not param.do_not_specialize:
                aligned = (
                    not param.do_not_specialize_on_alignment
                    and tensor.data_ptr() % 16 == 0
                )
                within = buffer_ops and tensor.untyped_storage().nbytes() <= _INT32_MAX
                attributes = ("D" if aligned else "") + ("S" if within else "")
            expected = (spec[0], attributes)
            if not str(spec[0]).startswith("*"):
                return False
        elif kind is int:
            value = cast("int", arg)
            if value == 1 and not param.do_not_specialize:
                expected = ("constexpr", 1)
            else:
                width = (
                    "i32"
                    if _INT32_MIN <= value <= _INT32_MAX
                    else "i64"
                    if value <= _INT64_MAX
                    else "u64"
                )
                divisible = (
                    "D"
                    if value % 16 == 0 and not param.do_not_specialize_on_alignment
                    else ""
                )
                expected = (width, None if param.do_not_specialize else divisible)
        elif kind is bool:
            expected = ("u1", None)
        elif kind is float:
            expected = ("fp32", None)
        else:
            expected = ("constexpr", None)
        if spec != expected:
            return False
    return True


def _check_hip_dispatch(grid: tuple[int, ...], num_ctas: int, num_warps: int) -> None:
    """Refuse the launch of ``grid`` on ROCm when HIP cannot count its
    threads along x (``HIP_DISPATCH_REFUSED``).  An empty grid launches
    nothing.  Triton launches ``num_ctas`` blocks of ``num_warps`` waves for
    each program (the ``num_ctas`` launch option; the launcher's
    ``num_warps``: nothing on ROCm compiles a kernel for more)."""
    if 0 in grid:
        return
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    program_threads = num_ctas * num_warps * props.warp_size
    threads = grid[0] * program_threads
    if threads >= HIP_DISPATCH_THREADS:
        raise RuntimeError(
            f"{HIP_DISPATCH_REFUSED}{grid[0]} programs along x of "
            f"{program_threads} threads are {threads} threads, of which ROCm "
            f"would run only the count modulo {HIP_DISPATCH_THREADS}. Use "
            "larger block sizes or fewer warps."
        )


def _patched_launch_lock(triton_kernel: object) -> threading.Lock:
    """The lock a launch of ``triton_kernel`` in clusters, as a resident
    cohort or as a cooperative grid holds from its compile and metadata patch
    until its restore: one a kernel, so a cold compile holds up only launches
    of that kernel.  (The precompiler keeps a kernel already cached:
    ``precompile_shim.make_precompiler``.)  Every launch of a generated
    kernel passes the same launcher arguments, so all of them take it."""
    state = vars(triton_kernel)
    lock = state.get("_helion_patched_launch_lock")
    if lock is None:
        # Two first launches on separate threads keep the one stored first.
        lock = state.setdefault("_helion_patched_launch_lock", threading.Lock())
    return lock


# How a config's launch in clusters that cannot run starts its error (the
# default launcher raises ``helion.exc.InvalidConfig`` for it, which the
# autotuner skips).
CLUSTER_LAUNCH_REFUSED = "A launch in clusters cannot run: "

# Likewise for a launch on ROCm whose programs along x hold 2**32 threads or
# more.  ROCm's dispatch packet counts a grid in threads, in 32 bits a
# dimension (its ``grid_size_x``), and ROCm 7.0 does not refuse a larger one:
# hipModuleLaunchKernel reports success and runs the count modulo 2**32, part
# of the grid.
HIP_DISPATCH_REFUSED = "A launch has more threads than a HIP dispatch counts: "
HIP_DISPATCH_THREADS = 2**32
# The fewest warps of such a launch: a wave has at most 64 threads.
_HIP_DISPATCH_WARPS = HIP_DISPATCH_THREADS // 64

# The largest portable cluster; larger ones need an opt-in
# (``CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED``) that the occupancy
# queries here do not make.
MAX_CLUSTER_SIZE = 8

# Likewise for a launch that no shared memory padding keeps from placing more
# CTAs on an SM than their tensor memory holds (``_fit_tensor_memory``).
TENSOR_MEMORY_REFUSED = "A launch cannot fit its CTAs' tensor memory: "

# The tensor memory columns of a Blackwell SM.
TENSOR_MEMORY_COLUMNS = 512


def _cluster_grid(
    compiled_kernel: object, grid: tuple[int, ...], cluster_size: int
) -> tuple[int, ...]:
    """The grid of clusters launching ``grid`` programs in clusters of
    ``cluster_size`` along x.  Triton's launcher takes the cluster size from the
    compiled kernel's packed metadata (``num_ctas``); a single-CTA module keeps
    its program ids (``blockIdx.x``) and only gains co-scheduled cluster peers.
    A launch that cannot run raises ``CLUSTER_LAUNCH_REFUSED``."""
    if cluster_size > MAX_CLUSTER_SIZE:
        raise RuntimeError(
            f"{CLUSTER_LAUNCH_REFUSED}clusters of {cluster_size} are not "
            f"portable (at most {MAX_CLUSTER_SIZE})"
        )
    if grid[0] % cluster_size:
        raise RuntimeError(
            f"{CLUSTER_LAUNCH_REFUSED}a grid of {grid} does not divide into "
            f"clusters of {cluster_size}"
        )
    # Builds may pack more after these three (fbtriton: a preferred cluster
    # shape); they pass through.
    num_warps, num_ctas, shared, *rest = compiled_kernel.packed_metadata  # type: ignore[attr-defined]
    if num_ctas != 1:
        # A multi-CTA module's program id is its cluster's, not the CTA's.
        raise RuntimeError(
            f"{CLUSTER_LAUNCH_REFUSED}a {num_ctas}-CTA kernel cannot launch in "
            f"clusters of {cluster_size}"
        )
    metadata = compiled_kernel.metadata  # type: ignore[attr-defined]
    if metadata.global_scratch_size or metadata.profile_scratch_size:
        # Triton sizes per-CTA scratch by the grid it launches (of clusters).
        raise RuntimeError(
            f"{CLUSTER_LAUNCH_REFUSED}a kernel with scratch memory cannot launch "
            "in clusters"
        )
    # Triton opts in to more than the default dynamic shared memory only past
    # 48 KB of it, not counting a static cluster slab beside it.
    error = _opt_in_shared(compiled_kernel, shared)
    if error is not None:
        raise RuntimeError(
            f"{CLUSTER_LAUNCH_REFUSED}{shared} bytes of dynamic shared memory "
            f"beside the static cluster slab exceed the SM's: {error}"
        )
    compiled_kernel.packed_metadata = (num_warps, cluster_size, shared, *rest)  # type: ignore[attr-defined]
    return (grid[0] // cluster_size, *grid[1:])


def _opt_in_shared(compiled_kernel: object, shared: int) -> object:
    """Let launches of ``compiled_kernel`` take ``shared`` bytes of dynamic
    shared memory: the driver's error, None once done.  The attribute is one
    limit, so it only rises: a launch asking for less keeps a larger one (set
    once a specialization: the launcher also runs during graph capture)."""
    if shared > vars(compiled_kernel).get("_helion_shared_optin", -1):
        cuda_driver = _cuda_driver()
        (error,) = cuda_driver.cuFuncSetAttribute(
            cuda_driver.CUfunction(int(compiled_kernel.function)),  # type: ignore[attr-defined]
            cuda_driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            shared,
        )
        if error != cuda_driver.CUresult.CUDA_SUCCESS:
            return error
        vars(compiled_kernel)["_helion_shared_optin"] = shared
    return None


def _fit_tensor_memory(compiled_kernel: object) -> None:
    """Pad a launch of ``compiled_kernel`` (its packed metadata's dynamic
    shared memory) so an SM fits no more of its CTAs than their tensor memory
    holds (``_tensor_memory_ctas``).  The block scheduler may give an SM as
    many CTAs as occupancy allows whatever the grid (other streams' CTAs, or a
    dependent launch's predecessor's, hold some SMs), and one past the tensor
    memory blocks in its allocation: a launch whose CTAs wait on each other's
    work (a resident cohort, a cluster's peers, a cooperative grid) would
    hang.  This holds one launch's CTAs to what their columns allow; CTAs of
    two such launches overlapping on separate streams, launches in clusters
    included, may still share an SM past its columns and deadlock when their
    column counts differ (a known limit: closing it needs a process-wide
    policy)."""
    fit = _tensor_memory_ctas(compiled_kernel.metadata)  # type: ignore[attr-defined]
    if fit is None:
        return
    num_warps, num_ctas, shared, *rest = compiled_kernel.packed_metadata  # type: ignore[attr-defined]
    # Once a specialization: the launcher also runs during graph capture.
    cache = vars(compiled_kernel).setdefault("_helion_tensor_memory_shared", {})
    if (num_warps, shared) not in cache:
        cache[num_warps, shared] = _tensor_memory_shared(
            compiled_kernel, num_warps, shared, fit
        )
    padded = cache[num_warps, shared]
    compiled_kernel.packed_metadata = (num_warps, num_ctas, padded, *rest)  # type: ignore[attr-defined]


def _tensor_memory_shared(
    compiled_kernel: object, num_warps: int, shared: int, fit: int
) -> int:
    """The least dynamic shared memory a CTA of ``compiled_kernel`` takes so
    that an SM holds at most ``fit`` of them (``_fit_tensor_memory``).  The
    kernel's own occupancy cannot tell: CUDA reports one CTA an SM for a
    kernel using tcgen05 (B200, driver 580), while the block scheduler places
    as many as its registers, threads and shared memory allow (9 CTAs an SM
    of a 32-column kernel, measured).  So bisect on the occupancy of an empty
    kernel of as many threads taking the same shared memory (static and
    dynamic): it counts the driver's shared memory model (allocation
    granularity, what the SM reserves a CTA), and its few registers fit at
    least as many CTAs as the kernel's."""
    cuda_driver = _cuda_driver()
    success = cuda_driver.CUresult.CUDA_SUCCESS
    error, static = cuda_driver.cuFuncGetAttribute(
        cuda_driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
        cuda_driver.CUfunction(int(compiled_kernel.function)),  # type: ignore[attr-defined]
    )
    if error != success:
        raise RuntimeError(f"unable to read the static shared memory: {error}")
    device = torch.device("cuda", torch.cuda.current_device())
    # The most a CTA may take beside its static shared memory.
    properties = torch.cuda.get_device_properties(device)
    optin = int(properties.shared_memory_per_block_optin)  # pyrefly: ignore [missing-attribute]
    most = optin - int(static)
    with _empty_function(device) as function:

        def blocks(dynamic: int) -> int:
            error, count = cuda_driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                function, num_warps * 32, int(static) + dynamic
            )
            if error != success:
                raise RuntimeError(f"CUDA occupancy query failed: {error}")
            return int(count)

        if blocks(shared) <= fit:
            return shared
        if blocks(most) > fit:
            raise RuntimeError(
                f"{TENSOR_MEMORY_REFUSED}{most} bytes of dynamic shared memory "
                f"still put more than {fit} CTAs on an SM"
            )
        # More than ``fit`` CTAs an SM at ``low``, at most ``fit`` at ``high``.
        low, high = shared, most
        while high - low > 1:
            middle = (low + high) // 2
            if blocks(middle) > fit:
                low = middle
            else:
                high = middle
    error = _opt_in_shared(compiled_kernel, high)
    if error is not None:
        raise RuntimeError(
            f"{TENSOR_MEMORY_REFUSED}unable to allow {high} bytes of dynamic "
            f"shared memory: {error}"
        )
    return high


# A kernel that does nothing, for asking CUDA what fits.
_EMPTY_PTX = b""".version 7.8
.target sm_90
.address_size 64
.visible .entry helion_empty() { ret; }
\0"""


def _cuda_driver() -> ModuleType:
    """``cuda.bindings.driver``, which the cluster, cohort and tensor memory
    queries take."""
    try:
        return importlib.import_module("cuda.bindings.driver")
    except ImportError as error:
        raise RuntimeError(
            "launches whose CTAs wait on each other on this GPU need the "
            "cuda-bindings package (pip install cuda-bindings)"
        ) from error


@functools.lru_cache(1)
def _hip_runtime_library() -> ctypes.CDLL:
    """``libamdhip64`` as a ``ctypes.CDLL``, resolved through Triton's own
    driver lookup: the occupancy query below must be asked of the same HIP
    runtime that loaded the kernel's function handle (a second runtime
    instance would not own it).  Triton's resolver raises a ``RuntimeError``
    listing the paths it tried when it cannot locate the library."""
    from triton.backends.amd.driver import _get_path_to_hip_runtime_dylib

    return ctypes.CDLL(_get_path_to_hip_runtime_dylib())


def _hip_occupancy_blocks(function: int, threads: int, shared: int) -> int:
    """How many CTAs of ``threads`` with ``shared`` dynamic shared memory fit
    per CU on Triton's ``function``: ``hipModuleOccupancy-
    MaxActiveBlocksPerMultiprocessor``, the module-kernel occupancy query
    (Triton's ROCm driver loads kernels as HIP modules, so its handles go to
    the module variant directly)."""
    lib = _hip_runtime_library()
    blocks = ctypes.c_int(0)
    err = lib.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
        ctypes.byref(blocks),
        ctypes.c_void_p(function),
        threads,
        ctypes.c_size_t(shared),
    )
    if err != 0:
        raise RuntimeError(f"HIP occupancy query failed: error {err}")
    return blocks.value


@contextlib.contextmanager
def _empty_function(device: torch.device) -> Iterator[object]:
    """``_EMPTY_PTX``'s function on ``device``, allowed all the dynamic shared
    memory a CTA may opt in to (unloaded after)."""
    cuda_driver = _cuda_driver()
    success = cuda_driver.CUresult.CUDA_SUCCESS
    with torch.cuda.device(device):
        # The driver calls below need the device's primary context, which
        # entering the device does not create (nor does torch.cuda.init());
        # asking for its current stream does.
        torch.cuda.current_stream(device)
        error, module = cuda_driver.cuModuleLoadData(_EMPTY_PTX)
        if error != success:
            raise RuntimeError(f"unable to load a probe kernel: {error}")
        try:
            error, function = cuda_driver.cuModuleGetFunction(module, b"helion_empty")
            if error != success:
                raise RuntimeError(f"unable to find the probe kernel: {error}")
            properties = torch.cuda.get_device_properties(device)
            (error,) = cuda_driver.cuFuncSetAttribute(
                function,
                cuda_driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                properties.shared_memory_per_block_optin,  # pyrefly: ignore [missing-attribute]
            )
            if error != success:
                raise RuntimeError(f"unable to size the probe kernel: {error}")
            yield function
        finally:
            cuda_driver.cuModuleUnload(module)


def check_cluster_device(device: torch.device, cluster_size: int) -> None:
    """Clusters of more than one CTA run on NVIDIA CUDA devices of sm_90 and
    up only."""
    if cluster_size <= 1:
        return
    if device.type != "cuda" or torch.version.hip is not None:
        raise ValueError(f"clusters need an NVIDIA CUDA device, not {device}")
    if torch.cuda.get_device_capability(device)[0] < 9:
        raise ValueError(f"clusters need sm_90 or newer, not {device}")


def get_cluster_capacity(device: torch.device, cluster_size: int) -> int:
    """How many CTAs of one an SM stay resident at once in clusters of
    ``cluster_size`` (a GPC's SMs left over by its clusters stay idle), also
    while the GPU's occupancy drains: a dependent placed as a previous kernel's
    CTAs leave (a PDL handoff, another stream's kernel finishing) gets its
    clusters one at a time, and a megakernel whose resident workers wait on
    unplaced ones never lets them in.

    Clusters of odd size take the count of the next even size,
    ``maxActiveClusters(c + c % 2)``, a lower bound on the clusters a
    work-conserving placer keeps co-resident in every release order, given
    that (1) a cluster lives in one GPC, (2) its CTA pairs take whole TPCs and
    an odd cluster's last CTA one SM of another, (3) a TPC is 2 SMs, (4) the
    placer places whenever a cluster fits and (5) each CTA takes an SM (with
    ``num_sm_multiplier`` > 1 several share one: unproven). Per GPC of T TPCs,
    clusters of 2m + 1 that leave no room touch at most m + 1 TPCs each and
    leave at most m whole ones free, so at least floor(T / (m + 1)) stay, the
    even size's count. The exact worst case is at most one cluster a GPC
    larger (2 on GB300 at size 3), which no driver query can tell. Even sizes
    compose from whole TPCs in any order: their empty-GPU count is reached.
    Measured on GB300 (152 SMs, ``clsweep``): clusters of 3 and 5 failed to
    co-reside at the driver's count in 267 and 258 of 300 handoffs; 7 and every
    even size never did.

    CuTe asks the same of the driver through cutlass-dsl, which Triton and
    Gluon launches do not need, for clusters of up to 16 CTAs
    (``runtime.cute.occupancy.get_max_active_clusters``).  The two size
    persistent grids with reserved SMs differently: CuTe keeps the clusters
    within the SMs the reserved ones leave, while ``cluster_workers`` also
    takes the reserved SMs off this capacity, because a megakernel's workers
    wait on one another, so each must be resident, and another kernel on a
    reserved SM may sit in a GPC's cluster slot."""
    if not 1 <= cluster_size <= MAX_CLUSTER_SIZE:
        raise ValueError(f"clusters of {cluster_size} (1 to {MAX_CLUSTER_SIZE})")
    index = torch.cuda.current_device() if device.index is None else device.index
    paired = cluster_size + cluster_size % 2 if cluster_size > 1 else 1
    return _cluster_capacity(index, paired) // paired * cluster_size


@functools.cache
def _cluster_capacity(index: int, cluster_size: int) -> int:
    """The CTAs clusters of ``cluster_size`` keep resident on an idle device
    ``index`` (``cuOccupancyMaxActiveClusters``)."""
    device = torch.device("cuda", index)
    cuda_driver = _cuda_driver()
    with _empty_function(device) as function:
        # All the shared memory a CTA may opt in to: one CTA an SM.
        properties = torch.cuda.get_device_properties(device)
        shared = properties.shared_memory_per_block_optin  # pyrefly: ignore [missing-attribute]
        error, clusters = cuda_driver.cuOccupancyMaxActiveClusters(
            function, _cluster_launch_config(cuda_driver, cluster_size, 128, shared)
        )
    if error != cuda_driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA cluster occupancy query failed: {error}")
    return int(clusters) * cluster_size


def _cluster_launch_config(
    cuda_driver: object, cluster_size: int, threads: int, shared: int
) -> object:
    """A launch configuration of one cluster of ``cluster_size`` CTAs."""
    config = cuda_driver.CUlaunchConfig()  # pyrefly: ignore [missing-attribute]
    config.gridDimX, config.gridDimY, config.gridDimZ = cluster_size, 1, 1
    config.blockDimX, config.blockDimY, config.blockDimZ = threads, 1, 1
    config.sharedMemBytes = shared
    attribute = cuda_driver.CUlaunchAttribute()  # pyrefly: ignore [missing-attribute]
    attribute.id = cuda_driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION  # pyrefly: ignore [missing-attribute]
    attribute.value.clusterDim.x = cluster_size
    attribute.value.clusterDim.y = 1
    attribute.value.clusterDim.z = 1
    config.attrs = [attribute]
    config.numAttrs = 1
    return config


def compile_only_launch_args(
    *args: object,
    _remote_copy_signal_slots_per_program: int = 0,
    _remote_barrier_signal_slots_per_program: int = 0,
    _remote_copy_scratch_specs: tuple[tuple[torch.Tensor, int], ...] = (),
    _persistent_state_specs: tuple[
        tuple[torch.Tensor, int, torch.dtype, bool], ...
    ] = (),
    **kwargs: object,
) -> tuple[tuple[object, ...], dict[str, object]]:
    """Return ``triton_kernel.run`` arguments for compiling without launching.

    The arguments ``default_launcher`` appends become empty tensors of the same
    dtypes, which is all compilation reads, and launcher-only options drop.
    """
    dtypes = [torch.int64] * (
        bool(_remote_copy_signal_slots_per_program)
        + bool(_remote_barrier_signal_slots_per_program)
    )
    dtypes += [like.dtype for like, _ in _remote_copy_scratch_specs]
    for _, _, dtype, symmetric in _persistent_state_specs:
        dtypes += [dtype, torch.int64] if symmetric else [dtype]
    kwargs = {name: value for name, value in kwargs.items() if not name.startswith("_")}
    if not dtypes:
        return args, kwargs
    # The specs' tensors name the device when every argument is a descriptor.
    likes = [like for like, _ in _remote_copy_scratch_specs]
    likes += [like for like, *_ in _persistent_state_specs]
    device = next(t.device for t in (*args, *likes) if isinstance(t, torch.Tensor))
    placeholders = [torch.empty(0, dtype=dtype, device=device) for dtype in dtypes]
    return (*args, *placeholders), kwargs


def _get_remote_copy_signal(
    triton_kernel: object,
    dst: torch.Tensor,
    process_group_name: str,
    required_slots: int,
) -> torch.Tensor:
    """Return compiler-owned completion slots from ``dst``'s signal pad."""
    import torch.distributed._symmetric_memory as symm_mem

    cache = vars(triton_kernel).setdefault("_helion_remote_copy_signal_cache", {})

    key = (id(dst), process_group_name)
    entry = cache.get(key)
    if entry is not None and entry[0]() is dst:
        signal_pad = entry[1]
    else:
        handle = symm_mem.rendezvous(
            dst,
            group=process_group_name,  # pyrefly: ignore[bad-argument-type]
        )
        signal_pad = handle.get_signal_pad(handle.rank, dtype=torch.int64)

        def remove_from_cache(_ref: object) -> None:
            cache.pop(key, None)

        cache[key] = (weakref.ref(dst, remove_from_cache), signal_pad)

    capacity = signal_pad.numel()
    if required_slots > capacity:
        raise RuntimeError(
            "Helion remote copies require "
            f"{required_slots} int64 completion slots, but the symmetric-memory "
            f"signal pad has capacity {capacity}. Increase the signal pad size "
            "before allocating symmetric tensors."
        )
    # Reserve from the end so Helion's slots do not overlap PyTorch's standard
    # low-offset signal-pad protocols.
    return signal_pad.narrow(0, capacity - required_slots, required_slots)


def _get_remote_barrier_signal(
    triton_kernel: object,
    process_group_name: str,
    required_slots: int,
) -> torch.Tensor:
    """Return compiler-owned peer-barrier counters from a group workspace."""
    import torch.distributed._symmetric_memory as symm_mem

    device = torch.device("cuda", torch.cuda.current_device())
    cache = vars(triton_kernel).setdefault("_helion_remote_barrier_signal_cache", {})
    key = (device, process_group_name)
    entry = cache.get(key)
    if entry is None:
        workspace = symm_mem.empty(1, dtype=torch.uint8, device=device)
        handle = symm_mem.rendezvous(
            workspace,
            group=process_group_name,  # pyrefly: ignore[bad-argument-type]
        )
        cache[key] = (workspace, handle)
    else:
        _, handle = entry
    signal_pad = handle.get_signal_pad(handle.rank, dtype=torch.int64)
    capacity = signal_pad.numel()
    if required_slots > capacity:
        raise RuntimeError(
            "Helion remote barriers require "
            f"{required_slots} int64 completion slots, but the symmetric-memory "
            f"signal pad has capacity {capacity}. Increase the signal pad size "
            "before launching the kernel."
        )
    return signal_pad.narrow(0, capacity - required_slots, required_slots)


# CUDA's per-thread default stream (``cudaStreamPerThread`` in
# ``driver_types.h``), which a program selects with
# ``torch.cuda.ExternalStream(2)``.
PER_THREAD_STREAM = 2


class _ThreadQueue:
    """The queue of one host thread on CUDA's per-thread default stream."""


class _ThreadQueues(threading.local):
    """``queue`` is an object of the host thread that reads it, and of no
    other thread, before or after it.  (``threading.get_ident()`` is a number
    that a thread started after this one has ended can get.)

    The object is of a class of this module, so that making it names no
    builtin: exported code inlines this module into a module that defines
    its kernel under the kernel's own name, which may be a builtin's.
    """

    def __init__(self) -> None:
        self.queue = _ThreadQueue()


_THREAD_QUEUES = _ThreadQueues()


def stream_queue(stream: int | None) -> object:
    """What launcher state kept per CUDA stream is keyed by, for the calling
    thread and the raw handle ``stream`` of its current stream (None where
    there is no stream).

    Such state (a workspace that one launch leaves for the next, a table
    that a launch reads, counters) rests on the stream's order: the device
    work of a launch runs behind the work of the launch before it.  A raw
    handle names one such queue, except that of CUDA's per-thread default
    stream, which is a queue of its own in every host thread: its key is
    the handle with an object of the thread.  A thread that starts after
    another has ended is another queue as well (the device may still be
    working through what the ended thread left), so the state of an ended
    thread is not handed on.  It stays in the caches keyed this way, as the
    state of a stream that a program no longer uses does: a cache with a
    limit drops it in its turn.
    """
    if stream != PER_THREAD_STREAM:
        return stream
    return (stream, _THREAD_QUEUES.queue)


def _get_remote_copy_scratch(
    triton_kernel: object,
    like: torch.Tensor,
    slot: int,
    required_numel: int,
) -> torch.Tensor:
    """Return stream-local global scratch for one computed DMA source."""
    if like.device.type != "cuda":
        raise RuntimeError("NVSHMEM remote-copy scratch requires a CUDA tensor")
    stream = torch.cuda.current_stream(like.device)
    cache = vars(triton_kernel).setdefault("_helion_remote_copy_scratch_cache", {})
    key = (like.device, like.dtype, stream_queue(stream.cuda_stream), slot)
    scratch = cache.get(key)
    if scratch is None or scratch.numel() < required_numel:
        scratch = torch.empty(
            required_numel,
            dtype=like.dtype,
            device=like.device,
        )
        cache[key] = scratch
    return scratch


# A bounded wait's record (``Settings.wait_deadline_s``): host-mapped pinned
# uint32 words, one record a device.  Words 0-7 take sgl-nvidia-mega's hop error
# record layout: [magic, kind, site, rank | peer << 8 | row << 16, epoch,
# elapsed ms, polled tag, deadline ms] (rank and peer 0xFF: the host knows its
# rank); word 8 arms it (the waits fault only while it is nonzero).
WAIT_RECORD_WORDS = 16
WAIT_RECORD_ARMED = 8
WAIT_RECORD_MAGIC = 0x48455252
WAIT_KIND_INBAND_POLL = 5
# Device index -> (host pointer, device pointer); records are never freed.
_wait_records: dict[int, tuple[int, int]] = {}
_wait_records_lock = threading.Lock()
# (device, state pointer, word) of peer states holding their device's record.
_bound_wait_records: set[tuple[torch.device, int, int]] = set()


def wait_record(device: torch.device | int | None = None) -> tuple[int, int]:
    """(host pointer, device pointer) of ``device``'s wait record, allocated and
    zeroed once a process (``cuMemHostAlloc``, portable and device-mapped) and
    never freed: the host reads it with ``ctypes`` and no CUDA call, so it
    stays readable after a timed-out wait traps.  Raises if CUDA cannot
    allocate it."""
    index = torch.cuda._get_device_index(device, optional=True)
    with _wait_records_lock:
        record = _wait_records.get(index)
        if record is not None:
            return record
        with torch.cuda.device(index):
            torch.cuda.init()
            torch.cuda.current_stream(index)  # the device's primary context
            cuda = ctypes.CDLL("libcuda.so.1")
            host = ctypes.c_void_p()
            # CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP
            result = cuda.cuMemHostAlloc(
                ctypes.byref(host), ctypes.c_size_t(4 * WAIT_RECORD_WORDS), 0x3
            )
            if result != 0 or not host.value:
                raise RuntimeError(f"cuMemHostAlloc of a wait record failed: {result}")
            ctypes.memset(host.value, 0, 4 * WAIT_RECORD_WORDS)
            device_ptr = ctypes.c_uint64()
            result = cuda.cuMemHostGetDevicePointer_v2(
                ctypes.byref(device_ptr), host, 0
            )
            if result != 0:
                raise RuntimeError(
                    f"cuMemHostGetDevicePointer of a wait record failed: {result}"
                )
        record = _wait_records[index] = (host.value, device_ptr.value)
        return record


def _bind_wait_record(state: torch.Tensor, word: int) -> None:
    """Store the address of the device's wait record in word ``word`` of a
    peer state, once (at its first launch, which runs eagerly)."""
    key = (state.device, state.data_ptr(), word)
    if key in _bound_wait_records:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Helion binds a bounded wait's record on first use; run the kernel "
            "once before CUDA graph capture"
        )
    _, device_ptr = wait_record(state.device)
    state.view(torch.int64)[word].fill_(device_ptr)
    _bound_wait_records.add(key)


def _get_persistent_state(
    triton_kernel: object,
    like: torch.Tensor,
    namespace: tuple[object, ...],
    slot: int,
    required_numel: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return stream-local compiler state retained across kernel launches."""
    if like.device.type != "cuda":
        raise RuntimeError("persistent Triton state requires a CUDA tensor")
    stream = torch.cuda.current_stream(like.device)
    cache = vars(triton_kernel).setdefault("_helion_persistent_state_cache", {})
    key = (like.device, dtype, stream_queue(stream.cuda_stream), namespace, slot)
    state = cache.get(key)
    if state is None or state.numel() < required_numel:
        state = torch.zeros(required_numel, dtype=dtype, device=like.device)
        cache[key] = state
    return state


def _get_process_group_state(
    triton_kernel: object,
    like: torch.Tensor,
    namespace: tuple[object, ...],
    slot: int,
    required_numel: int,
    dtype: torch.dtype,
    *,
    symmetric: bool,
    process_group_name: str,
    shares: tuple[int, ...] = (),
) -> tuple[object, ...]:
    """Return the kernel arguments of retained state shared by every stream.

    One epoch then covers the dispatch ticket and peer counters, so launches of
    one kernel must not overlap across streams. A symmetric state is followed by
    its per-rank base pointer table.
    """
    if like.device.type != "cuda":
        raise RuntimeError("persistent Triton state requires a CUDA tensor")
    cache = vars(triton_kernel).setdefault("_helion_persistent_state_cache", {})
    # The numel is part of the namespace, so a cached entry always fits.
    key = (like.device, dtype, process_group_name, namespace, slot)
    entry = cache.get(key)
    if entry is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Helion allocates distributed launch state on first use; run the "
                "kernel once before CUDA graph capture"
            )
        if symmetric:
            entry = _new_symmetric_state(
                like.device,
                (
                    triton_kernel.__name__,  # type: ignore[attr-defined]
                    namespace,
                    slot,
                    required_numel,
                    str(dtype),
                ),
                required_numel,
                dtype,
                process_group_name,
                shares,
            )
        else:
            entry = (torch.zeros(required_numel, dtype=dtype, device=like.device),)
        cache[key] = entry
    return entry[:2]


def _new_symmetric_state(
    device: torch.device,
    fingerprint: tuple[object, ...],
    numel: int,
    dtype: torch.dtype,
    process_group_name: str,
    shares: tuple[int, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, object]:
    """Allocate zeroed symmetric state once every rank agrees on the launch.

    ``shares``: the share of each tagged tensor this rank pushes; the ranks'
    shares must cover each tensor once.  Returns the state, its per-rank base
    pointer table followed by this rank, and the owning handle.
    """
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem
    from torch.distributed.distributed_c10d import _resolve_process_group

    group = _resolve_process_group(
        process_group_name  # pyrefly: ignore[bad-argument-type]
    )
    with torch.cuda.device(device):
        fingerprint = (*fingerprint, torch.cuda.get_device_capability(device))
        world = dist.get_world_size(group)
        gathered: list[object] = [None] * world
        dist.all_gather_object(gathered, (fingerprint, shares), group=group)
        entries = cast("list[tuple[object, tuple[int, ...]]]", gathered)
        fingerprints = [entry[0] for entry in entries]
        if any(other != fingerprint for other in fingerprints):
            raise RuntimeError(
                "Helion distributed kernels require the same launch on every "
                f"rank; got {fingerprints!r}"
            )
        for index in range(len(shares)):
            pushed = [entry[1][index] for entry in entries]
            if sorted(pushed) != list(range(world)):
                raise RuntimeError(
                    "Helion tagged peer transport needs each rank to push its own "
                    f"share of a tensor; the ranks push shares {pushed}, so some "
                    "ranks write the same part of every rank's copy."
                )
        state = symm_mem.empty(numel, dtype=dtype, device=device)
        state.zero_()
        # Zero before rendezvous, since peers may publish right after it.
        torch.cuda.current_stream(device).synchronize()
        handle = symm_mem.rendezvous(
            state,
            group=process_group_name,  # pyrefly: ignore[bad-argument-type]
        )
    ptrs = torch.tensor(
        [*handle.buffer_ptrs, handle.rank], dtype=torch.int64, device=device
    )
    return state, ptrs, handle


def _has_tensor_memory() -> bool:
    """Whether the current device has tensor memory (NVIDIA tcgen05 targets):
    elsewhere a cooperative grid's launch patches nothing
    (``_fit_tensor_memory``), so it takes neither the lock nor a compile
    lookup before its launch."""
    return (
        torch.version.hip is None
        and _cuda_available()
        and _device_has_tensor_memory(torch.cuda.current_device())
    )


# Once a process (it runs on every cooperative launch).
_cuda_available = functools.cache(torch.cuda.is_available)


@functools.cache
def _device_has_tensor_memory(device: int) -> bool:
    """Whether CUDA device ``device`` has tensor memory (``_has_tensor_memory``)."""
    # tcgen05: sm_100, sm_103 and sm_110, not sm_120 (consumer Blackwell).
    return 10 <= torch.cuda.get_device_capability(device)[0] < 12


def _tensor_memory_ctas(metadata: object) -> int | None:
    """The CTAs of a compiled kernel (its ``metadata``) an SM's tensor memory
    holds at once (None without tensor memory).  The occupancy queries count
    none, but a CTA allocates its columns (a power of two) at entry and holds
    them to its exit: one more resident CTA blocks in its allocation, while
    CTAs that wait on its work keep theirs."""
    columns = getattr(metadata, "tmem_size", None) or 0
    if not columns:
        return None
    # Triton's budget (``CompiledKernel._init_handles``): more on sm_107.
    budget = 576 if metadata.target.arch == 107 else TENSOR_MEMORY_COLUMNS  # type: ignore[attr-defined]
    return budget // columns


def _validate_resident_program_capacity(
    compiled_kernel: object,
    args: tuple[object, ...],
    *,
    required_programs: int,
    cluster_size: int = 1,
) -> None:
    """Reject a polling schedule whose required CTA cohort cannot be resident
    (in clusters of ``cluster_size``: a GPC's SMs left over by its clusters do
    not count), at the dynamic shared memory the launch takes (its packed
    metadata's: padded for tensor memory, ``_fit_tensor_memory``)."""
    tensor = next((arg for arg in args if isinstance(arg, torch.Tensor)), None)
    if tensor is not None and tensor.device.type != "cuda":
        raise RuntimeError("cross-loop residency checks require a CUDA tensor")
    # Without a bare tensor (all host tensor descriptors), the device Triton
    # launches on.
    device = (
        tensor.device
        if tensor is not None
        else torch.device("cuda", torch.cuda.current_device())
    )

    # The compiled warp count (a warp-specialized kernel's includes its
    # partitions').  Cache the exact driver result on the compiled
    # specialization because this wrapper is also called during graph capture.
    function = compiled_kernel.function  # type: ignore[attr-defined]
    num_warps, _, shared, *_ = compiled_kernel.packed_metadata  # type: ignore[attr-defined]
    cache = vars(compiled_kernel).setdefault(
        "_helion_resident_program_capacity_cache", {}
    )
    key = (device, num_warps, shared, cluster_size)
    capacity = cache.get(key)
    if capacity is None and _IS_HIP and cluster_size <= 1:
        # HIP has no cuda-bindings: ask libamdhip64's occupancy query of the
        # same runtime that loaded the kernel (Triton's resolver reports the
        # error, with the paths it tried, if the library cannot be located).
        # There are no thread block clusters on this target, so this branch
        # covers its launches.
        properties = torch.cuda.get_device_properties(device)
        # The CTA is num_warps wavefronts, 64 lanes each on CDNA: asking
        # about num_warps * 32 threads would overstate how many CTAs fit
        # and pass a spin schedule whose consumers outlive their producers.
        with torch.cuda.device(device):
            blocks_per_cu = _hip_occupancy_blocks(
                int(function), num_warps * int(properties.warp_size), shared
            )
        capacity = blocks_per_cu * int(properties.multi_processor_count)
        cache[key] = capacity
    if capacity is None:
        cuda_driver = _cuda_driver()
        if cluster_size > 1:
            with torch.cuda.device(device):
                error, clusters = cuda_driver.cuOccupancyMaxActiveClusters(
                    cuda_driver.CUfunction(int(function)),
                    _cluster_launch_config(
                        cuda_driver, cluster_size, num_warps * 32, shared
                    ),
                )
            if error != cuda_driver.CUresult.CUDA_SUCCESS:
                # E.g. a cluster size the device (a MIG slice) cannot launch.
                raise RuntimeError(
                    f"{CLUSTER_LAUNCH_REFUSED}the CUDA cluster occupancy query "
                    f"failed for cross-loop kernel: {error}"
                )
            capacity = int(clusters) * cluster_size
        else:
            with torch.cuda.device(device):
                error, blocks_per_sm = (
                    cuda_driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                        cuda_driver.CUfunction(int(function)),
                        num_warps * 32,
                        shared,
                    )
                )
            if error != cuda_driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(
                    f"CUDA occupancy query failed for cross-loop kernel: {error}"
                )
            properties = torch.cuda.get_device_properties(device)
            capacity = int(blocks_per_sm) * int(properties.multi_processor_count)
        cache[key] = capacity
    if cluster_size > 1 and capacity < cluster_size:
        raise RuntimeError(
            f"{CLUSTER_LAUNCH_REFUSED}no whole cluster of {cluster_size} CTAs fits "
            "at this launch's resources"
        )
    if required_programs > capacity:
        raise RuntimeError(
            "Cross-loop scheduling requires "
            f"{required_programs} concurrently resident programs, but this "
            f"kernel/device can residently execute only {capacity}. Choose a "
            "lower-resource configuration, a smaller ready prefix, or a "
            "root barrier."
        )
