"""The metadata-guarded, zero-marshalling relaunch of a compiled CuTe kernel.

:class:`CuteFastRelaunch` is the state the launcher builds for a launch's
metadata after a successful marshalled launch
(``launcher._cute_build_fast_relaunch`` probes the DSL's marshalled argument
slots): on a relaunch whose tensor
metadata, scalars, grid and block match, only the data pointers and the
stream are poked into the pre-packed C argument array before the compiled
entry point runs.  This module holds the relaunch state machine and its
guards (the one-call C++ tensor guard, the compiled metadata lambda, the
packed-argument copy), and :class:`FastRelaunchTable`, the bounded set of
states a kernel keeps, one per launch metadata; the probe itself stays with
the launcher because it reads the launcher's test seams.  Leaf module:
imports ``arg_signature``, ``capture_pdl_launch``, ``exchange_workspace``,
``stream_capture`` and the Triton launcher's ``PER_THREAD_STREAM``.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import functools
import logging
import math
import operator
import struct
import sys
import threading
from typing import TYPE_CHECKING
from typing import Any
from typing import NoReturn
from typing import cast
from weakref import WeakValueDictionary

import torch

from ..triton.launcher import PER_THREAD_STREAM
from .arg_signature import scalar_of_cache_value
from .capture_pdl_launch import side_launch_stream
from .exchange_workspace import new_exchange_workspace
from .stream_capture import stream_capturing

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence
    from types import ModuleType

    from .arg_signature import FastpathTensorGuard
    from .arg_signature import _CuteLastScalarArgGuard
    from .exchange_workspace import ExchangeWorkspaceArg
    from .host_wrappers.mma_dag import MmaDagAliasGuard

log: logging.Logger = logging.getLogger(__name__)

FASTPATH_MISS: tuple[bool, None] = (False, None)
# Lowest value the fast relaunch probe treats as a host heap address it may
# dereference. Python's mmap-backed allocator places ctypes cells above this on
# 64-bit Linux, the only platform the CUDA-only fast path runs on; by-value
# integers such as tensor extents stay below it. macOS arm64 user space sits
# entirely below this floor, so the probe never dereferences there.
HOST_CELL_ADDRESS_FLOOR = 1 << 40
# Streams a fast relaunch keeps an exchange workspace for; one more forgets
# them all (the current stream gets a new one on its next launch).
EXCHANGE_WORKSPACE_STREAM_LIMIT = 8
# The (context, stream) pairs a relaunch remembers as checked for the CTAs
# that wait for each other (``ExchangeWorkspaces.vouch``).
VOUCHED_STREAM_LIMIT = 64


class SharedExchangeWorkspaces:
    """The exchange workspaces that the relaunch states of one kernel object
    hold, by ``ExchangeWorkspaces._shared_key``, so that the states share
    them.  It refers to them weakly: a workspace lives as long as a state
    names it."""

    __slots__ = ("lock", "tensors")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.tensors: WeakValueDictionary[
            tuple[int, int, int, int, int], torch.Tensor
        ] = WeakValueDictionary()

    def held(self, key: tuple[int, int, int, int, int]) -> torch.Tensor | None:
        with self.lock:
            return self.tensors.get(key)

    def take(
        self, key: tuple[int, int, int, int, int], tensor: torch.Tensor
    ) -> torch.Tensor:
        """The workspace the states hold under ``key``; ``tensor``, which
        they hold from now on, where there is none."""
        with self.lock:
            return self.tensors.setdefault(key, tensor)


SHARED_EXCHANGE_WORKSPACES_ATTRIBUTE = "_helion_cute_relaunch_workspaces"


def shared_exchange_workspaces(cute_kernel: object) -> SharedExchangeWorkspaces:
    """The table through which the relaunch states of ``cute_kernel``
    share their exchange workspaces (``ExchangeWorkspaces``), kept on the
    kernel object.  It refers to tensors alone, and weakly: nothing of a
    compiled function, so ``launch_caches.drop_relaunch_state`` leaves it.
    One table a kernel: of two threads that build its first states at the
    same time, both get the one that reached the object first."""
    return vars(cute_kernel).setdefault(
        SHARED_EXCHANGE_WORKSPACES_ATTRIBUTE, SharedExchangeWorkspaces()
    )


class ExchangeWorkspaces:
    """The launcher-owned exchange workspaces of a fast relaunch.

    A kernel whose CTAs meet in a global workspace (the ``cute_mma_dag`` fixup
    split, tcgen05 split-K) takes the workspace's address as a host scalar.
    A workspace belongs to one (stream, capture): launches on two streams can
    run at the same time and must not share its counters, and a
    captured graph owns the workspace whose address it embeds
    (``launcher._mma_dag_fixup_workspace``).  The relaunch therefore serves
    eager launches only: on a capturing stream it misses, and the marshalled
    path gives the graph its workspace.  It keeps one workspace per stream,
    starting with the one of the launch it was built from (the marshalled
    path's for that stream; the one the kernel's other states hold for
    it, where they hold one), takes or makes one the first time it sees a
    stream, and writes the addresses into the scalars' slots whenever the
    stream changes.  A workspace it makes is another than the marshalled
    path's for that stream: each is used by that stream's launches only,
    one after the other.

    A stream is its raw handle here, and CUDA's per-thread default stream
    (``PER_THREAD_STREAM``: one handle, a queue of its own in every host
    thread) is not served: the relaunch misses on it, and the marshalled
    path keys its workspace by ``stream_queue``.

    A kernel object has a relaunch state per launch metadata
    (``FastRelaunchTable``), and metadata that differ in a stride, an
    alignment class or a scalar have workspaces of one geometry.  The
    states of a kernel therefore share their workspaces (``shared``, from
    ``shared_exchange_workspaces``): the states that name a stream hold
    one workspace of a geometry for it between them.  A state that is
    built from a launch on a stream for which the others already hold one
    takes theirs and leaves the launch's to the marshalled path
    (``adopted``: the first relaunch writes the addresses), and of two
    states that reach a stream at the same time one's allocation is
    dropped for the other's.  The launches of a stream run one after the
    other, so two states are no more two users of a workspace than two
    launches of one state.  The shared table holds no workspace alive, and
    a state holds no workspace but those of its streams.

    Starting over at
    ``EXCHANGE_WORKSPACE_STREAM_LIMIT`` drops workspaces whose streams may
    still have a launch in flight, which is sound for a handle of one
    queue: Torch's allocator keeps a dropped block for allocations on the
    same handle, whose work runs behind that launch.  Under the per-thread
    handle the block could go to another thread's queue
    (``stream_capture``).
    """

    __slots__ = (
        "adopted",
        "device",
        "device_index",
        "geometry",
        "residency",
        "resident",
        "shared",
        "slots",
        "streams",
        "vouched",
    )

    def __init__(
        self,
        *,
        args: tuple[ExchangeWorkspaceArg, ...],
        slots: tuple[tuple[int | None, object | None], ...],
        device_index: int,
        raw: int,
        resident: int = 0,
        shared: SharedExchangeWorkspaces | None = None,
    ) -> None:
        # Each workspace's bytes and the byte its one-time zeroing starts
        # at: what a new one of another stream is made by.  The tensors of
        # ``args`` are kept by the stream's entry below, or not at all.
        self.geometry = tuple((arg.tensor.numel(), arg.zero_from) for arg in args)
        self.device = args[0].tensor.device
        # The CTAs that wait for each other through the workspaces (0: the
        # launch has no such round), and the (context, stream) identities
        # their residency was checked for (``vouch``).
        self.resident = resident
        self.vouched: set[tuple[int, int]] = set()
        self.residency: ModuleType | None = None
        if resident:
            from . import cooperative_residency

            self.residency = cooperative_residency
        # Per workspace: its by-value slot of the argument array, or the
        # 8-byte cell its by-reference slot points at.
        self.slots = slots
        self.device_index = device_index
        # The workspaces of the kernel's states, this one's among them.
        self.shared = SharedExchangeWorkspaces() if shared is None else shared
        tensors = tuple(
            self.shared.take(self._shared_key(raw, index), arg.tensor)
            for index, arg in enumerate(args)
        )
        # Whether the states held other workspaces for the stream than the
        # launch this one is built from, whose addresses its slots hold
        # until a relaunch has written these (``CuteFastRelaunch``).
        self.adopted = any(
            tensor is not arg.tensor for tensor, arg in zip(tensors, args, strict=True)
        )
        # stream (its raw handle) -> (the stream's workspaces, their
        # addresses)
        self.streams: dict[int, tuple[tuple[torch.Tensor, ...], tuple[int, ...]]] = {
            raw: (tensors, tuple(int(tensor.data_ptr()) for tensor in tensors))
        }

    def capturing(self, raw: int) -> bool:
        """Whether the launch's stream, whose raw handle is ``raw``, is
        capturing a CUDA graph (``stream_capture.stream_capturing``: asked
        of the launch's device, and not of the default stream)."""
        return stream_capturing(self.device_index, raw)

    def vouch(self, raw: int) -> None:
        """See that a launch on stream ``raw``, which is current and not
        capturing, can hold the CTAs that wait for each other
        (``cooperative_residency.require_waiting_grid_residency``): checked
        once per context and stream, by their identities. A handle is not
        one: the default stream's is the same under a green context, on
        fewer SMs, and a destroyed stream's can come back as another's."""
        residency = cast("Any", self.residency)
        key = (residency.current_context_identity(), residency.stream_identity(raw))
        if key not in self.vouched:
            residency.require_waiting_grid_residency(raw, self.resident)
            if len(self.vouched) >= VOUCHED_STREAM_LIMIT:
                self.vouched.clear()
            self.vouched.add(key)

    def _shared_key(self, stream: int, index: int) -> tuple[int, int, int, int, int]:
        """What two states' workspaces have in common where one serves
        both: the device and stream, the workspace's place among the
        kernel's and its geometry."""
        return (self.device_index, stream, index, *self.geometry[index])

    def pointers(self, stream: int) -> tuple[int, ...]:
        """The workspace addresses of ``stream`` (its raw handle), which is
        current and not the per-thread default stream."""
        entry = self.streams.get(stream)
        if entry is None:
            # The new workspaces first: the launch's slots name the last
            # stream's until the caller has these, so a failed allocation
            # must leave that stream's workspaces alive.  One that another
            # state of the kernel holds for the stream is taken, not made;
            # one is made outside the table's lock, and dropped where
            # another state's has come first meanwhile.
            found = []
            for index, (nbytes, zero_from) in enumerate(self.geometry):
                key = self._shared_key(stream, index)
                tensor = self.shared.held(key)
                if tensor is None:
                    tensor = self.shared.take(
                        key, new_exchange_workspace(self.device, nbytes, zero_from)
                    )
                found.append(tensor)
            tensors = tuple(found)
            entry = (tensors, tuple(int(tensor.data_ptr()) for tensor in tensors))
            if len(self.streams) >= EXCHANGE_WORKSPACE_STREAM_LIMIT:
                self.streams.clear()
            self.streams[stream] = entry
        return entry[1]


class CuteFastRelaunch:
    """Metadata-guarded, zero-marshalling relaunch of a compiled cute kernel.

    The CuTe DSL's per-call path (schema/arg cache key construction plus
    ``generate_execution_args`` marshalling: ctypes storage allocation and
    pointer extraction, ~25-45us of Python) recomputes almost exactly the
    same values on every call — for a given compiled kernel only the tensor
    DATA POINTERS and the CUDA stream can change between calls once the
    tensor metadata (dtype/shape/stride/device), the scalars, the grid, and
    the block are pinned.  Real workloads allocate fresh output tensors on
    every call, so pointer-keyed caches miss constantly; for O(30us)
    memory-bound kernels the marshalling then starves the GPU.

    A launcher-owned exchange workspace is the one argument beyond those
    that follows the stream (``ExchangeWorkspaces``).

    This caches the marshalled ``exe_args`` once and per call only:

    1. checks metadata and compiled pointer alignment (no pointer equality),
    2. writes each tensor arg's ``data_ptr()`` into its probe-verified
       ``exe_args`` slot (tensor pointers marshal by value),
    3. refreshes the CUDA stream slot(s), and
    4. launches: a C-API ``JitExecutor`` is entered directly through its
       ``capi_func`` with a fastpath-owned copy of the packed ``void*``
       array it would build from ``exe_args`` on every call (the pointer
       and stream slots are written into that copy in steps 2-3), and the
       status that the entry leaves in the copy's own ``cuda_result`` cell
       is checked as ``run_compiled_program`` checks the executor's; any
       other executor still goes through ``run_compiled_program``.

    Slot discovery is probe-verified at build time: tensor slots by
    re-marshalling with per-tensor shifted pointers, stream slots by
    re-marshalling with a different stream handle (handling both by-value
    slots and by-reference ctypes cells).  Anything unexpected falls back
    to the full DSL call path.

    The current stream is sampled fresh on every call via
    ``torch._C._cuda_getCurrentRawStream`` (same primitive the Triton
    launcher uses), so CUDA-graph capture streams are honored.
    """

    __slots__ = (
        "adopted",
        "alias_guard",
        "alias_pick",
        "arg_count",
        "block",
        "by_ref_writers",
        "by_val_slots",
        "capi_func",
        "capture_contract",
        "compile_options",
        "constexpr_flags",
        "context",
        "cuda_error",
        "cuda_result",
        "cxx_check",
        "cxx_guards",
        "device_index",
        "exe_args",
        "executor",
        "grid",
        "keepalive",
        "last_raw",
        "lenient_masks",
        "lenient_wants",
        "lock",
        "packed_args",
        "pick_tensors",
        "pointer_indices",
        "pointer_masks",
        "pointer_wants",
        "pointer_writers",
        "pointer_slots",
        "raw_grid",
        "raw_kwargs",
        "relaunch",
        "scalar_fast",
        "scalar_guards",
        "tensor_guard",
        "tensor_guards",
        "tensor_slots",
        "workspaces",
        "wrapper_ready",
    )

    def __init__(
        self,
        *,
        executor: object,
        exe_args: list[object],
        tensor_guards: tuple[FastpathTensorGuard, ...],
        scalar_guards: tuple[_CuteLastScalarArgGuard, ...],
        constexpr_flags: tuple[bool, ...],
        tensor_slots: tuple[tuple[int, int | None, object | None], ...],
        by_ref_writers: list[object],
        by_val_slots: list[int],
        arg_count: int,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        compile_options: str | None,
        device_index: int,
        last_raw: int,
        keepalive: tuple[object, ...],
        capture_contract: bool = True,
        packed_launch: PackedLaunch | None = None,
        launch_lock: threading.Lock | None = None,
        alias_guard: MmaDagAliasGuard | None = None,
        cxx_guards: object | None = None,
        wrapper_ready: Callable[[tuple[int, ...]], bool] | None = None,
        context: int | None = None,
        workspaces: ExchangeWorkspaces | None = None,
    ) -> None:
        self.executor = executor
        # The CUDA context of the tensors' GPU, in which alone the launcher tries this
        # state: a launch from another one faults.
        self.context = context
        self.workspaces = workspaces
        # Whether the marshalled path would launch this metadata with other
        # pointer alignments (an alignment class per pointer, in
        # ``pointer_indices`` order) through a compiled wrapper that the
        # process holds with its C-API function, so that a state of its own
        # would cost a build only (``launcher._cute_relaunch_wrapper_ready``);
        # None: never (``FastRelaunchTable._try_lenient``).
        self.wrapper_ready = wrapper_ready
        # The alignment classes of better-aligned launches that this state
        # serves through its own wrapper as it serves its own, which its
        # table keeps it under (``FastRelaunchTable._adopt``).
        self.adopted: frozenset[tuple[int, ...]] = frozenset()
        # Whether the kernel's launches can enter the capture PDL guard
        # (``capture_pdl_launch.has_capture_contract``): the launcher's entry
        # skips that guard's preparation for every other kernel.  A state
        # built without the answer has the guard prepared.
        self.capture_contract = capture_contract
        self.alias_guard = alias_guard
        # One C++ check of every tensor's type / dtype / device / shape /
        # stride (``cxx_tensor_guards``); the Python guards decide when it
        # misses (it also pins requires_grad and the dispatch keys).
        self.cxx_guards = cxx_guards
        self.cxx_check: Callable[..., bool] | None = (
            None if cxx_guards is None else cast("Any", cxx_guards).check
        )
        self.pick_tensors = tuple_picker(tuple(g[0] for g in tensor_guards))
        # Scalars: an exact (type, value) match; the normalizing guard
        # decides otherwise (Sym* values, NaN).
        self.scalar_fast = tuple(
            (
                guard.index,
                SCALAR_TYPES[guard.scalar_kind],
                scalar_of_cache_value(guard.scalar_kind, guard.scalar_value),
            )
            for guard in scalar_guards
        )
        # The data pointers are gathered once, in ``tensor_slots`` order,
        # for the compiled alignment check, the alias guard and the patch.
        self.pointer_indices = tuple(index for index, _slot, _writer in tensor_slots)
        alignments = {g[0]: g[6] for g in tensor_guards}
        # The compiled schema's pointer alignment, exactly: a pointer serves
        # when ``pointer & mask == want`` (``alignment_test``).
        tests = [
            alignment_test(alignments.get(index)) for index in self.pointer_indices
        ]
        self.pointer_masks = tuple(mask for mask, _want in tests)
        self.pointer_wants = tuple(want for _mask, want in tests)
        # The test a pointer of at least the compiled alignment passes
        # (``pointer & mask == 0``), for a launch of a better-aligned pointer
        # whose own metadata has no state yet (``try_launch_lenient``): the
        # exact masks themselves when no pointer is compiled for less than 16
        # bytes, so that the two tests are one.
        lenient = tuple(
            min(16, alignment) - 1 if (alignment := alignments.get(index)) else 0
            for index in self.pointer_indices
        )
        self.lenient_masks = (
            self.pointer_masks if lenient == self.pointer_masks else lenient
        )
        self.lenient_wants = (0,) * len(lenient)
        # The by-reference cells and the by-value slots the pointers patch, as
        # two plain lists paired with the gathered pointers.
        self.pointer_writers = tuple(
            (position, writer)
            for position, (_index, _slot, writer) in enumerate(tensor_slots)
            if writer is not None
        )
        self.pointer_slots = tuple(
            (position, slot)
            for position, (_index, slot, writer) in enumerate(tensor_slots)
            if writer is None
        )
        self.alias_pick: Callable[[Sequence[int]], tuple[int, ...]] | None = None
        if alias_guard is not None and all(
            index in self.pointer_indices for index in alias_guard.indices
        ):
            self.alias_pick = tuple_picker(
                tuple(self.pointer_indices.index(i) for i in alias_guard.indices)
            )
        # The launch as the generated host code spells it (grid tuple and
        # keyword arguments), recorded by the entry after the first launch
        # so the relaunch compares them without normalizing.
        self.raw_grid: tuple[int, ...] | None = None
        self.raw_kwargs: dict[str, object] | None = None
        self.exe_args = exe_args
        self.tensor_guards = tensor_guards
        self.tensor_guard = compile_fastpath_tensor_guard(tensor_guards)
        self.scalar_guards = scalar_guards
        self.constexpr_flags = constexpr_flags
        self.tensor_slots = tensor_slots
        self.by_ref_writers = by_ref_writers
        self.by_val_slots = by_val_slots
        self.arg_count = arg_count
        self.grid = grid
        self.block = block
        self.compile_options = compile_options
        self.device_index = device_index
        # The slots name the workspaces of the launch the state is built
        # from.  Where the kernel's states already held others for that
        # stream, which the state takes (``ExchangeWorkspaces.adopted``), no
        # stream is the last one: the first relaunch writes the addresses.
        self.last_raw = (
            None if workspaces is not None and workspaces.adopted else last_raw
        )
        self.keepalive = keepalive
        self.lock = threading.Lock()
        if packed_launch is None:
            # ``run_compiled_program`` uses the executor's status cell, which all threads
            # share in CuTe DSL 4.8.1, as the launcher's other launches do
            # (``CompiledCuteLauncher.__call__``).
            self.lock = launch_lock or self.lock
            self.packed_args = None
            self.capi_func = None
            self.cuda_result = None
            self.cuda_error = None
        else:
            self.packed_args = packed_launch.packed_args
            self.capi_func = packed_launch.capi_func
            self.cuda_result = packed_launch.cuda_result
            self.cuda_error = packed_launch.cuda_error
        # What ``launch`` runs, called with the state: this launch's own
        # straight-line code where its shape allows (``compile_relaunch``),
        # else the general method.  A plain function, and one that does not
        # hold the state: a bound method here, or the state among the
        # generated function's globals, would be a reference cycle, and
        # dropping the state (``launch_caches.drop_relaunch_state``) would
        # leave its executor to the cyclic collector.
        self.relaunch: Callable[
            [CuteFastRelaunch, tuple[object, ...]], tuple[bool, object]
        ] = compile_relaunch(self) or CuteFastRelaunch.launch_general

    def try_launch(
        self,
        args: tuple[object, ...],
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        compile_options: str | None,
    ) -> tuple[bool, object]:
        if (
            len(args) != self.arg_count
            or grid != self.grid
            or block != self.block
            or compile_options != self.compile_options
        ):
            return FASTPATH_MISS
        return self.relaunch(self, args)

    def try_launch_lenient(
        self,
        args: tuple[object, ...],
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        compile_options: str | None,
    ) -> tuple[bool, object]:
        """``try_launch`` that takes a pointer of at least each compiled
        alignment, not only of exactly it: a state compiled for an
        under-aligned pointer also launches a better-aligned one, through its
        own wrapper, which is correct for it (the marshalled path would pick
        the better-aligned pointer's wrapper).  For a launch whose own
        metadata has no state yet (``FastRelaunchTable.try_launch``, which
        asks only a state compiled for an under-aligned pointer: for any
        other the two tests are one)."""
        if (
            len(args) != self.arg_count
            or grid != self.grid
            or block != self.block
            or compile_options != self.compile_options
        ):
            return FASTPATH_MISS
        return self.launch_general(args, None, True)

    def try_launch_raw(
        self,
        args: tuple[object, ...],
        grid: tuple[int, ...],
        kwargs: dict[str, object],
    ) -> tuple[bool, object]:
        """``try_launch`` on the launch as the host code spells it (before
        the entry normalizes grid, block and options)."""
        if (
            grid != self.raw_grid
            or kwargs != self.raw_kwargs
            or len(args) != self.arg_count
        ):
            return FASTPATH_MISS
        return self.relaunch(self, args)

    def launch(self, args: tuple[object, ...]) -> tuple[bool, object]:
        """Guards, then the relaunch, for a launch whose grid / block /
        options and argument count already matched."""
        return self.relaunch(self, args)

    def launch_general(
        self,
        args: tuple[object, ...],
        guarded: bool | None = None,
        lenient: bool = False,
    ) -> tuple[bool, object]:
        """``launch`` for every shape of launch, read from the state at each
        call (``relaunch`` is this method, or the code that
        ``compile_relaunch`` writes for one shape).  ``guarded`` is the C++
        guard's answer for ``args`` where the caller has asked it, so that a
        launch asks it once; ``lenient``: the pointer test of
        ``try_launch_lenient``."""
        # One C++ check of every tensor (``cxx_tensor_guards``); when it
        # is absent or misses (a negative view misses it, unless the caller
        # excluded the Negative dispatch key, under which eager PyTorch reads
        # the raw storage too; it is absent for a relaunch built while the key
        # was included), the compiled metadata guard (dtype, shape,
        # stride, device, not a negative view, compiled pointer alignment)
        # decides.
        if guarded is None:
            cxx_check = self.cxx_check
            guarded = cxx_check is not None and cxx_check(*self.pick_tensors(args))
        if not guarded and not self.tensor_guard(args):
            return FASTPATH_MISS
        for position, (index, kind, value) in enumerate(self.scalar_fast):
            arg = args[index]
            if (
                type(arg) is not kind
                or arg != value
                # -0.0 == 0.0, but a float travels by value and is pinned in
                # the argument array: the sign of a zero must match too.
                or (
                    kind is float
                    and arg == 0.0
                    and math.copysign(1.0, arg)
                    != math.copysign(1.0, cast("float", value))
                )
            ) and not self.scalar_guards[position].matches(args, self.constexpr_flags):
                return FASTPATH_MISS
        # (No ``typing.cast`` on this path: it is a Python call per use, and
        # the pointer gather and the slot pokes run once per tensor.)
        pointers = [
            args[index].data_ptr()  # pyrefly: ignore[missing-attribute]
            for index in self.pointer_indices
        ]
        # The compiled schema's pointer alignment (no pointer equality), or
        # the alignment classes of a launch this state adopted.
        if any(
            map(
                operator.ne,
                map(
                    operator.and_,
                    pointers,
                    self.lenient_masks if lenient else self.pointer_masks,
                ),
                self.lenient_wants if lenient else self.pointer_wants,
            )
        ) and (
            lenient
            or not self.adopted
            or tuple(_ALIGNMENT_CLASS[pointer & 15] for pointer in pointers)
            not in self.adopted
        ):
            return FASTPATH_MISS
        if self.alias_guard is not None:
            if self.alias_pick is not None:
                self.alias_guard.check_begins(self.alias_pick(pointers))
            else:
                self.alias_guard.check(args)
        raw = torch._C._cuda_getCurrentRawStream(self.device_index)
        workspaces = self.workspaces
        if workspaces is not None:
            # A workspace belongs to one (stream, capture): a launch on a
            # capturing stream is the marshalled path's, and so is one on
            # the per-thread default stream (``ExchangeWorkspaces``).
            if raw == PER_THREAD_STREAM or workspaces.capturing(raw):
                return FASTPATH_MISS
            if workspaces.resident:
                workspaces.vouch(raw)
        if self.capture_contract:
            # A detached launch of a captured graph goes to its side stream
            # (``capture_pdl_launch.PendingCaptureLaunch.enqueuing``). It is
            # captured, so a kernel with workspaces has left above.
            side = side_launch_stream()
            if side is not None:
                raw = side
        with self.lock:
            # The slots are poked in the pre-packed C array of a CuTe DSL
            # ``JitExecutor``; an executor that is not one (test doubles,
            # profiling wrappers) has no such array and keeps packing
            # ``exe_args`` itself through ``run_compiled_program``.
            packed_args = self.packed_args
            slots: Any = self.exe_args if packed_args is None else packed_args
            for position, writer in self.pointer_writers:
                writer.value = pointers[position]  # pyrefly: ignore[missing-attribute]
            for position, slot in self.pointer_slots:
                slots[slot] = pointers[position]
            if raw != self.last_raw:
                if workspaces is not None:
                    for (slot, writer), pointer in zip(
                        workspaces.slots, workspaces.pointers(raw), strict=True
                    ):
                        if writer is None:
                            slots[slot] = pointer
                        else:
                            writer.value = pointer  # pyrefly: ignore[missing-attribute]
                for stream_writer in self.by_ref_writers:
                    stream_writer.value = raw  # pyrefly: ignore[missing-attribute]
                for stream_slot in self.by_val_slots:
                    slots[stream_slot] = raw
                self.last_raw = raw
            if packed_args is None:
                return (
                    True,
                    cast("Any", self.executor).run_compiled_program(self.exe_args),
                )
            capi_func: Any = self.capi_func
            try:
                capi_func(packed_args)
            except Exception as error:
                raise_direct_launch_crash(error)
            cuda_result: Any = self.cuda_result
            if cuda_result is None:
                return (True, None)
            error_code = cuda_result.value
            if error_code == 0:
                return (True, 0)
            raise cast("Any", self.cuda_error)(error_code)


class FastRelaunchTable:
    """The fast relaunch states of one kernel object, one per launch metadata.

    A :class:`CuteFastRelaunch` pins the metadata of the launch it was built
    from (tensor dtypes, devices, sizes, strides and compiled pointer
    alignments; scalar values; grid, block and compile options), and its
    guards refuse any other.  A kernel object launched at several shapes (one
    binding serving every size of a bucket, a generated module shared by
    several bindings) therefore needs a state per metadata.  The kernel's
    ``FASTPATH_ATTRIBUTE`` names the state that served last, which the
    launcher's entry tries first; when it misses, the launcher computes the
    launch's ``launch_key`` once, asks the one state kept under it here
    (``try_launch``), which decides by all its own guards, and the state
    that serves becomes the kernel's current state.

    The policy, in three rules and no clock:

    * the kernel's first launch builds its state at once (the launcher does
      that before there is a table).  Any other metadata gets its state once
      its marshalled launches weigh ``BUILD_AFTER``, or ``BUILD_AFTER_JIT``
      when the build would JIT the compiled wrapper's C-API twin (a wrapper
      that bakes its layout is compiled per shape, and its twin costs tens of
      milliseconds).  A launch on the full marshalled path weighs
      ``FULL_LAUNCH``, one that the last-launch entry serves (the same
      tensors again, a cheaper launch, so a build takes more of them to pay
      back) ``REPEAT_LAUNCH``.  Launches are counted per key, for at most
      ``COUNTS`` keys, the least recently launched forgotten first; a build
      starts its key's count over.  The counts are kept by the key's hash:
      a key holds some forty small objects, and freeing the least recently
      launched one, long out of the CPU's caches, at every marshalled launch
      of never-repeating metadata cost several microseconds.  Two keys of
      one hash share a count, which can move a build but not decide a
      launch, as states are kept under their keys; keys that differ only in
      a scalar of -1 and -2 are such keys (``hash(-1) == hash(-2)``);
    * at most ``limit`` states are kept.  One more evicts the oldest state
      that is not the kernel's current one, passing once over a state that
      has served through the table since an eviction last looked at it
      (second chance);
    * a state evicted before it served a launch, or a build that failed,
      counts toward ``PAUSE_AFTER``; reaching it pauses building (and
      counting) for ``PAUSE_LAUNCHES`` launches of metadata without a state
      (marshalled, or served by the lenient fallback), twice as many
      for each pause since a new state last served its first launch, up to
      ``2 ** PAUSE_DOUBLINGS`` times.  The pause answers for the states the
      table keeps when it begins: their evictions do not count toward the
      next one.  The states keep serving meanwhile, and building resumes
      after it, so a workload that shifts gets its states within its own
      counts of launches.

    A launch whose metadata has no state may be served by the current state
    when that was compiled for an under-aligned pointer and the launch's
    pointers are better aligned (``_try_lenient``), through that state's
    own wrapper, as the kernel's one state served it before there was a
    table.  Unless the wrapper that the marshalled path would launch the
    metadata through is loaded with its C-API function, the state adopts
    the metadata (``_adopt``): it takes those launches on its own relaunch
    from then on, and the table keeps it under their key too, so that no
    other state is built for them while it does.  Otherwise the launches
    count toward a state of their own, which serves them once built.

    A new state is kept, not made current: the launch it first serves finds
    it through ``try_launch``, which marks it as having served.  Lookups read
    ``slots`` without the lock; the bookkeeping changes it under the lock.
    The table's keys hold no tensor: they are metadata (dtypes, devices,
    sizes, strides, alignment classes, scalars, grid, block and options).
    The states hold the compiled code, and those of a kernel with
    launcher-owned exchange workspaces hold these too
    (``ExchangeWorkspaces``: device memory): for each stream a state
    names, one workspace of its geometry, which the states of that
    geometry share.  So such a kernel keeps the workspaces of as many
    geometries alive as its states have, up to ``limit``, each for at most
    ``EXCHANGE_WORKSPACE_STREAM_LIMIT`` streams a state, where the
    marshalled path's caches keep eight workspaces.
    """

    __slots__ = (
        "building",
        "counts",
        "limit",
        "lock",
        "pause",
        "pauses",
        "slots",
        "unserved",
    )

    # The weight of a launch on the full marshalled path and of one that the
    # last-launch entry serves, and the weights of a metadata's marshalled
    # launches that build its state, or one whose build JITs a C-API twin:
    # at least 68 full-path launches or 269 of the same tensors, and 1536
    # full-path launches for a twin.  A model with per-layer KV caches
    # launches a prefill shape once per layer on the full path, so at
    # exactly 68 layers each prefill shape builds a state that never serves:
    # a CPU model of a serving loop pauses building 2-7 times there, and
    # never at 12, 16, 24, 32, 48, 60, 64, 72, 80 or 96 layers (at a count
    # of 64, a 64-layer model paused).  A build costs 1-2 ms where it runs
    # (0.6-1.2 ms timed alone), as much as 15-25 launches of the paged
    # attention kernel on the full path through a TVM-FFI wrapper, and 60-70
    # launches that the last-launch entry serves (17-26 us for a tiny kernel
    # and the paged one through TVM-FFI, the cheapest marshalled launches
    # measured); a twin about 30 ms, as much as 750 full-path launches of a
    # small kernel whose wrapper bakes its layout.  So a metadata launched
    # just more than its count costs at most about 1.6x of what it did
    # before there was a table, launcher only, and 1.4x through the kernel's
    # wrapper, on every marshalled path measured (smaller counts left the
    # paged kernel's same-tensor launches at 1.65x for 3/1/192 and 2.1x for
    # 2/1/48, and a twin at 1.8x for 1024 launches).  A better-aligned
    # metadata that the lenient fallback serves while it counts toward a
    # state of its own (only when the wrapper it would get is loaded with
    # its C-API function, or the marshalled path launched the metadata
    # before; otherwise it is adopted at once and costs what it did) costs
    # about 2.2x per launch, launcher only, until its state is built (about
    # 3x over its count, the build included) or it is adopted at the
    # threshold; once both alignment classes have states, alternating them
    # costs about 1.85x (a small kernel's launches through C-API).
    FULL_LAUNCH = 4
    REPEAT_LAUNCH = 1
    BUILD_AFTER = 272
    BUILD_AFTER_JIT = 6144
    # The keys whose launches the table counts: a metadata keeps its count
    # while up to 255 others are launched between two of its launches, four
    # times the 64 states, so a recurring set as large as the table keeps
    # its counts among as many never-repeating metadata three times over.
    COUNTS = 256
    # States evicted unserved (or builds that failed) that pause building: a
    # quarter of the 64 states, so a table that churns stops after 79 such
    # builds (the 63 that fill it and 16 more).  The launches of metadata
    # without a state that a first pause lasts (marshalled ones, and those
    # that the lenient fallback serves): about 60 metadata of the full-path
    # count, which keeps a churning workload's builds to 79 per 4096 + 79 x
    # 68 launches or fewer.  The doublings of a pause that follows pauses
    # with no new state serving in between: at most 65,536 launches, about
    # 2-12 s of the paged kernel's marshalled ones, the longest that a
    # workload which shifts after churn waits before it builds again.
    PAUSE_AFTER = 16
    PAUSE_LAUNCHES = 4096
    PAUSE_DOUBLINGS = 4

    def __init__(self, limit: int, key: object | None, state: CuteFastRelaunch) -> None:
        """A table of at most ``limit`` states that starts with the kernel's
        first, ``state`` (kept under ``key`` unless that is None), which
        serves as its current state from the start."""
        assert limit >= 2, limit
        self.limit = limit
        self.lock = threading.Lock()
        # Launch key -> its state, the next eviction candidate first.
        self.slots: dict[object, _Slot] = {}
        if key is not None:
            self.slots[key] = _Slot(state, served=True)
        # A launch key's hash -> the weight of the key's marshalled launches
        # since its last build, the least recently launched first.
        self.counts: dict[int, int] = {}
        # Launch keys whose state is being built.
        self.building: set[object] = set()
        # States evicted before they served, and failed builds, since the
        # last pause.
        self.unserved = 0
        # Marshalled launches the pause still lasts (0: building), and the
        # pauses since a new state last served its first launch.
        self.pause = 0
        self.pauses = 0

    @property
    def states(self) -> tuple[CuteFastRelaunch, ...]:
        """The states, the next eviction candidate first (a state kept under
        the keys it adopted too, once)."""
        return tuple(dict.fromkeys(slot.state for slot in self.slots.values()))

    def try_launch(
        self,
        current: object,
        key: object,
        args: tuple[object, ...],
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        compile_options: str | None,
        context: int | None = None,
    ) -> tuple[bool, object, CuteFastRelaunch | None]:
        """``CuteFastRelaunch.try_launch`` of the state kept under ``key``,
        unless it is ``current`` (which the launcher tried) or of another CUDA
        context than ``context``: the hit, its result, and the state that
        launched.  With no state under ``key``, ``current`` may launch it
        leniently (``_try_lenient``)."""
        slot = self.slots.get(key)
        if slot is None:
            if getattr(current, "context", None) != context:
                return TABLE_MISS
            return self._try_lenient(current, key, args, grid, block, compile_options)
        if slot.state is current or slot.state.context != context:
            return TABLE_MISS
        hit, result = slot.state.try_launch(args, grid, block, compile_options)
        if not hit:
            return TABLE_MISS
        if not slot.served:
            self._first_service(slot)
        slot.referenced = True
        return True, result, slot.state

    def _try_lenient(
        self,
        current: object,
        key: object,
        args: tuple[object, ...],
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        compile_options: str | None,
    ) -> tuple[bool, object, CuteFastRelaunch | None]:
        """A launch whose metadata has no state: ``current``, when it was
        compiled for an under-aligned pointer, launches it if every pointer
        has at least the compiled alignment
        (``CuteFastRelaunch.try_launch_lenient``), as the kernel's one state
        did before there was a table.

        The first such launch of the metadata (no count of it), and each one
        that brings its count to ``BUILD_AFTER`` or past it, ask whether a
        state of its own would cost a build only: whether the wrapper that
        the marshalled path would launch it through is loaded with its C-API
        function (``CuteFastRelaunch.wrapper_ready``).  If not, ``current``
        adopts the metadata (``_adopt``), as the kernel's one state took it
        before there was a table, and no wrapper is compiled, loaded or
        JITed for it.  If so, the launches count toward the metadata's state
        like ones that the last-launch entry serves (``REPEAT_LAUNCH``), and
        those from the threshold on go to the marshalled path, whose launch
        the build needs: one that it cannot build from (under CUDA-graph
        capture, or with another thread's last-launch entry) leaves the
        count past the threshold, and the next one tries again.  Neither is
        asked during a pause, whose launches the pause counts."""
        if current.__class__ is not CuteFastRelaunch:
            return TABLE_MISS
        state = cast("CuteFastRelaunch", current)
        if state.lenient_masks is state.pointer_masks:
            return TABLE_MISS
        weight = self.REPEAT_LAUNCH
        count = self.counts.get(hash(key), 0) + weight
        classes = None
        if not self.pause:
            # (A wrapper that is ready needs no C-API twin JIT, so
            # ``BUILD_AFTER_JIT`` does not apply.)
            due = count >= self.BUILD_AFTER
            if due or count == weight:
                if len(args) != state.arg_count:
                    return TABLE_MISS
                # (An argument that is no tensor is refused by the guards.)
                classes = tuple(
                    _ALIGNMENT_CLASS[arg.data_ptr() & 15]
                    if isinstance(arg := args[index], torch.Tensor)
                    else 0
                    for index in state.pointer_indices
                )
                ready = state.wrapper_ready
                if ready is not None and ready(classes):
                    if due:
                        return TABLE_MISS
                    classes = None
        hit, result = state.try_launch_lenient(args, grid, block, compile_options)
        if not hit:
            return TABLE_MISS
        if classes is None:
            self.count(key, weight)
        else:
            self._adopt(key, state, classes)
        return True, result, state

    def _adopt(
        self, key: object, state: CuteFastRelaunch, classes: tuple[int, ...]
    ) -> None:
        """``state``, the kernel's current one, takes the launches of
        metadata ``key``, whose pointers have the alignment ``classes``, on
        its own relaunch (``CuteFastRelaunch.adopted``), and the table keeps
        it under ``key`` too: a lookup from another current state finds it,
        and no state is built for ``key`` while that slot stays.  The slot
        counts as having served; evicting it gives the launches up
        (``_evict``)."""
        with self.lock:
            self.counts.pop(hash(key), None)
            if key in self.slots or key in self.building:
                return
            while len(self.slots) >= self.limit:
                self._evict(state)
            self.slots[key] = _Slot(state, served=True, adopted=classes)
            state.adopted = state.adopted | {classes}

    def count(self, key: object, weight: int) -> int:
        """Count a marshalled launch of metadata ``key`` that weighs
        ``weight`` (``FULL_LAUNCH`` or ``REPEAT_LAUNCH``): the weight of its
        launches since its last build, or 0 while building is paused."""
        with self.lock:
            if self.pause:
                self.pause -= 1
                return 0
            counts = self.counts
            digest = hash(key)
            count = counts.pop(digest, 0) + weight
            counts[digest] = count
            if len(counts) > self.COUNTS:
                del counts[next(iter(counts))]
            return count

    def claim(self, key: object) -> bool:
        """Start the build of the state of metadata ``key``, whose count
        starts over: False when it has a state or another thread is building
        one."""
        with self.lock:
            self.counts.pop(hash(key), None)
            if key in self.slots or key in self.building:
                return False
            self.building.add(key)
            return True

    def settle(
        self, key: object, state: CuteFastRelaunch | None, current: object
    ) -> None:
        """End the build that ``claim`` started: keep ``state`` under
        ``key``, evicting a state first when ``limit`` are kept (never the
        kernel's ``current`` state); None for a build that failed or
        raised."""
        with self.lock:
            self.building.discard(key)
            if state is None:
                self._unserved()
                return
            pauses = self.pauses
            while len(self.slots) >= self.limit:
                self._evict(current)
            slot = self.slots[key] = _Slot(state)
            # (A pause that this eviction began answers for the new state.)
            slot.counted = self.pauses != pauses

    def _evict(self, current: object) -> None:
        """Under the lock: evict the oldest state that is not ``current``
        and has not served since an eviction last passed over it (a state
        that has goes behind the others).  A key that a state adopted
        counts as a state of its own, ``current``'s too: evicting it gives
        its launches up (``_adopt``).  A lookup marks a slot ``referenced``
        without the lock, so another thread's hits can mark every candidate
        again between the two passes: the second evicts the oldest candidate
        whatever its mark."""
        slots = self.slots
        for second in (False, True):
            for key, slot in list(slots.items()):
                if slot.state is current and slot.adopted is None:
                    continue
                if slot.referenced and not second:
                    slot.referenced = False
                    del slots[key]
                    slots[key] = slot
                    continue
                del slots[key]
                if slot.adopted is not None:
                    slot.state.adopted = slot.state.adopted - {slot.adopted}
                elif not slot.served and not slot.counted:
                    self._unserved()
                return
        # (A limit of at least two leaves a key that is not the current
        # state's own.)
        raise AssertionError("no state to evict")

    def _first_service(self, slot: _Slot) -> None:
        """A state serves its first launch: a pause after this one waits the
        first pause's launches again."""
        with self.lock:
            if not slot.served:
                slot.served = True
                self.pauses = 0

    def _unserved(self) -> None:
        """Under the lock: count a state evicted unserved or a failed build;
        pause building at ``PAUSE_AFTER`` of them."""
        self.unserved += 1
        if self.unserved >= self.PAUSE_AFTER:
            self.unserved = 0
            self.pause = self.PAUSE_LAUNCHES << min(self.pauses, self.PAUSE_DOUBLINGS)
            self.pauses += 1
            # The pause answers for the states kept now as well: evicted
            # unserved after it, they do not start the next one.
            for slot in self.slots.values():
                slot.counted = True


TABLE_MISS: tuple[bool, None, None] = (False, None, None)


class _Slot:
    """A state in its kernel's table, with what the table knows of it."""

    __slots__ = ("adopted", "counted", "referenced", "served", "state")

    def __init__(
        self,
        state: CuteFastRelaunch,
        *,
        served: bool = False,
        adopted: tuple[int, ...] | None = None,
    ) -> None:
        self.state = state
        # The alignment classes of the key's launches, when ``state`` was
        # built for another key and adopted this one
        # (``FastRelaunchTable._adopt``).
        self.adopted = adopted
        # Whether the state has served a launch, and whether it has served
        # one through the table since an eviction last passed over it.
        self.served = served
        self.referenced = False
        # Whether a pause began while the table kept the state, which then
        # answers for its eviction unserved (``FastRelaunchTable._unserved``).
        self.counted = False


# The alignment ``arg_signature.pointer_alignment`` proves of a pointer (its
# lowest set bit, at most 16 bytes), by the pointer's four low bits.
_ALIGNMENT_CLASS = tuple(16 if bits == 0 else bits & -bits for bits in range(16))
_tensor_metadata = operator.attrgetter("dtype", "device", "shape")


def launch_key(
    args: tuple[object, ...],
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    compile_options: str | None,
) -> tuple[object, ...] | None:
    """The key of a launch's metadata in its kernel's table: the metadata
    that a state built for the launch pins, the pointers aside.  The grid,
    block and compile options as the launcher normalizes them; the argument
    count (the key's length); each tensor's dtype, device, sizes, strides
    and the alignment class of its pointer, which selects the compiled
    wrapper; each other argument's exact type and value, a float by its bits
    where equal values differ (``0.0`` and ``-0.0``, NaNs), so ``True`` and
    ``1`` are two keys, as are ``0.0`` and ``-0.0``.  Equal keys are equal
    metadata; a state found by its key still decides by its own guards
    (which also refuse a lazily negated view, as the marshalled path does).
    None for an argument that cannot be hashed (which the marshalled path
    refuses, or a ``Sym*`` scalar): such a launch goes without the table."""
    key = (
        grid,
        block,
        compile_options,
        *[
            (
                _tensor_metadata(arg),
                arg.stride(),
                _ALIGNMENT_CLASS[arg.data_ptr() & 15],
            )
            if isinstance(arg, torch.Tensor)
            else (
                arg.__class__,
                arg
                if not isinstance(arg, float) or (arg == arg and arg)
                else struct.pack("<d", arg),
            )
            for arg in args
        ],
    )
    try:
        hash(key)
    except TypeError:
        return None
    return key


def compile_relaunch(
    state: CuteFastRelaunch,
) -> Callable[[CuteFastRelaunch, tuple[object, ...]], tuple[bool, object]] | None:
    """``CuteFastRelaunch.launch_general`` as straight-line code for the
    launch that ``state`` serves at every call: tensors that the C++ guard
    accepts, scalars equal to the pinned ones, pointers poked into the
    packed arguments of a C-API entry.  None for a state without the C++
    guard or the packed arguments, or with an alias guard or exchange
    workspaces (``ExchangeWorkspaces``: the code below knows the pointers
    and the stream alone, and would relaunch on a second stream, or under a
    capture, with the first stream's workspace): those take the general
    method.  The function takes the state as its first argument and
    holds none of it but what the state itself holds (its lock, cells and
    entry), so the two form no cycle.

    The general method reads the launch's shape from the state at each
    call: a loop over the scalars, the pointers gathered into a list and
    tested through ``map``, a loop over the writers, an attribute of the
    state per step.  For a memory-bound kernel of tens of microseconds that
    is host time the device waits for.  Here the same steps are written out
    for this state's tensors and scalars, in the general method's order and
    with its answers: an argument that the C++ guard or a scalar's exact
    comparison does not accept goes to the general method with the C++
    guard's answer, and that method decides as before (the Python metadata
    guard, a scalar's normalizing guard).  What a test or a caller may
    replace after construction is still read at the call:
    ``state.cxx_check`` and the stream accessor of ``torch._C``.
    """
    if (
        state.cxx_check is None
        or state.packed_args is None
        or state.alias_guard is not None
        or state.workspaces is not None
    ):
        return None
    namespace: dict[str, object] = {
        "general": CuteFastRelaunch.launch_general,
        "pick": state.pick_tensors,
        "miss": FASTPATH_MISS,
        "torch": torch,
        "device_index": state.device_index,
        "lock": state.lock,
        "packed": state.packed_args,
        "capi": state.capi_func,
        "result": state.cuda_result,
        "cuda_error": state.cuda_error,
        "crash": raise_direct_launch_crash,
        "copysign": math.copysign,
        "hit_none": (True, None),
        "hit_zero": (True, 0),
    }
    lines = [
        "def relaunch(state, args):",
        "    cxx_check = state.cxx_check",
        "    if cxx_check is None or not cxx_check(*pick(args)):",
        "        return general(state, args, False)",
    ]
    for position, (index, kind, value) in enumerate(state.scalar_fast):
        namespace[f"kind{position}"] = kind
        namespace[f"value{position}"] = value
        test = (
            f"type(scalar := args[{index}]) is not kind{position}"
            f" or scalar != value{position}"
        )
        if kind is float and value == 0.0:
            # -0.0 == 0.0, but a float travels by value and is pinned in the
            # argument array: the sign of a zero must match too.
            namespace[f"sign{position}"] = math.copysign(1.0, cast("float", value))
            test += f" or copysign(1.0, scalar) != sign{position}"
        lines += [f"    if {test}:", "        return general(state, args, True)"]
    for position, index in enumerate(state.pointer_indices):
        lines.append(f"    pointer{position} = args[{index}].data_ptr()")
    # The compiled schema's pointer alignment (no pointer equality): one
    # test for the pointers of each alignment that wants no low bit set, and
    # one for each pointer that must have its lowest set bit where the
    # compiled alignment puts it (``alignment_test``).
    aligned: dict[int, list[str]] = {}
    exact: list[str] = []
    for position, (mask, want) in enumerate(
        zip(state.pointer_masks, state.pointer_wants, strict=True)
    ):
        if want:
            exact.append(f"pointer{position} & {mask} != {want}")
        elif mask:
            aligned.setdefault(mask, []).append(f"pointer{position}")
    tests = [
        f"({' | '.join(pointers)}) & {mask}" for mask, pointers in aligned.items()
    ] + exact
    if tests:
        lines.append(f"    if {' or '.join(tests)}:")
        if exact:
            # A state compiled for an under-aligned pointer also takes the
            # alignment classes of the launches it adopted.
            namespace["classes"] = _ALIGNMENT_CLASS
            found = ", ".join(
                f"classes[pointer{position} & 15]"
                for position in range(len(state.pointer_indices))
            )
            lines += [
                "        adopted = state.adopted",
                f"        if not adopted or ({found},) not in adopted:",
                "            return miss",
            ]
        else:
            lines.append("        return miss")
    lines.append("    raw = torch._C._cuda_getCurrentRawStream(device_index)")
    if state.capture_contract:
        # A detached launch of a captured graph goes to its side stream
        # (``capture_pdl_launch.PendingCaptureLaunch.enqueuing``), as in the
        # general method.
        namespace["side_launch_stream"] = side_launch_stream
        lines += [
            "    side = side_launch_stream()",
            "    if side is not None:",
            "        raw = side",
        ]
    lines.append("    with lock:")
    for position, writer in state.pointer_writers:
        namespace[f"writer{position}"] = writer
        lines.append(f"        writer{position}.value = pointer{position}")
    for position, slot in state.pointer_slots:
        lines.append(f"        packed[{slot}] = pointer{position}")
    lines += [
        "        if raw != state.last_raw:",
        "            for stream_writer in state.by_ref_writers:",
        "                stream_writer.value = raw",
        "            for stream_slot in state.by_val_slots:",
        "                packed[stream_slot] = raw",
        "            state.last_raw = raw",
        "        try:",
        "            capi(packed)",
        "        except Exception as error:",
        "            crash(error)",
    ]
    if state.cuda_result is None:
        lines.append("    return hit_none")
    else:
        lines += [
            "        error_code = result.value",
            "    if error_code == 0:",
            "        return hit_zero",
            "    raise cuda_error(error_code)",
        ]
    exec("\n".join(lines), namespace)
    # (Out of its own globals: a function that they name is a cycle too.)
    return cast(
        "Callable[[CuteFastRelaunch, tuple[object, ...]], tuple[bool, object]]",
        namespace.pop("relaunch"),
    )


def alignment_test(alignment: int | None) -> tuple[int, int]:
    """``(mask, want)``: the pointers with ``pointer & mask == want`` are
    those that the marshalled path would launch through the wrapper compiled
    for ``alignment``.

    That path proves a pointer's alignment as its lowest set bit, at most 16
    bytes (``arg_signature.pointer_alignment``), and compiles a wrapper for
    each proved alignment (``schema_with_pointer_alignment``).  So a state
    compiled for 16 bytes takes every multiple of 16, and one compiled for
    1, 2, 4 or 8 bytes only the pointers whose lowest set bit is that
    alignment: a better-aligned pointer is another wrapper's.  None (a
    pointer with no compiled alignment): no test."""
    if alignment is None:
        return (0, 0)
    if alignment >= 16:
        return (15, 0)
    return (2 * alignment - 1, alignment)


SCALAR_TYPES: dict[str, type] = {"bool": bool, "int": int, "float": float}


def tuple_picker(
    indices: tuple[int, ...],
) -> Callable[[Sequence[Any]], tuple[Any, ...]]:
    """``lambda items: tuple(items[i] for i in indices)`` at C speed."""
    if len(indices) > 1:
        return cast(
            "Callable[[Sequence[Any]], tuple[Any, ...]]", operator.itemgetter(*indices)
        )
    if len(indices) == 1:
        (index,) = indices
        return lambda items: (items[index],)
    return lambda items: ()


# The exact tensor types ``cxx_tensor_guards`` takes.
CXX_GUARDED_TYPES = (torch.Tensor, torch.nn.Parameter)


def cxx_tensor_guards(
    args: tuple[object, ...],
    tensor_guards: Sequence[tuple[Any, ...]],
) -> object | None:
    """Dynamo's C++ tensor guard over the launch's tensor arguments: one
    call checks every tensor's type, dtype, device, requires_grad, dispatch
    keys, sizes and strides against this launch's.  None when the guard is
    unavailable or does not accept these tensors (the Python guards then
    decide alone).

    The guard pins each argument's exact Python type, so a ``Parameter``
    (a module's weight passed to a kernel) is guarded as one: it reads its
    metadata as a plain tensor does.  Any other subclass may answer for its
    metadata itself and stays with the Python guards, which ask it.

    None, too, while the Negative dispatch key is included in thread-local
    state: the guard records the keys after that state applies, so every
    tensor's keys would carry Negative and a lazily negated view would pass
    it on any later launch.  The Python guards check ``is_neg()`` instead.
    (A guard built without the key misses every tensor under a later
    inclusion, so the build is the only point to check.)
    """
    try:
        from torch._C._dynamo.guards import TensorGuards
    except ImportError:  # pragma: no cover - older torch
        return None
    tensors = [args[guard[0]] for guard in tensor_guards]
    if not tensors or not all(type(t) in CXX_GUARDED_TYPES for t in tensors):
        return None
    if torch._C._dispatch_tls_is_dispatch_key_included(torch._C.DispatchKey.Negative):
        return None
    try:
        # (The stub types the per-tensor lists as flat; the binding takes
        # one list of concrete sizes / strides per tensor.)
        guards = TensorGuards(
            *tensors,
            dynamic_dims_sizes=cast("Any", [list(guard[4]) for guard in tensor_guards]),
            dynamic_dims_strides=cast(
                "Any", [list(guard[5]) for guard in tensor_guards]
            ),
        )
        if not guards.check(*tensors):
            return None
    except Exception:
        log.debug("CuTe fastpath: C++ tensor guards unavailable", exc_info=True)
        return None
    return guards


@dataclass(frozen=True)
class PackedLaunch:
    """A private copy of the DSL executor's packed C argument array.

    ``JitExecutor.run_compiled_program`` re-packs every ``exe_args`` entry into
    a thread-local ``c_void_p`` array on each call (type dispatch plus a
    ``ctypes.c_void_p(...)`` round trip per entry, ~3us for a flash kernel).
    Only the tensor-pointer and stream slots change between fast relaunches,
    so the array is packed once and those slots are poked in place before the
    C entry point is invoked directly.  The copy is private: the executor's
    thread-local buffer is rewritten by any slow-path launch of the same
    kernel, which would otherwise clobber the cached scalar slots.

    So is the cell that the entry writes the launch's CUDA status into
    (``cuda_result``).  In CuTe DSL 4.8.1 the executor has one cell for every
    thread (4.9.0 has a cell per launching thread), and the relaunch reads
    the status after the entry has returned: a launch of the
    same executor on another thread, which the relaunch's lock does not
    hold back when it goes through ``run_compiled_program``, could write
    its own status in between, and a failed launch would read as a
    successful one.  ``cuda_error`` names a status as that method does, by
    the runtime API's enumeration.
    """

    packed_args: object
    capi_func: object
    cuda_result: object | None
    cuda_error: object


def packed_launch(executor: object, exe_args: list[object]) -> object | None:
    """Pre-pack ``exe_args`` for a real CuTe DSL ``JitExecutor``; else ``None``.

    The DSL modules are looked up rather than imported: a real executor can
    only exist once ``cutlass.base_dsl.jit_executor`` is loaded, and test
    doubles must not pull the DSL in.
    """
    jit_executor = sys.modules.get("cutlass.base_dsl.jit_executor")
    if jit_executor is None or not isinstance(executor, jit_executor.JitExecutor):
        return None
    try:
        runtime_cuda = sys.modules["cutlass.base_dsl.runtime.cuda"]
        source = executor._get_invoke_packed_args(list(exe_args))
        total = len(exe_args) + executor._num_extra_args
        packed_args = (ctypes.c_void_p * total)()
        ctypes.memmove(packed_args, source, ctypes.sizeof(ctypes.c_void_p) * total)
        cuda_result = executor.cuda_result
        if cuda_result is not None:
            # The executor packs the address of its status cell (the calling
            # thread's, from CuTe DSL 4.9.0) behind the arguments; the copy
            # points that slot at a cell of its own.
            slot = len(exe_args)
            if packed_args[slot] != ctypes.addressof(cuda_result):
                log.debug("CuTe direct C-API launch unavailable: no status slot")
                return None
            cuda_result = type(cuda_result)()
            packed_args[slot] = ctypes.addressof(cuda_result)
        return PackedLaunch(
            packed_args=packed_args,
            capi_func=executor.capi_func,
            cuda_result=cuda_result,
            # (As ``run_compiled_program`` raises it: the entry's status is
            # the runtime API's, and the helper's default names the
            # driver's.)
            cuda_error=functools.partial(
                runtime_cuda.create_cuda_runtime_error,
                cuda_error_type=runtime_cuda.cudart.cudaError_t,
            ),
        )
    except Exception:
        # A packing-internals change in cutlass gives up only the direct C
        # entry; the fastpath keeps the ``run_compiled_program`` launch.
        log.debug("CuTe direct C-API launch unavailable", exc_info=True)
        return None


def compile_fastpath_tensor_guard(
    tensor_guards: tuple[FastpathTensorGuard, ...],
) -> Callable[[tuple[object, ...]], bool]:
    """Fold the per-tensor metadata checks into one straight-line expression.

    Same facts as the tuple form (dtype, shape, stride, device, compiled
    pointer alignment), and that the tensor is not a lazily negated view,
    whose data pointer holds its unnegated values (the slow path refuses one:
    ``launcher._cute_refuse_negative_views``); evaluating them as a single
    generated lambda avoids the per-tensor loop and tuple unpacking on every
    relaunch.
    """
    namespace: dict[str, object] = {"Tensor": torch.Tensor}
    checks: list[str] = []
    for (
        index,
        device_type,
        device_index,
        dtype,
        shape,
        stride,
        alignment,
    ) in tensor_guards:
        namespace[f"dtype_{index}"] = dtype
        namespace[f"shape_{index}"] = torch.Size(shape)
        namespace[f"stride_{index}"] = tuple(stride)
        namespace[f"device_{index}"] = (
            torch.device(device_type)
            if device_index is None
            else torch.device(device_type, device_index)
        )
        tensor = f"t{index}"
        item = [
            f"isinstance(({tensor} := args[{index}]), Tensor)",
            f"{tensor}.dtype is dtype_{index}",
            f"{tensor}.size() == shape_{index}",
            f"{tensor}.stride() == stride_{index}",
            f"{tensor}.device == device_{index}",
            f"not {tensor}.is_neg()",
        ]
        if alignment > 1:
            item.append(f"{tensor}.data_ptr() % {int(alignment)} == 0")
        checks.append(f"({' and '.join(item)})")
    return eval(f"lambda args: {' and '.join(checks) if checks else 'True'}", namespace)


def raise_direct_launch_crash(error: Exception) -> NoReturn:
    """Wrap a C-API entry failure as ``run_compiled_program`` does."""
    from cutlass.base_dsl.common import DSLRuntimeError

    raise DSLRuntimeError("Runtime Crash", cause=error)
