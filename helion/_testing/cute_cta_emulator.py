"""A CPU emulator of the scalar CuTe kernels the compiler generates.

``emulate(source, name, args)`` runs a generated module the way a launch
does, without a device and without the DSL: every thread of every CTA is a
Python thread that executes the kernel's body as plain Python, over stand-ins
for the few ``cutlass`` and ``cute`` names a scalar kernel uses.  Warp
shuffles and CTA barriers are rendezvous between those threads, shared
memory is one array per allocation site and CTA, and the tensor arguments
are the caller's CPU tensors.

It executes what the generated statements say: per-thread scalar
arithmetic (fp32 values are ``numpy.float32``, so every operation rounds as
IEEE fp32 does, without contraction), run-time loops and branches,
trace-time loops and lists, loads and stores, ``shuffle_sync_bfly`` and
``sync_threads``, the fp32 extremum of a ``torch.fmax`` or ``torch.fmin``
statement (``_cute_numeric_extremum``, as PTX defines ``max.f32`` and
``min.f32``: the operand that is no NaN, and ``+0.0`` above ``-0.0``), and
packet loads, plain or predicated, whose lanes are read as elements (a
lane of a packet is the element's value here, not its bits).  It is no
model of the device: ``cute.math.div`` is IEEE division, nothing is timed,
and a kernel that uses anything else (vector arithmetic, warp reduction
helpers, TMA, MMA, atomics, dependent launches) is refused with the name
that is missing.  Tests use it to check the logic of a
lowering (which elements a thread folds, in which tree, what the threads
join) for inputs whose result does not depend on rounding; a GPU run is
still what says that a kernel is correct on a device.
"""

from __future__ import annotations

import ast
import dataclasses
import operator
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import torch

from .._compiler.cute.cache_policy_loads import MASKED_PACKET_LOAD_HELPER_NAMES

if TYPE_CHECKING:
    from collections.abc import Callable

_TIMEOUT = 60.0

_NUMPY = {
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.bfloat16: np.float32,
    torch.float16: np.float32,
    torch.int32: np.int32,
    torch.int64: np.int64,
    torch.bool: np.bool_,
}


class _Pointer:
    def __init__(self, tensor: _Tensor, offset: int) -> None:
        self.tensor = tensor
        self.offset = offset

    def __add__(self, elements: object) -> _Pointer:
        return _Pointer(self.tensor, self.offset + int(elements))  # type: ignore[call-overload]

    def load(self) -> object:
        tensor = self.tensor
        assert 0 <= self.offset < tensor.flat.numel(), "load out of bounds"
        return tensor.scalar(tensor.flat[self.offset].item())

    def store(self, value: object) -> None:
        tensor = self.tensor
        assert 0 <= self.offset < tensor.flat.numel(), "store out of bounds"
        with tensor.lock:
            tensor.flat[self.offset] = float(value) if tensor.floating else int(value)  # type: ignore[arg-type]


@dataclasses.dataclass(frozen=True)
class _Packet:
    """The type of a packet load: that many consecutive elements."""

    lanes: int


class _Carrier:
    """A lane of a packet as the generated code reads it,
    ``cutlass.Uint16(packet[k]).bitcast(cutlass.BFloat16)``: the emulator's
    packets hold the elements' values, so the lane is that value."""

    mlir_type = None

    def __init__(self, value: object) -> None:
        self.value = value

    def bitcast(self, dtype: Callable[[object], object]) -> object:
        return dtype(self.value)


def _load(pointer: _Pointer, dtype: object, **_: object) -> object:
    if not isinstance(dtype, _Packet):
        return pointer.load()
    return [(pointer + lane).load() for lane in range(dtype.lanes)]


def _load_if(
    pointer: _Pointer, predicate: object, dtype: _Packet, priority: str = ""
) -> object:
    """A predicated packet (``masked_packet_load``): its elements where the
    predicate holds; zeros, and no access to the tensor, where it does not."""
    if predicate:
        return _load(pointer, dtype)
    return [pointer.tensor.scalar(0)] * dtype.lanes


class _Tensor:
    """A kernel's tensor argument: ``iterator`` and ``layout.stride``."""

    def __init__(self, tensor: torch.Tensor) -> None:
        assert tensor.is_contiguous(), "the emulator takes contiguous tensors"
        self.flat = tensor.view(-1)
        self.floating = tensor.dtype.is_floating_point
        self.scalar = _NUMPY[tensor.dtype]
        self.layout = SimpleNamespace(stride=tuple(tensor.stride()))
        self.lock = threading.Lock()

    @property
    def iterator(self) -> _Pointer:
        return _Pointer(self, 0)


class _Cta:
    """What the threads of one CTA share."""

    def __init__(self, block: tuple[int, int, int]) -> None:
        self.threads = block[0] * block[1] * block[2]
        self.barrier = threading.Barrier(self.threads, timeout=_TIMEOUT)
        self.warps = [
            _Warp(min(32, self.threads - first)) for first in range(0, self.threads, 32)
        ]
        self.shared: dict[int, list[object]] = {}
        self.lock = threading.Lock()


class _Warp:
    def __init__(self, threads: int) -> None:
        self.values: list[object] = [None] * 32
        self.posted = threading.Barrier(threads, timeout=_TIMEOUT)
        self.taken = threading.Barrier(threads, timeout=_TIMEOUT)


def _division(left: object, right: object, **_: object) -> object:
    with np.errstate(divide="ignore", invalid="ignore"):
        return left / right  # type: ignore[operator]


def _extremum(choose: Callable[..., object]) -> Callable[..., object]:
    def extremum(left: object, right: object, propagate_nan: bool = False) -> object:
        if propagate_nan and (left != left or right != right):
            return left if left != left else right
        if left != left or right != right:
            return right if left != left else left
        return choose(left, right)

    return extremum


def _numeric_extremum(left: object, right: object, *, minimum: bool) -> object:
    """``register_tensor._cute_numeric_extremum`` of two fp32 scalars."""
    if left != left or right != right:
        return right if left != left else left
    if left == right:
        # One value, or zeros of both signs: -0.0 is the smaller.
        return left if bool(np.signbit(left)) == minimum else right
    return min(left, right) if minimum else max(left, right)  # type: ignore[type-var]


def _namespace(context: threading.local) -> dict[str, object]:
    def shuffle_sync_bfly(value: object, mask: int) -> object:
        warp = context.cta.warps[context.linear // 32]
        lane = context.linear % 32
        warp.values[lane] = value
        warp.posted.wait()
        other = warp.values[lane ^ mask]
        warp.taken.wait()
        assert other is not None, "a shuffle read a lane that holds no thread"
        return other

    def alloc_smem(dtype: Callable[[object], object], count: int, **_: object) -> list:
        context.allocations += 1
        with context.cta.lock:
            return context.cta.shared.setdefault(
                context.allocations, [dtype(0)] * count
            )

    arch = SimpleNamespace(
        block_idx=lambda: context.block_idx,
        grid_dim=lambda: context.grid,
        block_dim=lambda: context.block,
        thread_idx=lambda: context.thread_idx,
        lane_idx=lambda: context.linear % 32,
        shuffle_sync_bfly=shuffle_sync_bfly,
        sync_threads=lambda: context.cta.barrier.wait(),
        alloc_smem=alloc_smem,
        load=_load,
    )
    cute = SimpleNamespace(
        kernel=lambda fn: fn,
        arch=arch,
        make_tensor=lambda memory, shape: memory,
        math=SimpleNamespace(
            div=_division, max=_extremum(max), min=_extremum(min), abs=abs
        ),
    )
    cutlass = SimpleNamespace(
        Float32=np.float32,
        Float64=np.float64,
        BFloat16=np.float32,
        Float16=np.float32,
        Int32=int,
        Int64=int,
        # The zero a loaded Boolean byte is compared with.
        Uint8=lambda value: int(value) & 0xFF,
        Uint16=_Carrier,
        Uint32=_Carrier,
        Uint64=_Carrier,
        Boolean=bool,
        range_constexpr=range,
        const_expr=lambda value: value,
    )
    ir = SimpleNamespace(
        VectorType=SimpleNamespace(get=lambda shape, element: _Packet(shape[0]))
    )
    return {
        "cutlass": cutlass,
        "cute": cute,
        "ir": ir,
        "operator": operator,
        "torch": torch,
        "_cute_python_mod": operator.mod,
        "_cute_join_cast": lambda value, like, exact=False: type(like)(value),
        "_cute_numeric_extremum": _numeric_extremum,
        # ``fold_valid_groups.py``: a bare float is an fp32 value of the device.
        "_cute_fold_device_value": lambda value: (
            np.float32(value) if type(value) is float else value
        ),
        "_cute_fold_all_hold": operator.and_,
        **dict.fromkeys(MASKED_PACKET_LOAD_HELPER_NAMES, _load_if),
    }


def _body_without_imports(source: str) -> ast.Module:
    module = ast.parse(source)
    module.body = [
        statement
        for statement in module.body
        if not isinstance(statement, (ast.Import, ast.ImportFrom))
    ]
    return module


def emulate(
    source: str,
    name: str,
    args: tuple[object, ...],
) -> object:
    """Run the host function ``name`` of the generated module ``source`` on
    the CPU tensors ``args`` and return what it returns."""
    context = threading.local()
    namespace = _namespace(context)

    def launch(
        kernel: Callable[..., None],
        grid: tuple[int, ...],
        *launch_args: object,
        block: tuple[int, int, int],
        **_: object,
    ) -> None:
        wrapped = [
            _Tensor(arg) if isinstance(arg, torch.Tensor) else arg
            for arg in launch_args
        ]
        grid3 = (*(int(extent) for extent in grid), 1, 1)[:3]
        failures: list[BaseException] = []

        def thread(cta: _Cta, block_idx: tuple[int, ...], linear: int) -> None:
            context.cta = cta
            context.grid = grid3
            context.block = block
            context.block_idx = block_idx
            context.linear = linear
            context.thread_idx = (
                linear % block[0],
                linear // block[0] % block[1],
                linear // (block[0] * block[1]),
            )
            context.allocations = 0
            try:
                kernel(*wrapped)
            except BaseException as error:
                failures.append(error)
                cta.barrier.abort()
                for warp in cta.warps:
                    warp.posted.abort()
                    warp.taken.abort()

        for z in range(grid3[2]):
            for y in range(grid3[1]):
                for x in range(grid3[0]):
                    cta = _Cta(block)
                    threads = [
                        threading.Thread(target=thread, args=(cta, (x, y, z), linear))
                        for linear in range(cta.threads)
                    ]
                    for worker in threads:
                        worker.start()
                    for worker in threads:
                        worker.join()
                    real = [
                        failure
                        for failure in failures
                        if not isinstance(failure, threading.BrokenBarrierError)
                    ]
                    if real or failures:
                        raise (real or failures)[0]

    namespace["_default_cute_launcher"] = launch
    exec(
        compile(_body_without_imports(source), "<cute-cta-emulator>", "exec"),
        namespace,
    )
    host = namespace[name]
    assert callable(host)
    return host(*args)
