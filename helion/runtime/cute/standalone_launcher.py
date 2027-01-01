"""Native launcher for concretely exported CuTe kernels; no Helion dependency."""

from __future__ import annotations

import ctypes as _standalone_ctypes
import inspect
import os as _standalone_os
import shlex
import struct as _standalone_struct
import sys as _standalone_sys
import threading as _standalone_threading
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

# pyrefly: ignore [missing-import]
import cuda.bindings.driver as _standalone_cuda_driver

# pyrefly: ignore [missing-import]
from cuda.bindings.driver import CUstream  # noqa: F401  # Emitted wrapper annotation.
import cutlass
from cutlass._mlir import ir as _standalone_ir
from cutlass._mlir.dialects import arith as _standalone_arith
from cutlass._mlir.dialects import llvm as _standalone_llvm
from cutlass.base_dsl.compiler import ExtraCompilerOpts
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl.cutlass import CuTeDSL as _StandaloneCuTeDSL
import cutlass.torch as cutlass_torch
import torch

try:
    # pyrefly: ignore [missing-import]
    from cutlass.base_dsl.dsl_lock import dsl_lock as _STANDALONE_DSL_LOCK
except ImportError:  # CuTe DSL 4.8.1
    _STANDALONE_DSL_LOCK = None

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

# Frozen copies of ``compile_cache.FULL_RANGE_DIVISION_COMPILE_OPTION``, of
# the two division options a launch may name and of
# ``compile_cache.NO_FP_CONTRACTION_COMPILE_OPTION`` (a test keeps the two
# launchers' option handling equal).
_STANDALONE_DIVISION_OPTION = "nvvm-options=-prec-div=0"
_STANDALONE_DIVISION_OPTIONS = (
    _STANDALONE_DIVISION_OPTION,
    "nvvm-options=-prec-div=1",
)
_STANDALONE_NO_CONTRACTION_OPTION = "nvvm-options=-fma=0"
_STANDALONE_LAUNCHES: dict[str, tuple[Any, ...]] = {}
_STANDALONE_COMPILED: dict[tuple[str, int], Any] = {}
# A frozen copy of ``helion._compiler.cute.dtypes.CUTLASS_POINTER_DTYPE_NAME``
# keyed by ``str(dtype)`` (this module stays Helion-free; a test keeps them equal).
_STANDALONE_DTYPES = {
    "torch.float16": cutlass.Float16,
    "torch.bfloat16": cutlass.BFloat16,
    "torch.float32": cutlass.Float32,
    "torch.float64": cutlass.Float64,
    "torch.int8": cutlass.Int8,
    "torch.int16": cutlass.Int16,
    "torch.int32": cutlass.Int32,
    "torch.int64": cutlass.Int64,
    "torch.uint8": cutlass.Uint8,
    "torch.uint32": cutlass.Uint32,
    "torch.uint64": cutlass.Int64,
    "torch.bool": cutlass.Uint8,
    "torch.float8_e4m3fn": cutlass.Float8E4M3FN,
    "torch.float8_e5m2": cutlass.Float8E5M2,
    "torch.float8_e8m0fnu": cutlass.Float8E8M0FNU,
    "torch.float4_e2m1fn_x2": cutlass.Uint8,
}


def _standalone_num_sm(device: torch.device, *, reserved_sms: int = 0) -> int:
    return max(
        1, torch.cuda.get_device_properties(device).multi_processor_count - reserved_sms
    )


# Frozen copies of ``helion.cdiv`` and ``helion.next_power_of_2``, which the
# host code of a kernel may call (a test keeps them equal).
def _standalone_cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _standalone_next_power_of_2(n: int) -> int:
    if n <= 0:
        return 1
    return 1 << (n - 1).bit_length()


helion = types.SimpleNamespace(
    cdiv=_standalone_cdiv,
    next_power_of_2=_standalone_next_power_of_2,
    runtime=types.SimpleNamespace(get_num_sm=_standalone_num_sm),
)


def _standalone_float_key(value: float) -> object:
    return _standalone_struct.pack("!d", value) if value != value else value.hex()


def _standalone_validate(arg: object, entry: tuple[Any, ...]) -> None:
    kind = entry[0]
    if kind == "tensor":
        _, dtype, rank, shape, strides, alignment = entry
        if (
            not isinstance(arg, torch.Tensor)
            or not arg.is_cuda
            or str(arg.dtype) != dtype
            or tuple(arg.shape) != shape
            or tuple(arg.stride()) != strides
            or arg.data_ptr() % alignment
        ):
            raise ValueError("Argument does not match the exported CuTe tensor layout")
    elif kind in ("constant", "scalar_constexpr"):
        expected = entry[-1]
        # Ints, bools and floats match exactly, type included, like the
        # launcher's keys (an int constant takes neither 2.0 nor True):
        # floats by ``hex``, to the sign of zero, and a NaN, of which ``hex``
        # has neither the sign nor the payload, by its bits.  (A pinned NaN
        # is ``float("nan")``: the export refuses any other.)
        if type(expected) is float:
            mismatch = type(arg) is not float or _standalone_float_key(
                arg
            ) != _standalone_float_key(expected)
        elif type(expected) in (bool, int):
            mismatch = type(arg) is not type(expected) or arg != expected
        else:
            mismatch = arg != expected
        if mismatch:
            raise ValueError(
                f"Argument {arg!r} does not match the exported CuTe constant "
                f"{expected!r}"
            )
    elif kind == "device":
        if not isinstance(arg, torch.device) or str(arg) != entry[1]:
            raise ValueError("Argument does not match the exported CuTe device")
    elif kind in ("tuple", "list"):
        if not isinstance(arg, tuple if kind == "tuple" else list) or len(arg) != len(
            entry[1]
        ):
            raise ValueError("Argument does not match the exported CuTe container")
        _standalone_validate_args(arg, entry[1])
    elif kind == "dict":
        if not isinstance(arg, dict) or set(arg) != {key for key, _ in entry[1]}:
            raise ValueError("Argument does not match the exported CuTe dictionary")
        for key, value in entry[1]:
            _standalone_validate(arg[key], value)
    elif type(arg).__name__ != entry[1]:
        raise ValueError("Argument does not match the exported CuTe scalar type")


def _standalone_validate_args(
    args: Sequence[object], schema: Sequence[tuple[Any, ...]]
) -> None:
    for entry, arg in zip(schema, args, strict=True):
        _standalone_validate(arg, entry)


# The compiler's persistent vec-alignment classifier keys pointer residues
# modulo this many bytes (``_CUTE_ALIGNMENT_MAX_BYTES`` in
# helion/_compiler/cute/memory_ops.py); the exported residues are its.
_STANDALONE_ALIGNMENT_BYTES = 32


def _standalone_validate_alignment(
    args: Sequence[torch.Tensor], residues: tuple[int, ...]
) -> None:
    if any(
        tensor.data_ptr() % _STANDALONE_ALIGNMENT_BYTES != residue
        for tensor, residue in zip(args, residues, strict=True)
    ):
        raise ValueError(
            "Input pointer alignment does not match the exported CuTe workload"
        )


# A frozen copy of ``helion._compiler.runtime_tensor_guards.elements_lie_apart``
# (this module stays Helion-free; a test keeps them equal).
def _standalone_elements_lie_apart(left: torch.Tensor, right: torch.Tensor) -> bool:
    itemsize = left.dtype.itemsize
    if not left.numel() or not right.numel():
        return True
    if itemsize != right.dtype.itemsize:
        return False
    offset = right.data_ptr() - left.data_ptr()
    if offset < 0:
        left, right, offset = right, left, -offset
    if offset % itemsize:
        return False
    offset //= itemsize
    if offset > sum(
        (size - 1) * stride
        for size, stride in zip(left.shape, left.stride(), strict=True)
    ):
        return True
    if left.ndim != right.ndim:
        return False
    # Per stride, the elements of each along it; stride 1 may be no dim's, as
    # in ``x[::2]`` beside ``x[1::2]``.
    extents: dict[int, tuple[int, int]] = {}
    for n, s, m, t in zip(
        left.shape, left.stride(), right.shape, right.stride(), strict=True
    ):
        if n == 1 and m == 1:
            continue
        stride = t if n == 1 else s
        if (n > 1 and m > 1 and s != t) or stride == 0 or stride in extents:
            return False
        extents[stride] = n, m
    extents.setdefault(1, (1, 1))
    apart = False
    steps = []
    for stride in sorted(extents, reverse=True):
        n, m = extents[stride]
        start, offset = divmod(offset, stride)
        apart = apart or start >= n
        steps.append((stride, max(n, start + m)))
    # The coordinates of both boxes name distinct addresses where each stride
    # steps past all the ones below it.
    reach = 0
    for stride, extent in reversed(steps):
        if stride <= reach:
            return False
        reach += stride * (extent - 1)
    return apart


def _standalone_validate_aliases(
    args: Sequence[torch.Tensor], expected: tuple[bool | str, ...]
) -> None:
    """Raise unless each pair of tensors is as at the export: storages that lie
    apart (True), two views of one that share no element ("elements"), or neither
    (False).  Views that share no element are as good as the last."""
    spans = []
    for tensor in args:
        storage = tensor.untyped_storage()
        start = storage.data_ptr()
        spans.append((tensor.device, start, start + storage.nbytes()))
    actual = tuple(
        left[1] == left[2]
        or right[1] == right[2]
        or left[0] != right[0]
        or left[2] <= right[1]
        or right[2] <= left[1]
        or (_standalone_elements_lie_apart(args[index], args[other]) and "elements")
        for index, left in enumerate(spans)
        for other, right in enumerate(spans[index + 1 :], index + 1)
    )
    # Code for tensors that may meet keeps their order, which views that do not
    # meet can take as well.
    if any(
        now != then and (then or now is True)
        for now, then in zip(actual, expected, strict=True)
    ):
        raise ValueError("Tensor aliasing does not match the exported CuTe workload")


def _standalone_validate_one_device(
    args: Sequence[torch.Tensor], expected: bool
) -> None:
    """The one-device fact of a grouped worklist whose rows are placed
    through a table: whether the packed rows, the tables and the
    destinations are on one device, as at the export."""
    if (len({tensor.device for tensor in args}) <= 1) != expected:
        raise ValueError("Tensor devices do not match the exported CuTe workload")


def _standalone_validate_mma_dag_aliases(
    args: Sequence[object], indices: tuple[int, ...], stored: tuple[bool, ...]
) -> None:
    """The cute_mma_dag alias guard, without its proof for columns of one matrix
    (``MmaDagAliasGuard``), which an export refuses: the byte span of every tensor argument
    the kernel stores to is disjoint from every other tensor argument's
    (the kernel was compiled against distinct storages and reads them as
    such; two loads may alias)."""
    spans: list[tuple[int, int] | None] = []
    for index in indices:
        tensor = args[index]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError("Argument does not match the exported CuTe tensor layout")
        if tensor.numel() == 0:
            spans.append(None)
            continue
        last = sum(
            (size - 1) * stride
            for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
        )
        begin = tensor.data_ptr()
        spans.append((begin, begin + (last + 1) * tensor.element_size()))
    for store, is_store in enumerate(stored):
        span = spans[store]
        if not is_store or span is None:
            continue
        for other in (*spans[:store], *spans[store + 1 :]):
            if other is not None and other[0] < span[1] and span[0] < other[1]:
                raise ValueError(
                    "Tensor arguments alias; the exported CuTe kernel reads and "
                    "writes them as distinct tensors"
                )


# Looked up once: every launch checks the context, the fast relaunch included.
_STANDALONE_CUDA_SUCCESS = _standalone_cuda_driver.CUresult.CUDA_SUCCESS
_standalone_cu_ctx_get_current = _standalone_cuda_driver.cuCtxGetCurrent


def _standalone_load_context_probe() -> Callable[[int], int] | None:
    """The driver's ``cuCtxGetCurrent`` as a plain C call that takes the
    address of a pointer, or None where libcuda does not load that way.  It
    returns 0 and writes the calling thread's current context there, a null
    pointer when the thread has none.  The bindings' ``cuCtxGetCurrent``
    answers the same question through a result enum, a context handle and a
    tuple built for every call: host time each launch pays, 0.5 to 1.8 us of
    the 18 us a 1024^3 bf16 tcgen05 matmul call takes on a GB300 host."""
    try:
        # (``PyDLL``: the call does not block, so the GIL stays held)
        probe = _standalone_ctypes.PyDLL("libcuda.so.1").cuCtxGetCurrent
    except (OSError, AttributeError):
        return None
    probe.argtypes = (_standalone_ctypes.c_void_p,)
    probe.restype = _standalone_ctypes.c_int
    return probe


class _StandaloneContextCell(_standalone_threading.local):
    """Where the probe writes the calling thread's context.  A launch reads
    the cell behind the call, and another thread's launch may probe in
    between: each thread has a cell of its own."""

    def __init__(self) -> None:
        self.pointer = _standalone_ctypes.c_void_p()
        self.address = _standalone_ctypes.addressof(self.pointer)


_standalone_context_probe = _standalone_load_context_probe()
_STANDALONE_CONTEXT_PROBE_CELL = _StandaloneContextCell()


def _standalone_ensure_cuda_context() -> int:
    """Make the current device's primary CUDA context current on this thread,
    before every launch: the compiled host code of a launch that sets function
    attributes aborts without one, and a thread can lack one at any launch.
    Returns the context that is current."""
    # Helion's own launcher runs this check too, and its
    # helion.runtime.cute.launcher._ensure_cuda_context says why.
    probe = _standalone_context_probe
    if probe is not None:
        cell = _STANDALONE_CONTEXT_PROBE_CELL
        if not probe(cell.address):
            handle = cell.pointer.value
            if handle:
                # A context is current.  A null handle (none is current) and
                # any other status (a driver that is not initialized) leave
                # the answer to the bindings below.
                return handle
    success = _STANDALONE_CUDA_SUCCESS
    error, context = _standalone_cu_ctx_get_current()
    # (None comes with an error.)
    handle = int(context) if error == success else 0
    if error == success and handle == 0:
        error, device = _standalone_cuda_driver.cuDeviceGet(torch.cuda.current_device())
        if error == success:
            error, context = _standalone_cuda_driver.cuDevicePrimaryCtxRetain(device)
        if error == success:
            (error,) = _standalone_cuda_driver.cuCtxSetCurrent(context)
            handle = int(context)
    if error != success:
        raise RuntimeError(f"No CUDA context for a CuTe launch: {error}")
    return handle


class _StandaloneNames(_standalone_threading.local):
    """Whether this thread compiles for Helion."""

    neutral = False


# ``_standalone_compile`` says why. Every exported module runs a copy of this
# file beside Helion's own, all on the one DSL class of the process and maybe in
# several threads. So the copies share the DSL's own mangler and the flag of the
# threads that compile for Helion, both in the globals of the DSL's module, where
# the first copy puts them (``setdefault`` is atomic). Each copy then installs a
# mangler that does the same, once, and no copy ever takes another's away. (Modules
# that another version of Helion exported share the two as well: keep what the keys
# hold.)
_STANDALONE_DSL_GLOBALS = vars(_standalone_sys.modules[_StandaloneCuTeDSL.__module__])
_STANDALONE_DSL_MANGLE_NAME = _STANDALONE_DSL_GLOBALS.setdefault(
    "_helion_dsl_mangle_name", _StandaloneCuTeDSL.mangle_name
)
_STANDALONE_NAMES = _STANDALONE_DSL_GLOBALS.setdefault(
    "_helion_neutral_names", _StandaloneNames()
)


def _standalone_compile_lock() -> Any:  # noqa: ANN401
    """The lock that a compile holds, one for the process.

    One thread compiles at a time. The DSL works on one object for the process
    (``CuTeDSL._get_dsl()``: the module that it builds, its kernels, the compile
    options), so two compiles at once raise errors of MLIR or abort. CuTe DSL 4.9.0
    has a lock against that, which its own compiles take. This is that one: a compile
    of another library may not run while this file clears the DSL's record of the last
    one. For 4.8.1 the first copy makes a lock, and the copies share it like the names
    above. Both are reentrant: Helion's launcher holds the lock around this file's
    compile."""
    if "_helion_compile_lock" in _STANDALONE_DSL_GLOBALS:
        return _STANDALONE_DSL_GLOBALS["_helion_compile_lock"]
    lock = _STANDALONE_DSL_LOCK or _standalone_threading.RLock()
    if _standalone_sys.platform != "win32":
        # A child forked while another thread compiles would inherit it held for good,
        # the DSL's own as well. Before another copy can find the lock and compile.
        _standalone_os.register_at_fork(
            # pyrefly: ignore[missing-attribute]
            after_in_child=lock._at_fork_reinit
        )
    return _STANDALONE_DSL_GLOBALS.setdefault("_helion_compile_lock", lock)


_STANDALONE_COMPILE_LOCK = _standalone_compile_lock()


def _standalone_mangler(
    dsl_mangler: Callable[..., str], names: _StandaloneNames
) -> Callable[..., str]:
    """The DSL's name of a kernel, with "cutedsl" for "cutlass" in a thread that
    compiles for Helion."""

    def mangle_name(dsl: object, *args: object, **kwargs: object) -> str:
        name = dsl_mangler(dsl, *args, **kwargs)
        return name.replace("cutlass", "cutedsl") if names.neutral else name

    # The DSL's class keeps this function until the process ends, and a function
    # keeps the globals of its module: those of an exported module, which hold its
    # compiled kernels (``_STANDALONE_COMPILED``), would outlive the module. It
    # reads none of them, so it gets a namespace of its own, an empty one.
    return types.FunctionType(mangle_name.__code__, {}, closure=mangle_name.__closure__)


cast("Any", _StandaloneCuTeDSL).mangle_name = _standalone_mangler(
    _STANDALONE_DSL_MANGLE_NAME, _STANDALONE_NAMES
)


def _standalone_align_int64(op: Any) -> None:  # noqa: ANN401
    """State the alignment of a load or a store of a 64-bit integer.

    The DSL's ``Pointer.load`` and ``Pointer.store`` state none, and LLVM then
    takes that of its default data layout, 4 bytes for an ``i64`` (8 for a
    ``double``). NVPTX splits an access that is aligned to less than its size, so
    an ``int64`` element was read by two ``ld.global.b32`` and written by two
    ``st.global.b32``. The DSL knows the alignment of a tensor's pointer, which
    the launch checked: an address that is a multiple of 4 alone keeps the two
    accesses. (An address that the kernel reads itself, a row of a stack tensor,
    was one access before: ``cute.make_ptr`` tells LLVM that it is a multiple of
    the element's size.)"""
    ir = cast("Any", _standalone_ir)
    if op.name == "llvm.load":
        word, address = op.results[0], op.operands[0]
    else:
        word, address = op.operands
    source = address.owner
    int64 = ir.IntegerType.get_signless(64, context=op.context)
    if (
        word.type != int64
        or "alignment" in op.attributes
        or isinstance(source, ir.Block)
        or source.name != "builtin.unrealized_conversion_cast"
    ):
        return
    pointer = source.operands[0]
    if isinstance(pointer, cute.Pointer) and pointer.alignment >= 8:
        op.attributes["alignment"] = ir.IntegerAttr.get(int64, 8)


_STANDALONE_EXTREMA = (
    "arith.maximumf",
    "arith.maxnumf",
    "arith.minimumf",
    "arith.minnumf",
)


def _standalone_selects(op: Any) -> bool:  # noqa: ANN401
    """Whether ``op`` takes one of two computed floats: ``torch.maximum(a, b)`` or
    ``a if c else b``. Not ``torch.relu(a)`` nor the value of a masked load, ``a if mask
    else 0``: beside a number ptxas has lost no operand."""
    ir = cast("Any", _standalone_ir)

    def computed(value: Any) -> bool:  # noqa: ANN401
        return isinstance(value.owner, ir.Block) or value.owner.name != "arith.constant"

    if op.name in _STANDALONE_EXTREMA:
        return all(map(computed, op.operands))
    if op.name not in ("arith.select", "scf.if"):
        return False
    # (To take a tensor out of such a list would trace a cute.get_iter of it into the
    # kernel, which crashes nvidia-cutlass-dsl 4.9.0. Its type comes without that.)
    floats = [
        i for i, type_ in enumerate(op.results.types) if isinstance(type_, ir.FloatType)
    ]
    if op.name == "arith.select":
        return bool(floats) and all(map(computed, list(op.operands)[1:]))
    # What the scf.yield at the end of each branch names
    yields = [list(region.blocks[0])[-1].operands for region in op.regions if floats]
    return any(all(computed(values[i]) for values in yields) for i in floats)


def _standalone_widen_halves(ops: Sequence[Any]) -> None:
    """Take operations on bf16 and fp16 values in fp32, and round their results.

    In

        out0[i] = a[i] + b[i]
        out1[i] = torch.maximum(b[i] + b[i], a[i])

    LLVM adds 16-bit values (``add.bf16``), also where the kernel adds them in fp32 and
    rounds the sum. ptxas joins two such operations in one instruction behind the
    selects. But it also lets a select write over an operand, as if no one read it again
    (13.4.59 at -O1 to -O3, which nvidia-cutlass-dsl 4.8.1 and 4.9.0 embed, for sm_80 to
    sm_103a):

        LDG.E.U16 R15, [...]          // a[i]
        @!P0 SEL R15, R15, R12, !P3   // out1[i]
        PRMT R15, R15, 0x5410, R4     // (out1[i], a[i + 1])
        HADD2.BF16_V2 R8, R15, R8     // (out1[i] + b[i], a[i + 1] + b[i + 1])

    Where only the sums were in fp32 it did the same to two comparisons, so every
    operation that takes 16-bit values goes. LLVM brings the sum back from arith.extf,
    but not from a shift of the bits of a bf16 value or from assembly. The sum has the
    same bits:

        shl.b32 %r2, %r1, 16          // a[i]
        add.rn.f32 %r4, %r2, %r3
        cvt.rn.bf16.f32 %rs1, %r4

    LLVM still writes ``neg.bf16`` for a negated fp32 value that is rounded. ptxas joins
    two of those as well, but has lost no operand of one."""
    ir, arith = cast("Any", _standalone_ir), _standalone_arith
    llvm = _standalone_llvm
    for op in ops:
        context, (result,) = op.context, op.results
        place = {"loc": op.location, "ip": ir.InsertionPoint(op)}
        fp32 = ir.F32Type.get(context=context)
        int32, int16 = (
            ir.IntegerType.get_signless(bits, context=context) for bits in (32, 16)
        )
        operands = []
        for value in op.operands:
            if isinstance(value.type, ir.BF16Type):
                bits = arith.extui(int32, arith.bitcast(int16, value, **place), **place)
                sixteen = arith.constant(int32, 16, **place)
                value = arith.bitcast(fp32, arith.shli(bits, sixteen, **place), **place)
            elif isinstance(value.type, ir.F16Type):
                value = llvm.inline_asm(
                    fp32,
                    [arith.bitcast(int16, value, **place)],
                    "cvt.f32.f16 $0, $1;",
                    "=f,h",
                    has_side_effects=False,
                    is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT,
                    **place,
                )
            operands.append(value)
        half = isinstance(result.type, (ir.BF16Type, ir.F16Type))
        if op.name == "arith.extf" and result.type == fp32:
            (value,) = operands
        else:
            attributes = {name: op.attributes[name] for name in op.attributes}
            dtype = fp32 if half else result.type
            (value,) = ir.Operation.create(
                op.name, [dtype], operands, attributes, **place
            ).results
        if half:
            value = arith.truncf(result.type, value, **place)
        result.replace_all_uses_with(value)


def _standalone_finalize_trace(_dsl: object, module: Any, _name: str) -> None:  # noqa: ANN401
    """The DSL calls this with the traced module, before its passes
    (``trace_finalize_hooks``)."""
    ir = cast("Any", _standalone_ir)
    halves: list[Any] = []
    selects = False

    def takes_halves(op: Any) -> bool:  # noqa: ANN401
        return op.name not in ("arith.select", "arith.bitcast") and any(
            isinstance(value.type, (ir.BF16Type, ir.F16Type)) for value in op.operands
        )

    def visit(op: Any) -> object:  # noqa: ANN401
        nonlocal selects
        if op.name in ("llvm.load", "llvm.store"):
            _standalone_align_int64(op)
            return ir.WalkResult.ADVANCE
        if op.name.startswith(("arith.", "math.")) and takes_halves(op):
            halves.append(op)
        selects = selects or _standalone_selects(op)
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    if selects:
        _standalone_widen_halves(halves)


def _standalone_compile(
    wrapper: object,
    launch_args: Sequence[object],
    options: str | None,
    *,
    tvm_ffi: bool = True,
) -> Callable[..., object]:
    """Compile under the options Helion's launcher compiles with: the FFI
    bridge, and fp32 ``/`` as ``div.full.f32`` unless the kernel chose the
    IEEE division (``helion.runtime.cute.compile_cache
    .merge_default_compile_options`` names the same defaults for the cache
    key; a test keeps the two equal).  The DSL's option string has no
    spelling for a libNVVM option, so those go in as raw pass options, next
    to the DSL's option objects for the options a kernel launches with.
    Helion's launcher compiles through this function too
    (``compile_with_options``).

    The compile reads one ``nvvm-options`` value: a second one replaces the
    first, so ``nvvm-options=-prec-div=0 nvvm-options=-fma=0`` would compile
    an fp32 ``/`` as the IEEE ``div.rn.f32``. The division and the
    contraction option (``-fma=0``) join in one value,
    ``nvvm-options='-prec-div=0 -fma=0'``.

    ``tvm_ffi=False`` compiles without the FFI bridge, whether ``options``
    name it or not, and with every other option as above: the C entry point
    that ``export_to_c`` writes takes the launch's plain arguments (Helion's
    ahead-of-time C export, ``helion.experimental.cute_export``).  The DSL's
    ``CUTE_DSL_ENABLE_TVM_FFI`` environment variable still turns the bridge
    on, over any option."""
    tokens = shlex.split(options or "")
    if not tvm_ffi:
        tokens = [token for token in tokens if token != "--enable-tvm-ffi"]
    elif "--enable-tvm-ffi" not in tokens:
        tokens.append("--enable-tvm-ffi")
    if not any(token in _STANDALONE_DIVISION_OPTIONS for token in tokens):
        tokens.append(_STANDALONE_DIVISION_OPTION)
    compile_options: list[object] = []
    division = []
    contraction = []
    remaining = iter(tokens)
    for token in remaining:
        if token in _STANDALONE_DIVISION_OPTIONS:
            division.append(token)
        elif token == _STANDALONE_NO_CONTRACTION_OPTION:
            contraction.append(token)
        elif token == "--enable-tvm-ffi":
            compile_options.append(cute.EnableTVMFFI(True))
        elif token == "--generate-line-info":
            compile_options.append(cute.GenerateLineInfo(True))
        elif token.startswith("--ptxas-options="):
            compile_options.append(cute.PtxasOptions(token.partition("=")[2]))
        elif token == "--opt-level":
            level = next(remaining, "")
            if not level.isdecimal():
                raise ValueError(
                    f"CuTe compile option --opt-level needs a level: {options!r}"
                )
            compile_options.append(cute.OptLevel(int(level)))
        else:
            raise ValueError(f"Unsupported CuTe compile option: {token!r}")
    if len(division) > 1:
        raise ValueError(f"More than one division option: {options!r}")
    if len(contraction) > 1:
        raise ValueError(f"More than one contraction option: {options!r}")
    nvvm = [token.partition("=")[2] for token in (*division, *contraction)]
    compile_options.append(
        ExtraCompilerOpts(
            division[0] if len(nvvm) == 1 else f"nvvm-options='{' '.join(nvvm)}'"
        )
    )
    # The DSL names each kernel kernel_cutlass_<function>_..., and ptxas
    # 13.4.59, which nvidia-cutlass-dsl 4.8.1 and 4.9.0 embed, assembles a kernel with
    # "cutlass" in its name in a way of its own at -O3. That way can lose the
    # index of a thread where the PTX reads %tid or %ctaid several times, as
    # libNVVM writes it:
    #
    #       mov.u32 %r44, %tid.x
    #       mul.wide.u32 %rd15, %r44, 2
    #       add.s64 %rd1, %rd10, %rd15        // a tensor's address + 2 * %tid.x
    #       ...
    #       mov.u32 %r95, %tid.x              // read again, in the loop below
    #
    # Both reads get the register of the second, R3, and the one S2R that
    # writes R3 stands below the first use. The kernel then reads and writes
    # wrong elements, others in each launch, or faults:
    #
    #       /*0060*/ LDC R3, c[0x0][0x374]    // %nctaid.y
    #       /*0190*/ IMAD.WIDE.U32 R30, R3, 0x2, R30
    #       /*0200*/ S2R R3, SR_TID.X
    #
    # The same PTX is right under a name without "cutlass", which ptxas looks for
    # in lower case. ptxas's --register-usage-level=3 avoids this too but is no
    # remedy: under it place_chunks_with_layout (pretuned_kernels/dist_moe) counts
    # wrong.
    #
    # So the DSL's name mangler writes "cutedsl" instead, for every kernel of
    # the launch and only in a thread that compiles for Helion
    # (``_standalone_mangler``). The DSL's own switch,
    # set_name_prefix(..., remove_cutlass_symbol=True), is set on one kernel
    # at a time and keeps a "cutlass" of the user's function name. This can go
    # once the DSL's ptxas gives one PTX the same code under both names at -O3.
    with _STANDALONE_COMPILE_LOCK:
        outer = _STANDALONE_NAMES.neutral
        _STANDALONE_NAMES.neutral = True
        try:
            return cute.compile[tuple(compile_options)](
                wrapper, *launch_args, trace_finalize_hooks=_standalone_finalize_trace
            )
        finally:
            _STANDALONE_NAMES.neutral = outer
            # The DSL keeps the functions of its last trace, which it does not read
            # again, and with them the globals of their module
            # (``_standalone_mangler``).
            dsl = cast("Any", _StandaloneCuTeDSL)._get_dsl()
            dsl.funcBody = None
            dsl.preprocessor.processed_functions = set()


def _default_cute_launcher(
    kernel: object, grid: tuple[int, ...], *args: object, **kwargs: object
) -> None:
    kernel_name = cast("Any", kernel).__name__
    schema, wrapper, block, options, alias = _STANDALONE_LAUNCHES[kernel_name]
    requested_block = tuple(cast("tuple[int, ...]", kwargs.get("block", (256, 1, 1))))
    requested_block = (*requested_block, *(1 for _ in range(3 - len(requested_block))))
    if requested_block != block or kwargs.get("cute_compile_options") != options:
        raise ValueError("Launch options do not match the exported CuTe wrapper")
    grid = (*grid, *(1 for _ in range(3 - len(grid))))
    if any(value <= 0 for value in grid):
        return
    launch_args: list[object] = []
    devices = set()
    for index, (entry, arg) in enumerate(zip(schema, args, strict=True)):
        _standalone_validate(arg, entry)
        kind = entry[0]
        if kind == "tensor":
            assert isinstance(arg, torch.Tensor)
            if arg.is_neg():
                # The launch passes the data pointer, which holds the unnegated
                # values (a tensor the host code reads only for its metadata
                # never reaches here).
                raise ValueError(
                    "Argument is a negative view, whose data pointer holds the "
                    "unnegated values: pass tensor.resolve_neg() (for a tensor the "
                    "kernel writes, copy the result back into the view afterwards)"
                )
            _, dtype, rank, shape, strides, alignment = entry
            devices.add(arg.device)
            launch_args.append(
                make_ptr(
                    _STANDALONE_DTYPES[dtype],
                    arg.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=alignment,
                )
            )
        elif kind != "scalar_constexpr":
            if type(arg) is int and not -(2**63) <= arg < 2**63:
                # The wrapper takes a runtime int as ``cutlass.Int64``, as
                # Helion's launcher refuses one that does not fit
                # (``helion.runtime.cute.arg_signature.check_runtime_int``).
                # An int of the module's own arguments that only host code
                # reads is not a launch's argument and is not checked.  The
                # kernel's parameters are the schema's entries, in order.
                parameter = tuple(inspect.signature(cast("Any", kernel)).parameters)[
                    index
                ]
                raise OverflowError(
                    f"The int argument `{parameter}` of the CuTe kernel "
                    f"{kernel_name} is {arg}, which does not fit in int64"
                )
            launch_args.append(arg)
    if alias is not None:
        _standalone_validate_mma_dag_aliases(args, *alias)
    if len(devices) != 1:
        raise ValueError("Standalone CuTe launch tensors must share one CUDA device")
    device = devices.pop()
    launch_args.extend(grid)
    with torch.cuda.device(device):
        _standalone_ensure_cuda_context()
        launch_args.append(cutlass_torch.current_stream())
        key = (kernel_name, torch.cuda.current_device())
        compiled = _STANDALONE_COMPILED.get(key)
        if compiled is None:
            with _STANDALONE_COMPILE_LOCK:
                # (another thread may have made it while this one waited)
                compiled = _STANDALONE_COMPILED.get(key)
                if compiled is None:
                    # The DSL's name of the host function holds the values of this
                    # call, and one such as 1e+16 is not valid in a symbol.
                    wrapper.set_name_prefix(
                        wrapper.__name__,
                        remove_cutlass_symbol=True,
                        keep_mangled_name=False,
                    )
                    compiled = _standalone_compile(wrapper, launch_args, options)
                    _STANDALONE_COMPILED[key] = compiled
        compiled(*launch_args)
