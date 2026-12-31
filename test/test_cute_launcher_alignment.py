"""CPU coverage for pointer alignment and CuTe launch cache compatibility."""

from __future__ import annotations

import ctypes
import dataclasses
import gc
import inspect
import struct
import threading
from types import SimpleNamespace
from typing import Any
from typing import cast
from unittest.mock import MagicMock
import weakref

import pytest
import torch

from helion._testing import skipUnlessCuteAvailable
from helion._testing.cute_launcher import mock_cute_launcher_runtime
from helion.runtime.cute import capture_pdl_launch
from helion.runtime.cute import fast_relaunch
from helion.runtime.cute import launcher
from helion.runtime.cute.arg_signature import _CuteLastScalarArgGuard

# Not a cpu_only module: test_fast_relaunch_capi_executor_raises_cuda_errors
# and test_fast_relaunch_reads_the_status_of_its_own_launch raise the DSL's
# real CUDA error, whose name lookup loads the CUDA runtime library, and the
# CPU-lane runners have no CUDA library.


@dataclasses.dataclass
class _Pointer:
    address: int
    alignment: int
    cell: ctypes.c_uint64 = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        assert self.address % self.alignment == 0
        self.cell = ctypes.c_uint64(self.address)


@dataclasses.dataclass
class _Stream:
    value: int


@pytest.fixture
def fake_runtime(monkeypatch: pytest.MonkeyPatch) -> list[_Pointer]:
    pointers: list[_Pointer] = []

    def make_ptr(
        dtype: object, address: int, space: object, *, assumed_align: int
    ) -> _Pointer:
        pointer = _Pointer(address, assumed_align)
        pointers.append(pointer)
        return pointer

    mock_cute_launcher_runtime(monkeypatch, make_ptr)
    return pointers


@pytest.mark.parametrize("bake", [False, True])
@pytest.mark.parametrize(
    "dtype,offset,alignment",
    [
        (torch.uint8, 1, 1),
        (torch.float16, 0, 16),
        (torch.float16, 1, 2),
        (torch.float16, 2, 4),
        (torch.float16, 4, 8),
        (torch.float16, 8, 16),
        (torch.float32, 1, 4),
        (torch.float64, 1, 8),
    ],
)
def test_actual_view_pointer_alignment_enters_schema(
    fake_runtime: list[_Pointer],
    bake: bool,
    dtype: torch.dtype,
    offset: int,
    alignment: int,
) -> None:
    tensor = torch.empty(64, dtype=dtype)[offset : offset + 16]
    built = launcher._build_cute_schema_and_args(
        SimpleNamespace(), (tensor,), (1, 1, 1), bake_tensor_shapes=bake
    )
    pointer = cast("_Pointer", built.launch_args[0])
    assert pointer.address == tensor.data_ptr()
    assert pointer.alignment == alignment
    legacy: tuple[object, ...] = ("tensor", str(dtype), 1)
    if bake:
        legacy = (*legacy, (16,), (1,))
    assert built.schema == ((legacy if alignment == 16 else (*legacy, alignment)),)
    assert launcher._cute_schema_pointer_alignment(built.schema[0]) == alignment


def test_empty_tensor_zero_pointer_remains_valid(fake_runtime: list[_Pointer]) -> None:
    tensor = torch.empty(0, dtype=torch.float16)
    built = launcher._build_cute_schema_and_args(
        SimpleNamespace(), (tensor,), (1, 1, 1)
    )
    pointer = cast("_Pointer", built.launch_args[0])
    assert pointer.address == 0
    assert pointer.alignment == 16
    assert built.schema == (("tensor", "torch.float16", 1),)


def test_real_cute_constructor_accepts_a_naturally_aligned_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("cutlass")
    monkeypatch.setattr(launcher, "_validate_cute_launcher_tensor", lambda tensor: None)
    monkeypatch.setattr(launcher, "_cute_kernel_param_is_constexpr", lambda kernel: ())
    tensor = torch.empty(33, dtype=torch.float16)[1:]
    built = launcher._build_cute_schema_and_args(
        SimpleNamespace(), (tensor,), (1, 1, 1)
    )
    pointer = cast("Any", built.launch_args[0])
    assert pointer.__cache_key__[-1] == 2
    assert pointer.__tvm_ffi_opaque_ptr__() == tensor.data_ptr()


@pytest.mark.parametrize("bake", [False, True])
def test_pointer_and_compiled_caches_distinguish_alignment(
    fake_runtime: list[_Pointer], monkeypatch: pytest.MonkeyPatch, bake: bool
) -> None:
    kernel = SimpleNamespace(
        __name__="cute_kernel",
        _helion_cute_disable_bake_tensor_shapes=not bake,
        _helion_cute_source_hash="alignment-test",
    )
    storage = torch.empty(64, dtype=torch.float16)
    aligned = storage[:16]
    unaligned = storage[1:17]
    fresh_aligned = torch.empty_like(aligned)
    first = launcher._build_cached_cute_schema_and_args(kernel, (aligned,), (1, 1, 1))
    same = launcher._build_cached_cute_schema_and_args(
        kernel, (aligned.view_as(aligned),), (1, 1, 1)
    )
    changed = launcher._build_cached_cute_schema_and_args(
        kernel, (unaligned,), (1, 1, 1)
    )
    fresh = launcher._build_cached_cute_schema_and_args(
        kernel, (fresh_aligned,), (1, 1, 1)
    )
    assert first is same
    assert first is not changed
    assert first.schema == fresh.schema
    assert first.schema != changed.schema
    monkeypatch.setattr(
        launcher, "_create_cute_wrapper", lambda *args, **kwargs: object()
    )
    compiled = launcher._get_compiled_cute_launcher(kernel, first.schema, (32, 1, 1))
    assert compiled is launcher._get_compiled_cute_launcher(
        kernel, fresh.schema, (32, 1, 1)
    )
    other = launcher._get_compiled_cute_launcher(kernel, changed.schema, (32, 1, 1))
    assert compiled is not other
    assert isinstance(compiled, launcher._CompiledCuteLauncher)
    assert isinstance(other, launcher._CompiledCuteLauncher)
    assert compiled._cache_key is not None
    assert compiled._cache_key != other._cache_key
    guard = launcher._cute_last_launch_arg_guard(kernel, (aligned,), (1, 1, 1))
    assert guard.matches(kernel, (aligned.view_as(aligned),), (1, 1, 1))
    assert not guard.matches(kernel, (unaligned,), (1, 1, 1))


@pytest.mark.parametrize("runtime_extent", [False, True])
def test_wrapper_side_tensor_alignment_is_specialized(
    fake_runtime: list[_Pointer], monkeypatch: pytest.MonkeyPatch, runtime_extent: bool
) -> None:
    layout = torch.empty(2, dtype=torch.int32)
    workspace = torch.empty(21, dtype=torch.int32)[1:].view(2, 10)
    result = launcher._Tcgen05GroupedStaticMetadataResult(
        problem_sizes=None if runtime_extent else workspace,
        starts=None if runtime_extent else layout,
        total_clusters=2,
        runtime_tile_records=workspace if runtime_extent else None,
    )
    entry = launcher._Tcgen05GroupedStaticMetadataCacheEntry(
        layout_ref=weakref.ref(layout),
        n_sizes_ref=None,
        k_sizes_ref=None,
        has_m_tail=False,
        has_n_tail=False,
        result=result,
    )
    plan = {
        "kind": "tcgen05_grouped_static_persistent",
        "problem_sizes_arg": "workspace",
        "starts_arg": "starts",
        "runtime_tile_records_arg": "workspace",
        "total_clusters_arg": "total_clusters",
    }
    kernel = SimpleNamespace(_helion_cute_wrapper_plans=[plan])
    monkeypatch.setattr(
        launcher, "_tcgen05_grouped_static_layout_arg", lambda *args: layout
    )
    monkeypatch.setattr(
        launcher, "_build_tcgen05_grouped_static_metadata", lambda *args: entry
    )
    built = launcher._build_cute_schema_and_args(kernel, (layout,), (1, 1, 1))
    pointer = next(
        pointer for pointer in fake_runtime if pointer.address == workspace.data_ptr()
    )
    assert pointer.alignment == 4
    workspace_schema = next(
        schema for schema in built.schema if schema[1] == "workspace"
    )
    kind = (
        "wrapper_tensor_runtime_leading_extent" if runtime_extent else "wrapper_tensor"
    )
    assert workspace_schema == (
        kind,
        "workspace",
        "torch.int32",
        2,
        (10,) if runtime_extent else (2, 10),
        (10, 1),
        4,
    )


@pytest.mark.parametrize(
    "schema,expected",
    [
        (("tensor", "torch.float16", 1, 2), "arg0_shape0: cutlass.Int64"),
        (("tensor", "torch.float16", 1, (16,), (1,), 2), "arg0_shape0 = 16"),
        (
            ("wrapper_tensor", "workspace", "torch.int32", 1, (16,), (1,), 4),
            "cute.make_layout((16,), stride=(1,))",
        ),
        (
            (
                "wrapper_tensor_runtime_leading_extent",
                "workspace",
                "torch.int32",
                2,
                (10,),
                (10, 1),
                4,
            ),
            "workspace_shape0: cutlass.Int64",
        ),
    ],
)
def test_wrapper_codegen_accepts_alignment_specialized_schemas(
    schema: tuple[object, ...], expected: str
) -> None:
    pytest.importorskip("cutlass")
    wrapper = launcher._create_cute_wrapper(SimpleNamespace(), (schema,), (32, 1, 1))
    assert expected in inspect.getsource(cast("Any", wrapper))


def _cuda_tensor(pointer: int, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    tensor = MagicMock(spec=torch.Tensor)
    tensor.device = torch.device("cuda", 0)
    tensor.dtype = dtype
    tensor.ndim = 1
    tensor.data_ptr.return_value = pointer
    tensor.is_neg.return_value = False
    tensor.shape = torch.Size((16,))
    tensor.size.side_effect = lambda dim=None: (16,) if dim is None else 16
    tensor.stride.side_effect = lambda dim=None: (1,) if dim is None else 1
    return cast("torch.Tensor", tensor)


class _ExecutionArgs:
    def __init__(self, by_reference: bool) -> None:
        self.by_reference = by_reference

    def generate_execution_args(
        self, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> tuple[list[object], list[object]]:
        result: list[object] = []
        for arg in args:
            if isinstance(arg, _Pointer):
                result.append(
                    ctypes.addressof(arg.cell) if self.by_reference else arg.address
                )
            elif isinstance(arg, _Stream):
                result.append(arg.value)
            else:
                result.append(arg)
        return result, list(args)


class _Executor:
    def __init__(self, by_reference: bool, pointer_index: int = 0) -> None:
        self.by_reference = by_reference
        self.pointer_index = pointer_index
        self.calls: list[tuple[int, int]] = []

    def run_compiled_program(self, args: list[object]) -> str:
        first = cast("int", args[self.pointer_index])
        pointer = (
            ctypes.c_uint64.from_address(first).value if self.by_reference else first
        )
        self.calls.append((pointer, cast("int", args[-1])))
        return "launched"


def _compiled(executor: object, by_reference: bool) -> launcher._CompiledCuteLauncher:
    compiled = launcher._CompiledCuteLauncher(object(), None)
    compiled._compiled = SimpleNamespace(
        execution_args=_ExecutionArgs(by_reference), _default_executor=executor
    )
    return compiled


def _capi_executor_class() -> type:
    """A C-API ``JitExecutor`` whose entry point records its packed arguments.

    ``JitExecutor.__init__`` needs a compiled module; the fields that
    ``_get_invoke_packed_args`` reads are set directly instead.  The recorded
    stream is the last marshalled argument, followed by the cuda-result slot.
    """
    jit_executor = pytest.importorskip("cutlass.base_dsl.jit_executor")

    class _CapiExecutor(jit_executor.JitExecutor):
        def __init__(
            self, by_reference: bool, pointer_index: int = 0, error_code: int = 0
        ) -> None:
            self.by_reference = by_reference
            self.pointer_index = pointer_index
            self.error_code = error_code
            self._has_cuda_result = True
            if isinstance(
                getattr(jit_executor.JitExecutor, "cuda_result", None), property
            ):
                # CuTe DSL 4.9.0 gives each launching thread a status cell of
                # its own, made at the thread's first launch.
                self._cuda_result_type = ctypes.c_int32
            else:
                self.cuda_result = ctypes.c_int32(0)
                self._cuda_result_addr = ctypes.addressof(self.cuda_result)
            self._kernel_ptrs = None
            self._num_extra_args = 1
            self._tls = threading.local()
            self.calls: list[tuple[int, int]] = []
            self.run_compiled_program_calls = 0

        def capi_func(self, packed: ctypes.Array[ctypes.c_void_p]) -> None:
            first = cast("int", packed[self.pointer_index])
            pointer = (
                ctypes.c_uint64.from_address(first).value
                if self.by_reference
                else first
            )
            self.calls.append((pointer, cast("int", packed[len(packed) - 2])))
            result_address = cast("int", packed[len(packed) - 1])
            ctypes.c_int32.from_address(result_address).value = self.error_code

        def run_compiled_program(self, exe_args: list[object]) -> int | None:
            self.run_compiled_program_calls += 1
            return 0

    return _CapiExecutor


def _require_probe_visible_cells(pointers: list[_Pointer]) -> None:
    """The fast relaunch probe only dereferences by-reference cells above the
    launcher's host address floor, which fits the Linux user-space layout the
    CUDA-only fast path runs under. macOS arm64 allocates every host cell
    below it, so by-reference detection cannot be exercised there."""
    if any(
        ctypes.addressof(pointer.cell) <= launcher._CUTE_HOST_CELL_ADDRESS_FLOOR
        for pointer in pointers
    ):
        pytest.skip("host ctypes cells sit below the fast relaunch address floor")


def _mock_cuda_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = launcher.importlib.import_module
    monkeypatch.setattr(
        launcher.importlib,
        "import_module",
        lambda name: (
            SimpleNamespace(CUstream=_Stream)
            if name == "cuda.bindings.driver"
            else original_import(name)
        ),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    # CPU-only torch builds (Metal, XPU, TPU, Pallas interpret) do not define
    # the CUDA stream accessor; create it for the mocked launch either way.
    monkeypatch.setattr(
        torch._C,
        "_cuda_getCurrentRawStream",
        lambda device: 0xD00,
        raising=False,
    )


def test_a_launch_without_a_tensor_has_no_fast_relaunch(
    fake_runtime: list[_Pointer], monkeypatch: pytest.MonkeyPatch
) -> None:
    """It runs on the current device, which can be another one the next time."""
    _mock_cuda_driver(monkeypatch)
    kernel = SimpleNamespace()
    launch = launcher._build_cute_schema_and_args(kernel, (2,), (1, 1, 1))
    fastpath = launcher._cute_build_fast_relaunch(
        kernel,
        (2,),
        (1, 1, 1),
        (32, 1, 1),
        None,
        launch,
        _compiled(_Executor(False), False),
    )
    assert fastpath is None


@pytest.mark.parametrize("by_reference", [False, True])
@pytest.mark.parametrize(
    "initial,replacement,hit",
    [
        (0x1000, 0x2000, True),
        (0x1000, 0x2002, False),
        (0x1002, 0x2006, True),
        # A 16-byte pointer is the 16-byte wrapper's, which the marshalled
        # path launches it through.
        (0x1002, 0x2000, False),
    ],
)
def test_fast_relaunch_respects_compiled_alignment_before_patching(
    fake_runtime: list[_Pointer],
    monkeypatch: pytest.MonkeyPatch,
    by_reference: bool,
    initial: int,
    replacement: int,
    hit: bool,
) -> None:
    _mock_cuda_driver(monkeypatch)
    kernel = SimpleNamespace()
    original = _cuda_tensor(initial)
    launch = launcher._build_cute_schema_and_args(kernel, (original,), (1, 1, 1))
    executor = _Executor(by_reference)
    fastpath = launcher._cute_build_fast_relaunch(
        kernel,
        (original,),
        (1, 1, 1),
        (32, 1, 1),
        None,
        launch,
        _compiled(executor, by_reference),
    )
    if by_reference:
        _require_probe_visible_cells(fake_runtime)
    assert fastpath is not None
    expected_alignment = 16 if initial == 0x1000 else 2
    assert all(pointer.alignment == expected_alignment for pointer in fake_runtime)
    # A lazily negated view misses the guard (the launcher then refuses it).
    negative = _cuda_tensor(initial)
    cast("MagicMock", negative).is_neg.return_value = True
    assert fastpath.try_launch((negative,), (1, 1, 1), (32, 1, 1), None) == (
        False,
        None,
    )
    assert executor.calls == []
    result = fastpath.try_launch(
        (_cuda_tensor(replacement),), (1, 1, 1), (32, 1, 1), None
    )
    assert result == ((True, "launched") if hit else (False, None))
    assert executor.calls == ([(replacement, 0xD00)] if hit else [])
    if not hit:
        assert fastpath.try_launch((original,), (1, 1, 1), (32, 1, 1), None) == (
            True,
            "launched",
        )
        assert executor.calls == [(initial, 0xD00)]


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
@pytest.mark.parametrize("by_reference", [False, True])
def test_fast_relaunch_enters_capi_executor_with_owned_packed_args(
    fake_runtime: list[_Pointer], monkeypatch: pytest.MonkeyPatch, by_reference: bool
) -> None:
    executor = _capi_executor_class()(by_reference, pointer_index=1)
    _mock_cuda_driver(monkeypatch)
    kernel = SimpleNamespace()
    args = (3, _cuda_tensor(0x1000), _cuda_tensor(0x5000))
    launch = launcher._build_cute_schema_and_args(kernel, args, (1, 1, 1))
    fastpath = launcher._cute_build_fast_relaunch(
        kernel,
        args,
        (1, 1, 1),
        (32, 1, 1),
        None,
        launch,
        _compiled(executor, by_reference),
    )
    if by_reference:
        _require_probe_visible_cells(fake_runtime)
    assert fastpath is not None
    assert fastpath.packed_args is not None
    # The owned copy ends with the status slot, which names a cell of the
    # relaunch's own and not the executor's (every other launch of the
    # executor writes that one), and holds the by-value stream handle in the
    # slot the probe found.
    assert len(fastpath.packed_args) == len(fastpath.exe_args) + 1
    status_slot = fastpath.packed_args[len(fastpath.exe_args)]
    assert status_slot == ctypes.addressof(fastpath.cuda_result)
    assert status_slot != ctypes.addressof(executor.cuda_result)
    assert executor.calls == []

    assert fastpath.try_launch(
        (3, _cuda_tensor(0x2000), _cuda_tensor(0x6000)), (1, 1, 1), (32, 1, 1), None
    ) == (True, 0)
    assert executor.calls == [(0x2000, 0xD00)]
    # A second call with another pointer and stream is written before launch.
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda device: 0xE00)
    assert fastpath.try_launch(
        (3, _cuda_tensor(0x3000), _cuda_tensor(0x6000)), (1, 1, 1), (32, 1, 1), None
    ) == (True, 0)
    assert executor.calls == [(0x2000, 0xD00), (0x3000, 0xE00)]
    assert executor.run_compiled_program_calls == 0
    # Metadata misses still never touch the executor.
    assert fastpath.try_launch(
        (3, _cuda_tensor(0x3002), _cuda_tensor(0x6000)), (1, 1, 1), (32, 1, 1), None
    ) == (False, None)
    assert len(executor.calls) == 2


def _capi_fastpath(
    monkeypatch: pytest.MonkeyPatch, executor: Any
) -> launcher._CuteFastRelaunch:
    """The relaunch state of a one-tensor launch through ``executor``."""
    _mock_cuda_driver(monkeypatch)
    kernel = SimpleNamespace()
    original = _cuda_tensor(0x1000)
    launch = launcher._build_cute_schema_and_args(kernel, (original,), (1, 1, 1))
    fastpath = launcher._cute_build_fast_relaunch(
        kernel,
        (original,),
        (1, 1, 1),
        (32, 1, 1),
        None,
        launch,
        _compiled(executor, False),
    )
    assert fastpath is not None
    return fastpath


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
def test_fast_relaunch_reads_the_status_of_its_own_launch(
    fake_runtime: list[_Pointer], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The executor of CuTe DSL 4.8.1 has one status cell for all of its
    # launches, and only the relaunch takes the relaunch's lock: a launch of
    # the same executor on another thread, through ``run_compiled_program``,
    # can write the cell between the relaunch's entry and its read.  The entry
    # here ends with such a write, of a launch that succeeded.
    executor = _capi_executor_class()(False, error_code=9)
    common = pytest.importorskip("cutlass.base_dsl.common")
    entry = executor.capi_func

    def entry_then_another_launch(packed: ctypes.Array[ctypes.c_void_p]) -> None:
        entry(packed)
        executor.cuda_result.value = 0

    executor.capi_func = entry_then_another_launch
    fastpath = _capi_fastpath(monkeypatch, executor)
    assert fastpath.packed_args is not None
    with pytest.raises(common.DSLCudaRuntimeError, match="error code: 9"):
        fastpath.try_launch((_cuda_tensor(0x2000),), (1, 1, 1), (32, 1, 1), None)
    assert executor.calls == [(0x2000, 0xD00)]
    # And the other way around: the relaunch succeeds while the executor's
    # cell holds the status of a launch that failed, which it leaves there.
    executor.error_code = 0
    executor.capi_func = entry
    fastpath = _capi_fastpath(monkeypatch, executor)
    executor.cuda_result.value = 9
    assert fastpath.try_launch(
        (_cuda_tensor(0x3000),), (1, 1, 1), (32, 1, 1), None
    ) == (True, 0)
    assert executor.cuda_result.value == 9


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
def test_fast_relaunch_keeps_the_executor_launch_without_a_status_slot(
    fake_runtime: list[_Pointer], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The packed copy takes the slot behind the arguments for the status
    # cell only where the executor packed its own cell's address.  Anything
    # else there is a packing that this module does not know: the relaunch
    # keeps the executor's own launch.
    executor = _capi_executor_class()(False)
    elsewhere = ctypes.c_int32(0)
    pack = executor._get_invoke_packed_args

    def pack_with_another_cell(
        exe_args: list[object],
    ) -> ctypes.Array[ctypes.c_void_p]:
        packed = pack(exe_args)
        packed[len(exe_args)] = ctypes.addressof(elsewhere)
        return packed

    executor._get_invoke_packed_args = pack_with_another_cell
    fastpath = _capi_fastpath(monkeypatch, executor)
    assert fastpath.packed_args is None
    assert fastpath.try_launch(
        (_cuda_tensor(0x2000),), (1, 1, 1), (32, 1, 1), None
    ) == (True, 0)
    assert executor.run_compiled_program_calls == 1
    assert executor.calls == []


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
@pytest.mark.parametrize(
    "error_code,name",
    [
        (1, "cudaErrorInvalidValue"),
        # (A status that the driver's enumeration, the default of the DSL's
        # helper, has no name for.)
        (9, "cudaErrorInvalidConfiguration"),
    ],
)
def test_fast_relaunch_capi_executor_raises_cuda_errors(
    fake_runtime: list[_Pointer],
    monkeypatch: pytest.MonkeyPatch,
    error_code: int,
    name: str,
) -> None:
    # The entry's status is the CUDA runtime API's (``cudaError_t``), and it
    # is named as ``JitExecutor.run_compiled_program`` names it.
    executor = _capi_executor_class()(False, error_code=error_code)
    common = pytest.importorskip("cutlass.base_dsl.common")
    fastpath = _capi_fastpath(monkeypatch, executor)
    with pytest.raises(common.DSLCudaRuntimeError, match=name):
        fastpath.try_launch((_cuda_tensor(0x2000),), (1, 1, 1), (32, 1, 1), None)
    assert executor.calls == [(0x2000, 0xD00)]


@pytest.mark.parametrize("mode", ("eligible", "excluded-plan", "rejit-fails"))
def test_fastpath_builder_rehosts_fresh_tvm_ffi_compiles_only_when_eligible(
    fake_runtime: list[_Pointer], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    tvm_ffi_provider = pytest.importorskip("cutlass.cutlass_dsl.tvm_ffi_provider")
    _mock_cuda_driver(monkeypatch)
    # What a fresh ``cute.compile`` under --enable-tvm-ffi returns: no
    # JitExecutor, so the fastpath cannot be probed against it directly.
    fresh = object.__new__(tvm_ffi_provider.TVMFFIJitCompiledFunctionBase)
    fresh.ir_module = object()
    fresh.function_name = "fresh_entry"
    fresh.has_gpu_module = True
    executor = _Executor(False)
    rehosted = SimpleNamespace(
        execution_args=_ExecutionArgs(False),
        _default_executor=None,
        to=lambda device=None: executor,
    )
    rejit_calls: list[tuple[object, str, bool]] = []

    def rejit(
        self: object, module: object, function_name: str, *, has_gpu_module: bool
    ) -> object:
        rejit_calls.append((module, function_name, has_gpu_module))
        if mode == "rejit-fails":
            raise RuntimeError("no host JIT here")
        return rehosted

    monkeypatch.setattr(
        launcher._CompiledCuteLauncher, "_jit_cuda_dialect_function", rejit
    )
    kernel = SimpleNamespace(
        _helion_cute_wrapper_plans=(
            [{"kind": "gathered_mma_tma"}] if mode == "excluded-plan" else []
        )
    )
    original = _cuda_tensor(0x1000)
    launch = launcher._build_cute_schema_and_args(kernel, (original,), (1, 1, 1))
    compiled = launcher._CompiledCuteLauncher(object(), None)
    compiled._compiled = fresh
    fastpath = launcher._cute_build_fast_relaunch(
        kernel, (original,), (1, 1, 1), (32, 1, 1), None, launch, compiled
    )
    if mode == "excluded-plan":
        # Kernels outside the fastpath keep the tvm-ffi launch and never pay
        # for the re-JIT.
        assert fastpath is None and rejit_calls == []
        assert compiled._compiled is fresh and compiled._capi_compiled is None
        return
    assert rejit_calls == [(fresh.ir_module, "fresh_entry", True)]
    if mode == "rejit-fails":
        assert fastpath is None and compiled._compiled is fresh
        assert compiled._capi_compiled is None
        return
    assert fastpath is not None
    # The C-API twin serves the fast relaunch; the tvm-ffi function keeps
    # serving the full path and the twin is memoised for later builds.
    assert compiled._compiled is fresh
    assert compiled._capi_compiled is rehosted
    assert compiled.capi_function() is rehosted and len(rejit_calls) == 1
    assert fastpath.executor is executor
    assert fastpath.try_launch(
        (_cuda_tensor(0x2000),), (1, 1, 1), (32, 1, 1), None
    ) == (True, "launched")
    assert executor.calls == [(0x2000, 0xD00)]


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
def test_fast_relaunch_wraps_capi_entry_failures_like_run_compiled_program(
    fake_runtime: list[_Pointer], monkeypatch: pytest.MonkeyPatch
) -> None:
    common = pytest.importorskip("cutlass.base_dsl.common")
    executor = _capi_executor_class()(False)

    def crash(packed: object) -> None:
        raise OSError("entry point faulted")

    executor.capi_func = crash
    _mock_cuda_driver(monkeypatch)
    kernel = SimpleNamespace()
    original = _cuda_tensor(0x1000)
    launch = launcher._build_cute_schema_and_args(kernel, (original,), (1, 1, 1))
    fastpath = launcher._cute_build_fast_relaunch(
        kernel,
        (original,),
        (1, 1, 1),
        (32, 1, 1),
        None,
        launch,
        _compiled(executor, False),
    )
    assert fastpath is not None and fastpath.packed_args is not None
    with pytest.raises(common.DSLRuntimeError, match="Runtime Crash") as info:
        fastpath.try_launch((_cuda_tensor(0x2000),), (1, 1, 1), (32, 1, 1), None)
    assert isinstance(info.value.cause, OSError)


def test_direct_launch_setup_failure_keeps_run_compiled_program(
    fake_runtime: list[_Pointer], monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _capi_executor_class()(False)
    # A packing-internals change in cutlass must not disable the whole
    # fastpath; only the direct C entry is given up.
    monkeypatch.setattr(
        type(executor),
        "_get_invoke_packed_args",
        lambda self, exe_args: (_ for _ in ()).throw(AttributeError("renamed")),
    )
    _mock_cuda_driver(monkeypatch)
    kernel = SimpleNamespace()
    original = _cuda_tensor(0x1000)
    launch = launcher._build_cute_schema_and_args(kernel, (original,), (1, 1, 1))
    compiled = _compiled(executor, False)
    fastpath = launcher._cute_build_fast_relaunch(
        kernel,
        (original,),
        (1, 1, 1),
        (32, 1, 1),
        None,
        launch,
        compiled,
    )
    assert fastpath is not None and fastpath.packed_args is None
    # The launches of the executor write their status to one cell.
    assert fastpath.lock is compiled._launch_lock
    assert fastpath.try_launch(
        (_cuda_tensor(0x2000),), (1, 1, 1), (32, 1, 1), None
    ) == (True, 0)
    assert executor.run_compiled_program_calls == 1 and executor.calls == []


def test_fastpath_builder_refuses_a_pointer_weaker_than_compiled_schema(
    fake_runtime: list[_Pointer], monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_cuda_driver(monkeypatch)
    kernel = SimpleNamespace()
    launch = launcher._build_cute_schema_and_args(
        kernel, (_cuda_tensor(0x1000),), (1, 1, 1)
    )
    executor = _Executor(False)
    fastpath = launcher._cute_build_fast_relaunch(
        kernel,
        (_cuda_tensor(0x1002),),
        (1, 1, 1),
        (32, 1, 1),
        None,
        launch,
        _compiled(executor, False),
    )
    assert fastpath is None
    assert executor.calls == []
    assert len(fake_runtime) == 1


@pytest.mark.parametrize("by_reference", [False, True])
def test_fastpath_tracks_each_pointer_alignment_among_scalar_arguments(
    fake_runtime: list[_Pointer], monkeypatch: pytest.MonkeyPatch, by_reference: bool
) -> None:
    _mock_cuda_driver(monkeypatch)
    kernel = SimpleNamespace()
    args = (3, _cuda_tensor(0x1002), 7, _cuda_tensor(0x5000))
    launch = launcher._build_cute_schema_and_args(kernel, args, (1, 1, 1))
    executor = _Executor(by_reference, pointer_index=1)
    fastpath = launcher._cute_build_fast_relaunch(
        kernel,
        args,
        (1, 1, 1),
        (32, 1, 1),
        None,
        launch,
        _compiled(executor, by_reference),
    )
    if by_reference:
        _require_probe_visible_cells(fake_runtime)
    assert fastpath is not None
    assert [pointer.alignment for pointer in fake_runtime] == [2, 16, 2, 16, 2, 16]
    assert fastpath.try_launch(
        (3, _cuda_tensor(0x2002), 7, _cuda_tensor(0x6002)),
        (1, 1, 1),
        (32, 1, 1),
        None,
    ) == (False, None)
    assert executor.calls == []
    assert fastpath.try_launch(
        (3, _cuda_tensor(0x2002), 7, _cuda_tensor(0x6000)),
        (1, 1, 1),
        (32, 1, 1),
        None,
    ) == (True, "launched")
    assert executor.calls == [(0x2002, 0xD00)]


@pytest.mark.parametrize("by_reference", [False, True])
def test_fast_relaunch_raw_launch_compares_the_host_call_as_spelled(
    fake_runtime: list[_Pointer], monkeypatch: pytest.MonkeyPatch, by_reference: bool
) -> None:
    # The entry hands the relaunch the grid tuple and keyword arguments as
    # the generated host code spells them; anything else (another grid,
    # block, an option, a missing record) goes through the normalizing path.
    _mock_cuda_driver(monkeypatch)
    kernel = SimpleNamespace()
    original = _cuda_tensor(0x1000)
    launch = launcher._build_cute_schema_and_args(kernel, (original,), (1, 1, 1))
    executor = _Executor(by_reference)
    fastpath = launcher._cute_build_fast_relaunch(
        kernel,
        (original,),
        (1, 1, 1),
        (32, 1, 1),
        None,
        launch,
        _compiled(executor, by_reference),
    )
    if by_reference:
        _require_probe_visible_cells(fake_runtime)
    assert fastpath is not None
    assert fastpath.cxx_guards is None  # mocks are not torch.Tensor objects
    miss = (False, None)
    tensor = _cuda_tensor(0x2000)
    assert fastpath.try_launch_raw((tensor,), (1,), {"block": (32, 1, 1)}) == miss
    fastpath.raw_grid = (1,)
    fastpath.raw_kwargs = {"block": (32, 1, 1)}
    assert fastpath.try_launch_raw((tensor,), (1,), {"block": (32, 1, 1)}) == (
        True,
        "launched",
    )
    assert executor.calls == [(0x2000, 0xD00)]
    assert fastpath.try_launch_raw((tensor,), (2,), {"block": (32, 1, 1)}) == miss
    assert fastpath.try_launch_raw((tensor,), (1,), {"block": (64, 1, 1)}) == miss
    assert (
        fastpath.try_launch_raw(
            (tensor,), (1,), {"block": (32, 1, 1), "cute_compile_options": "--x"}
        )
        == miss
    )
    assert fastpath.try_launch_raw((tensor, 3), (1,), {"block": (32, 1, 1)}) == miss
    assert executor.calls == [(0x2000, 0xD00)]


def test_fast_relaunch_scalar_guards_match_type_and_value(
    fake_runtime: list[_Pointer], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Scalars compare as (type, value) first; a value the exact compare
    # cannot settle (NaN) falls back to the normalizing guard, which compares
    # a NaN bit for bit.
    _mock_cuda_driver(monkeypatch)
    kernel = SimpleNamespace()
    args = (3, _cuda_tensor(0x1000), 0.5, float("nan"))
    launch = launcher._build_cute_schema_and_args(kernel, args, (1, 1, 1))
    executor = _Executor(False, pointer_index=1)
    fastpath = launcher._cute_build_fast_relaunch(
        kernel, args, (1, 1, 1), (32, 1, 1), None, launch, _compiled(executor, False)
    )
    assert fastpath is not None
    assert [(index, kind) for index, kind, _value in fastpath.scalar_fast] == [
        (0, int),
        (2, float),
        (3, float),
    ]

    def relaunch(*scalars: object) -> tuple[bool, object]:
        a, b, c = scalars
        return fastpath.try_launch(
            (a, _cuda_tensor(0x2000), b, c), (1, 1, 1), (32, 1, 1), None
        )

    assert relaunch(3, 0.5, float("nan")) == (True, "launched")
    assert relaunch(4, 0.5, float("nan")) == (False, None)
    assert relaunch(3.0, 0.5, float("nan")) == (False, None)
    assert relaunch(True, 0.5, float("nan")) == (False, None)
    assert relaunch(3, 0.25, float("nan")) == (False, None)
    assert relaunch(3, 0.5, 1.0) == (False, None)
    # A NaN of another sign or payload is another argument: the float travels
    # by value and is pinned in the relaunch's argument array, so a hit would
    # launch with the pinned NaN in place of the caller's.
    assert relaunch(3, 0.5, -float("nan")) == (False, None)
    payload = struct.unpack("!d", bytes.fromhex("7ff8000000000001"))[0]
    assert relaunch(3, 0.5, payload) == (False, None)
    assert relaunch(3, 0.5, float("nan")) == (True, "launched")
    assert executor.calls == [(0x2000, 0xD00), (0x2000, 0xD00)]


@pytest.mark.parametrize("pinned,other", [(0.0, -0.0), (-0.0, 0.0)])
def test_fast_relaunch_distinguishes_the_sign_of_a_zero_scalar(
    fake_runtime: list[_Pointer],
    monkeypatch: pytest.MonkeyPatch,
    pinned: float,
    other: float,
) -> None:
    # -0.0 == 0.0, but the float travels by value and is pinned in the
    # relaunch's argument array -- a division by it would produce infinities of
    # the wrong sign.  The normalizing guard's hex compare distinguished them;
    # so does the exact compare now.
    _mock_cuda_driver(monkeypatch)
    kernel = SimpleNamespace()
    args = (pinned, _cuda_tensor(0x1000))
    launch = launcher._build_cute_schema_and_args(kernel, args, (1, 1, 1))
    executor = _Executor(False, pointer_index=1)
    fastpath = launcher._cute_build_fast_relaunch(
        kernel, args, (1, 1, 1), (32, 1, 1), None, launch, _compiled(executor, False)
    )
    assert fastpath is not None
    assert fastpath.try_launch(
        (other, _cuda_tensor(0x2000)), (1, 1, 1), (32, 1, 1), None
    ) == (False, None)
    assert fastpath.try_launch(
        (pinned, _cuda_tensor(0x2000)), (1, 1, 1), (32, 1, 1), None
    ) == (True, "launched")
    assert executor.calls == [(0x2000, 0xD00)]


def test_the_raw_launch_is_recorded_only_for_the_fastpaths_own_launch(
    fake_runtime: list[_Pointer], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The entry recorded the raw (grid, kwargs) of whichever call first found
    # none, so a concurrent first launch with another grid could leave its
    # spelling on a fastpath pinned to a different grid, and the raw relaunch
    # then launched the pinned grid.
    _mock_cuda_driver(monkeypatch)
    kernel = SimpleNamespace()
    original = _cuda_tensor(0x1000)
    launch = launcher._build_cute_schema_and_args(kernel, (original,), (2, 1, 1))
    executor = _Executor(False)
    fastpath = launcher._cute_build_fast_relaunch(
        kernel,
        (original,),
        (2, 1, 1),
        (32, 1, 1),
        None,
        launch,
        _compiled(executor, False),
    )
    assert fastpath is not None and fastpath.raw_grid is None
    kernel._helion_cute_fastpath = fastpath
    block = {"block": (32, 1, 1)}
    launcher._cute_record_raw_launch(kernel, (1,), block, (1, 1, 1), (32, 1, 1), None)
    assert fastpath.raw_grid is None and fastpath.raw_kwargs is None
    launcher._cute_record_raw_launch(kernel, (2,), block, (2, 1, 1), (64, 1, 1), None)
    assert fastpath.raw_grid is None
    launcher._cute_record_raw_launch(kernel, (2,), block, (2, 1, 1), (32, 1, 1), "--x")
    assert fastpath.raw_grid is None
    launcher._cute_record_raw_launch(kernel, (2,), block, (2, 1, 1), (32, 1, 1), None)
    assert fastpath.raw_grid == (2,) and fastpath.raw_kwargs == block
    # The first record stays.
    launcher._cute_record_raw_launch(kernel, (2, 1), block, (2, 1, 1), (32, 1, 1), None)
    assert fastpath.raw_grid == (2,)
    assert fastpath.try_launch_raw((_cuda_tensor(0x2000),), (1,), block) == (
        False,
        None,
    )
    assert fastpath.try_launch_raw((_cuda_tensor(0x2000),), (2,), block) == (
        True,
        "launched",
    )


def test_fast_relaunch_cxx_guard_accelerates_but_python_guards_decide(
    fake_runtime: list[_Pointer], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A passing C++ check (type, dtype, device, requires_grad, dispatch keys,
    # sizes, strides) stands in for the Python metadata guards; a failing
    # one (e.g. requires_grad differs) hands the decision to them.
    _mock_cuda_driver(monkeypatch)
    kernel = SimpleNamespace()
    original = _cuda_tensor(0x1000)
    launch = launcher._build_cute_schema_and_args(kernel, (original,), (1, 1, 1))
    executor = _Executor(False)
    fastpath = launcher._cute_build_fast_relaunch(
        kernel,
        (original,),
        (1, 1, 1),
        (32, 1, 1),
        None,
        launch,
        _compiled(executor, False),
    )
    assert fastpath is not None
    seen: list[tuple[object, ...]] = []

    def check(*tensors: object) -> bool:
        seen.append(tensors)
        return False

    fastpath.cxx_check = check
    other_dtype = _cuda_tensor(0x2000, dtype=torch.float32)
    assert fastpath.try_launch((other_dtype,), (1, 1, 1), (32, 1, 1), None) == (
        False,
        None,
    )
    same = _cuda_tensor(0x2000)
    assert fastpath.try_launch((same,), (1, 1, 1), (32, 1, 1), None) == (
        True,
        "launched",
    )
    assert seen == [(other_dtype,), (same,)]
    fastpath.cxx_check = lambda *tensors: True
    assert fastpath.try_launch((other_dtype,), (1, 1, 1), (32, 1, 1), None) == (
        True,
        "launched",
    )
    # The alignment of the compiled schema is checked on the gathered
    # pointers whichever guard decided.
    assert fastpath.try_launch(
        (_cuda_tensor(0x2002),), (1, 1, 1), (32, 1, 1), None
    ) == (False, None)
    assert executor.calls == [(0x2000, 0xD00), (0x2000, 0xD00)]


def test_cxx_tensor_guards_pin_dtype_shape_stride_and_device() -> None:
    guards_module = pytest.importorskip("torch._C._dynamo.guards")
    assert hasattr(guards_module, "TensorGuards")
    a = torch.empty((4, 8), dtype=torch.float16)
    b = torch.empty((8,), dtype=torch.float32)
    tensor_guards = (
        (0, "cpu", None, a.dtype, (4, 8), (8, 1), 16),
        (2, "cpu", None, b.dtype, (8,), (1,), 16),
    )
    cxx = launcher._cute_cxx_tensor_guards((a, 1, b), tensor_guards)
    assert cxx is not None
    check = cast("Any", cxx).check
    assert check(a, b)
    assert check(torch.empty_like(a), torch.empty_like(b))
    assert not check(a[:, :4], b)
    assert not check(a.t().contiguous().t(), b)
    assert not check(a.to(torch.bfloat16), b)
    assert not check(a, b.requires_grad_(True))
    assert not check(a, 3)
    # Mocks (no torch.Tensor type) leave the Python guards alone.
    assert (
        launcher._cute_cxx_tensor_guards(
            (_cuda_tensor(0x1000),), ((0, "cuda", 0, torch.float16, (16,), (1,), 16),)
        )
        is None
    )


def test_cxx_tensor_guards_take_a_parameter_as_its_own_type() -> None:
    pytest.importorskip("torch._C._dynamo.guards")
    # A module's weight reaches a kernel as a Parameter: it is guarded in
    # C++ like a plain tensor, and the guard pins the type it saw.
    weight = torch.nn.Parameter(torch.empty((8,), dtype=torch.float32))
    tensor_guards = ((0, "cpu", None, weight.dtype, (8,), (1,), 16),)
    cxx = launcher._cute_cxx_tensor_guards((weight,), tensor_guards)
    assert cxx is not None
    check = cast("Any", cxx).check
    assert check(weight)
    assert check(torch.nn.Parameter(torch.empty_like(weight)))
    assert not check(torch.nn.Parameter(torch.empty((4,), dtype=torch.float32)))
    # A plain tensor of the same metadata is another type: the C++ guard
    # misses and the Python guards decide.
    assert not check(torch.empty((8,), dtype=torch.float32, requires_grad=True))

    # Any other subclass, one of Parameter included, may answer for its
    # metadata itself: it stays with the Python guards, which ask it.
    class Subclass(torch.Tensor):
        pass

    class Derived(torch.nn.Parameter):
        pass

    for other in (weight.detach().as_subclass(Subclass), Derived(torch.empty((8,)))):
        assert launcher._cute_cxx_tensor_guards((other,), tensor_guards) is None


_GENERAL = fast_relaunch.CuteFastRelaunch.launch_general


class _RecordingEntry:
    """A C entry of a packed launch: records the pointer behind the cell of
    its first argument, the second argument's by-value pointer and the
    stream, and answers the launch with ``error_code``."""

    def __init__(self, cell: ctypes.c_uint64, result: ctypes.c_int32) -> None:
        self.cell = cell
        self.result = result
        self.error_code = 0
        self.failure: Exception | None = None
        self.calls: list[tuple[int, int | None, int | None]] = []

    def __call__(self, packed: ctypes.Array[ctypes.c_void_p]) -> None:
        if self.failure is not None:
            raise self.failure
        self.calls.append((self.cell.value, packed[1], packed[2]))
        self.result.value = self.error_code


class _MarshallingExecutor:
    """An executor that is no ``JitExecutor``: the launch packs its own
    arguments."""

    def run_compiled_program(self, exe_args: list[object]) -> str:
        return "launched"


def _hand_built_fastpath(
    monkeypatch: pytest.MonkeyPatch,
    *,
    packed: bool = True,
    alias_guard: object | None = None,
    cuda_result: bool = True,
) -> tuple[Any, _RecordingEntry]:
    """The relaunch state of the launch ``(a, 3, b, 0.0)`` over real CPU
    tensors, which the C++ guard takes: ``a`` of 64 FP32 elements at a
    16-byte boundary, behind a by-reference cell, and ``b`` of 8 int64
    elements 8 bytes past one (compiled for an 8-byte alignment), in a
    by-value slot beside the stream's."""
    pytest.importorskip("torch._C._dynamo.guards")
    _mock_cuda_driver(monkeypatch)
    a = torch.empty(64)
    b = torch.empty(9, dtype=torch.int64)[1:]
    args = (a, 3, b, 0.0)
    tensor_guards = (
        (0, "cpu", None, a.dtype, (64,), (1,), 16),
        (2, "cpu", None, b.dtype, (8,), (1,), 8),
    )
    cell = ctypes.c_uint64(0)
    result = ctypes.c_int32(0)
    packed_args = (ctypes.c_void_p * 3)()
    packed_args[0] = ctypes.addressof(cell)
    packed_args[2] = 0xD00
    entry = _RecordingEntry(cell, result)
    fastpath = fast_relaunch.CuteFastRelaunch(
        executor=_MarshallingExecutor(),
        exe_args=[None, None, None],
        tensor_guards=tensor_guards,
        scalar_guards=(
            _CuteLastScalarArgGuard(1, False, "int", 3),
            _CuteLastScalarArgGuard(3, False, "float", (0.0).hex()),
        ),
        constexpr_flags=(False, False, False, False),
        tensor_slots=((0, None, cell), (2, 1, None)),
        by_ref_writers=[],
        by_val_slots=[2],
        arg_count=4,
        grid=(1, 1, 1),
        block=(32, 1, 1),
        compile_options=None,
        device_index=0,
        last_raw=0xD00,
        keepalive=(),
        packed_launch=(
            fast_relaunch.PackedLaunch(
                packed_args=packed_args,
                capi_func=entry,
                cuda_result=result if cuda_result else None,
                cuda_error=lambda code: RuntimeError(f"CUDA error {code}"),
            )
            if packed
            else None
        ),
        alias_guard=cast("Any", alias_guard),
        cxx_guards=fast_relaunch.cxx_tensor_guards(args, tensor_guards),
    )
    assert fastpath.cxx_check is not None
    return fastpath, entry


def _fresh_launch(
    a: torch.Tensor | None = None,
    scalar: object = 3,
    b: torch.Tensor | None = None,
    zero: object = 0.0,
) -> tuple[object, ...]:
    return (
        torch.empty(64) if a is None else a,
        scalar,
        torch.empty(9, dtype=torch.int64)[1:] if b is None else b,
        zero,
    )


def test_a_packed_relaunch_is_written_out_as_straight_line_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launch that the C++ guard checks and a C-API entry takes gets its
    guards and pokes as code of its own (``fast_relaunch.compile_relaunch``):
    the pointers reach the cell and the slot that the general method writes,
    and what its exact tests do not accept goes to the general method."""
    fastpath, entry = _hand_built_fastpath(monkeypatch)
    assert fastpath.relaunch is not _GENERAL
    assert fastpath.relaunch.__name__ == "relaunch"
    args = _fresh_launch()
    assert fastpath.launch(args) == (True, 0)
    assert entry.calls == [(args[0].data_ptr(), args[2].data_ptr(), 0xD00)]
    # The compiled alignments are tested exactly on the pointers: ``a``
    # (16 bytes) takes no other, and ``b`` (8 bytes) only a pointer whose
    # lowest set bit is the eighth: an aligned one is another wrapper's.
    entry.calls.clear()
    assert fastpath.launch(_fresh_launch(a=torch.empty(65)[1:])) == (False, None)
    aligned = torch.empty(8, dtype=torch.int64)
    assert fastpath.launch(_fresh_launch(b=aligned)) == (False, None)
    offset = torch.empty(9, dtype=torch.int64)[1:]
    assert fastpath.launch(_fresh_launch(b=offset)) == (True, 0)
    assert [call[1] for call in entry.calls] == [offset.data_ptr()]
    # A scalar of another value, of another type, or a zero of the other
    # sign: the general method's normalizing guard declines each.
    entry.calls.clear()
    for other in (
        _fresh_launch(scalar=4),
        _fresh_launch(scalar=3.0),
        _fresh_launch(scalar=True),
        _fresh_launch(zero=-0.0),
        _fresh_launch(zero=0),
        _fresh_launch(zero=float("nan")),
    ):
        assert fastpath.launch(other) == (False, None)
    # Metadata that the C++ guard does not accept: the Python guard of the
    # general method decides.  It declines another dtype and takes a tensor
    # that differs in ``requires_grad`` alone, which only the C++ guard pins.
    assert fastpath.launch(_fresh_launch(a=torch.empty(64, dtype=torch.float64))) == (
        False,
        None,
    )
    assert not entry.calls
    tracked = torch.empty(64, requires_grad=True)
    assert fastpath.launch(_fresh_launch(a=tracked)) == (True, 0)
    assert [call[0] for call in entry.calls] == [tracked.data_ptr()]
    # What a caller replaces on the state after construction is read at the
    # call: the C++ check, and through ``torch._C`` the current stream, which
    # lands in the stream's slot.
    entry.calls.clear()
    seen: list[tuple[object, ...]] = []
    check = fastpath.cxx_check

    def spying_check(*tensors: object) -> bool:
        seen.append(tensors)
        return check(*tensors)

    fastpath.cxx_check = spying_check
    args = _fresh_launch()
    assert fastpath.launch(args) == (True, 0)
    assert seen == [(args[0], args[2])]
    # A launch asks it once, also where the general method goes on to
    # decide: after it declined, and after a scalar's exact test did.
    for declined in (
        _fresh_launch(a=torch.empty(64, requires_grad=True)),
        _fresh_launch(scalar=4),
    ):
        seen.clear()
        fastpath.launch(declined)
        assert seen == [(declined[0], declined[2])]
    # A changed stream lands in the stream's slot, by the written-out code:
    # the C++ check is asked and accepts.
    entry.calls.clear()
    seen.clear()
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda device: 0xE00)
    args = _fresh_launch()
    assert fastpath.launch(args) == (True, 0)
    assert seen == [(args[0], args[2])]
    assert [call[2] for call in entry.calls] == [0xE00]
    assert fastpath.last_raw == 0xE00
    # Without the C++ check the general method launches.
    fastpath.cxx_check = None
    assert fastpath.launch(_fresh_launch()) == (True, 0)
    assert [call[2] for call in entry.calls] == [0xE00, 0xE00]


@pytest.mark.cpu_only
def test_a_detached_launch_relaunches_on_its_side_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A captured launch that leaves the launches it is independent of is
    enqueued on a side stream (``PendingCaptureLaunch.enqueuing``).  The
    relaunch of a kernel with the capture contract hands the entry that
    stream, from its straight-line code as from the general method; a
    kernel without the contract, which no launch detaches, never asks."""
    fastpath, entry = _hand_built_fastpath(monkeypatch)
    assert fastpath.capture_contract
    assert fastpath.relaunch is not _GENERAL
    assert capture_pdl_launch.side_launch_stream() is None
    assert fastpath.launch(_fresh_launch()) == (True, 0)
    monkeypatch.setattr(capture_pdl_launch._LOCAL, "side_stream", 0xF00, raising=False)
    assert capture_pdl_launch.side_launch_stream() == 0xF00
    assert fastpath.launch(_fresh_launch()) == (True, 0)
    assert [call[2] for call in entry.calls] == [0xD00, 0xF00]
    assert fastpath.last_raw == 0xF00
    # The general method, which a launch without the C++ check takes.
    entry.calls.clear()
    fastpath.cxx_check = None
    assert fastpath.launch(_fresh_launch()) == (True, 0)
    fastpath.capture_contract = False
    assert fastpath.launch(_fresh_launch()) == (True, 0)
    assert [call[2] for call in entry.calls] == [0xF00, 0xD00]
    # The launch behind the detached one is on the current stream again.
    entry.calls.clear()
    fastpath.capture_contract = True
    monkeypatch.setattr(capture_pdl_launch._LOCAL, "side_stream", None)
    assert fastpath.launch(_fresh_launch()) == (True, 0)
    assert [call[2] for call in entry.calls] == [0xD00]


def _relaunch_outcome(
    entry: _RecordingEntry, launch: Any, args: tuple[object, ...]
) -> tuple[object, ...]:
    """What a relaunch answers or raises, and what reached the entry."""
    entry.calls.clear()
    try:
        answer: object = launch(args)
    except Exception as error:
        answer = (type(error).__name__, str(error))
    return (answer, *entry.calls)


def test_the_straight_line_relaunch_answers_as_the_general_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Argument by argument: the same answer or error, the same arguments at
    the entry."""
    fastpath, entry = _hand_built_fastpath(monkeypatch)
    assert fastpath.relaunch is not _GENERAL

    def outcome(launch: Any, args: tuple[object, ...]) -> tuple[object, ...]:
        return _relaunch_outcome(entry, launch, args)

    a = torch.empty(64)
    b = torch.empty(9, dtype=torch.int64)[1:]
    launches = [
        (a, 3, b, 0.0),
        (torch.empty(65)[1:], 3, b, 0.0),
        (a, 3, torch.empty(8, dtype=torch.int64), 0.0),
        (a, 4, b, 0.0),
        (a, True, b, 0.0),
        (a, 3, b, -0.0),
        (a, 3, b, float("nan")),
        (a.double(), 3, b, 0.0),
        (a[:32], 3, b, 0.0),
        (torch.empty(64, requires_grad=True), 3, b, 0.0),
        (torch.nn.Parameter(torch.empty(64)), 3, b, 0.0),
        (a, 3, a, 0.0),
        (3, a, b, 0.0),
    ]
    for args in launches:
        assert outcome(fastpath.launch, args) == outcome(fastpath.launch_general, args)
    # A stream that changes between the launches of each: both write it into
    # the stream's slot and remember it.
    for raw, launch in (
        (0xE00, fastpath.launch),
        (0xF00, fastpath.launch_general),
        (0xE00, fastpath.launch_general),
        (0xF00, fastpath.launch),
    ):
        monkeypatch.setattr(
            torch._C, "_cuda_getCurrentRawStream", lambda device, raw=raw: raw
        )
        answer, call = outcome(launch, launches[0])
        assert answer == (True, 0) and cast("tuple[int, ...]", call)[2] == raw
        assert fastpath.last_raw == raw
    # An error code of the launch.
    entry.error_code = 7
    assert outcome(fastpath.launch, launches[0]) == outcome(
        fastpath.launch_general, launches[0]
    )
    assert outcome(fastpath.launch, launches[0])[0] == ("RuntimeError", "CUDA error 7")


def test_the_straight_line_relaunch_wraps_an_entry_failure_as_the_general_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (Before the launcher's import seam is mocked: the wrapper is the DSL's.)
    pytest.importorskip("cutlass.base_dsl.common")
    fastpath, entry = _hand_built_fastpath(monkeypatch)
    assert fastpath.relaunch is not _GENERAL
    entry.failure = OSError("the entry failed")
    args = _fresh_launch()
    crashed = _relaunch_outcome(entry, fastpath.launch, args)
    assert crashed == _relaunch_outcome(entry, fastpath.launch_general, args)
    assert cast("tuple[str, str]", crashed[0])[0] == "DSLRuntimeError"


def test_a_relaunch_of_another_shape_keeps_the_general_method(
    monkeypatch: pytest.MonkeyPatch, fake_runtime: list[_Pointer]
) -> None:
    """Without the packed arguments of a C-API entry, with an alias guard,
    or without the C++ guard (a tensor of another type): the general
    method, which reads those branches from the state."""
    begins: list[tuple[int, ...]] = []
    alias_guard = SimpleNamespace(indices=(0, 2), check_begins=begins.append)
    for options in ({"packed": False}, {"alias_guard": alias_guard}):
        fastpath, _entry = _hand_built_fastpath(monkeypatch, **options)
        assert fastpath.relaunch is _GENERAL
    args = _fresh_launch()
    assert fastpath.launch(args) == (True, 0)
    assert begins == [(args[0].data_ptr(), args[2].data_ptr())]
    # A launch without a result to read has its own return.
    fastpath, entry = _hand_built_fastpath(monkeypatch, cuda_result=False)
    assert fastpath.relaunch is not _GENERAL
    assert fastpath.launch(_fresh_launch()) == (True, None)
    assert fastpath.launch_general(_fresh_launch()) == (True, None)
    assert len(entry.calls) == 2
    kernel = SimpleNamespace()
    original = _cuda_tensor(0x1000)
    launch = launcher._build_cute_schema_and_args(kernel, (original,), (1, 1, 1))
    mocked = launcher._cute_build_fast_relaunch(
        kernel,
        (original,),
        (1, 1, 1),
        (32, 1, 1),
        None,
        launch,
        _compiled(_Executor(False), False),
    )
    assert mocked is not None and mocked.cxx_check is None
    assert mocked.relaunch is _GENERAL


@pytest.mark.parametrize("packed", [True, False])
def test_a_dropped_relaunch_state_is_freed_at_once(
    monkeypatch: pytest.MonkeyPatch, packed: bool
) -> None:
    """Neither the written-out relaunch nor the general method holds the
    state that holds it: dropping the state
    (``launch_caches.drop_relaunch_state``) frees its executor and its
    packed arguments without the cyclic collector."""
    fastpath, entry = _hand_built_fastpath(monkeypatch, packed=packed)
    assert (fastpath.relaunch is _GENERAL) is not packed
    assert fastpath.launch(_fresh_launch()) == (True, 0 if packed else "launched")
    # (The state has slots and takes no weak reference: what it holds does.)
    held = [weakref.ref(fastpath.executor), weakref.ref(entry)]
    if packed:
        held.append(weakref.ref(fastpath.relaunch))
    enabled = gc.isenabled()
    gc.disable()
    try:
        del fastpath, entry
        assert [reference() for reference in held] == [None] * len(held)
    finally:
        if enabled:
            gc.enable()


def test_standalone_alignment_guard_uses_the_classifiers_32_byte_residue() -> None:
    pytest.importorskip("cutlass.cute")
    from helion._compiler.cute.memory_ops import _CUTE_ALIGNMENT_MAX_BYTES
    from helion.runtime.cute import standalone_launcher as standalone

    # The exported residues come from the compiler's classifier: the two
    # moduli must agree or an export accepts pointers of another class.
    assert standalone._STANDALONE_ALIGNMENT_BYTES == _CUTE_ALIGNMENT_MAX_BYTES == 32
    backing = torch.empty(64, dtype=torch.float32)
    residue = backing.data_ptr() % 32
    shifted16 = backing[4:]  # +16 bytes: another 32-byte class
    shifted32 = backing[8:]  # +32 bytes: the same class
    standalone._standalone_validate_alignment((backing, shifted32), (residue, residue))
    with pytest.raises(ValueError, match="alignment"):
        standalone._standalone_validate_alignment((shifted16,), (residue,))
    # A workload exported for a residue-16 input accepts that input ...
    standalone._standalone_validate_alignment((shifted16,), ((residue + 16) % 32,))
    # ... and not the residue-0 one (a 16-byte check conflated the two).
    with pytest.raises(ValueError, match="alignment"):
        standalone._standalone_validate_alignment((backing,), ((residue + 16) % 32,))
