"""CPU-only Triton code generation helpers shared by the test suite."""

from __future__ import annotations

import ast
from contextlib import ExitStack
from contextlib import contextmanager
from contextlib import nullcontext
import dataclasses
import functools
from functools import partial
import inspect
from types import MappingProxyType
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from .cute_codegen import cuda_metadata_trace
from .cute_codegen import load_generated_module

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from collections.abc import Mapping
    from pathlib import Path

    from triton.runtime.jit import JITFunction

    from ..runtime.kernel import BoundKernel


def descriptor_coordinates(
    source: str, op: str, *, descriptor: str | None = None
) -> list[tuple[str, ...]]:
    """Return each descriptor operation's coordinates without its ABI int32 casts."""

    def coordinate(arg: ast.expr) -> str:
        if (
            isinstance(arg, ast.Call)
            and ast.unparse(arg.func) == "tl.cast"
            and len(arg.args) == 2
            and ast.unparse(arg.args[1]) == "tl.int32"
        ):
            arg = arg.args[0]
        return ast.unparse(arg)

    calls = (node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call))
    return [
        tuple(coordinate(arg) for arg in call.args[0].elts)
        for call in sorted(calls, key=lambda node: (node.lineno, node.col_offset))
        if isinstance(call.func, ast.Attribute)
        and call.func.attr == op
        and (descriptor is None or ast.unparse(call.func.value) == descriptor)
        and call.args
        and isinstance(call.args[0], ast.List)
    ]


@pytest.fixture
def cpu_codegen() -> Generator[None, None, None]:
    """Generate Triton source in a CPU-only process for an sm90 target.

    The runtime sees 132 SMs and the config spec 128 compute units. The
    device probes report no CUDA, maxnreg, tensor descriptors, HIP or TileIR
    tunables, and initializing CUDA fails the test.
    """
    with ExitStack() as stack:
        for name, value in (
            ("torch.cuda.is_available", False),
            ("helion._compat._supports_maxnreg", False),
            ("helion._compat._supports_tensor_descriptor", False),
            ("helion._compat._is_hip", False),
            ("helion.language.loops.use_tileir_tunables", False),
            ("helion.autotuner.config_spec.num_compute_units", 128),
            ("helion.runtime.kernel.target_device_capability", (9, 0)),
            ("helion._compiler.compile_environment.target_device_capability", (9, 0)),
            ("helion.runtime.get_num_sm", 132),
        ):
            stack.enter_context(patch(name, return_value=value))
        stack.enter_context(
            patch("torch.cuda._lazy_init", side_effect=AssertionError("GPU forbidden"))
        )
        yield


# The config every Gluon ring test starts from: tensor-descriptor operands, one
# persistent worker a SM, a two-stage ring (read-only: tests spread it).
GLUON_RING_CONFIG: Mapping[str, object] = MappingProxyType(
    {
        "indexing": "tensor_descriptor",
        "pid_type": "persistent_blocked",
        "num_sm_multiplier": 1,
        "num_stages": 2,
    }
)


def gluon_tail_ring_config(
    bound: BoundKernel, *, task_loop: int = -1, **extra: object
) -> dict[str, object]:
    """The ring config of the ``cross_loop_tmem_prefetch`` tests (their
    ``scale_then_*`` kernels): the ``task_loop``-th
    warp-specializable loop warp-specialized, 128-row weight tiles over K steps
    of 64, a four-stage ring; ``extra`` overrides."""
    slots: list[bool | None] = [None] * len(bound.config_spec.range_warp_specialize)
    slots[task_loop] = True
    block_sizes = [32, 64, 128, 32, 64]
    block_sizes += [64] * (len(bound.config_spec.block_sizes) - len(block_sizes))
    return {
        **GLUON_RING_CONFIG,
        "block_sizes": block_sizes,
        "range_warp_specializes": slots,
        "cross_loop_pipeline": "static",
        "num_warps": 4,
        "num_stages": 4,
        **extra,
    }


# The sm100 device properties the Gluon ring lowering reads (read-only: a
# modelled device extends them): an SM's 2048 thread slots and shared memory,
# 228 KB a SM and 227 KB a CTA.
SM100_DEVICE_PROPERTIES: Mapping[str, int] = MappingProxyType(
    {
        "max_threads_per_multi_processor": 2048,
        "shared_memory_per_multiprocessor": 233472,
        "shared_memory_per_block_optin": 232448,
    }
)


@contextmanager
def body_issued_dots() -> Generator[None, None, None]:
    """The Gluon ring's body issues every dot the MMA partition would take but
    a resident accumulator's (``RingLowering._issue_class``): the form its
    lowering falls back to without tensor memory for the MMA side's rings, for
    tests that compare the two issuers or cover the body's side."""
    from helion._compiler.triton import gluon_ring

    issue_class = gluon_ring.RingLowering._issue_class

    def body_first(self: object, interp: object, node: object) -> int | None:
        kind = issue_class(self, interp, node)  # pyrefly: ignore [bad-argument-type]
        return kind if kind == gluon_ring._RESIDENT else None

    with patch.object(gluon_ring.RingLowering, "_issue_class", body_first):
        yield


@contextmanager
def gluon_cpu_codegen() -> Generator[None, None, None]:
    """Generate Gluon (``backend="gluon"``) source in a CPU-only process for a
    148-SM sm100 target: kernels trace on ``cuda:0`` as on the GPU
    (``cute_codegen.cuda_metadata_trace``, so kernels with cross-loop
    dependencies bind), the Gluon, warp-specialization and tensor-descriptor
    probes report support, the device properties are
    ``SM100_DEVICE_PROPERTIES``, the driver's cluster occupancy query sees
    every SM in clusters of any size (``_cluster_capacity``; the launcher's
    ``get_cluster_capacity`` applies its rule on top), and initializing CUDA
    fails the test."""
    device = SimpleNamespace(**SM100_DEVICE_PROPERTIES)
    with ExitStack() as stack:
        stack.enter_context(cuda_metadata_trace())
        for name, value in (
            ("torch.cuda.get_device_properties", device),
            ("helion._compat.supports_gluon", True),
            ("helion._compat._supports_tensor_descriptor", True),
            ("helion.language.loops._supports_warp_specialize", True),
            ("helion.autotuner.config_spec.num_compute_units", 148),
        ):
            stack.enter_context(patch(name, return_value=value))
        stack.enter_context(
            patch(
                "helion.runtime.triton.launcher._cluster_capacity",
                side_effect=_cluster_capacity,
            )
        )
        yield


def _cluster_capacity(index: int, cluster_size: int) -> int:
    """A model of the driver's query (``launcher._cluster_capacity``) on a
    148-SM GPU whose GPCs all divide into clusters of any size (the driver's
    answer is smaller on real parts: a GPC's leftover SMs stay idle)."""
    return 148 // cluster_size * cluster_size


def interpret_triton_kernel(
    kernel: JITFunction,
    grid: tuple[int, ...],
    *args: object,
    selected_ops: set[str] | None = None,
    physical_pid: int | None = None,
    **kwargs: object,
) -> object:
    """Interpret a launch on CPU and restore Triton builtins before native compilation."""
    from triton.runtime.interpreter import InterpretedFunction
    from triton.runtime.interpreter import _patch_lang
    from triton.runtime.jit import JITFunction

    # The standard library was imported before interpreter mode. Dispatch
    # its existing JIT helpers through the same interpreter, without
    # replacing top-k/sort arithmetic with a reference implementation.
    def device_call(
        function: JITFunction, *values: object, **options: object
    ) -> object:
        if selected_ops is not None and function.fn.__name__ in ("sort", "topk"):
            selected_ops.add(function.fn.__name__)
        interpreted = InterpretedFunction(function.fn)
        # InterpretedFunction.__call__ patches each helper's language
        # namespace without restoring it. Helpers may import tl.core,
        # which the outer grid's tl patch does not cover.
        scope = _patch_lang(function.fn)
        try:
            return interpreted.rewrite()(*values, **options)
        finally:
            scope.restore()

    with ExitStack() as stack:
        stack.enter_context(patch.object(JITFunction, "__call__", device_call))
        if physical_pid is not None:
            from triton.runtime.interpreter import interpreter_builder

            # Execute one physical program of a large 1-D launch; the kernel
            # still sees the original grid size and the real Int32 program ID.
            (size,) = grid
            set_grid_idx = interpreter_builder.set_grid_idx

            def select(x: int, y: int, z: int) -> None:
                interpreter_builder.set_grid_dim(size, 1, 1)
                set_grid_idx(physical_pid, y, z)

            stack.enter_context(
                patch.object(interpreter_builder, "set_grid_idx", select)
            )
            grid = (1,)
        return InterpretedFunction(kernel.fn)[grid](*args, **kwargs)


def use_triton_cpu_interpreter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Interpret new and already-imported native JIT functions on CPU."""
    from triton.runtime.jit import JITFunction

    def run(
        kernel: JITFunction,
        *args: object,
        grid: tuple[int, ...],
        warmup: bool,
        **kwargs: object,
    ) -> object:
        if warmup:
            return None
        return interpret_triton_kernel(
            kernel, grid, *args, selected_ops=None, physical_pid=None, **kwargs
        )

    # triton.jit chooses its function class at decoration time. A generated
    # Python module can be shared with an earlier native bind in this process.
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setattr(JITFunction, "run", run)


# The libdevice functions the interpreter runs, each with numpy's function of
# the same name (a predicate's result becomes the int32 libdevice returns).
_INTERPRETED_LIBDEVICE = (
    "copysign",
    "floor",
    "fmod",
    "isinf",
    "isnan",
    "ldexp",
    "signbit",
    "trunc",
)
# Triton compiles libdevice flush-to-zero (``enable_reflect_ftz``): on a GPU
# the float32 forms of these read a subnormal operand as a zero of its sign
# and return one for a subnormal result (measured on a B200; the float64
# forms are not flushed).
_FLUSHED_LIBDEVICE = ("__nv_floorf", "__nv_fmodf")


def _interpret_libdevice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give Triton's CPU interpreter the calls of ``_INTERPRETED_LIBDEVICE``.

    Generated code calls the target-independent ``libdevice`` stubs, which
    the compiler maps to the target's library and which do nothing when
    interpreted, and the interpreter's builder refuses a library call.  The
    stubs become the CUDA declarations under the interpreter's semantic, and
    the builder runs their symbols with numpy, flushing subnormals where the
    compiled library does (``_FLUSHED_LIBDEVICE``).
    """
    import numpy as np
    from triton.language.extra import libdevice
    from triton.language.extra.cuda import libdevice as cuda_libdevice
    from triton.runtime import interpreter

    symbols: dict[str, Callable[..., np.ndarray]] = {}
    for name in _INTERPRETED_LIBDEVICE:
        # ``__nv_fmodf`` and ``__nv_fmod``, ``__nv_isinff`` and ``__nv_isinfd``.
        for symbol in (f"__nv_{name}f", f"__nv_{name}", f"__nv_{name}d"):
            symbols[symbol] = getattr(np, name)
        monkeypatch.setattr(
            libdevice,
            name,
            functools.partial(
                getattr(cuda_libdevice, name),
                _semantic=interpreter.interpreter_semantic,
            ),
        )

    def flushed(data: np.ndarray) -> np.ndarray:
        subnormal = np.abs(data) < np.finfo(np.float32).tiny
        return np.where(subnormal, np.copysign(np.float32(0), data), data)

    def extern_elementwise(
        builder: object,
        library: str,
        path: str,
        symbol: str,
        arguments: list[interpreter.TensorHandle],
        result_type: object,
        is_pure: bool,
    ) -> interpreter.TensorHandle:
        operands = [argument.data for argument in arguments]
        with np.errstate(all="ignore"):
            if symbol in _FLUSHED_LIBDEVICE:
                data = flushed(symbols[symbol](*map(flushed, operands)))
            else:
                data = symbols[symbol](*operands)
        return interpreter.TensorHandle(
            data.astype(interpreter._get_np_dtype(result_type)),  # pyrefly: ignore
            result_type.scalar,  # pyrefly: ignore [missing-attribute]
        )

    monkeypatch.setattr(
        type(interpreter.interpreter_builder),
        "create_extern_elementwise",
        extern_elementwise,
    )


@functools.cache
def _interpreter_stores_through_descriptors() -> bool:
    """Whether Triton's CPU interpreter runs a store through a tensor
    descriptor: whether its builder takes what the frontend passes it.

    fbtriton's frontend (3.9.0.dev20261113) passes the store's reduce kind
    to ``create_descriptor_store``, a fourth argument that its interpreter's
    ``InterpreterBuilder`` has no parameter for, so every such store raises
    a TypeError.  Read from the two signatures: a build whose interpreter
    takes the reduce kind runs the tests again.
    """
    from triton.language.semantic import TritonSemantic
    from triton.runtime.interpreter import InterpreterBuilder

    frontend = inspect.signature(TritonSemantic.descriptor_store).parameters
    if "store_reduce" not in frontend:
        return True
    builder = inspect.signature(InterpreterBuilder.create_descriptor_store)
    try:
        # The frontend's call: the builder, the descriptor, the value, the
        # offsets and the reduce kind, all positional.
        builder.bind(None, None, None, None, None)
    except TypeError:
        return False
    return True


def skip_unless_interpreter_stores_through_descriptors() -> None:
    """Skip the calling test when Triton's CPU interpreter cannot run a
    store through a tensor descriptor (fbtriton's, see
    ``_interpreter_stores_through_descriptors``).

    The code renders as it does under any Triton, so call this after the
    checks of the generated code and ahead of the interpreter.
    """
    if not _interpreter_stores_through_descriptors():
        pytest.skip(
            "this Triton's CPU interpreter cannot store through a tensor "
            "descriptor: InterpreterBuilder.create_descriptor_store() has no "
            "parameter for the reduce kind that the frontend passes "
            "(fbtriton 3.9.0.dev20261113)"
        )


@functools.cache
def _interpreter_has_bfloat16_constants() -> bool:
    """Whether Triton's CPU interpreter can make a bfloat16 constant: whether
    its builder has ``get_bf16``.

    The ``InterpreterBuilder`` of Triton 3.8.0 and of triton-xpu 3.7.2 has
    none, so a kernel that names a bfloat16 constant, such as the identity of
    a reduction, stops there with an AttributeError.
    """
    from triton.runtime.interpreter import InterpreterBuilder

    return hasattr(InterpreterBuilder, "get_bf16")


def skip_unless_interpreter_has_bfloat16_constants() -> None:
    """Skip the calling test when Triton's CPU interpreter cannot make a
    bfloat16 constant (that of Triton 3.8.0 or triton-xpu 3.7.2, see
    ``_interpreter_has_bfloat16_constants``).

    The code renders and compiles as it does under any Triton, so call this
    after the checks of the generated code and ahead of the interpreter.
    """
    if not _interpreter_has_bfloat16_constants():
        pytest.skip(
            "this Triton's CPU interpreter cannot make a bfloat16 constant: "
            "InterpreterBuilder has no get_bf16"
        )


def interpret_triton_selection(
    source: str,
    inputs: tuple[object, ...],
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    selected_ops: set[str] | None = None,
    *,
    libdevice: bool = False,
) -> object:
    """Execute the exact generated body through Triton's CPU interpreter.

    ``source`` is written to ``path`` and imported; its last function, the
    host wrapper, runs on ``inputs``. The names of the ``sort`` and ``topk``
    helpers the kernel calls are added to ``selected_ops``.  A libdevice
    call evaluates to nothing in the interpreter; ``libdevice`` runs those
    of ``_INTERPRETED_LIBDEVICE`` with numpy.  The interpreter truncates
    where a cast to bfloat16 rounds.
    """
    from triton.runtime import interpreter

    if libdevice:
        _interpret_libdevice(monkeypatch)

    # Compiled kernels check integer overflow only in debug mode, and the
    # ordered images (_emit_ordered_image) rely on unsigned wraparound. The
    # interpreter checks by default, so turn that off to run the body as
    # compiled. Newer Triton builds fresh InterpreterOptions on every launch
    # (InterpretedFunction.run), so the default changes as well as the
    # builder's current options.
    @dataclasses.dataclass(frozen=True)
    class UncheckedOverflowOptions(interpreter.InterpreterOptions):
        sanitize_overflow: bool = False

    monkeypatch.setattr(interpreter, "InterpreterOptions", UncheckedOverflowOptions)
    monkeypatch.setattr(
        interpreter.interpreter_builder,
        "options",
        dataclasses.replace(
            interpreter.interpreter_builder.options, sanitize_overflow=False
        ),
    )
    return _host_wrapper(source, path)(
        *inputs, _launcher=partial(interpret_triton_kernel, selected_ops=selected_ops)
    )


def _host_wrapper(source: str, path: Path) -> Callable[..., object]:
    """``source`` written to ``path`` and executed anew: its last function, the
    host wrapper."""
    path.write_text(source)
    module = load_generated_module(path)
    return vars(module)[
        next(
            node.name
            for node in reversed(ast.parse(source).body)
            if isinstance(node, ast.FunctionDef)
        )
    ]


@functools.cache
def compiles_for_nvidia(capability: tuple[int, int] = (10, 0)) -> bool:
    """Whether this Triton holds the NVIDIA compiler and the ptxas that it
    runs for ``capability``, the target of :func:`compile_ttgir`: an XPU
    build has no NVIDIA backend, and a tool's knob raises in a build that
    ships no such ptxas.  From sm_90 on, Triton runs ``ptxas-blackwell``
    (``get_ptxas``); a Triton without it runs one ``ptxas`` for every
    target."""
    from triton import backends
    from triton import knobs

    if "nvidia" not in backends.backends:
        return False
    try:
        from triton.backends.nvidia.compiler import get_ptxas
    except ImportError:
        get_ptxas = None
    try:
        if get_ptxas is None:
            return bool(knobs.nvidia.ptxas.path)
        return bool(get_ptxas(capability[0] * 10 + capability[1]).path)
    except RuntimeError:
        return False


def compile_ttgir(
    source: str,
    inputs: tuple[object, ...],
    path: Path,
    *,
    capability: tuple[int, int] = (10, 0),
    num_sm: int = 148,
) -> tuple[str, list[str]]:
    """The final TTGIR of the kernel the generated module ``source`` launches
    on ``inputs`` (CPU tensors), compiled on the CPU for an explicit CUDA
    target, and the names of its arguments (the parameters that are no
    constexpr), in order.  Each tensor is a 16-byte aligned pointer, as Triton
    specializes a fresh allocation; each persistent state is its own dtype, a
    symmetric one (a peer state) with its ranks' ``*i64`` bases."""
    import torch
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.runtime.jit import mangle_type

    from .._compat import gluon_api_available

    launches: list[tuple[JITFunction, list[object], dict[str, object]]] = []

    def capture(
        kernel: JITFunction,
        grid: tuple[int, ...],
        *args: object,
        num_warps: int,
        num_stages: int,
        _persistent_state_specs: tuple[tuple[object, int, torch.dtype, bool], ...] = (),
        **_options: object,
    ) -> None:
        bases = torch.empty(0, dtype=torch.int64)
        values = [*args]
        for _like, _numel, dtype, symmetric in _persistent_state_specs:
            values += [torch.empty(0, dtype=dtype), *([bases] if symmetric else [])]
        launches.append(
            (kernel, values, {"num_warps": num_warps, "num_stages": num_stages})
        )

    with patch("helion.runtime.get_num_sm", return_value=num_sm):
        _host_wrapper(source, path)(*inputs, _launcher=capture)
    ((kernel, values, options),) = launches
    signature: dict[str, str] = {}
    constexprs: dict[tuple[int, ...], object] = {}
    attrs: dict[tuple[int, ...], list[list[object]]] = {}
    for index, (param, value) in enumerate(zip(kernel.params, values, strict=True)):
        if param.is_constexpr:
            signature[param.name] = "constexpr"
            constexprs[(index,)] = value
        else:
            signature[param.name] = mangle_type(value)
            if isinstance(value, torch.Tensor):
                attrs[(index,)] = [["tt.divisibility", 16]]
    # A native Gluon kernel traces with Helion's layout semantic, as its launch does.
    source_type, native = ASTSource, nullcontext()
    if gluon_api_available():
        from triton.experimental.gluon._runtime import GluonASTSource

        from .._compiler.triton import gluon_ops

        if isinstance(kernel, gluon_ops.NativeJITFunction):
            source_type, native = GluonASTSource, gluon_ops.compiling_native()
    with native:
        compiled = triton.compile(
            source_type(
                fn=kernel, signature=signature, constexprs=constexprs, attrs=attrs
            ),
            target=GPUTarget("cuda", capability[0] * 10 + capability[1], 32),
            options=options,
        )
    arguments = [param.name for param in kernel.params if not param.is_constexpr]
    return compiled.asm["ttgir"], arguments


# The global reads and writes ``token_slices`` follows.
_TTGIR_READS = frozenset(
    {
        "tt.load",
        "ttg.async_copy_global_to_local",
        "ttng.async_tma_copy_global_to_local",
        "tt.descriptor_load",
        "tt.descriptor_gather",
    }
)
_TTGIR_WRITES = frozenset(
    {"tt.store", "tt.descriptor_store", "ttng.async_tma_copy_local_to_global"}
)


def token_slices(
    ttgir: str, arguments: list[str], path: Path
) -> list[tuple[str, bool, frozenset[str], bool]]:
    """Each global access in the TTGIR module ``ttgir`` (written to ``path``
    and parsed): its operation, whether it writes, the kernel ``arguments``
    (the public function's, in order) its SSA backward slice reaches (a
    write's address only), and whether that slice reaches a token wait's
    result: the innermost ``scf.if`` around an ``ld.acquire`` asm.  The slice
    follows operands, region results to their yields, loop arguments to their
    inits and yields, a warp-specialized partition's arguments to their
    captures, a function's arguments to its calls' operands, and a device
    descriptor's scratch to its tensormap_create's operands."""
    from triton._C.libtriton import ir  # pyrefly: ignore[missing-module-attribute]
    from triton._C.libtriton import nvidia  # pyrefly: ignore[missing-module-attribute]

    context = ir.context()
    ir.load_dialects(context)
    nvidia.load_dialects(context)
    path.write_text(ttgir)
    module = ir.parse_mlir_module(str(path), context)
    ops: list[ir.operation] = []
    module.walk(ops.append)  # post-order: a block's operations in order
    owner: dict[int, tuple[ir.operation, int]] = {}  # region id: (op, index)
    blocks: dict[int, list[ir.operation]] = {}  # block id: its operations
    entry: dict[int, ir.block] = {}  # region id: its block
    defs: dict[int, tuple[ir.operation, int]] = {}  # value id: (op, result)
    for op in ops:
        for index in range(op.get_num_regions()):
            owner[op.get_region(index).id()] = (op, index)
        for index in range(op.get_num_results()):
            defs[op.get_result(index).id()] = (op, index)
        block = op.get_block()
        if block is not None:
            blocks.setdefault(block.id(), []).append(op)
            entry.setdefault(block.get_parent().id(), block)
    block_arguments: dict[int, tuple[ir.block, int]] = {}
    for block in entry.values():
        for index in range(block.get_num_arguments()):
            block_arguments[block.arg(index).id()] = (block, index)

    def parent(op: ir.operation) -> tuple[ir.operation, int] | None:
        block = op.get_block()
        return None if block is None else owner.get(block.get_parent().id())

    def terminator(op: ir.operation, region: int) -> ir.operation:
        return blocks[entry[op.get_region(region).id()].id()][-1]

    def operands(op: ir.operation, count: int | None = None) -> list[int]:
        count = op.get_num_operands() if count is None else count
        return [op.get_operand(index).id() for index in range(count)]

    # A device descriptor's scratch takes what ttng.tensormap_create writes.
    tensormaps = {
        op.get_operand(0).id(): operands(op)[1:]
        for op in ops
        if op.get_name() == "ttng.tensormap_create"
    }
    calls: dict[str, list[ir.operation]] = {}
    for op in ops:
        if op.get_name() == "tt.call":
            calls.setdefault(op.get_flat_symbol_ref_attr("callee"), []).append(op)
    (kernel,) = [
        op
        for op in ops
        if op.get_name() == "tt.func" and op.get_str_attr("sym_visibility") != "private"
    ]
    kernel_entry = entry[kernel.get_region(0).id()]
    names = {kernel_entry.arg(index).id(): name for index, name in enumerate(arguments)}
    tokens: set[int] = set()
    for op in ops:
        if op.get_name() != "tt.elementwise_inline_asm" or "ld.acquire" not in (
            op.get_str_attr("asm_string") or ""
        ):
            continue
        current = parent(op)
        while current is not None and current[0].get_name() != "scf.if":
            current = parent(current[0])
        if current is not None:
            tokens.update(
                current[0].get_result(index).id()
                for index in range(current[0].get_num_results())
            )

    def sources(value: int) -> list[int]:
        if value in defs:
            op, index = defs[value]
            found = [*operands(op), *tensormaps.get(value, ())]
            name = op.get_name()
            if name == "scf.if":
                for region in range(op.get_num_regions()):
                    if op.get_region(region).id() in entry:
                        found.append(terminator(op, region).get_operand(index).id())
            elif name in ("scf.for", "scf.while"):
                # scf.while's results are its condition's operands after the test.
                found.append(
                    terminator(op, 0).get_operand(index + (name == "scf.while")).id()
                )
            return found
        if value not in block_arguments:
            return []
        block, index = block_arguments[value]
        region_owner = owner.get(block.get_parent().id())
        if region_owner is None:
            return []
        op, region = region_owner
        name = op.get_name()
        if name == "tt.func":
            return [
                call.get_operand(index).id()
                for call in calls.get(op.get_str_attr("sym_name"), ())
            ]
        if name == "ttg.warp_specialize.partitions":
            # A partition's arguments are the captures, one to one.
            return [op.get_operand(index).id()]
        if name == "scf.for":
            if index == 0:  # the induction variable
                return operands(op, 3)
            return [
                op.get_operand(2 + index).id(),
                terminator(op, 0).get_operand(index - 1).id(),
            ]
        if name == "scf.while":
            if region == 0:
                return [
                    op.get_operand(index).id(),
                    terminator(op, 1).get_operand(index).id(),
                ]
            return [terminator(op, 0).get_operand(index + 1).id()]
        return operands(op)

    accesses: list[tuple[str, bool, frozenset[str], bool]] = []
    for op in ops:
        name = op.get_name()
        if name not in _TTGIR_READS | _TTGIR_WRITES:
            continue
        writes = name in _TTGIR_WRITES
        seen: set[int] = set()
        pending = operands(op, 1 if writes else None)
        while pending:
            value = pending.pop()
            if value not in seen:
                seen.add(value)
                pending.extend(sources(value))
        accesses.append(
            (
                name,
                writes,
                frozenset(names[v] for v in seen if v in names),
                bool(seen & tokens),
            )
        )
    return accesses
