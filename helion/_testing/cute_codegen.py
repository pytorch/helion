"""CPU-only CuTe code generation helpers shared by the test suite."""

from __future__ import annotations

import ast
from contextlib import ExitStack
from contextlib import contextmanager
import dataclasses
import functools
import importlib
import importlib.util
import inspect
import linecache
import operator
import re
import sys
import textwrap
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast
from unittest import SkipTest
from unittest.mock import patch
import weakref

import torch
from torch._inductor.runtime.hints import DeviceProperties
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
from torch.utils._pytree import tree_leaves
from torch.utils._triton import has_triton

from .._compiler.backend import Backend
from .._compiler.compile_environment import CompileEnvironment
from .._compiler.cute import cute_mma
from .._compiler.cute import tcgen05_constants
from .._compiler.cute.cutedsl_compat import _cute_backend_requirement_error
from .._compiler.cute.full_tile_bounds import prove_full_tile_launch
from .._compiler.cute.lane_loops.statements import is_barrier as is_barrier
from .._compiler.cute.target_facts import B200
from .._compiler.tensor_utils import host_dispatch_mode
from .._utils import triton_is_available
from ..runtime.config import Config
from ..runtime.cute.compile_cache import IEEE_DIVISION_COMPILE_OPTION
from ..runtime.cute.compile_cache import compile_with_options
from ..runtime.ref_mode import RefMode
from ..runtime.ref_mode import RefModeContext
from ..runtime.ref_mode import RefModeTorchFunctionMode
from ..runtime.settings import Settings
from . import cpu_render_target
from . import default_cute_mma_support
from . import patch_cute_mma_support
from . import patch_target_facts
import helion

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from collections.abc import Sequence
    from contextlib import AbstractContextManager
    from pathlib import Path
    from types import ModuleType
    from typing import Any
    from unittest.mock import MagicMock

    from torch._dynamo.source import Source
    from torch._subclasses.meta_utils import MetaTensorDesc

    from .._compiler.cute.full_tile_bounds import FullTilePlan
    from ..runtime.kernel import BoundKernel
    from ..runtime.kernel import Kernel


def tcgen05_mma_support() -> SimpleNamespace:
    """Fresh legacy tcgen05 support record, without supported_impls or FP8."""
    return SimpleNamespace(
        universal=True, warp_f16bf16=True, tcgen05_f16bf16=True, tcgen05_tf32=False
    )


def warp_only_mma_support() -> SimpleNamespace:
    """The support record of a device without tensor memory (an H100, an
    A100): the universal and warp (``mma.sync``) atoms, no tcgen05 atom."""
    return default_cute_mma_support(
        supported_impls=("universal", "warp"),
        tcgen05_f16bf16=False,
        tcgen05_f8=False,
    )


def b200_target() -> ExitStack:
    """The B200 capability, SM count and HIP flag without CUDA work."""
    stack = ExitStack()
    stack.enter_context(
        patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False)
    )
    return stack


def tcgen05_target() -> ExitStack:
    """``b200_target`` plus tcgen05 MMA support, the B200 opt-in SMEM capacity
    (the budget derives from it) and the B200 hardware identity."""
    stack = b200_target()
    stack.enter_context(patch_cute_mma_support(tcgen05_mma_support()))
    stack.enter_context(
        patch_target_facts(
            smem_capacity_bytes=232448, hardware=B200.hardware_info(), is_hip=False
        )
    )
    return stack


def check_config_compile_options(bound: BoundKernel, config: Config) -> None:
    """Exercise a real emitter while keeping its device source and ABI fixed."""
    original = ast.parse(bound.to_code(config))
    requested = Config.from_dict(
        config.config
        | {
            "cute_compiler_pipeline": "opt2",
            "advanced_controls_file": "control.txt",
        }
    )
    configured = ast.parse(bound.to_code(requested))
    observed = []
    for node in ast.walk(configured):
        if isinstance(node, ast.Call):
            for keyword in list(node.keywords):
                if keyword.arg == "cute_compile_options":
                    observed.append(ast.literal_eval(keyword.value))
                    node.keywords.remove(keyword)
    assert observed == ["--opt-level 2 --ptxas-options='--apply-controls control.txt'"]
    assert ast.dump(configured) == ast.dump(original)


def stage_sources(source: str) -> list[str]:
    """Extract ordered stage modules embedded in a generated wrapper."""
    return [
        node.args[0].value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "PyCodeCache.load"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ]


class _HostModules:
    """Load actual generated host code, replacing device functions with tokens."""

    def __init__(self) -> None:
        self.sources: list[str] = []
        self.markers: list[SimpleNamespace] = []

    def load(self, source: str, extra: str = "") -> SimpleNamespace:
        self.sources.append(source)
        module = ast.parse(source)
        namespace: dict[str, object] = {
            "torch": torch,
            "operator": operator,
            "_default_cute_launcher": None,
            "PyCodeCache": self,
            "__file__": "<cpu-fission-test>",
        }
        stage_hosts = [
            stmt
            for stmt in module.body
            if isinstance(stmt, ast.FunctionDef)
            and "__region_" in stmt.name
            and not stmt.name.startswith("_helion_")
        ]
        if stage_hosts:
            assert len(stage_hosts) == 1
            host = stage_hosts[0]
            marker = SimpleNamespace(index=len(self.markers))
            self.markers.append(marker)
            namespace[f"_helion_{host.name}"] = marker
            statements: list[ast.stmt] = [host]
        else:
            statements = [
                stmt
                for stmt in module.body
                if not isinstance(stmt, (ast.Import, ast.ImportFrom))
            ]
        statements.insert(
            0,
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
        )
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=statements, type_ignores=[])),
                "<cpu-fission-test>",
                "exec",
            ),
            namespace,
        )
        return SimpleNamespace(**namespace)


def load_generated_module(path: Path) -> ModuleType:
    """Execute a generated module anew, including repeated uses of one stem."""
    # Triton needs the generated module to be importable. A test file
    # such as decimal.py must leave the worker's other imports intact.
    spec = importlib.util.spec_from_file_location(f"_helion_test_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    # Two specializations can have the same size and timestamp.
    # Read the current bytes directly and let inspect.getsource (used
    # by Triton) see them as well, even on a coarse filesystem clock.
    assert spec.origin is not None
    linecache.cache.pop(spec.origin, None)
    exec(
        compile(path.read_bytes(), spec.origin, "exec", dont_inherit=True), vars(module)
    )
    return module


def power_expression(base: str, exponent: str, element: str = "Float32") -> str:
    """The CuTe backend's ``ops.pow`` of two names
    (``CuteHandlerOpOverrides.pow``): the base converted to a DSL value, and
    the exponent written so that the DSL's compiler does not know it."""
    block = "cutlass.Float32(cute.arch.block_idx()[0])"
    return (
        f"cutlass.{element}({base}) ** (cutlass.{element}({exponent})"
        f" + cutlass.{element}(operator.ne({block}, {block})) * 0.0)"
    )


def require_cute_codegen() -> None:
    # Source generation imports SDK types even when native compilation is
    # forbidden. Keep these tests runnable in Triton-only installations.
    if reason := _cute_backend_requirement_error():
        raise SkipTest(reason)


def codegen_skip_reason(backend: str) -> str | None:
    """Report why ``backend`` cannot generate source, without raising."""
    if backend == "cute":
        return _cute_backend_requirement_error()
    if backend in ("triton", "tileir") and not triton_is_available():
        return "Triton is required for source generation"
    return None


# What a kernel compiled under ``Settings.cute_exact_division`` adds to a
# launch that names no other compile option: ``/`` is the IEEE division
# there, ``div.full.f32`` otherwise.
IEEE_DIVISION_LAUNCH = f", cute_compile_options='{IEEE_DIVISION_COMPILE_OPTION}'"


def with_exact_division(kernel: Kernel[object]) -> Kernel[object]:
    """``kernel`` again under ``Settings.cute_exact_division`` (off by
    default): its ``/`` is the IEEE division, with the hoisted form and its
    redo copies."""
    return type(kernel)(
        kernel.fn,
        configs=kernel.configs,
        settings=dataclasses.replace(kernel.settings, cute_exact_division=True),
        key=kernel._key_fn,
        cute_structural_policy=kernel._cute_structural_policy,
    )


def without_ieee_division_launch(code: str) -> str:
    """``code`` without the compile option of ``Settings.cute_exact_division``
    (the first of a launch's options, or its only one), for comparing an
    exact render's statements with a default render's."""
    return code.replace(IEEE_DIVISION_LAUNCH, "").replace(
        f"{IEEE_DIVISION_COMPILE_OPTION} ", ""
    )


def kernel_body(code: str) -> str:
    """The ``@cute.kernel`` function of rendered module ``code``, up to the
    next top-level function (the host function), without the ``# src[...]``
    comments that quote the kernel's source."""
    start = code.index("@cute.kernel")
    kernel_def = code.index("\ndef ", start)
    end = code.find("\ndef ", kernel_def + 1)
    return "\n".join(
        line
        for line in code[start : end if end >= 0 else len(code)].splitlines()
        if "# src[" not in line
    )


# Bytes of the element types generated kernels allocate shared memory in.
_SMEM_ELEMENT_BYTES = {
    "Uint8": 1,
    "BFloat16": 2,
    "Float16": 2,
    "Int32": 4,
    "Float32": 4,
    "Int64": 8,
}


def smem_allocations(code: str) -> list[tuple[str, int | None, int]]:
    """The shared memory a rendered CuTe module allocates, in source order.

    Args:
        code: Source of a rendered module.

    Returns:
        ``(name, bytes, alignment)`` of each ``name = cute.arch.alloc_smem(
        dtype, count[, alignment=...])`` statement. ``bytes`` is None where
        the count is not a literal (a layout's ``cute.cosize``); without an
        alignment argument the element's size aligns the allocation.
    """
    statements = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "cute.arch.alloc_smem"
    ]
    allocations: list[tuple[str, int | None, int]] = []
    for node in sorted(statements, key=lambda node: node.lineno):
        call = cast("ast.Call", node.value)
        element = _SMEM_ELEMENT_BYTES[
            ast.unparse(call.args[0]).removeprefix("cutlass.")
        ]
        count = call.args[1]
        if isinstance(count, ast.Call) and ast.unparse(count.func) == "cutlass.Int32":
            count = count.args[0]
        elements = count.value if isinstance(count, ast.Constant) else None
        alignment = element
        for keyword in call.keywords:
            assert keyword.arg == "alignment"
            alignment = cast("int", ast.literal_eval(keyword.value))
        allocations.append(
            (
                ast.unparse(node.targets[0]),
                element * elements if isinstance(elements, int) else None,
                alignment,
            )
        )
    return allocations


def priced_smem_allocations(
    footprint: Callable[[], int],
) -> tuple[list[tuple[int, int]], int]:
    """What a tcgen05 shared-memory footprint bound prices.

    Args:
        footprint: A call of a bound of ``tcgen05_constants``, such as
            ``tcgen05_grouped_worklist_smem_bytes`` with its geometry bound.

    Returns:
        The ``(bytes, alignment)`` allocations the bound lays out, in the
        order in which the kernel makes them, and its total. Tests compare the
        allocations with those of a rendered kernel (``smem_allocations``).
    """
    layout = tcgen05_constants.tcgen05_smem_layout_bytes
    with patch.object(
        tcgen05_constants, "tcgen05_smem_layout_bytes", wraps=layout
    ) as laid_out:
        total = footprint()
    ((allocations,), _) = laid_out.call_args
    return allocations, total


def cpu_bind(
    kernel: Kernel[object],
    args: tuple[object, ...],
    *,
    capability: tuple[int, int] | None = (10, 0),
    num_sm: int = 148,
    is_hip: bool = False,
) -> BoundKernel[object]:
    """Bind ``kernel`` for code generation on a CPU-only process.

    ``capability`` is the compute capability the bound kernel targets; ``None``
    models an unknown target (``target_device_capability`` without CUDA).
    ``num_sm`` is the SM count the bind reads for its persistent grids: the
    B200's unless a test models a device with another count.
    Set ``is_hip`` to keep a simulated ROCm target active during binding.
    Patching the public ``is_hip`` function can leak the mock into codegen
    modules that the first bind imports.
    """
    if reason := codegen_skip_reason(kernel.settings.backend):
        raise SkipTest(reason)
    with patch_target_facts(capability=capability, num_sm=num_sm, is_hip=is_hip):
        return kernel._bind_isolated(args)


def codes_not_held_to_the_storage_facts(
    bound: BoundKernel[object],
) -> dict[str, Callable[[], AbstractContextManager[None]]]:
    """The code that ``bound`` generates for calls which its dispatch does
    not hold to the storage facts of its key, by what serves them, each as
    a function that returns the context such code is generated in: the
    ahead-of-time cache's standalone module without a structural policy
    (its static variants), and an Inductor graph's calls, without a copy
    and with a copy, made by the graph for the call, of every tensor the
    kernel is handed."""
    from .._compiler._dynamo.variables import _bind_param_tensors
    from .._compiler._inductor.template_buffer import inductor_call_facts

    env = bound.env
    host_function = bound.host_function
    assert host_function is not None
    handed = tuple(_bind_param_tensors(host_function))
    assert handed

    @contextmanager
    def exported() -> Generator[None, None, None]:
        # As ``AOTAutotuneCache._compile_current_static_shape`` enters them.
        with env.without_storage_facts(), env.without_per_call_facts(static_aot=True):
            yield

    def graph(cloned: Sequence[str]) -> AbstractContextManager[None]:
        return inductor_call_facts(
            bound, symbolic_input_layouts=False, cloned_inputs=cloned
        )

    return {
        "a module exported without its storage facts": exported,
        "an Inductor graph's calls": lambda: graph(()),
        "an Inductor graph's calls on its copies": lambda: graph(handed),
    }


def kernel_named(kernel: Kernel[object], name: str) -> Kernel[object]:
    """``kernel`` with ``name`` for its function: the same source under
    another ``def``, with the globals of its module, its configs and its
    settings.  For a rule that asks what the generated module's names are,
    which defines the host function by the user's name for it."""
    fn = kernel.fn
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    (definition,) = tree.body
    assert isinstance(definition, ast.FunctionDef)
    definition.name = name
    definition.decorator_list = []
    source = ast.unparse(tree) + "\n"
    filename = f"<{fn.__module__}.{fn.__name__} as {name}>"
    # ``inspect.getsource`` reads the renamed function's source from here.
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    scope = dict(fn.__globals__)
    exec(compile(source, filename, "exec", dont_inherit=True), scope)
    return type(kernel)(
        scope[name],
        configs=list(kernel.configs),
        settings=kernel.settings,
        key=kernel._key_fn,
    )


def with_index_type(
    kernel: Kernel[object], index_dtype: torch.dtype = torch.int32
) -> Kernel[object]:
    """``kernel``'s function, configs and settings with ``index_dtype`` for
    the type of its indices.

    A kernel whose settings name no index type takes the environment's
    (``HELION_INDEX_DTYPE``). A test whose expectation follows the index
    type of its bind, what a bind with 32-bit row indices is offered for
    one, binds the kernel this returns, so that it holds under either
    setting of the environment."""
    return type(kernel)(
        kernel.fn,
        configs=list(kernel.configs),
        settings=dataclasses.replace(kernel.settings, index_dtype=index_dtype),
        key=kernel._key_fn,
    )


def multi_shape_fingerprint(
    bound_kernel: BoundKernel[Any], *beside: BoundKernel[Any]
) -> tuple[tuple[str | int, ...], ...]:
    """What ``Kernel.autotune_multi`` compares of ``bound_kernel`` in a search with the
    bindings ``beside`` it, without overrides. Alone, it keeps its own lane choices."""
    specs = [bound.config_spec for bound in (bound_kernel, *beside)]
    optional: set[str] = set()
    for spec in specs:
        optional |= spec.search_surface.multi_shape_optional_fields(spec)
    with specs[0].search_surface.multi_shape_search(specs):
        fingerprint = specs[0].structural_fingerprint()
    return tuple(row for row in fingerprint if row[0] not in optional)


def cpu_bind_in_outer_trace(
    kernel: Kernel[object], args: Sequence[object]
) -> BoundKernel[object]:
    """Bind inside a foreign FakeTensor trace without specializing its example hints."""
    with FakeTensorMode(allow_non_fake_inputs=True) as mode, cpu_target():
        wrapped = tuple(
            mode.from_tensor(t) if isinstance(t, torch.Tensor) else t for t in args
        )
        return kernel._bind_isolated(wrapped)


def whole_refusal(limit: str) -> str:
    """A ``pytest.raises`` pattern for a native block-scaled plan declined at
    ``limit`` and nothing else: "proof declined: ", the limit's whole text,
    then the end of the refusal or the location that ``helion.exc`` appends
    ("\\nWhile processing:\\n"). A refusal with another reason, or with one
    more, fails it, and so does a text that says more or less than the one
    written in the test, in front or behind, on the same line or on a new
    one: what a limit tells a kernel it may write is part of what such a
    test holds."""
    return re.escape(f"proof declined: {limit}") + r"(\nWhile processing:\n|$)"


def aten_operations(bound: BoundKernel[object]) -> list[torch.fx.Node]:
    """The nodes of the aten operations in the device IR of ``bound``, in
    graph order."""
    assert bound.host_function is not None
    return [
        node
        for graph in bound.host_function.device_ir.graphs
        for node in graph.graph.nodes
        if node.op == "call_function" and str(node.target).startswith("aten.")
    ]


def roll_loops(code: str, target: str = "roffset_1") -> list[ast.For]:
    """The loops over ``target`` in the kernel of rendered module ``code``,
    in order: a looped reduction's sweeps (reduce, then consume)."""
    kernel = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    return [
        node
        for node in ast.walk(kernel)
        if isinstance(node, ast.For) and ast.unparse(node.target) == target
    ]


def exact_division_redo_branches(tree: ast.AST) -> list[ast.If]:
    """The exact division's redo branches in ``tree``: its
    ``if _cute_exact_div_redo_*(...)`` statements."""
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and "_cute_exact_div_redo_" in ast.unparse(node.test)
    ]


@contextmanager
def held_proof_given() -> Generator[None, None, None]:
    """Inside, a bind is held wherever its reach is proven: the held proof
    (``cute_mma._held_bind_proven``) answers as the reach proof does.

    No bind is held under 64-bit row indices, where a key does not hold the
    caller, so a test of what a held bind is planned under them binds and
    renders its kernel in here; the same bind outside is one that takes
    nothing that is added."""
    with patch.object(cute_mma, "_held_bind_proven", cute_mma._index_reach_proven):
        yield


@contextmanager
def mock_cuda_unavailable() -> Generator[None, None, None]:
    """Model CPU code generation without filling process-wide device caches.

    The capability probes are ``functools.cache``'d for the process, so each
    is patched itself rather than computed under ``torch.cuda.is_available``
    False; the CuTe environment check becomes a skip when the DSL is missing
    so source-generation tests stay runnable in Triton-only installations.
    """
    with (
        ExitStack() as cleanup,
        patch(
            "helion._compiler.cute.backend.CuteBackend.validate_environment",
            side_effect=require_cute_codegen,
        ),
        patch("torch.cuda.is_available", return_value=False),
        patch("helion._compat._target_device_capability", return_value=None),
        patch("helion._compat._supports_maxnreg", return_value=False),
        patch("helion._compat._supports_tensor_descriptor", return_value=False),
        patch("helion._compat._is_hip", return_value=False),
        patch("helion.language.loops.use_tileir_tunables", return_value=False),
        patch("helion.autotuner.config_spec.num_compute_units", return_value=128),
    ):
        # Inductor caches this probe even when the device is mocked. A real
        # native test in the same worker must rediscover its available GPU.
        has_triton.cache_clear()
        cleanup.callback(has_triton.cache_clear)
        yield


@contextmanager
def without_wide_row_reload_seed() -> Generator[None, None, None]:
    """Hide the wide-row reload seed when checking earlier seed families' order."""
    with patch(
        "helion._compiler.cute.autotune.heuristics.CuteWideRowReloadHeuristic.get_seed_config",
        return_value=None,
    ):
        yield


@contextmanager
def without_unrolled_masked_row_seeds() -> Generator[None, None, None]:
    """Isolate tests that pin families earlier than the unrolled masked rows."""
    with (
        without_wide_row_reload_seed(),
        patch(
            "helion._compiler.cute.autotune.heuristics.unrolled_masked_row_seed_configs",
            return_value=[],
        ),
    ):
        yield


@contextmanager
def without_packed_register_row_twins() -> Generator[None, None, None]:
    """Seed families without the launch-bound twins of the register rows
    (``packed_register_row_seed_configs``), which ``postprocess_seed_configs``
    appends after every family: for a test that pins an older family as the
    last of a kernel's seeds or compares whole seed lists.  The twins' own
    tests are ``test/test_cute_packed_register_row_seeds.py``.
    """
    with patch(
        "helion._compiler.cute.autotune.heuristics.packed_register_row_seed_configs",
        return_value=[],
    ):
        yield


@contextmanager
def forbid_native_compile() -> Generator[list[MagicMock], None, None]:
    """Fail if CuTe DSL compilation runs; a no-op when cutlass is not installed."""
    with ExitStack() as stack:
        mocks: list[MagicMock] = []
        if importlib.util.find_spec("cutlass") is not None:
            for target in ("cutlass.cute.compile", "cutlass.compile"):
                mock = stack.enter_context(
                    patch(target, side_effect=AssertionError("native forbidden"))
                )
                # ``cute.compile[options](...)``, the launchers' spelling, is
                # the same forbidden call: a MagicMock's subscript would
                # return a child that neither raises nor counts.
                mock.__getitem__.return_value = mock
                mocks.append(mock)
        yield mocks


@contextmanager
def forbid_cuda_work(*, forbid_native: bool = True) -> Generator[None, None, None]:
    """Reject CUDA work; optionally allow device compilation without a JIT engine."""
    initialized = torch.cuda.is_initialized()
    with ExitStack() as stack:
        stack.enter_context(RejectNativeCuda())
        guards = stack.enter_context(forbid_native_compile()) if forbid_native else []
        guards.extend(
            stack.enter_context(
                patch(target, side_effect=AssertionError("CUDA work forbidden"))
            )
            for target in (
                "torch.cuda._lazy_init",
                "torch.cuda.init",
                "torch.cuda.synchronize",
                "torch.cuda.current_stream",
                "torch.cuda.default_stream",
                "torch.cuda.Stream",
                "torch.cuda.Event",
                "torch.cuda.CUDAGraph",
            )
        )
        yield
        for guard in guards:
            guard.assert_not_called()
        assert torch.cuda.is_initialized() == initialized


@host_dispatch_mode
class RejectNativeCuda(TorchDispatchMode):
    """Stop direct ATen dispatch before it can reach a live CUDA context."""

    def __torch_dispatch__(
        self,
        func: Callable[..., object],
        types: object,
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        kwargs = {} if kwargs is None else kwargs
        inputs = tree_leaves((args, kwargs))
        fake_modes = [
            mode
            for mode in _get_current_dispatch_mode_stack()
            if isinstance(mode, FakeTensorMode)
        ]
        for value in inputs:
            if isinstance(value, FakeTensor) and value.fake_mode not in fake_modes:
                fake_modes.append(value.fake_mode)
        for value in inputs:
            if (
                isinstance(value, torch.device)
                and value.type == "cuda"
                and not fake_modes
            ):
                raise AssertionError("CUDA device forbidden by dispatch guard")
            if (
                isinstance(value, torch.Tensor)
                and not isinstance(value, FakeTensor)
                and value.device.type == "cuda"
            ):
                raise AssertionError("CUDA tensor forbidden by dispatch guard")
        # Fake metadata operations need an installed mode or a typed fake input;
        # native fallback must not escape while this dispatch guard is popped.
        with ExitStack() as stack:
            for mode in fake_modes:
                stack.enter_context(patch.object(mode, "allow_fallback_kernels", False))
            result = func(*args, **kwargs)
        for value in tree_leaves(result):
            if (
                isinstance(value, torch.Tensor)
                and not isinstance(value, FakeTensor)
                and value.device.type == "cuda"
            ):
                raise AssertionError("CUDA result forbidden by dispatch guard")
        return result


@contextmanager
def cpu_pid_codegen() -> Generator[None, None, None]:
    """Run standalone PID mapping expressions with CuTe's scheduling types."""
    with (
        cpu_target(),
        CompileEnvironment(torch.device("cpu"), Settings(backend="cute")),
    ):
        yield


@contextmanager
def cpu_target(*, forbid_native: bool = True) -> Generator[None, None, None]:
    """Generate tcgen05 CuTe source for a 148-SM sm100 target without CUDA.

    ``cpu_render_target`` with the default (tcgen05-on) MMA support record and
    the full 227 KiB opt-in SMEM as the AB budget: the B200 model's compute
    capability, SM count and HIP flag, ``mock_cuda_unavailable`` and the
    ``torch.cuda._lazy_init`` guard that fails the test if anything
    initializes CUDA. ``forbid_native=False`` permits offline device compilation
    and selects the SDK's sm100a target without probing the physical device.
    """
    with ExitStack() as stack:
        stack.enter_context(
            cpu_render_target(
                mma_support=default_cute_mma_support(),
                smem_budget_bytes=232448,
                forbid_native=forbid_native,
            )
        )
        if not forbid_native:
            stack.enter_context(offline_dsl_arch("sm_100a"))
        yield


@contextmanager
def offline_dsl_arch(arch: str) -> Generator[None, None, None]:
    """Make ``arch`` (``"sm_100a"``, ``"sm_90a"``, ``"sm_80"``) the CuTe DSL's
    compile target without probing a device, for an offline compile.

    The SDK caches its environment at import. Setting CUTE_DSL_ARCH later can
    still probe CUDA through its lazy architecture getter. Its module cache
    key includes this plain backing field, so change it without reading the
    getter and restore it on every exit.
    """
    from cutlass.cutlass_dsl import CuTeDSL

    with patch.object(CuTeDSL._get_dsl().envar, "_arch", arch):
        yield


@contextmanager
def offline_compile(dump_dir: Path | None = None) -> Generator[None, None, None]:
    """Make ``cute.compile``, indexed with option objects as the launcher's
    compile function (``compile_with_options``) indexes it, compile without
    the CuTe DSL's JIT engine or cache: nothing is loaded, and a function
    compiled before is compiled again.

    With ``dump_dir`` the compile keeps its PTX there, asked for in this
    compile's own options: the SDK's dump settings would stay on for every
    later compile of the process.
    """
    from cutlass.base_dsl.compiler import DumpDir
    from cutlass.base_dsl.compiler import KeepPTX
    import cutlass.cute as cute

    compile_ = cast("Any", cute.compile)
    kept = () if dump_dir is None else (KeepPTX(True), DumpDir(str(dump_dir)))

    class Offline:
        def __getitem__(self, options: tuple[object, ...]) -> Callable[..., object]:
            return functools.partial(
                compile_[(*options, *kept)], no_jit_engine=True, no_cache=True
            )

    with patch.object(cute, "compile", Offline()):
        yield


def compile_only_launcher(
    *, num_sm: int = 148, dump_dir: Path | None = None
) -> Callable[..., None]:
    """A ``_launcher`` for a generated host function that compiles each
    launch the way the CuTe launcher does and launches nothing.

    It builds the launcher's own schema and ``@cute.jit`` wrapper for a
    device of ``num_sm`` SMs and compiles it through the launcher's compile
    function (``compile_with_options``) under the launch's
    ``cute_compile_options``, and so with the launcher's defaults (the FFI
    bridge, its division), for the CuTe DSL's target (``offline_dsl_arch``
    without a GPU). ``offline_compile`` keeps the PTX in ``dump_dir``.
    """

    def launcher(
        cute_kernel: object,
        grid: tuple[int, ...],
        *args: object,
        block: tuple[int, ...] = (256, 1, 1),
        cute_compile_options: str | None = None,
    ) -> None:
        from ..runtime.cute import launcher as cute_launcher

        cuda_driver = importlib.import_module("cuda.bindings.driver")

        grid_xyz = cast(
            "tuple[int, int, int]", tuple(int(g) for g in (*grid, 1, 1)[:3])
        )
        block_xyz = cast(
            "tuple[int, int, int]", tuple(int(b) for b in (*block, 1, 1)[:3])
        )
        with patch.object(
            cute_launcher, "_validate_cute_launcher_tensor", lambda arg: None
        ):
            launch = cute_launcher._build_cute_schema_and_args(
                cute_kernel, tuple(args), grid_xyz
            )
        jit_func = cute_launcher._create_cute_wrapper(
            cute_kernel, launch.schema, block_xyz, num_sm=num_sm
        )
        with offline_compile(dump_dir):
            compile_with_options(
                jit_func,
                (*launch.launch_args, cuda_driver.CUstream(0)),
                cute_compile_options,
            )

    return launcher


@contextmanager
def device_inputs(backend: type[Backend]) -> Generator[None, None, None]:
    """Trace the CPU inputs of ``backend``'s kernels as tensors of ``cuda:0``.

    Code generation then sees device inputs without a CUDA context: CuTe's
    device-type gates (the tcgen05 planners, the recurrence planners and the
    TMA routes) see a CUDA target, and so do the Inductor lowerings that
    differ by device (addcdiv's ``div_rn``), which a Triton test uses this for.

    Each input is the tensor that a bind on the device makes for it. The
    compiler knows its inputs by their fake tensors, so a copy of one is
    another input to it: a tensor passed as two arguments became two inputs,
    and a dynamic-shape kernel that reads an input's layout rendered with
    other parameters than the device gives it. For a dynamic-shape kernel
    torch's converter makes the fake tensor, one per argument tensor and with
    the views it has; told that the argument is on the device, it makes that
    tensor for the device, with the device's dispatch keys and not only its
    name. A static-shape kernel gets a new tensor for every argument, on a
    device too, and here that tensor is made again on ``cuda:0``.
    """
    device = torch.device("cuda:0")
    to_fake_tensor = CompileEnvironment._to_fake_tensor

    def input_on_device(
        env: CompileEnvironment, tensor: torch.Tensor, source: Source
    ) -> torch.Tensor:
        if not isinstance(env.backend, backend):
            return to_fake_tensor(env, tensor, source)
        converter = env.fake_mode.fake_tensor_converter
        describer = converter.meta_converter.describer
        describe_tensor = describer.describe_tensor

        def described_on_device(
            tensor: torch.Tensor, **options: bool
        ) -> MetaTensorDesc[torch.Tensor]:
            description = describe_tensor(tensor, **options)
            if description.device.type == "cpu":
                description = dataclasses.replace(description, device=device)
            return description

        # Both changes are to this environment's converter, for this input.
        # The description says where the tensor is. One thing the converter
        # asks the argument itself: a 0-D integer or float64 argument on the
        # CPU gets a symbol for its value in the shape environment, which
        # the tensor then answers ``item()`` with, and an argument on the
        # device gets neither. A converter that exports gives none.
        with (
            patch.object(describer, "describe_tensor", described_on_device),
            patch.object(converter, "export", True),
        ):
            return to_fake_tensor(env, tensor, source)

    def made_on_device(_backend: Backend, tensor: torch.Tensor) -> torch.Tensor:
        """``normalize_input_fake_tensor``: the converter's tensor as it is,
        the tensor of a static-shape kernel's argument made for the device."""
        assert isinstance(tensor, FakeTensor)
        if tensor.device == device:
            return tensor
        with torch._C._DisableTorchDispatch():
            # View the converter's meta storage so that proof probes keep
            # their symbolic storage offset.
            meta = tensor.as_strided(
                tensor.shape, tensor.stride(), tensor.storage_offset()
            )
        return FakeTensor(tensor.fake_mode, meta, device)

    with (
        patch.object(CompileEnvironment, "_to_fake_tensor", input_on_device),
        patch.object(backend, "normalize_input_fake_tensor", made_on_device),
    ):
        yield


class HostStorage(torch.Tensor):
    """A CPU tensor that reports ``cuda:0``: the launch validators then read
    its real byte range and layout without a GPU."""

    @property
    def device(self) -> torch.device:  # pyrefly: ignore[bad-override]
        return torch.device("cuda", 0)


def grouped_raw_launch_kernel(
    plans: list[dict[str, object]], arg_count: int
) -> SimpleNamespace:
    """A stand-in for the compiled kernel of a rendered grouped worklist: its
    launch plans, and no Constexpr parameter among its ``arg_count``."""
    return SimpleNamespace(
        _helion_cute_wrapper_plans=plans,
        _helion_cute_param_constexpr=(False,) * arg_count,
    )


def marshal_grouped_raw_launch(
    plans: list[dict[str, object]],
    args: Sequence[torch.Tensor],
    *,
    host_schedule: tuple[int, int, int] | None = None,
) -> object:
    """Marshal a raw launch of a rendered grouped worklist from CPU tensors.

    ``args`` are in the launcher's argument order (the plans' ``*_idx``
    entries). Runs the stage of a launch that builds its arguments
    (``launcher._build_cute_schema_and_args``): the launcher's operand
    validation and its alias guard, as a relaunch with new tensors would run
    them, with a stand-in for the compiled kernel
    (``grouped_raw_launch_kernel``) and for the TensorMap workspace; raises
    what that stage would raise. What a launch asks ahead of that stage is
    not asked here: the element type of a layout that a plan names
    (``launcher._validate_held_layouts``), which
    ``helion._testing.cute_launcher.marshalled_launch`` runs.

    ``host_schedule``: for a kernel whose schedule the host builds (a static
    layout, a host worklist). The launcher makes that schedule's tensors on
    the device, so the launch takes a stand-in of the given reach instead:
    the rows and the columns of the output that the schedule reaches and the
    first row of its last group, which the launch holds the output to. The
    stand-in runs what the launcher validates before it builds a schedule
    (the tensors' device, the fixed TensorMaps of a host worklist) and
    skips the build: it reads no value of the layout, so it refuses nothing
    of what the launcher refuses while it builds (groups out of order,
    sizes off the tile, a tail the kernel was not specialized for), and it
    has none of the schedule's tensors, so what is returned lacks them. It
    is for what the launch validates of its operands and its output.
    """
    from ..runtime.cute import launch_caches
    from ..runtime.cute import launcher

    kernel = grouped_raw_launch_kernel(plans, len(args))
    workspace = torch.empty((1, 3, 128), dtype=torch.uint8).as_subclass(HostStorage)
    host = tuple(tensor.as_subclass(HostStorage) for tensor in args)
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                launcher,
                "_get_cute_launcher_imports",
                return_value=(
                    None,
                    lambda typ, address, space, assumed_align: address,
                    None,
                ),
            )
        )
        stack.enter_context(
            patch.object(
                launcher,
                "_tcgen05_grouped_dynamic_tensormap_workspace",
                return_value=workspace,
            )
        )
        if host_schedule is not None:
            (grouped,) = launcher._tcgen05_grouped_static_plans(kernel)
            layout = launcher._tcgen05_grouped_static_layout_arg(grouped, host)
            rows, columns, last_start = host_schedule
            schedule = launch_caches.GroupedStaticMetadataCacheEntry(
                layout_ref=weakref.ref(layout),
                n_sizes_ref=None,
                k_sizes_ref=None,
                has_m_tail=False,
                has_n_tail=False,
                result=launch_caches.GroupedStaticMetadataResult(
                    problem_sizes=None,
                    starts=None,
                    total_clusters=1,
                    destination_rows=rows,
                    destination_columns=columns,
                    destination_last_start=last_start,
                ),
            )

            def build(
                cute_kernel: object,
                plan: dict[str, object],
                launched: tuple[object, ...],
            ) -> object:
                # (the launcher's own first steps)
                launcher._validate_tcgen05_grouped_tensor_devices(
                    launcher._tcgen05_grouped_static_layout_arg(plan, launched),
                    launched,
                )
                launcher._validate_tcgen05_grouped_fixed_tensormaps(
                    cute_kernel, plan, launched
                )
                return schedule

            stack.enter_context(
                patch.object(launcher, "_build_tcgen05_grouped_static_metadata", build)
            )
        return launcher._build_cute_schema_and_args(kernel, host, (1, 1, 8))


def full_tile_launch_plan(
    prefix: str = "n = input_tensor.numel(); flat = input_tensor.view(-1)",
    *,
    grid: str = "((n + BLOCK - 1) // BLOCK,)",
    block: str = "(4, 1, 1)",
    arguments: str = "flat, out, n",
    keyword: str = "block",
    integer_parameters: tuple[str, ...] = ("n",),
    constants: dict[str, Any] | None = None,
    rank: int = 1,
) -> FullTilePlan | None:
    body = ast.parse(
        prefix
        + "\nout = torch.empty_like(flat)\nBLOCK = 8\n"
        + f"_launcher(kernel, {grid}, {arguments}, {keyword}={block})\n"
        + "return out\n"
    ).body
    return prove_full_tile_launch(
        body,
        kernel_name="kernel",
        parameter_names=("x", "y", "n"),
        tensor_parameters={"x": rank, "y": rank},
        integer_parameters=integer_parameters,
        tensor_inputs={"input_tensor": 2, "other": 2},
        scalar_inputs={"length", "runtime"},
        constexpr_values={"BLOCK": 8} if constants is None else constants,
    )


@contextmanager
def cuda_metadata_trace() -> Generator[None, None, None]:
    """Real static converter, with only the traced device replaced by CUDA."""
    old_init = CompileEnvironment.__init__
    old_threads = torch.get_num_threads()
    initial_cuda_state = torch.cuda.is_initialized()
    torch.set_num_threads(1)

    def initialize(
        env: CompileEnvironment,
        device: torch.device,
        settings: Settings,
        *,
        index_dtype: torch.dtype | None = None,
        is_distributed: bool = False,
        wide_empty_grid: bool = False,
    ) -> None:
        # (Meta tensors have the layout of memory that no test can allocate.)
        assert device.type in ("cpu", "cuda", "meta")
        old_init(
            env,
            torch.device("cuda:0"),
            settings,
            index_dtype=index_dtype,
            is_distributed=is_distributed,
            wide_empty_grid=wide_empty_grid,
        )

    try:
        with ExitStack() as stack:
            stack.enter_context(
                patch_target_facts(
                    capability=(10, 0),
                    num_sm=148,
                    is_hip=False,
                    smem_capacity_bytes=232448,
                    hardware=B200.hardware_info(),
                )
            )
            stack.enter_context(
                patch_cute_mma_support(default_cute_mma_support(tcgen05_f8=False))
            )
            stack.enter_context(
                patch.object(CompileEnvironment, "__init__", initialize)
            )
            stack.enter_context(device_inputs(Backend))
            stack.enter_context(mock_cuda_unavailable())
            stack.enter_context(
                patch(
                    "torch.cuda._lazy_init", side_effect=AssertionError("GPU forbidden")
                )
            )
            stack.enter_context(
                patch("torch.cuda.get_device_capability", return_value=(10, 0))
            )
            stack.enter_context(
                patch.object(
                    DeviceProperties,
                    "create",
                    return_value=DeviceProperties(
                        type="cuda",
                        index=0,
                        multi_processor_count=148,
                        cc=100,
                        major=10,
                        regs_per_multiprocessor=65536,
                        max_threads_per_multi_processor=2048,
                        max_threads_per_block=1024,
                        warp_size=32,
                    ),
                )
            )
            yield
    finally:
        torch.set_num_threads(old_threads)
        assert torch.cuda.is_initialized() == initial_cuda_state


def full_and_edge_store_bodies(code: str) -> tuple[str, str]:
    """The full-tile and edge-tile bodies of a hybrid tcgen05 store: the
    ``if tcgen05_full_tile:`` branch and its ``else:`` branch, at the
    indentation the generated code gives them."""
    lines = code.splitlines()
    start = next(
        i for i, line in enumerate(lines) if line.strip() == "if tcgen05_full_tile:"
    )
    indent = lines[start][: len(lines[start]) - len(lines[start].lstrip())]
    end = next(i for i in range(start + 1, len(lines)) if lines[i] == f"{indent}else:")
    stop = next(
        (
            i
            for i in range(end + 1, len(lines))
            if lines[i].strip()
            and len(lines[i]) - len(lines[i].lstrip()) <= len(indent)
        ),
        len(lines),
    )
    return "\n".join(lines[start + 1 : end]), "\n".join(lines[end + 1 : stop])


def _fp32_product(lhs: object, rhs: object) -> torch.Tensor:
    lhs, rhs = cast("torch.Tensor", lhs), cast("torch.Tensor", rhs)
    assert lhs.device.type == rhs.device.type == "cpu"
    return lhs.float() @ rhs.float()


class CpuRefMode(RefModeTorchFunctionMode):
    """The ref-mode torch function mode for a reference run on CPU, where
    ``torch.mm`` has no ``out_dtype``: ``hl.dot``'s ``torch.mm(lhs, rhs,
    out_dtype=torch.float32)`` and an ``addmm`` into an FP32 accumulator
    multiply the operands in FP32 explicitly."""

    def __init__(self) -> None:
        super().__init__()
        self._func_handlers[torch.mm] = self._handle_mm

    def _handle_mm(
        self, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> torch.Tensor:
        if "out_dtype" not in kwargs:
            return cast("Callable[..., torch.Tensor]", torch.mm)(*args, **kwargs)
        assert kwargs["out_dtype"] is torch.float32
        return _fp32_product(*args)

    def _handle_mm_with_bias(
        self,
        args: tuple[object, ...],
        kwargs: dict[str, object],
        mm_func: object,
        op_name: str,
    ) -> torch.Tensor:
        assert op_name == "addmm"
        bias = cast("torch.Tensor", args[0])
        assert bias.dtype is torch.float32 and bias.device.type == "cpu"
        result = _fp32_product(*args[1:3])
        alpha = cast("float", kwargs.get("alpha", 1))
        if alpha != 1:
            result = result * alpha
        # As torch.addmm: a zero beta ignores the bias, NaN and Inf included.
        beta = cast("float", kwargs.get("beta", 1))
        return result if beta == 0 else result + beta * bias


def reference_host_function(bound: BoundKernel[object]) -> ast.FunctionDef:
    """The host function ``bound`` generates, parsed back from its source for
    a test to edit (to give its ``hl.tile`` loops block sizes, say) before
    ``compile_reference`` builds it."""
    host = bound.host_function
    assert host is not None
    with bound.env, host:
        definition = host.codegen_function_def(list(host.body))
    parsed = ast.parse(ast.unparse(ast.fix_missing_locations(definition))).body[0]
    assert isinstance(parsed, ast.FunctionDef)
    return parsed


def compile_reference(
    bound: BoundKernel[object], definition: ast.FunctionDef, filename: str
) -> Callable[..., object]:
    """``definition``, a host function of ``bound``, compiled into the
    kernel's globals without the CuTe launcher, for ``run_cpu_reference``."""
    namespace = dict(bound.kernel.fn.__globals__)
    namespace["_default_cute_launcher"] = None
    module = ast.Module(body=[definition], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), filename, "exec"), namespace)
    return namespace[definition.name]


def run_cpu_reference(
    bound: BoundKernel[object], fn: Callable[..., object], args: Sequence[object]
) -> object:
    """``fn(*args)`` in ref mode EAGER on CPU under ``CpuRefMode``, with the
    settings of ``bound``: the kernel's function, or a host function
    ``compile_reference`` built."""
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        env = CompileEnvironment(
            torch.device("cpu"),
            dataclasses.replace(bound.settings, ref_mode=RefMode.EAGER),
        )
    context = RefModeContext(env, None)
    context.func_mode = CpuRefMode()
    with context:
        return fn(*args)


@contextmanager
def full_slice_target() -> Generator[None, None, None]:
    """The B200 capability, SM count and HIP flag with a 128 KiB reduction
    SMEM budget (the tcgen05 SMEM capacity stays unmodelled)."""
    with patch_target_facts(
        capability=(10, 0),
        num_sm=148,
        is_hip=False,
        reduction_smem_budget_bytes=128 * 1024,
    ):
        yield


def epilogue_role(code: str) -> str:
    """Slice rendered CuTe tcgen05 kernel source from the epilogue role's C tile."""
    start = code.index("tcgen05_gC = cute.local_tile(")
    return code[start:]


def bind_full_slice_matmul(
    function: Callable[..., object],
    args: tuple[torch.Tensor, ...],
    *,
    enabled: bool = True,
    fission: bool = False,
    static_shapes: bool = True,
    backend: str = "cute",
) -> BoundKernel[Any]:
    kernel = helion.kernel(
        backend=backend,
        static_shapes=static_shapes,
        autotune_effort="none",
        cute_full_slice_matmul_tiling=enabled,
        cute_region_fission=fission,
    )(function)
    with full_slice_target():
        return kernel._bind_isolated(args)
