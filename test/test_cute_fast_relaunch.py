"""End-to-end checks of the CuTe launcher on real launches: the metadata-guarded
fast relaunch, and the CUDA context of a thread that launches."""

from __future__ import annotations

from collections import Counter
import gc
import os
import sys
import tempfile
import threading
import types
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
import unittest
from unittest.mock import patch

# pyrefly: ignore [missing-import]
import torch

import helion
from helion._compat import requires_torch_version
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing.cuda_context import clear_current_context
from helion._testing.cuda_context import current_context
from helion._testing.cuda_context import on_new_thread
from helion._testing.cute_mxfp8 import native_config as _mxfp8_config
from helion._testing.cute_mxfp8 import packed_mxfp8 as _packed_mxfp8
from helion._testing.cute_mxfp8 import packed_mxfp8_case as _mxfp8_case
import helion.language as hl
from helion.runtime.cute import capture_pdl_launch
from helion.runtime.cute import launch_caches
from helion.runtime.cute import launcher as cute_launcher
from helion.runtime.cute import standalone_launcher
from helion.runtime.cute.compile_cache import CompiledCuteLauncher
from helion.runtime.cute.compile_cache import is_tvm_ffi_compiled_function
from helion.runtime.cute.fast_relaunch import FASTPATH_MISS
from helion.runtime.cute.fast_relaunch import FastRelaunchTable

if TYPE_CHECKING:
    from collections.abc import Callable


def _make_add_pair() -> helion.Kernel:
    @helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[64]))
    def add_pair(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + y[tile]
        return out

    return add_pair


def _make_add_int() -> helion.Kernel:
    @helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[64]))
    def add_int(x: torch.Tensor, n: int) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + n
        return out

    return add_int


def _make_add_dynamic() -> helion.Kernel:
    @helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[64]))
    def add_dynamic(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + y[tile]
        return out

    return add_dynamic


def _make_add_into() -> helion.Kernel:
    @helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[64]))
    def add_into(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + y[tile]

    return add_into


def _fresh_pair(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(n, device=DEVICE)
    return x, torch.randn_like(x)


def _shape_of(state: object) -> tuple[int, ...]:
    """The first tensor's shape that a fast relaunch state pins."""
    return cast("Any", state).tensor_guards[0][4]


def _make_gemm() -> helion.Kernel:
    @helion.kernel(
        static_shapes=True,
        config=helion.Config(block_sizes=[64, 64, 64], pid_type="persistent_blocked"),
    )
    def gemm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        m, k = x.size()
        k2, n = y.size()
        assert k == k2
        out = torch.empty(
            [m, n], dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
        )
        for tile_m, tile_n in hl.tile([m, n]):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
            out[tile_m, tile_n] = acc
        return out

    return gemm


def _host_operations(
    call: Callable[[], object], calls: int
) -> list[tuple[Counter[str], Counter[str]]]:
    """For each of ``calls`` calls of ``call``: the Python functions it
    enters outside torch's modules and this file, and the callables those
    functions call that are not such functions themselves, by qualified name
    (C callables, and the Python functions of torch that Helion's code
    enters; not what torch's functions do in turn, which changes with
    torch).  These are the operations that Helion's code and the code it
    generates put around a launch, and unlike the host time of a call their
    number does not move with the machine's load.

    Counted on the calling thread only, with the garbage collector held off
    (a collection runs finalizers and weak reference callbacks wherever it
    happens to start).  The calls of ``__enter__`` and ``__exit__`` that a
    ``with`` statement makes are left out (Python 3.14 reports both, 3.12
    at most the second); where the two are Python functions outside torch
    their frames are still counted.
    """
    monitoring = sys.monitoring
    tool = monitoring.PROFILER_ID
    monitoring.use_tool_id(tool, "helion-host-operations")
    torch_dir = os.path.dirname(torch.__file__) + os.sep
    foreign = (torch_dir, __file__)
    thread = threading.get_ident()
    per_call: list[tuple[Counter[str], Counter[str]]] = []

    def on_start(code: types.CodeType, offset: int) -> None:
        if threading.get_ident() == thread and not code.co_filename.startswith(foreign):
            per_call[-1][0][code.co_qualname] += 1

    def on_call(
        code: types.CodeType, offset: int, callee: object, arg0: object
    ) -> None:
        if threading.get_ident() != thread or code.co_filename.startswith(foreign):
            return
        function = callee.__func__ if isinstance(callee, types.MethodType) else callee
        if getattr(function, "__name__", None) in ("__enter__", "__exit__"):
            return
        if isinstance(function, types.FunctionType):
            # Counted as a frame where it is entered, unless it is torch's.
            if not function.__code__.co_filename.startswith(torch_dir):
                return
            name = f"{function.__module__}.{function.__qualname__}"
        else:
            name = getattr(callee, "__qualname__", type(callee).__qualname__)
        per_call[-1][1][name] += 1

    events = monitoring.events
    monitoring.register_callback(tool, events.PY_START, on_start)
    monitoring.register_callback(tool, events.CALL, on_call)
    gc.collect()
    collecting = gc.isenabled()
    gc.disable()
    try:
        for _ in range(calls):
            per_call.append((Counter(), Counter()))
            monitoring.set_events(tool, events.PY_START | events.CALL)
            call()
            monitoring.set_events(tool, 0)
    finally:
        monitoring.set_events(tool, 0)
        if collecting:
            gc.enable()
        monitoring.register_callback(tool, events.PY_START, None)
        monitoring.register_callback(tool, events.CALL, None)
        monitoring.free_tool_id(tool)
    return per_call


def _cute_kernel(bound: helion.runtime.kernel.BoundKernel) -> object:
    """The ``@cute.kernel`` object of a compiled bound kernel."""
    run = bound._run
    assert run is not None
    return run.__globals__[f"_helion_{bound.kernel.name}"]


@onlyBackends(["cute"])
class TestCuteFastRelaunch(RefEagerTestDisabled, TestCase):
    @unittest.skipIf(torch.cuda.device_count() < 2, "needs two CUDA devices")
    def test_a_launch_runs_on_the_gpu_of_its_tensors(self) -> None:
        """Also where that is not the current one: a launch from the context of another
        GPU faults on them. A state is tried in its own context only."""
        x = torch.arange(1.0, 257.0, device=torch.device(DEVICE.type, 1))
        for warm in (False, True):
            add_pair = _make_add_pair()
            for current in (1, 1, 0, 0, 1) if warm else (0, 0, 1, 0):
                with (
                    self.subTest(warm=warm, current=current),
                    torch.cuda.device(current),
                ):
                    torch.testing.assert_close(add_pair(x, x), x + x)
                    self.assertEqual(torch.cuda.current_device(), current)

    def test_fresh_compile_builds_packed_fast_relaunch(self) -> None:
        """A fresh ``cute.compile`` yields a TVM-FFI function; the relaunch
        must still build (through the lazily JIT-ed C-API twin) and launch
        fresh allocations through the pre-packed argument array."""
        add_pair = _make_add_pair()
        x = torch.randn(256, device=DEVICE)
        y = torch.randn_like(x)
        with (
            tempfile.TemporaryDirectory() as cache_dir,
            patch.dict(os.environ, {"CUTE_DSL_CACHE_DIR": cache_dir}),
        ):
            torch.testing.assert_close(add_pair(x, y), x + y)
            cute_kernel = _cute_kernel(add_pair.bind((x, y)))
            launchers = list(cute_kernel._helion_cute_compiled_launchers.values())  # type: ignore[attr-defined]
            self.assertEqual(len(launchers), 1)
            compiled = launchers[0]
            self.assertTrue(is_tvm_ffi_compiled_function(compiled._compiled))
            fastpath = cute_kernel._helion_cute_fastpath  # type: ignore[attr-defined]
            self.assertIsInstance(fastpath, cute_launcher._CuteFastRelaunch)
            self.assertIsNotNone(fastpath.packed_args)
            # The build JITed the twin: a later build for this wrapper JITs
            # nothing (the table builds its states after ``BUILD_AFTER``
            # launches, not ``BUILD_AFTER_JIT``).
            self.assertFalse(compiled.jits_capi_function())
            twin = compiled.capi_function()
            self.assertIsNot(twin, compiled._compiled)
            self.assertIs(compiled.capi_function(), twin)
            self.assertIs(
                fastpath.executor.jit_module.execution_args, twin.execution_args
            )
            with patch.object(
                fastpath.executor,
                "run_compiled_program",
                side_effect=AssertionError("packed relaunch fell back"),
            ):
                for _ in range(3):
                    a = torch.randn(256, device=DEVICE)
                    b = torch.randn_like(a)
                    torch.testing.assert_close(add_pair(a, b), a + b)
                stream = torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    a = torch.randn(256, device=DEVICE)
                    b = torch.randn_like(a)
                    out = add_pair(a, b)
                stream.synchronize()
                torch.testing.assert_close(out, a + b)
                self.assertEqual(fastpath.last_raw, stream.cuda_stream)
            # Mismatched metadata misses the guard before any slot is patched.
            self.assertEqual(
                fastpath.try_launch(
                    (x[::2], y[::2], torch.empty_like(x[::2])),
                    fastpath.grid,
                    fastpath.block,
                    fastpath.compile_options,
                ),
                FASTPATH_MISS,
            )

    def test_a_parameter_argument_is_guarded_in_cxx(self) -> None:
        """A module's weight reaches a kernel as an ``nn.Parameter``. The
        relaunch guards it in the one C++ check, as it does a plain tensor;
        a plain tensor in its place misses that check and the Python guards
        keep the relaunch."""
        add_pair = _make_add_pair()
        x = torch.randn(256, device=DEVICE)
        weight = torch.nn.Parameter(torch.randn_like(x))
        with torch.no_grad():
            torch.testing.assert_close(add_pair(x, weight), x + weight)
            fastpath = _cute_kernel(add_pair.bind((x, weight)))._helion_cute_fastpath  # type: ignore[attr-defined]
            self.assertIsInstance(fastpath, cute_launcher._CuteFastRelaunch)
            cxx_check = fastpath.cxx_check
            self.assertIsNotNone(cxx_check)
            hits: list[bool] = []

            def spying_check(*tensors: object) -> bool:
                hit = cxx_check(*tensors)
                hits.append(hit)
                return hit

            fastpath.cxx_check = spying_check
            with patch.object(
                cute_launcher,
                "_launch_cute_marshalled",
                side_effect=AssertionError("the relaunch fell back"),
            ):
                other = torch.nn.Parameter(torch.randn_like(x))
                torch.testing.assert_close(add_pair(x, other), x + other)
                self.assertEqual(hits, [True])
                plain = torch.randn_like(x).requires_grad_()
                torch.testing.assert_close(add_pair(x, plain), x + plain)
                self.assertEqual(hits, [True, False])

    def test_negative_views_are_refused_on_every_launch(self) -> None:
        """A lazily negated view (``torch._neg_view``) has its storage's data
        pointer, which a CuTe launch passes, and its metadata, which the launch
        caches key on.  A first launch refuses it, and so does a launch after a
        plain call built the fast relaunch: the C++ check misses a negative view
        and the Python guard does too, also when the C++ check is absent."""
        add_pair = _make_add_pair()
        x = torch.randn(256, device=DEVICE)
        y = torch.randn_like(x)
        with self.assertRaisesRegex(helion.exc.BackendUnsupported, "negative view"):
            add_pair(torch._neg_view(x), y)
        torch.testing.assert_close(add_pair(x, y), x + y)
        fastpath = _cute_kernel(add_pair.bind((x, y)))._helion_cute_fastpath  # type: ignore[attr-defined]
        self.assertIsInstance(fastpath, cute_launcher._CuteFastRelaunch)
        with self.assertRaisesRegex(helion.exc.BackendUnsupported, "negative view"):
            add_pair(x, torch._neg_view(y))
        negative = (x, torch._neg_view(y), torch.empty_like(x))
        self.assertFalse(fastpath.tensor_guard(negative))
        # The kernel and its relaunch are shared with the other tests of the
        # process (one module per source text): restore the C++ check.
        with patch.object(fastpath, "cxx_check", None):
            self.assertEqual(
                fastpath.try_launch(
                    negative, fastpath.grid, fastpath.block, fastpath.compile_options
                ),
                FASTPATH_MISS,
            )
        torch.testing.assert_close(add_pair(x, y), x + y)

    def test_a_relaunch_built_under_an_included_negative_key_refuses_negative_views(
        self,
    ) -> None:
        """Dynamo's C++ guard records each tensor's dispatch keys after the
        thread-local state applies, so a relaunch built while the Negative key
        is included would take a negative view for a plain tensor later.  Such
        a relaunch keeps the Python guards alone, and a negative view is
        refused outside the inclusion and inside it."""
        add_pair = _make_add_pair()
        x = torch.randn(256, device=DEVICE)
        y = torch.randn_like(x)
        torch.testing.assert_close(add_pair(x, y), x + y)
        cute_kernel = _cute_kernel(add_pair.bind((x, y)))
        # The kernel is shared with the other tests of the process: give it
        # back its relaunch afterwards.
        self.addCleanup(
            setattr,
            cute_kernel,
            "_helion_cute_fastpath",
            cute_kernel._helion_cute_fastpath,  # type: ignore[attr-defined]
        )
        # Rebuild the relaunch from a launch under the inclusion; fresh
        # allocations miss the pointer-keyed launch cache.
        cute_kernel._helion_cute_fastpath = None  # type: ignore[attr-defined]
        a = torch.randn_like(x)
        b = torch.randn_like(x)
        with torch._C._IncludeDispatchKeyGuard(torch._C.DispatchKey.Negative):
            torch.testing.assert_close(add_pair(a, b), a + b)
        fastpath = cute_kernel._helion_cute_fastpath  # type: ignore[attr-defined]
        self.assertIsInstance(fastpath, cute_launcher._CuteFastRelaunch)
        self.assertIsNone(fastpath.cxx_check)
        with self.assertRaisesRegex(helion.exc.BackendUnsupported, "negative view"):
            add_pair(x, torch._neg_view(y))
        with (
            torch._C._IncludeDispatchKeyGuard(torch._C.DispatchKey.Negative),
            self.assertRaisesRegex(helion.exc.BackendUnsupported, "negative view"),
        ):
            add_pair(x, torch._neg_view(y))
        torch.testing.assert_close(add_pair(x, y), x + y)

    def test_relaunch_leaves_from_the_entry_unless_capture_can_guard_it(self) -> None:
        """A kernel launched before relaunches from the launcher's entry,
        without the capture PDL guard's preparation or the marshalling path;
        a kernel whose plans carry that guard's contract still prepares it
        before every launch, and a launch the relaunch does not serve (another
        grid) takes the full path."""
        add_pair = _make_add_pair()
        x = torch.randn(256, device=DEVICE)
        y = torch.randn_like(x)
        torch.testing.assert_close(add_pair(x, y), x + y)
        torch.testing.assert_close(add_pair(x, y), x + y)
        cute_kernel = cast("Any", _cute_kernel(add_pair.bind((x, y))))
        fastpath = cute_kernel._helion_cute_fastpath
        self.assertIsInstance(fastpath, cute_launcher._CuteFastRelaunch)
        self.assertIsNotNone(fastpath.raw_grid)
        self.assertFalse(fastpath.capture_contract)
        self.assertFalse(capture_pdl_launch.has_capture_contract(cute_kernel))
        with (
            patch.object(
                cute_launcher,
                "prepare_capture_launch",
                side_effect=AssertionError("prepared a guard no launch can enter"),
            ),
            patch.object(
                cute_launcher,
                "_default_cute_launcher_normalized",
                side_effect=AssertionError("relaunch left the entry"),
            ),
        ):
            a = torch.randn(256, device=DEVICE)
            b = torch.randn_like(a)
            torch.testing.assert_close(add_pair(a, b), a + b)
        with patch.object(
            cute_launcher,
            "prepare_capture_launch",
            wraps=cute_launcher.prepare_capture_launch,
        ) as prepare:
            fastpath.capture_contract = True
            try:
                torch.testing.assert_close(add_pair(x, y), x + y)
            finally:
                fastpath.capture_contract = False
            self.assertEqual(prepare.call_count, 1)
            # Another grid (one block fewer) is not the relaunch's: the full
            # path serves it.
            self.assertEqual(fastpath.raw_grid, (4,))
            out = torch.zeros_like(x)
            cute_launcher.default_cute_launcher(
                cute_kernel, (3,), x, y, out, **fastpath.raw_kwargs
            )
            torch.testing.assert_close(out[:192], (x + y)[:192])
            torch.testing.assert_close(out[192:], torch.zeros_like(x[192:]))
            self.assertEqual(prepare.call_count, 2)
        plans = [
            {
                "kind": "helion_paged_attention",
                "capture_pdl_contract": "paired-output-stores-v1",
            },
            {"kind": "helion_mma_dag_alias"},
        ]
        contract = SimpleNamespace(_helion_cute_wrapper_plans=plans)
        self.assertTrue(capture_pdl_launch.has_capture_contract(contract))
        for broken in (
            plans[:1],
            [{**plans[0], "capture_pdl_contract": None}, plans[1]],
            [plans[0], {"kind": "tcgen05_d_tma"}],
        ):
            self.assertFalse(
                capture_pdl_launch.has_capture_contract(
                    SimpleNamespace(_helion_cute_wrapper_plans=broken)
                )
            )

    def test_host_code_runs_with_a_cuda_context_on_a_new_thread(self) -> None:
        """Launches that set function attributes need a current context; the
        first launch on a new thread, here of a module reloaded from the disk
        cache, runs its host code with one."""
        add_pair = _make_add_pair()
        x = torch.randn(256, device=DEVICE)
        y = torch.randn_like(x)
        contexts: list[int] = []
        call = CompiledCuteLauncher.__call__

        def recording_call(launcher: CompiledCuteLauncher, *args: object) -> object:
            contexts.append(current_context())
            return call(launcher, *args)

        with (
            tempfile.TemporaryDirectory() as cache_dir,
            patch.dict(os.environ, {"CUTE_DSL_CACHE_DIR": cache_dir}),
        ):
            torch.testing.assert_close(add_pair(x, y), x + y)
            # Forget the compiled launcher, the fast relaunch and the last
            # launch: the next launch reloads the persisted module and runs
            # its host code, as in a later process.
            cute_kernel = cast("Any", _cute_kernel(add_pair.bind((x, y))))
            cute_kernel._helion_cute_compiled_launchers.clear()
            cute_kernel._helion_cute_fastpath = None
            cute_kernel._helion_cute_last_launch_cache = None
            with patch.object(CompiledCuteLauncher, "__call__", recording_call):
                start, out = on_new_thread(lambda: (current_context(), add_pair(x, y)))
        self.assertEqual(start, 0)
        self.assertEqual(len(contexts), 1)
        self.assertNotEqual(contexts[0], 0)
        torch.testing.assert_close(out, x + y)

    def test_an_int_that_does_not_fit_in_int64_raises_on_every_wrapper(self) -> None:
        """The wrapper takes a runtime int as ``cutlass.Int64``.  For an int
        in [2**63, 2**64) the TVM-FFI function of a fresh compile raised
        TypeError ("Mismatched type on argument"), and the plain C-API
        function that a wrapper reloaded from the on-disk cache is packed it
        without a check: 2**63 reached the kernel as -2**63, and
        ``x + 2**63`` was ``x - 2**63``.  The launcher refuses the int before
        either, naming the kernel and its parameter."""
        add_int = _make_add_int()
        x = torch.zeros(256, device=DEVICE)

        def refused() -> None:
            for n in (2**63, 2**64 - 1, -(2**63) - 1):
                with self.assertRaisesRegex(
                    OverflowError,
                    rf"argument `n` of the CuTe kernel \w+ is {n}, which does not fit",
                ):
                    add_int(x, n)
            # The edge of int64 launches.
            torch.testing.assert_close(add_int(x, 2**63 - 1), x + (2**63 - 1))

        with (
            tempfile.TemporaryDirectory() as cache_dir,
            patch.dict(os.environ, {"CUTE_DSL_CACHE_DIR": cache_dir}),
        ):
            torch.testing.assert_close(add_int(x, 3), x + 3)
            cute_kernel = cast("Any", _cute_kernel(add_int.bind((x, 3))))
            (compiled,) = cute_kernel._helion_cute_compiled_launchers.values()
            with self.subTest(wrapper="compiled in this process"):
                self.assertTrue(is_tvm_ffi_compiled_function(compiled._compiled))
                refused()
                self.assertEqual(len(cute_kernel._helion_cute_compiled_launchers), 1)
            # Forget the compiled launcher, the fast relaunch and the last
            # launch: the next launch reloads the persisted module, as a
            # later process does.
            cute_kernel._helion_cute_compiled_launchers.clear()
            cute_kernel._helion_cute_fastpath = None
            cute_kernel._helion_cute_last_launch_cache = None
            torch.testing.assert_close(add_int(x, 5), x + 5)
            (compiled,) = cute_kernel._helion_cute_compiled_launchers.values()
            with self.subTest(wrapper="reloaded from the disk cache"):
                self.assertFalse(is_tvm_ffi_compiled_function(compiled._compiled))
                refused()

    def test_fast_relaunch_finds_a_cuda_context_on_every_launch(self) -> None:
        """A kernel launched on the main thread and relaunched on a new thread
        (a backward on the autograd device thread), which starts without a
        current context, finds the device's primary context current before
        the fast relaunch runs, and again on the thread's next launch after
        other code cleared its context (a check once per thread would skip
        it, and a launch that sets function attributes would abort)."""
        add_pair = _make_add_pair()
        x = torch.randn(256, device=DEVICE)
        y = torch.randn_like(x)
        for _ in range(2):
            torch.testing.assert_close(add_pair(x, y), x + y)
        relaunch_type = cute_launcher._CuteFastRelaunch
        self.assertIsInstance(
            cast("Any", _cute_kernel(add_pair.bind((x, y))))._helion_cute_fastpath,
            relaunch_type,
        )
        seen: list[tuple[int, bool]] = []
        try_launch_raw = relaunch_type.try_launch_raw

        def recording_try_launch_raw(
            relaunch: object, *args: object
        ) -> tuple[bool, object]:
            context = current_context()
            hit, result = try_launch_raw(cast("Any", relaunch), *args)
            seen.append((context, hit))
            return hit, result

        def launch_clear_launch() -> tuple[int, torch.Tensor, int, torch.Tensor]:
            start = current_context()
            first = add_pair(x, y)
            clear_current_context()
            between = current_context()
            return start, first, between, add_pair(x, y)

        with patch.object(relaunch_type, "try_launch_raw", recording_try_launch_raw):
            start, first, between, second = on_new_thread(launch_clear_launch)
        self.assertEqual((start, between), (0, 0))
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(hit and context for context, hit in seen), seen)
        torch.testing.assert_close(first, x + y)
        torch.testing.assert_close(second, x + y)

    def test_context_probe_answers_for_the_calling_thread(self) -> None:
        """The launch's one-call probe (``cuCtxGetCurrent`` through ctypes)
        writes the context of a thread that has one and none on a thread
        without one, where the check then makes one current; it answers as
        the bindings' ``cuCtxGetCurrent`` does, and the launch's check
        returns what it wrote."""
        standalone = standalone_launcher
        add_pair = _make_add_pair()
        x = torch.randn(256, device=DEVICE)
        torch.testing.assert_close(add_pair(x, x), x + x)
        probe = standalone._standalone_context_probe
        cell = standalone._STANDALONE_CONTEXT_PROBE_CELL
        self.assertIsNotNone(probe)
        assert probe is not None
        self.assertIs(cute_launcher._STANDALONE_CONTEXT_PROBE, probe)
        self.assertIs(cute_launcher._STANDALONE_CONTEXT_PROBE_CELL, cell)
        context = current_context()
        self.assertNotEqual(context, 0)
        self.assertEqual(probe(cell.address), 0)
        self.assertEqual(cell.pointer.value, context)
        self.assertEqual(cute_launcher._ensure_cuda_context(), context)
        self.assertEqual(standalone._standalone_ensure_cuda_context(), context)

        def probe_check_probe() -> tuple[int, bool, int, int, int, int | None]:
            start = current_context()
            answered = probe(cell.address) == 0 and bool(cell.pointer.value)
            made = standalone._standalone_ensure_cuda_context()
            status = probe(cell.address)
            return start, answered, made, current_context(), status, cell.pointer.value

        start, answered, made, current, status, written = on_new_thread(
            probe_check_probe
        )
        self.assertEqual(start, 0)
        self.assertFalse(answered)
        self.assertNotEqual(current, 0)
        self.assertEqual((made, status, written), (current, 0, current))

    @unittest.skipUnless(
        hasattr(sys, "monitoring"), "counts with sys.monitoring (Python 3.12)"
    )
    def test_a_repeated_static_gemm_call_keeps_to_its_host_operations(self) -> None:
        """A kernel of a few microseconds waits for the host statements of
        its call, so what a repeated call of a static-shape GEMM runs on the
        host is pinned by count: the prepared call's guard, the generated
        host function with its one allocation and its SM count, and the
        straight-line relaunch.  A change that adds a function of Helion's
        code to this path, or a call out of it (a second guard pass, a
        device query of torch or of the driver, the general relaunch, the
        full bind), fails here instead of in a benchmark; one that needs
        the operation raises the ceiling and says why.  What a function of
        torch does once entered is torch's and is not counted."""
        if sys.monitoring.get_tool(sys.monitoring.PROFILER_ID) is not None:
            self.skipTest("another tool holds sys.monitoring's profiler id")
        gemm = _make_gemm()
        x = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)
        torch.testing.assert_close(
            gemm(x, y).float(), (x @ y).float(), atol=1.0, rtol=0.05
        )
        bound = gemm.bind((x, y))
        for _ in range(3):
            bound(x, y)
        self.assertIsNotNone(bound._direct_prepared_call)
        per_call = _host_operations(lambda: bound(x, y), 8)
        torch.cuda.synchronize()
        frames, called = per_call[0]
        listing = f"frames {dict(frames)}, calls {dict(called)}"
        # Every call runs the same operations.
        for other in per_call[1:]:
            self.assertEqual(other, per_call[0])
        # The prepared call, its argument guard and its storage guard (3
        # functions of two compiled guards), the function that holds the
        # argument guard's C++ check, the host function, the SM count
        # (Helion's function and the launcher module's), the launcher, its
        # context check and the relaunch (2).  The C++ check sits behind a
        # function of Helion's since an error of its read of a tensor's
        # sizes or strides is a miss of the prepared call and no longer
        # ends the process (``_prepared_cxx_tensor_check``): that function
        # takes a lock, asks the guard manager and releases the lock.
        self.assertLessEqual(sum(frames.values()), 13, listing)
        self.assertEqual(
            frames["_prepared_cxx_tensor_check.<locals>.check"], 1, listing
        )
        # 37 C calls and the two functions of torch that the prepared call
        # asks (torch.compiler.is_compiling, torch.distributed's
        # is_initialized). One of the C calls is torch.get_default_dtype,
        # which the prepared call's guard compares with the binding's. Two are
        # torch._C._is_torch_function_mode_enabled: the host function's,
        # which guards the promoted dtype that the output's allocation takes
        # as a literal, and the argument guard's, ahead of the element
        # count of its first tensor (one more C call; a rotation of shapes
        # misses there, before the alias and metadata checks).  Before
        # PyTorch 2.17 the function that holds the C++ check also
        # constructs ``torch._C.DisableTorchFunction`` around it, one more
        # C call (``_prepared_cxx_tensor_check``, ``restores_state``).
        call_ceiling = 39 if requires_torch_version("2.17") else 40
        self.assertLessEqual(sum(called.values()), call_ceiling, listing)
        self.assertEqual(called["_is_torch_function_mode_enabled"], 2, listing)
        self.assertEqual(frames["gemm"], 1, listing)
        self.assertEqual(frames["relaunch"], 1, listing)
        for name in (
            "Kernel.bind",
            "Kernel._bind",
            "Kernel.normalize_args",
            "CuteFastRelaunch.launch_general",
            "_default_cute_launcher_normalized",
        ):
            self.assertNotIn(name, frames, listing)
        self.assertEqual(called["_VariableFunctionsClass.empty"], 1, listing)
        # The C++ guard of the launch's tensors; the call's tensors are
        # asked through the guard manager, in the function pinned above.
        self.assertLessEqual(called["TensorGuards.check"], 1, listing)
        self.assertEqual(
            sorted(name for name in called if name.startswith("torch.")),
            [
                "torch.compiler.is_compiling",
                "torch.distributed.distributed_c10d.is_initialized",
            ],
            listing,
        )
        # The kernel's own call reaches the same prepared call through one
        # more function (the structural policy's check).
        per_call = _host_operations(lambda: gemm(x, y), 8)
        torch.cuda.synchronize()
        frames, called = per_call[0]
        listing = f"frames {dict(frames)}, calls {dict(called)}"
        for other in per_call[1:]:
            self.assertEqual(other, per_call[0])
        self.assertLessEqual(sum(frames.values()), 14, listing)
        self.assertLessEqual(sum(called.values()), call_ceiling, listing)
        self.assertEqual(frames["relaunch"], 1, listing)

    def test_fast_relaunch_under_cuda_graph_capture(self) -> None:
        add_pair = _make_add_pair()
        x = torch.randn(256, device=DEVICE)
        y = torch.randn_like(x)
        torch.testing.assert_close(add_pair(x, y), x + y)
        fastpath = _cute_kernel(add_pair.bind((x, y)))._helion_cute_fastpath  # type: ignore[attr-defined]
        self.assertIsInstance(fastpath, cute_launcher._CuteFastRelaunch)
        static_x = torch.randn(256, device=DEVICE)
        static_y = torch.randn_like(static_x)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                add_pair(static_x, static_y)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with (
            patch.object(
                fastpath.executor,
                "run_compiled_program",
                side_effect=AssertionError("packed relaunch fell back"),
            ),
            torch.cuda.graph(graph),
        ):
            static_out = add_pair(static_x, static_y)
        static_x.copy_(torch.randn(256, device=DEVICE))
        static_y.copy_(torch.randn(256, device=DEVICE))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(static_out, static_x + static_y)

    def test_block_scaled_relaunch_reads_the_tensors_of_each_launch(self) -> None:
        """The SM100 block-scaled entry encodes the TensorMaps of its
        operands in the compiled host function, from the tensors of each
        launch.  A relaunch with other tensors is therefore the fast
        relaunch's, which only pokes their pointers into the packed
        arguments, and it multiplies those tensors: eagerly, and replayed
        from a CUDA graph that captured it."""
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("SM100-family native MXFP8 required")
        m, n, k = 128, 256, 512
        values, expected = _mxfp8_case(m, n, k, seed=0)
        bound = _packed_mxfp8._bind_isolated(values)
        config = _mxfp8_config(
            bound,
            cute_scaled_tile_n=128,
            cute_scaled_tile_k=128,
            cute_scaled_cluster_m=1,
            cute_scaled_stages=2,
            cute_scaled_fused_scales=True,
        )
        self.assertIn("'kind': 'block_scaled_mma'", bound.to_code(config))
        compiled = bound.compile_config(config)

        def check(actual: torch.Tensor, wanted: torch.Tensor) -> None:
            torch.cuda.synchronize()
            torch.testing.assert_close(actual, wanted, atol=0.02, rtol=0.016)

        check(compiled(*values), expected)
        cute_kernel = compiled.__globals__[f"_helion_{_packed_mxfp8.name}"]
        fastpath = cute_kernel._helion_cute_fastpath
        self.assertIsInstance(fastpath, cute_launcher._CuteFastRelaunch)
        with patch.object(
            cute_launcher,
            "_launch_cute_marshalled",
            side_effect=AssertionError("the relaunch was marshalled again"),
        ):
            for seed in (1, 2, 3):
                others, wanted = _mxfp8_case(m, n, k, seed)
                check(compiled(*others), wanted)
            static, _ = _mxfp8_case(m, n, k, seed=4)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                compiled(*static)
        replacement, wanted = _mxfp8_case(m, n, k, seed=5)
        for held, value in zip(static[:-1], replacement[:-1], strict=True):
            held.copy_(value)
        graph.replay()
        check(static[-1], wanted)

    def test_first_launch_inside_capture_defers_the_relaunch_build(self) -> None:
        """A fresh compile's first launch inside CUDA-graph capture neither
        JITs the C-API twin nor builds the relaunch; the captured marshalled
        launch replays, and the next eager launch builds both."""
        add_pair = _make_add_pair()
        x = torch.randn(256, device=DEVICE)
        y = torch.randn_like(x)
        # A fresh cache dir keeps this a fresh TVM-FFI compile even when an
        # earlier test in the same process compiled an identical kernel (a
        # disk-cache reload needs no twin, which the assertions below pin).
        with (
            tempfile.TemporaryDirectory() as cache_dir,
            patch.dict(os.environ, {"CUTE_DSL_CACHE_DIR": cache_dir}),
        ):
            torch.testing.assert_close(add_pair(x, y), x + y)
        cute_kernel = _cute_kernel(add_pair.bind((x, y)))
        (compiled,) = cute_kernel._helion_cute_compiled_launchers.values()  # type: ignore[attr-defined]
        self.assertTrue(is_tvm_ffi_compiled_function(compiled._compiled))
        self.assertIsInstance(
            cute_kernel._helion_cute_fastpath,  # type: ignore[attr-defined]
            cute_launcher._CuteFastRelaunch,
        )
        # Rewind to the state right after a fresh compile: no twin, no relaunch.
        compiled._capi_compiled = None
        cute_kernel._helion_cute_fastpath = None  # type: ignore[attr-defined]
        # Fresh allocations miss the pointer-keyed launch cache, so the capture
        # takes the build path that would otherwise construct the relaunch.
        static_x = torch.randn(256, device=DEVICE)
        static_y = torch.randn_like(static_x)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            static_out = add_pair(static_x, static_y)
        self.assertIsNone(compiled._capi_compiled)
        self.assertIsNone(cute_kernel._helion_cute_fastpath)  # type: ignore[attr-defined]
        static_x.copy_(torch.randn(256, device=DEVICE))
        static_y.copy_(torch.randn(256, device=DEVICE))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(static_out, static_x + static_y)
        a = torch.randn(256, device=DEVICE)
        b = torch.randn_like(a)
        torch.testing.assert_close(add_pair(a, b), a + b)
        self.assertIsInstance(
            cute_kernel._helion_cute_fastpath,  # type: ignore[attr-defined]
            cute_launcher._CuteFastRelaunch,
        )
        self.assertIsNotNone(compiled._capi_compiled)

    def _kernel_with_states(
        self, add: helion.Kernel, shapes: tuple[int, ...]
    ) -> object:
        """``add``'s ``@cute.kernel`` object with a fast relaunch state for
        each of ``shapes``, from a fresh start (the generated module is
        shared with the other tests of the process that compile its source):
        the first shape's first launch builds its state, every other shape's
        first marshalled launch (``BUILD_AFTER`` and ``BUILD_AFTER_JIT`` set
        to one: each shape has a wrapper of its own, whose twin the build
        JITs; ``test_cute_relaunch_table.py`` tests the counts), each of
        fresh tensors; each shape is then launched once more, which its state
        serves."""
        x, y = _fresh_pair(shapes[0])
        torch.testing.assert_close(add(x, y), x + y)
        cute_kernel = _cute_kernel(add.bind((x, y)))
        launch_caches.drop_relaunch_state(cute_kernel)
        with (
            patch.object(FastRelaunchTable, "BUILD_AFTER", 1),
            patch.object(FastRelaunchTable, "BUILD_AFTER_JIT", 1),
        ):
            for index, n in enumerate(shapes):
                for _repeat in range(2):
                    x, y = _fresh_pair(n)
                    torch.testing.assert_close(add(x, y), x + y)
                    table = cute_kernel._helion_cute_fastpaths  # type: ignore[attr-defined]
                    self.assertEqual(len(table.states), index + 1)
                self.assertEqual(_shape_of(cute_kernel._helion_cute_fastpath), (n,))  # type: ignore[attr-defined]
        return cute_kernel

    def test_each_launch_shape_relaunches_through_its_own_state(self) -> None:
        """One bound kernel launched at several shapes keeps a fast relaunch
        state per shape, each a packed C-API relaunch; from then on launches
        at any of the shapes, of fresh allocations, skip the marshalled
        path, and the state that served last is tried first."""
        add = _make_add_dynamic()
        shapes = (256, 384, 512)
        cute_kernel = self._kernel_with_states(add, shapes)
        self.assertEqual(len(add._bound_kernels), 1)
        table = cute_kernel._helion_cute_fastpaths  # type: ignore[attr-defined]
        self.assertEqual(
            sorted(_shape_of(state) for state in table.states),
            [(256,), (384,), (512,)],
        )
        self.assertTrue(all(state.packed_args is not None for state in table.states))
        with patch.object(
            cute_launcher,
            "_launch_cute_marshalled",
            side_effect=AssertionError("relaunch fell back to the marshalled path"),
        ):
            for n in (*shapes, *reversed(shapes)) * 2:
                x, y = _fresh_pair(n)
                torch.testing.assert_close(add(x, y), x + y)
                state = cute_kernel._helion_cute_fastpath  # type: ignore[attr-defined]
                self.assertEqual(_shape_of(state), (n,))

    def test_a_new_shape_of_a_baked_wrapper_builds_no_state_on_its_second_launch(
        self,
    ) -> None:
        """A wrapper that bakes its layout is compiled for each shape, and a
        state for a new shape would JIT that wrapper's C-API twin (tens of
        milliseconds): the table builds it once the shape's marshalled
        launches weigh ``BUILD_AFTER_JIT``, not ``BUILD_AFTER``, and then the
        build JITs the twin.  (Every launch here has tensors of its own, kept
        alive, so each takes the full marshalled path.)"""
        add = _make_add_dynamic()
        x, y = _fresh_pair(256)
        torch.testing.assert_close(add(x, y), x + y)
        cute_kernel = _cute_kernel(add.bind((x, y)))
        launch_caches.drop_relaunch_state(cute_kernel)
        torch.testing.assert_close(add(x, y), x + y)
        table = cute_kernel._helion_cute_fastpaths  # type: ignore[attr-defined]
        launchers = cute_kernel._helion_cute_compiled_launchers  # type: ignore[attr-defined]
        before = set(launchers)
        full = FastRelaunchTable.FULL_LAUNCH
        launches = -(-FastRelaunchTable.BUILD_AFTER // full)
        pairs = [_fresh_pair(448) for _ in range(launches + 2)]
        with (
            tempfile.TemporaryDirectory() as cache_dir,
            patch.dict(os.environ, {"CUTE_DSL_CACHE_DIR": cache_dir}),
        ):
            for x, y in pairs[:launches]:
                torch.testing.assert_close(add(x, y), x + y)
            (new,) = [launchers[key] for key in set(launchers) - before]
            self.assertEqual(len(table.states), 1)
            self.assertIsNone(new._capi_compiled)
            self.assertTrue(new.jits_capi_function())
            # The launch that brings the weight to ``BUILD_AFTER_JIT`` (set
            # lower here: two more launches) builds.
            with patch.object(
                FastRelaunchTable, "BUILD_AFTER_JIT", launches * full + 2 * full
            ):
                for states, (x, y) in enumerate(pairs[launches:], 1):
                    torch.testing.assert_close(add(x, y), x + y)
                    self.assertEqual(len(table.states), states)
            self.assertIsNotNone(new._capi_compiled)
            self.assertFalse(new.jits_capi_function())
            x, y = _fresh_pair(448)
            with patch.object(
                cute_launcher,
                "_launch_cute_marshalled",
                side_effect=AssertionError("relaunch fell back to the marshalled path"),
            ):
                torch.testing.assert_close(add(x, y), x + y)

    def test_a_state_from_the_table_serves_under_cuda_graph_capture(self) -> None:
        """A launch captured into a CUDA graph at a shape whose state is not
        the kernel's current one is relaunched by that state on the capture
        stream (no marshalled launch, the packed C-API entry), and the graph
        replays it."""
        add = _make_add_dynamic()
        cute_kernel = self._kernel_with_states(add, (256, 384))
        x, y = _fresh_pair(256)
        torch.testing.assert_close(add(x, y), x + y)
        table = cute_kernel._helion_cute_fastpaths  # type: ignore[attr-defined]
        (other,) = [state for state in table.states if _shape_of(state) == (384,)]
        self.assertIsNot(cute_kernel._helion_cute_fastpath, other)  # type: ignore[attr-defined]
        static_x, static_y = _fresh_pair(384)
        graph = torch.cuda.CUDAGraph()
        with (
            patch.object(
                other.executor,
                "run_compiled_program",
                side_effect=AssertionError("packed relaunch fell back"),
            ),
            patch.object(
                cute_launcher,
                "_launch_cute_marshalled",
                side_effect=AssertionError("relaunch fell back to the marshalled path"),
            ),
            torch.cuda.graph(graph),
        ):
            static_out = add(static_x, static_y)
        self.assertIs(cute_kernel._helion_cute_fastpath, other)  # type: ignore[attr-defined]
        static_x.copy_(torch.randn(384, device=DEVICE))
        static_y.copy_(torch.randn(384, device=DEVICE))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(static_out, static_x + static_y)

    def test_a_shape_relaunched_with_the_same_tensors_builds_its_state(self) -> None:
        """A launch that repeats the last marshalled one, pointers included,
        is served by the last-launch cache; it counts toward its metadata's
        state for ``REPEAT_LAUNCH``, the first launch of the shape for
        ``FULL_LAUNCH``, so the kernel builds the shape's state on the launch
        that brings the weight to ``BUILD_AFTER`` (``BUILD_AFTER_JIT`` set to
        that too: the shape's wrapper is its own, whose twin the build
        JITs)."""
        add_into = _make_add_into()
        first = (*_fresh_pair(256), torch.empty(256, device=DEVICE))
        add_into(*first)
        cute_kernel = _cute_kernel(add_into.bind(first))
        launch_caches.drop_relaunch_state(cute_kernel)
        add_into(*first)
        table = cute_kernel._helion_cute_fastpaths  # type: ignore[attr-defined]
        self.assertEqual(len(table.states), 1)
        second = (*_fresh_pair(384), torch.empty(384, device=DEVICE))
        after = FastRelaunchTable.BUILD_AFTER
        repeats = -(
            -(after - FastRelaunchTable.FULL_LAUNCH) // FastRelaunchTable.REPEAT_LAUNCH
        )
        with patch.object(FastRelaunchTable, "BUILD_AFTER_JIT", after):
            for launches in range(1, repeats + 2):
                add_into(*second)
                self.assertEqual(
                    len(table.states), 1 if launches <= repeats else 2, launches
                )
        self.assertEqual(sorted(map(_shape_of, table.states)), [(256,), (384,)])
        with patch.object(
            cute_launcher,
            "_launch_cute_marshalled",
            side_effect=AssertionError("relaunch fell back to the marshalled path"),
        ):
            for args in (second, first, second):
                args[2].zero_()
                add_into(*args)
                torch.testing.assert_close(args[2], args[0] + args[1])

    def test_an_under_aligned_first_state_adopts_aligned_launches(self) -> None:
        """A kernel whose first state is compiled for views at a 4-byte
        offset, launched on aligned tensors of the shape: no wrapper of the
        kernel is compiled for the aligned pointers, so the first state
        adopts their launches, and no wrapper is compiled, no state built
        and no launch marshalled for them.  Once the aligned wrapper is
        loaded with its C-API function, a first state adopts nothing: the
        aligned launches count toward a state of their own, built on the
        ``BUILD_AFTER``-th of them (a lenient launch weighs
        ``REPEAT_LAUNCH``, and the one at the threshold is marshalled)."""
        add_into = _make_add_into()

        def views(offset: int) -> tuple[torch.Tensor, ...]:
            return tuple(
                torch.randn(256 + 4, device=DEVICE)[offset : offset + 256]
                for _ in range(3)
            )

        odd, aligned = views(1), views(0)
        add_into(*odd)
        cute_kernel = _cute_kernel(add_into.bind(odd))
        launchers = cute_kernel._helion_cute_compiled_launchers  # type: ignore[attr-defined]
        for _ in range(2):
            launch_caches.drop_relaunch_state(cute_kernel)
            add_into(*odd)
            first = cute_kernel._helion_cute_fastpath  # type: ignore[attr-defined]
            self.assertEqual(first.pointer_masks, (7, 7, 7))
            table = cute_kernel._helion_cute_fastpaths  # type: ignore[attr-defined]
            loaded = dict(launchers)
            ready = first.wrapper_ready((16, 16, 16))
            with patch.object(
                cute_launcher,
                "_launch_cute_marshalled",
                side_effect=AssertionError("an adopted launch was marshalled"),
            ):
                for _ in range(1 if ready else FastRelaunchTable.BUILD_AFTER + 2):
                    aligned[2].zero_()
                    add_into(*aligned)
                    torch.testing.assert_close(aligned[2], aligned[0] + aligned[1])
            self.assertEqual(dict(launchers), loaded)
            if not ready:
                self.assertIs(cute_kernel._helion_cute_fastpath, first)  # type: ignore[attr-defined]
                self.assertEqual(first.adopted, {(16, 16, 16)})
                self.assertEqual(table.states, (first,))
                # Load the aligned wrapper, a fresh compile, with its C-API
                # function: a first aligned launch builds its state at once,
                # which JITs the twin.
                launch_caches.drop_relaunch_state(cute_kernel)
                with (
                    tempfile.TemporaryDirectory() as cache_dir,
                    patch.dict(os.environ, {"CUTE_DSL_CACHE_DIR": cache_dir}),
                ):
                    add_into(*aligned)
                (new,) = [launchers[key] for key in set(launchers) - set(loaded)]
                self.assertTrue(first.wrapper_ready((16, 16, 16)))
                # Neither without its twin nor unloaded.
                for name in ("_capi_compiled", "_compiled"):
                    kept = getattr(new, name)
                    setattr(new, name, None)
                    try:
                        self.assertFalse(first.wrapper_ready((16, 16, 16)), name)
                    finally:
                        setattr(new, name, kept)
                continue
            self.assertFalse(first.adopted)
            for launches in range(2, FastRelaunchTable.BUILD_AFTER + 2):
                add_into(*aligned)
                self.assertEqual(
                    len(table.states),
                    1 if launches < FastRelaunchTable.BUILD_AFTER else 2,
                    launches,
                )
            current = cute_kernel._helion_cute_fastpath  # type: ignore[attr-defined]
            self.assertEqual(current.pointer_masks, (15, 15, 15))
            self.assertEqual(dict(launchers), loaded)
        self.assertTrue(ready)

    def test_threads_alternating_shapes_share_the_table(self) -> None:
        """Two threads launching one kernel at two shapes in opposite order
        promote states under each other; every launch is relaunched by the
        state of its own shape and computes its own sum."""
        add = _make_add_dynamic()
        cute_kernel = self._kernel_with_states(add, (256, 384))
        errors: list[BaseException] = []

        def work(shapes: tuple[int, int]) -> None:
            try:
                for step in range(64):
                    x, y = _fresh_pair(shapes[step % 2])
                    torch.testing.assert_close(add(x, y), x + y)
            except BaseException as error:
                errors.append(error)

        with patch.object(
            cute_launcher,
            "_launch_cute_marshalled",
            side_effect=AssertionError("relaunch fell back to the marshalled path"),
        ):
            threads = [
                threading.Thread(target=work, args=(order,))
                for order in ((256, 384), (384, 256))
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(cute_kernel._helion_cute_fastpaths.states), 2)  # type: ignore[attr-defined]


if __name__ == "__main__":
    unittest.main()
