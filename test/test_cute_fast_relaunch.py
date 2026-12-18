"""End-to-end checks of the CuTe launcher on real launches: the metadata-guarded
fast relaunch, and the CUDA context of a thread that launches."""

from __future__ import annotations

import os
import tempfile
from typing import Any
from typing import cast
import unittest
from unittest.mock import patch

# pyrefly: ignore [missing-import]
import torch

import helion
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
from helion.runtime.cute import launcher as cute_launcher
from helion.runtime.cute.compile_cache import CompiledCuteLauncher
from helion.runtime.cute.compile_cache import is_tvm_ffi_compiled_function
from helion.runtime.cute.fast_relaunch import FASTPATH_MISS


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


def _cute_kernel(bound: helion.runtime.kernel.BoundKernel) -> object:
    """The ``@cute.kernel`` object of a compiled bound kernel."""
    run = bound._run
    assert run is not None
    return run.__globals__[f"_helion_{bound.kernel.name}"]


@onlyBackends(["cute"])
class TestCuteFastRelaunch(RefEagerTestDisabled, TestCase):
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


if __name__ == "__main__":
    unittest.main()
