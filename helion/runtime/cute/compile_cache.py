"""The compiled CuTe wrapper and its on-disk cache.

:class:`CompiledCuteLauncher` compiles a generated ``@cute.jit`` wrapper once
(``cute.compile``) and persists the lowered IR under ``CUTE_DSL_CACHE_DIR``
keyed by :func:`disk_cache_key`: a digest of everything that determines the
lowered module -- the generated device source, the helper sources it
compiles (``source_dependencies``), the argument schema, launch shape,
compile options, the IR-affecting ``CUTE_DSL_*`` environment and the cutlass
version.  The module also owns when a compiled module's CUDA library is
unloaded: :func:`patch_cutlass_jit_shutdown_unload` keeps the DSL's finalizer
from calling the driver at interpreter shutdown or inside a CUDA graph
capture, and :meth:`CompiledCuteLauncher.release_kernel` unloads at a point
its caller chooses.  Leaf module of the launcher: it imports
``source_dependencies``, ``launch_descriptor`` and ``launch_caches`` only,
and, to compile, the standalone launcher's ``_standalone_compile``
(``compile_with_options``) and its lock, which a reload and the JIT of a C-API
twin hold too.
"""

from __future__ import annotations

import base64
from contextlib import suppress
import hashlib
import importlib
import inspect
import json
import logging
import os
import sys
import threading
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch

from ..._process_state import variable_here
from .launch_caches import drop_relaunch_state
from .launch_caches import outside_captures
from .launch_descriptor import cooperative
from .launch_descriptor import preferred_smem_carveout
from .launch_descriptor import use_pdl
from .source_dependencies import referenced_helper_sources
from .source_dependencies import sass_check_source_dependencies
from .source_dependencies import wrapper_source_dependencies

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

log: logging.Logger = logging.getLogger(__name__)


_CUTLASS_SHUTDOWN_PATCHED = False
# Modules whose finalizer left their CUDA libraries loaded because a CUDA
# graph capture may have been underway (``skipped_capture_unloads``).
_SKIPPED_CAPTURE_UNLOADS = 0


def skipped_capture_unloads() -> int:
    """How many dropped modules kept their CUDA libraries loaded because the
    collector finalized them while a CUDA graph capture may have been
    underway or beginning, or while another thread held the capture gate
    for driver calls of its own (``patch_cutlass_jit_shutdown_unload``)."""
    return _SKIPPED_CAPTURE_UNLOADS


def _unload(module: Any) -> None:  # noqa: ANN401
    """``module.unload()``, without the lock that it takes from CuTe DSL 4.9.0 on: that of
    the DSL's compiles. Nothing else uses the module any more. The callers hold the
    capture gate, and would hold it until another thread's compile ends. One of them is
    the finalizer, which can have interrupted a thread that holds a lock which that
    compile waits for."""
    inspect.unwrap(type(module).unload)(module)


def _leave_libraries_loaded(module: Any) -> None:  # noqa: ANN401
    """Finalize ``module`` without calling the driver: mark it unloaded and,
    when it still held loaded libraries, count it and warn the first time."""
    global _SKIPPED_CAPTURE_UNLOADS
    # (a module whose construction failed has neither attribute)
    held = bool(getattr(module, "cuda_library", None)) and not getattr(
        module, "_unloaded", True
    )
    module._unloaded = True
    if not held:
        return
    _SKIPPED_CAPTURE_UNLOADS += 1
    if _SKIPPED_CAPTURE_UNLOADS == 1:
        log.warning(
            "A dropped CuTe module was collected while a CUDA graph capture "
            "may have been underway, or while the runtime made driver calls "
            "that keep a capture from beginning; its CUDA library stays "
            "loaded for the life of the process, because unloading it there "
            "could invalidate a capture. To have such libraries unloaded, drop "
            "compiled kernels and run gc.collect() outside a capture, before "
            "starting the next one. Further ones are counted without a "
            "warning (helion.runtime.cute.compile_cache."
            "skipped_capture_unloads)."
        )


def patch_cutlass_jit_shutdown_unload() -> None:
    """Keep the DSL's finalizer from unloading a CUDA library where the
    driver call hangs or does damage.

    On current CUTLASS DSL builds, ``CudaDialectJitModule.__del__`` calls
    ``cudaLibraryUnload`` and ignores its result. Two places need the call
    skipped; elsewhere the normal unload during regular runtime GC is
    preserved.

    Interpreter shutdown: on B200 the unload can hang during Python
    finalization after a CuTe kernel has already finished executing. Skipping
    it lets the process exit cleanly. From 4.8.1 on the CuTe DSL skips it
    there itself; the check here stays as a second guard.

    A CUDA graph capture: the collector runs wherever an allocation crosses
    its threshold, also between a capture's begin and end, and CUDA refuses
    ``cudaLibraryUnload`` while a capture is underway
    (``CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED``; in the default "global"
    capture mode from every thread of the process, not only the capturing
    one). Refused on the capturing thread, the call invalidates the capture,
    so every later launch and the capture's end fail with "operation failed
    due to a previous error during capture". While a capture may be underway
    (``launch_caches.capture_may_be_active``) the finalizer therefore makes
    no driver call: the module is marked unloaded and its library stays
    loaded, which is what the refused call left behind as well, minus the
    damage. Nothing unloads such a library later: a raw ``torch.cuda.graph``
    captured meanwhile may still replay its code. An owner that knows when
    its module dies unloads it there instead
    (``CompiledCuteLauncher.unload_libraries``); without one, dropping
    kernels and collecting outside a capture keeps their libraries from
    reaching the next one.

    The question and the unload are one step against the begin of a
    ``cute_cuda_graph`` capture on any thread
    (``launch_caches.outside_captures``): the capture waits for an unload
    that is underway. The finalizer itself never waits. Where it cannot
    have that step at once (another thread is counting its capture or
    making such driver calls, or the collector runs the finalizer on the
    very thread that is), it leaves the library loaded as inside a capture.
    """

    global _CUTLASS_SHUTDOWN_PATCHED
    if _CUTLASS_SHUTDOWN_PATCHED:
        return

    try:
        import cutlass.cutlass_dsl.cuda_jit_executor as cuda_jit_executor
    except ImportError:
        return

    def _helion_del(self: object) -> None:
        module = cast("Any", self)
        if sys.is_finalizing():
            with suppress(Exception):
                module._unloaded = True
            return
        with outside_captures(wait=False) as safe:
            if safe:
                _unload(module)
            else:
                _leave_libraries_loaded(module)

    # (Two threads may each do this. Neither calls the finalizer that it finds: around
    # the other's it would hold the capture gate that this one asks for, and every
    # library would stay loaded.)
    cuda_jit_executor.CudaDialectJitModule.__del__ = _helion_del
    _CUTLASS_SHUTDOWN_PATCHED = True


def _disable_mlir_multithreading(ir_module: object) -> None:
    """Disable MLIR multithreading on ``ir_module.context``.

    ``cutlass.base_dsl.cache_helpers.load_ir`` opens ``ir.Context()`` with
    multithreading enabled (unlike ``BaseDSL``'s compile path), so calling
    ``compiler_provider.jit(module, ...)`` spawns a per-context ``nproc``-wide
    ``llvm-worker`` thread pool that stays alive for as long as the compiled
    module is cached.  With phase-cached benchmark sweeps retaining many
    disk-reloaded CuTe kernels simultaneously in one worker, that otherwise
    accumulates ``N * nproc`` (1,000+) ``llvm-worker`` threads.
    """
    if ir_module is not None:
        cast("Any", ir_module).context.enable_multithreading(False)


class CompiledCuteLauncher:
    """Lazily compile a Helion ``@cute.jit`` wrapper via ``cute.compile``.

    The first call compiles ``jit_func`` under the launcher's options
    (``compile_with_options``) to produce a compiled
    callable; subsequent calls invoke the compiled callable directly. This
    bypasses the per-launch ``@cute.jit`` argument-handling/dispatch path,
    matching Quack's pattern (see ``gemm_tvm_ffi_utils.py``). On B200 this
    collapses ~200ms of per-launch host overhead into ~0.1ms.

    When ``cache_key`` is provided, the lowered IR module of the compiled
    kernel is persisted under ``CUTE_DSL_CACHE_DIR`` and reloaded on a later
    process, skipping recompilation.  ``cute.compile`` forces the CuTe DSL's
    own ``no_cache=True`` path, so Helion drives the on-disk cache itself: it
    writes the post-pass ``ir_module`` bytecode (plus a small JSON sidecar
    holding the mangled entry symbol) and, on a hit, reconstructs a runnable
    ``CudaDialectJitCompiledFunction`` by JIT-loading the stored module.
    Any failure in the cache layer falls back to a plain ``cute.compile``.
    """

    __slots__ = (
        "_cache_key",
        "_capi_compiled",
        "_compile_options",
        "_compiled",
        "_jit_func",
        "_proven_grids",
        "_kernel_name",
        "_launch_devices",
        "_launch_lock",
        "_sass_checks",
    )

    def __init__(
        self,
        jit_func: object,
        compile_options: str | None,
        cache_key: str | None = None,
        sass_checks: tuple[str, ...] = (),
        kernel_name: str = "",
        expected_grid_x: int | None = None,
    ) -> None:
        if expected_grid_x is not None:
            from .cooperative_residency import ProvenCooperativeGrids

            self._proven_grids: ProvenCooperativeGrids | None = ProvenCooperativeGrids(
                expected_grid_x
            )
        else:
            self._proven_grids = None
        self._jit_func = jit_func
        self._compile_options = compile_options
        self._compiled: object = None
        self._capi_compiled: object = None
        self._cache_key = cache_key
        # The kernel's ``_helion_cute_sass_checks``: run on the cubin of a
        # fresh compile before it is persisted or launched (a disk-cache hit
        # was verified by the process that wrote it, under the checker whose
        # source ``disk_cache_key`` folded into the key).
        self._sass_checks = sass_checks
        self._kernel_name = kernel_name
        # Indices of the CUDA devices this launcher launched on
        # (``unload_libraries`` waits for them).
        self._launch_devices: set[int] = set()
        self._launch_lock = threading.Lock()

    def capi_function(self) -> object:
        """The compiled function in its C-API (``JitExecutor``) form.

        ``cute.compile`` under ``--enable-tvm-ffi`` returns a TVM-FFI function
        whose launches never create a ``JitExecutor``; only a disk-cache
        reload yields the plain ``CudaDialectJitCompiledFunction``.  The fast
        relaunch patches an executor's packed C arguments, so a fresh-compile
        process would otherwise never build it (and every call would pay the
        FFI marshalling).  JIT the host module once more (~50ms, in memory)
        into the same object a cache hit produces; the TVM-FFI function keeps
        serving the slow path.

        One JIT at a time, as for every use of the DSL's one object
        (``standalone_launcher._STANDALONE_COMPILE_LOCK``): the fast relaunch
        builds of two launch metadata that share this wrapper can run on two
        threads, and a twin JITed beside the one kept here would escape
        ``unload_libraries``.
        """
        compiled = self._compiled
        if compiled is None or not is_tvm_ffi_compiled_function(compiled):
            return compiled
        twin = self._capi_compiled
        if twin is None:
            from .standalone_launcher import _STANDALONE_COMPILE_LOCK

            with _STANDALONE_COMPILE_LOCK:
                twin = self._capi_compiled
                if twin is None:
                    twin = self._jit_cuda_dialect_function(
                        cast("Any", compiled).ir_module,
                        cast("Any", compiled).function_name,
                        has_gpu_module=bool(cast("Any", compiled).has_gpu_module),
                    )
                    self._capi_compiled = twin
        return twin

    def jits_capi_function(self) -> bool:
        """Whether ``capi_function`` would JIT the C-API twin: a fresh
        TVM-FFI compile that has none yet."""
        compiled = self._compiled
        return (
            self._capi_compiled is None
            and compiled is not None
            and is_tvm_ffi_compiled_function(compiled)
        )

    def release_kernel(self, kernel: object) -> None:
        """Release what ``kernel`` has of this launcher, for an owner that
        drops the kernel at a point it knows: the autotuner's benchmark
        worker at the end of a job, which finds this method by its name.

        The libraries are unloaded where that is safe
        (``unload_libraries``), and the kernel's relaunch state, which holds
        the functions' executors, is dropped either way
        (``launch_caches.drop_relaunch_state``): the kernel object may
        outlive the job, and a relaunch from that state would run unloaded
        code."""
        self.unload_libraries()
        drop_relaunch_state(kernel)

    def unload_libraries(self) -> None:
        """Unload the CUDA libraries the compiled functions loaded, now, and
        forget the functions (a later call compiles or reloads them again).

        Left alone, the libraries are unloaded by the DSL's finalizer
        whenever the collector reclaims the dropped kernel, which can be
        inside a later CUDA graph capture
        (``patch_cutlass_jit_shutdown_unload``). The kernel's relaunch state
        holds the functions' executors: ``release_kernel`` drops it too.

        Nothing happens, and the finalizer keeps the libraries, while a
        capture may be underway or when a device this launcher launched on
        cannot be synchronized: after a launch that failed, kernels of these
        libraries may still be running there. Such a device is the wait
        raising a ``RuntimeError``, which CUDA's errors are; it is logged at
        DEBUG, and any other exception of the wait is raised. The wait is
        for the devices that were current at the launcher's calls, wherever
        the caller is by now (a benchmark job has left its device when it
        releases its candidate), and for no other: a device nothing launched
        on may not have a CUDA context yet, and synchronizing it would
        create one.

        The question, the wait and the unloads are one step against the
        begin of a ``cute_cuda_graph`` capture on any thread
        (``launch_caches.outside_captures``): a capture that another thread
        starts meanwhile begins behind them, and this call waits for one
        that is being counted.

        A raw ``torch.cuda.graph`` on another thread is not seen. Beside
        one in CUDA's default ``global`` mode the wait is refused, so the
        libraries stay loaded, and the refused wait invalidates that
        capture (measured on a B200). CUDA's ``THREAD_LOCAL`` capture mode
        for the calling thread does not lift that: a device
        synchronization waits for the capturing stream too, and CUDA
        refuses it in either mode. The callers are the ends of the
        autotuner's jobs, in a process that synchronizes its device around
        every timed launch.
        """
        # Looked up rather than imported, as ``is_tvm_ffi_compiled_function``
        # does: a function that loaded a library came from this module.
        executor = sys.modules.get("cutlass.cutlass_dsl.cuda_jit_executor")
        if executor is None:
            return
        modules = [
            module
            for compiled in (self._compiled, self._capi_compiled)
            # A function that never launched has no module yet, and a TVM-FFI
            # function never gets one: its library stays loaded. (Its module
            # has a destructor for it, which neither CuTe DSL 4.8.1 nor 4.9.0
            # runs when the function is dropped.)
            if isinstance(
                module := getattr(compiled, "jit_module", None),
                executor.CudaDialectJitModule,
            )
            and not module.is_unloaded()
        ]
        if not modules:
            return
        with outside_captures(wait=True) as safe:
            if not safe:
                return
            devices = sorted(self._launch_devices)
            try:
                for device in devices:
                    torch.cuda.synchronize(device)
            except RuntimeError:
                # (a CUDA error of the wait: ``torch.AcceleratorError`` is a
                # ``RuntimeError``; anything else is a bug and is raised)
                log.debug(
                    "CuTe kernel %r keeps its CUDA libraries until the "
                    "collector finalizes their modules: a device it launched "
                    "on (%s) did not synchronize",
                    self._kernel_name,
                    ", ".join(map(str, devices)),
                    exc_info=True,
                )
                return
            self._compiled = None
            self._capi_compiled = None
            if self._proven_grids is not None:
                # Its admissions hold the functions, each to keep its id from
                # being reused: the next call's function is admitted afresh.
                self._proven_grids.proven.clear()
            self._launch_devices.clear()
            for module in modules:
                _unload(module)

    def _first_function(self, args: tuple[object, ...]) -> object:
        """The compiled function for the first call, reloaded from disk or
        compiled: one for the threads that make it together, since a second one
        would escape ``unload_libraries``."""
        from .standalone_launcher import _STANDALONE_COMPILE_LOCK

        with _STANDALONE_COMPILE_LOCK:
            compiled = self._compiled
            if compiled is None and self._cache_key is not None:
                compiled = self._reload_from_disk()
            if compiled is None:
                compiled = self._compile_and_persist(args)
            self._compiled = compiled
        return compiled

    def _compile_and_persist(self, args: Sequence[object]) -> object:
        """Compile the wrapper for a launch with ``args`` and write the module to
        the disk cache.  Of ``args`` the compile reads the types and layouts."""
        compiled = compile_with_options(self._jit_func, args, self._compile_options)
        _disable_mlir_multithreading(getattr(compiled, "ir_module", None))
        if self._sass_checks:
            from .sass_check import verify_compiled

            verify_compiled(compiled, self._sass_checks, self._kernel_name)
        if self._cache_key is not None:
            self._persist_to_disk(compiled)
        return compiled

    def compile_to_disk(self, args: Sequence[object]) -> None:
        """Compile for a launch with ``args`` where the disk cache lacks the
        module, and launch nothing, in a process that must not call the driver
        (``compile_ahead``).  The process that launches the kernel then loads the
        module (``_reload_from_disk``)."""
        if self._cache_key is None:
            return
        _cache_dir, mlir, meta = self._cache_file_paths()
        if not (os.path.exists(mlir) and os.path.exists(meta)):
            self._compile_and_persist(args)

    def __call__(self, *args: object) -> object:
        compiled = self._compiled
        if compiled is None:
            compiled = self._first_function(args)
        # One launch at a time. In CuTe DSL 4.8.1 the executor of a C-API function has
        # one cell for the CUDA status of every thread's launch and reads it after the
        # launch, so a failed one could read the success of another
        # (``fast_relaunch.PackedLaunch``).
        with self._launch_lock:
            if self._proven_grids is not None:
                self._proven_grids.check(cast("Any", compiled), args)
            if torch.cuda.is_initialized():
                # The launch goes to the current device's stream (the last
                # argument); the fast relaunch built from it stays on that
                # device, which its tensors are on. Recorded before the launch:
                # one that fails may leave kernels running.
                self._launch_devices.add(torch.cuda.current_device())
            return cast("Any", compiled)(*args)

    def persist_compiled(self) -> None:
        """Persist the already-compiled module into the current on-disk cache dir.

        Used by ``finalize_ephemeral_cache``: the artifact written during
        autotuning died with the ephemeral dir, but the compiled module is
        still in memory and ``_cache_file_paths`` resolves the destination
        from ``CUTE_DSL_CACHE_DIR`` at call time, behind the search.
        """
        if self._cache_key is not None and self._compiled is not None:
            self._persist_to_disk(self._compiled)

    def _cache_file_paths(self) -> tuple[str, str, str]:
        from cutlass.base_dsl.cache_helpers import get_default_generated_ir_path

        cache_dir = variable_here(
            "CUTE_DSL_CACHE_DIR"
        ) or get_default_generated_ir_path("CUTE_DSL")
        mlir = os.path.join(cache_dir, f"cute_dsl_{self._cache_key}.mlir")
        meta = os.path.join(cache_dir, f"cute_dsl_{self._cache_key}.json")
        return cache_dir, mlir, meta

    def _persist_to_disk(self, compiled: object) -> None:
        try:
            from cutlass.base_dsl.cache_helpers import save_ir
            from cutlass.base_dsl.cache_helpers import write_bytecode_with_crc32

            ir_module = getattr(compiled, "ir_module", None)
            function_name = getattr(compiled, "function_name", None)
            if ir_module is None or function_name is None:
                return
            cache_dir, _mlir, meta = self._cache_file_paths()
            os.makedirs(cache_dir, exist_ok=True)
            save_ir(
                "CUTE_DSL",
                ir_module,
                str(self._cache_key),
                output_dir=cache_dir,
                as_bytecode=True,
                bytecode_writer=lambda f: write_bytecode_with_crc32(f, ir_module),
            )
            # Atomic sidecar with the mangled entry symbol (process-dependent,
            # so it cannot be recomputed and must be stored alongside the IR).
            tmp = f"{meta}.tmp.{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump(
                    {
                        "function_name": function_name,
                        "has_gpu_module": bool(
                            getattr(compiled, "has_gpu_module", True)
                        ),
                    },
                    f,
                )
            os.replace(tmp, meta)
        except (ImportError, OSError):
            # Old cutlass or an unwritable cache dir; just recompile next time.
            log.debug(
                "CuTe disk-cache persist failed for key %s",
                self._cache_key,
                exc_info=True,
            )

    def _reload_from_disk(self) -> object:
        try:
            from cutlass.base_dsl.cache_helpers import load_ir
            from cutlass.base_dsl.cache_helpers import read_bytecode_and_check_crc32

            _cache_dir, mlir, meta = self._cache_file_paths()
            if not (os.path.exists(mlir) and os.path.exists(meta)):
                return None
            with open(meta) as f:
                metadata = json.load(f)
            function_name = metadata["function_name"]
            # The parsed Module holds an internal reference to the ir.Context
            # that load_ir opened, so it stays valid after load_ir returns even
            # though its ``with ir.Context()`` block has already exited.
            _, module = load_ir(
                mlir,
                asBytecode=True,
                bytecode_reader=read_bytecode_and_check_crc32,
            )
            return self._jit_cuda_dialect_function(
                module,
                function_name,
                has_gpu_module=bool(metadata.get("has_gpu_module", True)),
            )
        except Exception:
            # Any cutlass-internal change or corrupt artifact -> recompile.
            return None

    def _jit_cuda_dialect_function(
        self,
        module: object,
        function_name: str,
        *,
        has_gpu_module: bool,
    ) -> object:
        """JIT the lowered host module into a plain C-API compiled function."""
        from cutlass.cutlass_dsl.cuda_jit_executor import CudaDialectJitCompiledFunction
        from cutlass.cutlass_dsl.cutlass import CuTeDSL

        if (
            self._compile_options
            and TVM_FFI_COMPILE_OPTION in self._compile_options.split()
        ):
            # Compilation imports this runtime through the SDK's FFI
            # provider. A fresh-process disk hit must also load its global
            # symbols before the cached host module is linked.
            importlib.import_module("tvm_ffi")
        dsl = CuTeDSL._get_dsl()
        _disable_mlir_multithreading(module)
        engine = dsl.compiler_provider.jit(module, shared_libs=dsl.get_shared_libs())
        capi_func = engine.lookup(function_name)
        # The signature is reconstructable from the wrapper, so it does not
        # need to be persisted.
        wrapped = getattr(self._jit_func, "__wrapped__", self._jit_func)
        signature = inspect.signature(cast("Any", wrapped), eval_str=True)
        # Empty kernel_info / default extra-arg state is correct only for the
        # non-experimental ``cute.compile`` path Helion uses here; the
        # experimental DSL would populate these from module attributes.
        return CudaDialectJitCompiledFunction(
            module,
            engine,
            capi_func,
            signature,
            function_name,
            {},
            False,
            None,
            has_gpu_module=has_gpu_module,
        )


def is_tvm_ffi_compiled_function(compiled: object) -> bool:
    """Whether ``compiled`` launches through the DSL's TVM-FFI bridge.

    Looked up rather than imported: a TVM-FFI function can only exist once the
    provider module is loaded, and test doubles must not pull the DSL in.
    """
    provider = sys.modules.get("cutlass.cutlass_dsl.tvm_ffi_provider")
    return provider is not None and isinstance(
        compiled, provider.TVMFFIJitCompiledFunctionBase
    )


TVM_FFI_COMPILE_OPTION = "--enable-tvm-ffi"

# How libNVVM compiles an fp32 ``/`` (and a 16-bit one, which it divides in
# fp32).  ``-prec-div=0`` is ``div.full.f32``: within 2 ulp over the full
# range and without a slow path, what Triton's ``/`` compiles to, and the
# CuTe backend's division too.  ``-prec-div=1`` is the IEEE ``div.rn.f32``
# of ``Settings.cute_exact_division``.  A division the kernel spells as an
# NVVM intrinsic (``cute.math.div(..., rounding=...)``, ``approx=True``) keeps
# its own rounding under either.
FULL_RANGE_DIVISION_COMPILE_OPTION = "nvvm-options=-prec-div=0"
IEEE_DIVISION_COMPILE_OPTION = "nvvm-options=-prec-div=1"
_DIVISION_COMPILE_OPTIONS = (
    FULL_RANGE_DIVISION_COMPILE_OPTION,
    IEEE_DIVISION_COMPILE_OPTION,
)
# ``Settings.fp_contraction=False``: libNVVM contracts no multiply and add
# into an FMA. For ``a * b + c`` the PTX holds ``mul.rn.f32`` and
# ``add.rn.f32``, which ptxas does not contract either, where by default it
# holds ``fma.rn.f32``; an explicit ``cute.math.fma`` stays an FMA. The
# compile joins it and the division option into one ``nvvm-options`` value
# (``standalone_launcher._standalone_compile``).
NO_FP_CONTRACTION_COMPILE_OPTION = "nvvm-options=-fma=0"


def merge_default_compile_options(compile_options: str | None) -> str:
    """*compile_options* with the launcher's defaults spliced in.

    ``--enable-tvm-ffi``: the generic launcher always benefits from the FFI
    bridge (it skips CUTLASS-DSL's per-arg cast/pointer work).  The division
    option, unless the kernel chose one (``IEEE_DIVISION_COMPILE_OPTION``).
    Other flags such as ``--generate-line-info`` may already be present
    (e.g. when the autotuner picks ``tcgen05_cubin_lineinfo=True``), so we
    splice rather than replace.
    """
    tokens = compile_options.split() if compile_options is not None else []
    if TVM_FFI_COMPILE_OPTION not in tokens:
        tokens.append(TVM_FFI_COMPILE_OPTION)
    if not any(token in _DIVISION_COMPILE_OPTIONS for token in tokens):
        tokens.append(FULL_RANGE_DIVISION_COMPILE_OPTION)
    return " ".join(tokens)


def compile_with_options(
    jit_func: object,
    args: Sequence[object],
    compile_options: str | None,
    *,
    tvm_ffi: bool = True,
) -> object:
    """``cute.compile`` of *jit_func* under *compile_options*.

    The DSL's option string has no spelling for a libNVVM option, so the
    options go in as the DSL's option objects: its public classes for the
    ones a kernel launches with, and the division option as a raw pass
    option of the compile pipeline (``ExtraCompilerOpts``, what
    ``CUTE_DSL_COMPILER_OPT`` sets for a whole process).  The standalone
    launcher does that (``_standalone_compile``; the exporter splices that
    module's text into exported files, so the code lives there) and merges
    the launcher's defaults in as ``merge_default_compile_options`` does, so
    no caller, with options or without, compiles with the DSL's own
    division.  ``tvm_ffi=False`` leaves the FFI bridge out (the ahead-of-time
    C export, ``helion.experimental.cute_export``).
    """
    from .standalone_launcher import _standalone_compile

    return _standalone_compile(jit_func, args, compile_options, tvm_ffi=tvm_ffi)


def function_globals(function: object) -> Mapping[str, object]:
    """The module namespace a ``@cute.jit`` / ``@cute.kernel`` object's Python
    function runs in (the generated module's globals); empty for a test double."""
    return getattr(getattr(function, "__wrapped__", function), "__globals__", {})


def cache_relevant_env() -> tuple[tuple[str, str], ...]:
    """Return CuTe DSL env vars that can change the compiled IR.

    The CuTe DSL folds *every* one of its ``CUTE_DSL_*`` env vars into its own
    module hash (e.g. ``CUTE_DSL_ENABLE_ASSERTIONS``, ``CUTE_DSL_LINEINFO``,
    ``CUTE_DSL_KEEP``, the tvm-ffi flags), so any of them can alter the
    persisted artifact.  We snapshot the whole set (so future flags are covered
    too) and only exclude the cache *location* ``CUTE_DSL_CACHE_DIR`` — that
    selects where artifacts live (autotuning uses an ephemeral dir) and must not
    affect the key.  Including an env var that does not actually affect codegen
    only costs an occasional missed cache hit, never a wrong-kernel reload.
    """
    return tuple(
        sorted(
            (k, v)
            for k, v in os.environ.items()
            if k.startswith("CUTE_DSL_") and k != "CUTE_DSL_CACHE_DIR"
        )
    )


def disk_cache_key(
    cute_kernel: object,
    schema_key: tuple[tuple[object, ...], ...],
    block: tuple[int, int, int],
    wrapper_plans: tuple[object, ...],
    cluster_shape: object,
    compile_options: str | None,
    num_sm: int | None = None,
    resident_clusters: int | None = None,
    *,
    wrapper_globals: Mapping[str, object] | None = None,
) -> str | None:
    """Compute a stable cross-process key for the on-disk CuTe compile cache.

    Returns ``None`` (disabling the on-disk cache) when the generated-source
    hash is unavailable.  The key must be computable *before* the kernel is
    compiled (so a hit can skip recompilation), so it is derived from the
    inputs that determine the lowered IR rather than from the IR itself:
    generated device-kernel source and the device kernel's name in it (the
    kernels of one generated module carry the module's source hash, a host
    zero fill's kernel beside the main one, and can agree in everything
    else), external compiled-helper sources, the
    sources of the Helion helper modules the kernel's globals reference
    (``referenced_helper_sources``), full input
    specialization (dtypes, ranks,
    pointer alignments, baked shapes/strides, constexpr values), launch shape
    (block/cluster), CuTe compile options,
    the IR-affecting
    ``CUTE_DSL_*`` env vars (target SM arch among them), the architecture that
    the DSL compiles for in this process, and the cutlass version.

    ``num_sm`` is the device SM count the persistent flash wrapper bakes into
    its grid clamp as a literal (``cute.compile`` lowers that literal into the
    persisted ``ir_module``).  The env-var arch capture only distinguishes the
    target *arch*, not the SM *count*, so two same-arch GPUs with different SM
    counts would otherwise collide on one on-disk artifact carrying the wrong
    grid clamp.  It is included unconditionally to match the in-memory cache
    key; for non-persistent kernels num_sm does not affect codegen, so it only
    costs an occasional cross-GPU miss, never a wrong-kernel reload.
    ``resident_clusters`` is the driver's co-resident cluster count a wrapper
    with a cluster above two CTAs bakes into that clamp instead
    (``_cute_resident_clusters``): it varies with the GPC floorsweeping of
    same-SM-count devices, so it joins the key where it is not ``None`` (the
    other kernels' keys are unchanged).  A kernel that declares SASS checks
    (``_helion_cute_sass_checks``) adds them and the checker's source
    fingerprint (``sass_check_source_dependencies``): a cache hit is trusted
    on its writer's verification, so a stricter rule must re-verify.
    """
    source_hash = getattr(cute_kernel, "_helion_cute_source_hash", None)
    if source_hash is None:
        return None
    plans = cast(
        "Sequence[dict[str, object]]",
        getattr(cute_kernel, "_helion_cute_wrapper_plans", ()),
    )
    helper_kinds = [cast("str", plan.get("kind", "")) for plan in plans]
    helper_kinds.extend(
        cast("Sequence[str]", getattr(cute_kernel, "_helion_cute_helper_kinds", ()))
    )
    helper_sources = wrapper_source_dependencies(helper_kinds)
    if helper_sources is None:
        return None
    # The helpers the kernel's globals and the wrapper's namespace (the host
    # entries and tensor-map builders the wrapper body names) reach.
    called_helper_sources = referenced_helper_sources(
        {**function_globals(cute_kernel), **(wrapper_globals or {})}
    )
    if called_helper_sources is None:
        return None
    sass_checks = tuple(
        getattr(cast("Any", cute_kernel), "_helion_cute_sass_checks", ())
    )
    checker: tuple[object, ...] = ()
    if sass_checks:
        checker_sources = sass_check_source_dependencies()
        if checker_sources is None:
            return None
        checker = ((sass_checks, checker_sources),)
    try:
        import cutlass
        from cutlass.cutlass_dsl.cutlass import CuTeDSL

        cutlass_version = getattr(cutlass, "__version__", "")
        # The one that the DSL compiles for in this process, also where the environment
        # names that of another GPU (``_ensure_cute_dsl_arch_env``).
        arch = CuTeDSL._get_dsl().envar.arch
    except Exception:
        log.debug("No on-disk cache without the CuTe DSL's architecture", exc_info=True)
        return None
    payload = repr(
        (
            "helion-cute-cache-v4",
            source_hash,
            # Read without a default: kernels without a name would share
            # one key again wherever they agree in the rest.
            cast("Any", cute_kernel).__name__,
            helper_sources,
            called_helper_sources,
            schema_key,
            block,
            wrapper_plans,
            repr(cluster_shape),
            preferred_smem_carveout(cute_kernel, plans),
            compile_options or "",
            cache_relevant_env(),
            cutlass_version,
            arch,
            num_sm,
            use_pdl(cute_kernel),
            *(("cooperative",) if cooperative(cute_kernel) else ()),
            *(() if resident_clusters is None else (resident_clusters,)),
            *checker,
        )
    )
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return base64.b32encode(digest).decode().rstrip("=")
