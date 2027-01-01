"""Tests for the subprocess benchmark path used to hang-protect autotune."""

from __future__ import annotations
import __future__

import asyncio
import dataclasses
import linecache
import logging
import math
import multiprocessing as mp
from multiprocessing import connection as mp_connection
from multiprocessing.connection import Connection
import os
from pathlib import Path
import pickle
import random
import select
import signal
import statistics
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from types import ModuleType
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
import unittest
from unittest.mock import Mock
from unittest.mock import call
from unittest.mock import patch
import uuid
import weakref

import pytest
import torch

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import import_path
from helion._testing import onlyBackends
from helion._testing import onlyOn
from helion._testing import skipIfPallasTpu
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessCuteAvailable
from helion.autotuner import PatternSearch
from helion.autotuner import benchmark_job
from helion.autotuner import benchmark_worker as benchmark_worker_module
from helion.autotuner.base_search import PopulationBasedSearch
from helion.autotuner.base_search import PopulationMember
from helion.autotuner.benchmark_job import AccuracyCheckJob
from helion.autotuner.benchmark_job import AccuracyCheckResult
from helion.autotuner.benchmark_job import BenchmarkJob
from helion.autotuner.benchmark_job import CompiledFunctionLoadError
from helion.autotuner.benchmark_job import _load_compiled_fn_for_worker
from helion.autotuner.benchmark_prelude import PreludeFailed
from helion.autotuner.benchmark_provider import CANDIDATE_WINDOW_MS
from helion.autotuner.benchmark_provider import BenchmarkResult
from helion.autotuner.benchmark_provider import IsolatedBenchmarkFailure
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_provider import MultiShapeBenchmarkProvider
from helion.autotuner.benchmark_worker import _DEFAULT_START_TIMEOUT_SECONDS
from helion.autotuner.benchmark_worker import _REAP_TIMEOUT_SECONDS
from helion.autotuner.benchmark_worker import PHASE_COMPILED
from helion.autotuner.benchmark_worker import BenchmarkSubprocessError
from helion.autotuner.benchmark_worker import BenchmarkTimeout
from helion.autotuner.benchmark_worker import BenchmarkWorker
from helion.autotuner.benchmark_worker import BenchmarkWorkerDied
from helion.autotuner.benchmark_worker import BenchmarkWorkerUnkillable
from helion.autotuner.benchmark_worker import PhasedJob
from helion.autotuner.benchmark_worker import _PhaseReport
from helion.autotuner.benchmark_worker import _set_job_phase
from helion.autotuner.benchmark_worker import job_phase
from helion.autotuner.benchmarking import SEARCH_REPLAY_BATCH_US
from helion.autotuner.benchmarking import KernelTraceUnreadable
from helion.autotuner.benchmarking import _allocated_bytes
from helion.autotuner.benchmarking import _bytes_taken_from_device
from helion.autotuner.benchmarking import _estimate_runtime_and_warmup
from helion.autotuner.benchmarking import do_bench
from helion.autotuner.benchmarking import do_bench_generic
from helion.autotuner.kernel_args import load_trusted_kernel_args
from helion.autotuner.logger import AutotuningLogger
from helion.autotuner.logger import match_device_out_of_memory
from helion.autotuner.logger import match_unrecoverable_runtime_error
from helion.autotuner.logger import runtime_error_message
from helion.autotuner.metrics import AutotuneMetrics
from helion.autotuner.precompile_future import _INLINE_SOURCE_MODULES
from helion.autotuner.precompile_future import SerializedCompiledFunction
from helion.autotuner.precompile_future import _load_compiled_fn
from helion.autotuner.precompile_future import _PrecompileWorkerUnkillable
from helion.autotuner.precompile_future import _run_kernel_in_subprocess_spawn
from helion.autotuner.precompile_future import _serialize_compiled_fn
from helion.autotuner.precompile_future import _unload_compiled_fn
from helion.autotuner.process_utils import SupervisedWorker
from helion.autotuner.process_utils import _signal_unreaped_group
from helion.autotuner.process_utils import start_isolated_process_group
from helion.autotuner.process_utils import worker_pipe
from helion.autotuner.random_search import RandomSearch
from helion.autotuner.surrogate_pattern_search import LFBOPatternSearch
import helion.language as hl
from helion.runtime.config import Config
from helion.runtime.cute.launcher import _create_cute_wrapper
from helion.runtime.settings import Settings

if TYPE_CHECKING:
    from collections.abc import Callable
    import contextlib

    from helion.runtime.kernel import CompiledConfig


# Job callables: must be at module level so multiprocessing.spawn can
# re-import them in the child.


class _LoadAndCallInlineJob:
    """Module-level job for testing spawned BenchmarkWorker loading of
    inline (linecache-backed) source modules."""

    def __init__(self, fn_spec: SerializedCompiledFunction, x: int) -> None:
        self.fn_spec = fn_spec
        self.x = x

    def __call__(self) -> int:
        fn = _load_compiled_fn(self.fn_spec)
        try:
            return int(fn(self.x))
        finally:
            _unload_compiled_fn(fn)


def _precompile_after_ready(
    ready: Connection,
    fn_spec: SerializedCompiledFunction,
    args_path: str,
    result_path: str,
) -> None:
    # spawn has now imported this module and its runtime dependencies. The
    # serialization checks below exercise Python callables and need no device.
    ready.send("ready")
    ready.close()
    _run_kernel_in_subprocess_spawn(fn_spec, args_path, result_path, "@test")


def _run_spawned_precompile(
    fn_spec: SerializedCompiledFunction, args_path: Path, result_path: Path
) -> int | None:
    context = mp.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(
        target=_precompile_after_ready,
        args=(send, fn_spec, str(args_path), str(result_path)),
    )
    try:
        process.start()
        send.close()
        # Interpreter/import startup is separate from execution, as it is in
        # BenchmarkWorker. Keep the original 30-second execution deadline.
        assert receive.poll(_DEFAULT_START_TIMEOUT_SECONDS), (
            "spawn did not become ready"
        )
        assert receive.recv() == "ready"
        process.join(timeout=30)
        assert not process.is_alive(), "precompile execution exceeded 30 seconds"
        return process.exitcode
    finally:
        receive.close()
        send.close()
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        assert not process.is_alive(), "precompile child was not reaped"


@dataclasses.dataclass
class _Sleep:
    seconds: float

    def __call__(self) -> float:
        time.sleep(self.seconds)
        return self.seconds


@dataclasses.dataclass
class _RaiseRuntimeError:
    message: str

    def __call__(self) -> object:
        raise RuntimeError(self.message)


@dataclasses.dataclass
class _RaiseKernelTraceUnreadable:
    message: str

    def __call__(self) -> object:
        raise KernelTraceUnreadable(self.message)


class _DeviceError(RuntimeError):
    def __init__(self, code: int, name: str) -> None:
        # Like CuTe's SDK error, the formatted message in .args does not
        # contain the two arguments needed to reconstruct this exception.
        super().__init__(f"{code}: {name}")


def _raise_device_assertion() -> None:
    raise _DeviceError(710, "cudaErrorAssert")


def _raise_assertion_with_tensor() -> None:
    raise RuntimeError("CUDA_ERROR_ASSERT", torch.ones(1))


def _raise_prelude_assertion() -> None:
    raise PreludeFailed("CUDA_ERROR_ASSERT")


class _LocalStringError(RuntimeError):
    def __str__(self) -> str:
        class LocalMessage(str):
            __slots__ = ()

            def __format__(self, spec: str) -> str:
                return "parent-only text"

        return LocalMessage("CUDA_ERROR_ASSERT")


def _raise_local_string_assertion() -> None:
    raise _LocalStringError


class _InterruptedReduction(RuntimeError):
    def __reduce__(self):
        raise asyncio.CancelledError


def _raise_interrupted_reduction() -> None:
    raise _InterruptedReduction("CUDA_ERROR_ASSERT")


class _RestoresAsOrdinaryError(SystemExit):
    def __reduce__(self):
        return RuntimeError, ("not a control",)


def _raise_wrongly_restored_exit() -> None:
    raise _RestoresAsOrdinaryError


class _CancelledFormatter(RuntimeError):
    def __str__(self) -> str:
        raise asyncio.CancelledError


def _raise_cancelled_formatter() -> None:
    raise _CancelledFormatter


def _raise_unpickleable_exit() -> None:
    raise SystemExit(lambda: None)


class _UnprintableError(RuntimeError):
    def __str__(self) -> str:
        raise ValueError("exception message unavailable")


def _raise_unprintable_assertion() -> None:
    raise _UnprintableError("CUDA_ERROR_ASSERT")


class _ProcessLocalError(RuntimeError):
    def __str__(self) -> str:
        return self.args[1] if os.getpid() == self.args[0] else self.args[2]


def _raise_process_local_assertion() -> None:
    raise _ProcessLocalError(
        os.getpid(), "CUDA_ERROR_ASSERT: child status 710", "status 710"
    )


def _raise_parent_only_assertion() -> None:
    raise _ProcessLocalError(os.getpid(), "status 710", "CUDA_ERROR_ASSERT")


class _InterruptedFormatter(RuntimeError):
    def __str__(self) -> str:
        raise KeyboardInterrupt


def _raise_interrupted_formatter() -> None:
    raise _InterruptedFormatter


@dataclasses.dataclass
class _RaiseUnpickleableLocalException:
    def __call__(self) -> object:
        class LocalError(Exception):
            pass

        raise LocalError("local exception")


class _CodedError(Exception):
    """An exception the parent cannot rebuild from its pickle, as the CuTe
    DSL's ``DSLCudaRuntimeError``: its constructor takes a code and a name
    and hands ``Exception`` one message, which opens with a blank line."""

    def __init__(self, code: int, name: str) -> None:
        super().__init__(f"\n{name} (error code: {code})\n- note: error code {code}")


@dataclasses.dataclass
class _RaiseCodedError(PhasedJob):
    """Raises a ``_CodedError``, after reporting ``phase`` if it has one."""

    code: int
    name: str
    phase: str | None = None

    def __call__(self, report_phase: Any = None) -> object:
        if self.phase is not None:
            report_phase(self.phase)
        raise _CodedError(self.code, self.name)


# The CUDA errors after which a process's context fails every later call, as
# CUDA's headers document them (``CUresult`` in ``cuda.h``): the code, the
# driver's name for it, and the runtime's error string
# (``cudaGetErrorString``), which PyTorch raises behind "CUDA error: ". Names
# and strings are CUDA 13.0's.
_STICKY_CUDA_ERRORS = (
    (
        226,
        "CUDA_ERROR_CONTAINED",
        "Invalid access of peer GPU memory over nvlink or a hardware error",
    ),
    (700, "CUDA_ERROR_ILLEGAL_ADDRESS", "an illegal memory access was encountered"),
    (702, "CUDA_ERROR_LAUNCH_TIMEOUT", "the launch timed out and was terminated"),
    (710, "CUDA_ERROR_ASSERT", "device-side assert triggered"),
    (714, "CUDA_ERROR_HARDWARE_STACK_ERROR", "hardware stack error"),
    (715, "CUDA_ERROR_ILLEGAL_INSTRUCTION", "an illegal instruction was encountered"),
    (716, "CUDA_ERROR_MISALIGNED_ADDRESS", "misaligned address"),
    (
        717,
        "CUDA_ERROR_INVALID_ADDRESS_SPACE",
        "operation not supported on global/shared address space",
    ),
    (718, "CUDA_ERROR_INVALID_PC", "invalid program counter"),
    (719, "CUDA_ERROR_LAUNCH_FAILED", "unspecified launch failure"),
    (721, "CUDA_ERROR_TENSOR_MEMORY_LEAK", "tensor memory not completely freed"),
    (
        810,
        "CUDA_ERROR_MPS_CLIENT_TERMINATED",
        "the MPS client has been terminated by the server",
    ),
    (
        911,
        "CUDA_ERROR_EXTERNAL_DEVICE",
        # (the runtime's spelling)
        "an async error has occured in external entity outside of CUDA",  # codespell:ignore occured
    ),
)
# Errors that leave the context usable, the ones nearest to a sticky error
# in name or in wording among them.
_RECOVERABLE_CUDA_ERRORS = (
    (1, "CUDA_ERROR_INVALID_VALUE", "invalid argument"),
    (218, "CUDA_ERROR_INVALID_PTX", "a PTX JIT compilation failed"),
    (
        401,
        "CUDA_ERROR_ILLEGAL_STATE",
        "the operation cannot be performed in the present state",
    ),
    (
        701,
        "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES",
        "too many resources requested for launch",
    ),
    (801, "CUDA_ERROR_NOT_SUPPORTED", "operation not supported"),
    (
        901,
        "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED",
        "operation failed due to a previous error during capture",
    ),
    (909, "CUDA_ERROR_TIMEOUT", "wait operation timed out"),
)
# Hints that PyTorch's CUDA check can append to the runtime's string of an
# error (``c10/cuda``); none of them names a sticky error.
_PYTORCH_CUDA_ERROR_HINTS = (
    "\nCUDA kernel errors might be asynchronously reported at some other API"
    " call, so the stacktrace below might be incorrect."
    "\nFor debugging consider passing CUDA_LAUNCH_BLOCKING=1"
    "\nDevice-side assertions were explicitly omitted for this error check;"
    " the error probably arose while initializing the DSA handlers."
)


class _SealedError(Exception):
    """An exception the parent rebuilds from its pickle and that takes no
    attribute its class does not define."""

    def __setattr__(self, name: str, value: object) -> None:
        if not name.startswith("__"):
            raise AttributeError(f"{type(self).__name__} is sealed: {name}")
        super().__setattr__(name, value)


def _after_compile(error: Exception) -> Exception:
    """``error`` as ``BenchmarkWorker.run`` re-raises it for a job that had
    reported its compile phase."""
    _set_job_phase(error, PHASE_COMPILED)
    return error


@dataclasses.dataclass
class _Crash:
    def __call__(self) -> object:
        os.kill(os.getpid(), signal.SIGKILL)
        return None


@dataclasses.dataclass
class _ReturnPid:
    def __call__(self) -> int:
        return os.getpid()


@dataclasses.dataclass
class _OutOfMemory:
    """Runs out of device memory, naming the worker process it ran in."""

    def __call__(self) -> object:
        raise RuntimeError(f"CUDA out of memory in pid {os.getpid()}")


@dataclasses.dataclass
class _OutOfMemoryInProcess:
    """Runs out of device memory, as a Triton module load does on a full
    device, in worker process ``pid``; returns the pid of any other."""

    pid: int

    def __call__(self) -> int:
        if os.getpid() == self.pid:
            raise RuntimeError("Triton Error [CUDA]: out of memory")
        return os.getpid()


@dataclasses.dataclass
class _OutOfMemoryWhileAlive:
    """Runs out of device memory while process ``pid`` exists, as beside a
    killed worker whose CUDA teardown holds the device; returns its own pid
    once ``pid`` is gone."""

    pid: int

    def __call__(self) -> int:
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return os.getpid()
        raise RuntimeError("CUDA out of memory")


@dataclasses.dataclass
class _SpawnChild:
    pid_path: str
    sleep: bool

    def __call__(self) -> None:
        child = subprocess.Popen(["sleep", "60"])
        Path(self.pid_path).write_text(str(child.pid))
        if self.sleep:
            time.sleep(60)


def _close_descriptors_and_sleep(
    connection: Connection, seconds: float, release: int | None
) -> None:
    """A benchmark worker partway through an exit that its CUDA teardown
    holds up: its descriptors are closed, so the parent's sentinel reads EOF,
    but the process remains for ``seconds``, or until the parent closes the
    write end of the ``release`` pipe. The job pipe stays open, so
    ``shutdown``'s stop message still goes through."""
    start_isolated_process_group()
    kept = [connection.fileno()] if release is None else [connection.fileno(), release]
    low = 3
    for fd in sorted(kept):
        os.closerange(low, fd)
        low = fd + 1
    os.closerange(low, os.sysconf("SC_OPEN_MAX"))
    if release is None:
        time.sleep(seconds)
    else:
        select.select([release], [], [], seconds)


def _exit_leaving_the_sentinel_open(release: int, release_writer: int) -> None:
    """Exit once a descendant has left the process group (which a worker's
    kill then misses), holding the sentinel's write end until the parent
    closes ``release_writer``, the write end of the ``release`` pipe."""
    os.close(release_writer)
    start_isolated_process_group()
    ready, ready_writer = os.pipe()
    if os.fork() == 0:
        os.close(ready)
        os.setsid()
        os.close(ready_writer)
        select.select([release], [], [], 600.0)
        os._exit(0)
    os.close(ready_writer)
    # EOF once the descendant has its own session: a kill of this process
    # group before that would take the descendant along, and the sentinel
    # with it.
    os.read(ready, 1)
    os.close(ready)


def _sleep_leaving_the_sentinel_open(
    connection: Connection, release: int, release_writer: int
) -> None:
    """``_exit_leaving_the_sentinel_open``'s descendant, then report it and
    sleep until killed."""
    _exit_leaving_the_sentinel_open(release, release_writer)
    connection.send("forked")
    time.sleep(600.0)


@dataclasses.dataclass
class _AddInPlace:
    """``b += a`` returning the baseline's output regardless of ``extra``."""

    extra: float = 0.0

    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        output = a + b
        b.add_(a).add_(self.extra)
        return output


@dataclasses.dataclass
class _ReturnValue:
    """Compiled-function stand-in: the job calls it once on the kernel's
    arguments before the (mocked) timers."""

    value: object

    def __call__(self, *args: object, **kwargs: object) -> object:
        return self.value


class _FakeTimingEvent:
    def __init__(self, elapsed_times: list[float]) -> None:
        self.elapsed_times = elapsed_times

    def record(self) -> None:
        pass

    def elapsed_time(self, end_event: _FakeTimingEvent) -> float:
        return self.elapsed_times.pop(0)


# Whether allocations on ``DEVICE`` come from PyTorch's caching allocator and
# its blocks: a CUDA device that is there, the native allocator, caching on
# (either spelling of the variable turns it off).
_HAS_CACHING_ALLOCATOR = (
    torch.cuda.is_available()
    and DEVICE.type == "cuda"
    and torch.cuda.get_allocator_backend() == "native"
    and os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING") != "1"
    and os.environ.get("PYTORCH_NO_HIP_MEMORY_CACHING") != "1"
)


def _scripted_event_timer(
    elapsed_times: list[float],
    flush_buffer: Callable[[], object] = object,
) -> Any:
    """``do_bench`` on a stand-in Triton driver, as a patch to enter: each
    pair of events reads the next of ``elapsed_times``, a flush does nothing
    and the flush buffer is what ``flush_buffer`` makes."""
    active = SimpleNamespace()
    active.get_device_interface = lambda: SimpleNamespace(
        Event=lambda **kwargs: _FakeTimingEvent(elapsed_times),
        synchronize=lambda: None,
    )
    active.get_empty_cache_for_benchmark = flush_buffer
    active.clear_cache = lambda cache: None
    triton_module = ModuleType("triton")
    triton_module.runtime = SimpleNamespace(driver=SimpleNamespace(active=active))
    testing_module = ModuleType("triton.testing")
    testing_module._summarize_statistics = lambda times, quantiles, return_mode: (
        statistics.median(times)
    )
    return patch.dict(
        sys.modules, {"triton": triton_module, "triton.testing": testing_module}
    )


@pytest.mark.cpu_only
class TestAutotuneDataclassCompatibility(unittest.TestCase):
    def test_benchmark_job_preserves_fixed_repetitions_position(self) -> None:
        job = BenchmarkJob(
            cast("SerializedCompiledFunction", object()),
            "args.pt",
            2,
            3,
            True,
            7,
        )

        self.assertEqual(job.fixed_repetitions, 7)
        self.assertFalse(job.probe_long_kernel)

    def test_metrics_preserve_original_positional_fields(self) -> None:
        metrics = AutotuneMetrics(
            1.0,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9.0,
            10.0,
            "kernel",
            "source",
            "shapes",
            "dtypes",
            "hardware",
            16,
            "search",
        )

        self.assertEqual(metrics.num_accuracy_failures, 5)
        self.assertEqual(metrics.num_unique_sources, 6)
        self.assertEqual(metrics.search_algorithm, "search")
        self.assertEqual(metrics.num_isolated_rebenchmark_timeouts, 0)
        self.assertEqual(metrics.num_successful_candidate_measurements, 0)


@skipIfRefEager(
    "Spawns real benchmark-worker subprocesses and exercises their "
    "SIGKILL/process-group reaping -- compile-mode machinery that "
    "HELION_INTERPRET=1 bypasses, and it flakes (crashing the xdist worker "
    "with no traceback) on the single-GPU A10G ref-eager runner."
)
# These jobs exercise serialization, process control and simulated failures on
# Python values/CPU tensors. Do not initialize CUDA in every spawned child while
# the native lane is also compiling and benchmarking kernels on the same GPU.
@pytest.mark.cpu_only
class TestBenchmarkWorkerFailureModes(unittest.TestCase):
    def test_worker_failure_uses_only_plain_strings_after_formatting_fails(
        self,
    ) -> None:
        class BrokenArgument:
            def __repr__(self) -> str:
                raise AssertionError("should not format another argument")

        error = _UnprintableError(BrokenArgument(), "CUDA_ERROR_ASSERT")
        captured = benchmark_worker_module._WorkerFailure.capture(error)
        self.assertTrue(captured.sticky)
        self.assertIn("CUDA_ERROR_ASSERT", captured.diagnostic)

    @pytest.mark.slow
    def test_spawn_main_exception_restores_in_the_parent_module(self) -> None:
        # Running a script makes multiprocessing import it as __mp_main__;
        # the parent must still catch its own JobError after worker retirement.
        with tempfile.TemporaryDirectory() as tmpdir:
            script = Path(tmpdir) / "raise_job_error.py"
            script.write_text(
                "from helion.autotuner.benchmark_worker import BenchmarkWorker\n"
                "class JobError(RuntimeError): pass\n"
                "def fail(): raise JobError('CUDA_ERROR_ASSERT')\n"
                "if __name__ == '__main__':\n"
                "    worker = BenchmarkWorker()\n"
                "    try:\n"
                "        worker.run(fail, timeout=30)\n"
                "    except JobError as error:\n"
                "        assert type(error) is JobError and not worker.alive()\n"
                "    else:\n"
                "        raise AssertionError('expected the script-defined JobError')\n"
                "    finally:\n"
                "        worker.shutdown()\n"
            )
            subprocess.run(
                [sys.executable, str(script)],
                check=True,
                timeout=120,
                env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
            )

    def test_worker_preserves_failure_role_across_pickle_reducers(self) -> None:
        class CandidateError(RuntimeError):
            def __reduce__(self):
                return PreludeFailed, self.args

        class PreludeError(PreludeFailed):
            def __reduce__(self):
                return RuntimeError, self.args

        for error, expected in (
            (CandidateError("CUDA_ERROR_ASSERT"), RuntimeError),
            (PreludeError("CUDA_ERROR_ASSERT"), PreludeFailed),
        ):
            with self.subTest(error=type(error)):
                captured = benchmark_worker_module._WorkerFailure.capture(error)
                self.assertTrue(captured.sticky)
                restored = captured.restore()
                self.assertIs(type(restored), expected)
                self.assertIn("CUDA_ERROR_ASSERT", runtime_error_message(restored))

    def test_runtime_error_formatting_preserves_interrupt(self) -> None:
        with self.assertRaises(KeyboardInterrupt):
            runtime_error_message(_InterruptedFormatter())

    def test_unprintable_candidate_failure_records_benchmark_and_accuracy(self) -> None:
        config = Config(indexing="pointer")
        for phase in ("benchmark", "accuracy"):
            for message in ("CUDA_ERROR_ASSERT", "bad launch"):
                with self.subTest(phase=phase, message=message):
                    provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
                    provider.config_spec = SimpleNamespace(
                        compiler_seed_timeout_retry_repetitions=None
                    )
                    provider.settings = Settings(autotune_accuracy_check=True)
                    provider.log = Mock()
                    provider.kernel = Mock()
                    provider.args = []
                    provider._autotune_metrics = AutotuneMetrics()
                    provider._compile_failure_config_ids = []
                    provider._compile_failure_values = None
                    error = _UnprintableError(message)
                    with (
                        patch.object(
                            provider,
                            "_run_subprocess_benchmark_job",
                            return_value=1.0,
                            side_effect=error if phase == "benchmark" else None,
                        ),
                        patch.object(
                            provider,
                            "_run_subprocess_accuracy_check_job",
                            side_effect=error,
                        ),
                    ):
                        result = provider._benchmark_function_subprocess(
                            config, cast("CompiledConfig", object())
                        )
                    self.assertEqual(result, math.inf)
                    self.assertEqual(provider._autotune_metrics.num_compile_failures, 1)
                    assert provider._compile_failure_values is not None
                    self.assertIn(
                        message,
                        provider._compile_failure_values[("indexing", "pointer")][1],
                    )

    def test_setup_failures_keep_unprintable_diagnostics(self) -> None:
        job = BenchmarkJob.__new__(BenchmarkJob)
        object.__setattr__(job, "prelude_path", "prelude")
        for error in (_UnprintableError("CUDA_ERROR_ASSERT"), _LocalStringError()):
            with (
                self.subTest(kind=type(error).__name__),
                patch(
                    "helion.autotuner.benchmark_job._load_compiled_fn",
                    side_effect=error,
                ),
                self.assertRaisesRegex(CompiledFunctionLoadError, "CUDA_ERROR_ASSERT"),
            ):
                _load_compiled_fn_for_worker(Mock())
            with (
                patch(
                    "helion.autotuner.benchmark_job.load_prelude", return_value=Mock()
                ),
                patch(
                    "helion.autotuner.benchmark_job.synchronize_device",
                    side_effect=error,
                ),
                self.assertRaisesRegex(PreludeFailed, "CUDA_ERROR_ASSERT"),
            ):
                job._warm_prelude(None)

    def test_sticky_prelude_failure_is_not_charged_to_the_candidate(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(autotune_accuracy_check=False)
        provider.log = Mock()
        provider.kernel = Mock()
        provider.args = []
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=None
        )
        provider._autotune_metrics = AutotuneMetrics()
        provider._worker_failure_config_ids = []
        provider._compile_failure_config_ids = []
        error = benchmark_worker_module._WorkerFailure.capture(
            PreludeFailed("CUDA_ERROR_ASSERT")
        )
        self.assertTrue(error.sticky)
        with patch.object(
            provider, "_run_subprocess_benchmark_job", side_effect=error.restore()
        ):
            result = provider._benchmark_function_subprocess(
                Config(), cast("CompiledConfig", object())
            )
        self.assertEqual(result, math.inf)
        self.assertEqual(provider._autotune_metrics.num_worker_failures, 1)
        self.assertEqual(provider._autotune_metrics.num_compile_failures, 0)

    def test_precompile_worker_starts_isolated_process_group(self) -> None:
        with patch("helion.autotuner.process_utils.os.setsid") as setsid:
            start_isolated_process_group()

        setsid.assert_called_once_with()

    def test_precompile_timeout_signals_process_group(self) -> None:
        with patch.object(os, "kill") as kill, patch.object(os, "killpg") as killpg:
            _signal_unreaped_group(123, signal.SIGKILL)

        # Before the group exists the child could still create it and
        # launch a compiler. Stop the child first, then its whole group.
        kill.assert_called_once_with(123, signal.SIGKILL)
        killpg.assert_called_once_with(123, signal.SIGKILL)

    def test_precompile_timeout_falls_back_when_group_is_not_ready(self) -> None:
        with (
            patch.object(os, "killpg", side_effect=ProcessLookupError),
            patch.object(os, "kill") as kill,
        ):
            _signal_unreaped_group(123, signal.SIGTERM)

        kill.assert_called_once_with(123, signal.SIGTERM)

    @skipUnlessCuteAvailable("_create_cute_wrapper requires the CuTe DSL")
    def test_cute_wrapper_failure_does_not_leak_linecache(self) -> None:
        launcher_filenames_before = {
            filename
            for filename in linecache.cache
            if filename.startswith("<helion_cute_launcher:")
        }

        with (
            patch("builtins.exec", side_effect=RuntimeError("decoration failed")),
            self.assertRaisesRegex(RuntimeError, "decoration failed"),
        ):
            _create_cute_wrapper(object(), (), (32, 1, 1))

        launcher_filenames_after = {
            filename
            for filename in linecache.cache
            if filename.startswith("<helion_cute_launcher:")
        }
        self.assertEqual(launcher_filenames_after, launcher_filenames_before)

    def test_compiled_fn_restores_cute_source_hash_and_unloads(self) -> None:
        launcher_filename = "<helion_cute_launcher:test>"
        source = (
            "class Kernel:\n"
            "    pass\n"
            f"exec(compile('def launcher():\\n    pass\\n', {launcher_filename!r}, 'exec'))\n"
            "class Launcher:\n"
            "    pass\n"
            "compiled_launcher = Launcher()\n"
            "compiled_launcher._jit_func = launcher\n"
            "_helion_call = Kernel()\n"
            "_helion_call._helion_cute_compiled_launchers = "
            "{'compiled': compiled_launcher}\n"
            "_helion_call._helion_cute_launch_arg_cache = {'args': object()}\n"
            "def call():\n"
            "    return _helion_call._helion_cute_source_hash\n"
        )
        expected_hash = "parent-source-hash"
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "compiled_module.py"
            path.write_text(source)
            source_module = ModuleType("_test_compiled_module")
            source_module.__file__ = str(path)
            sys.modules[source_module.__name__] = source_module
            try:
                exec(compile(source, str(path), "exec"), source_module.__dict__)
                source_module._helion_call._helion_cute_source_hash = expected_hash
                fn_spec = _serialize_compiled_fn(source_module.call)
            finally:
                sys.modules.pop(source_module.__name__, None)

        fn = _load_compiled_fn(fn_spec)
        module_name = fn.__module__
        loaded_module = sys.modules[module_name]
        cute_kernel = loaded_module._helion_call
        self.assertEqual(fn_spec.source_hash, expected_hash)
        self.assertEqual(fn(), expected_hash)
        self.assertIn(module_name, sys.modules)
        linecache.cache[launcher_filename] = (0, None, [], launcher_filename)

        _unload_compiled_fn(fn)
        self.assertNotIn(module_name, sys.modules)
        self.assertEqual(cute_kernel._helion_cute_compiled_launchers, {})
        self.assertEqual(cute_kernel._helion_cute_launch_arg_cache, {})
        self.assertNotIn(launcher_filename, linecache.cache)

    def test_compiled_fn_restores_the_source_hash_of_every_kernel_that_had_it(
        self,
    ) -> None:
        """A generated module can hold more kernels than the one named after
        its function (a host zero fill launches a kernel of its own). The
        backend gives each of them the module's source hash in the parent,
        and the copy a worker loads gives it to the same globals: a kernel
        without the hash has no on-disk compile-cache key and would be
        compiled afresh in every job. The fill kernels are found by the name
        the generator gives them and named where they carry the module's hash
        in the parent, so a global with a hash of its own, or with none,
        keeps what the module gave it."""
        source = (
            "class Kernel:\n"
            "    pass\n"
            "_helion_call = Kernel()\n"
            "_helion_zero_fill_0_helion_call = Kernel()\n"
            "_helion_stage = Kernel()\n"
            "_helion_stage._helion_cute_source_hash = 'the stage kernel own hash'\n"
            "_helion_plain = Kernel()\n"
            "def call():\n"
            "    pass\n"
        )
        module_hash = "parent-source-hash"
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "compiled_module.py"
            path.write_text(source)
            source_module = ModuleType("_test_compiled_module_with_fill")
            source_module.__file__ = str(path)
            sys.modules[source_module.__name__] = source_module
            try:
                exec(compile(source, str(path), "exec"), source_module.__dict__)
                # What a backend's ``annotate_compiled_module`` leaves.
                for annotated in (
                    source_module.call,
                    source_module._helion_call,
                    source_module._helion_zero_fill_0_helion_call,
                ):
                    annotated._helion_cute_source_hash = module_hash
                fn_spec = _serialize_compiled_fn(source_module.call)
            finally:
                sys.modules.pop(source_module.__name__, None)

        self.assertEqual(fn_spec.source_hash, module_hash)
        self.assertEqual(
            fn_spec.source_hash_globals, ("_helion_zero_fill_0_helion_call",)
        )
        # Two jobs load a copy each: both give the fill kernel the hash.
        for _job in range(2):
            fn = _load_compiled_fn(fn_spec)
            try:
                loaded = fn.__globals__
                for name in ("_helion_call", "_helion_zero_fill_0_helion_call"):
                    self.assertEqual(loaded[name]._helion_cute_source_hash, module_hash)
                self.assertEqual(
                    loaded["_helion_stage"]._helion_cute_source_hash,
                    "the stage kernel own hash",
                )
                self.assertFalse(
                    hasattr(loaded["_helion_plain"], "_helion_cute_source_hash")
                )
            finally:
                _unload_compiled_fn(fn)

        # A bundle's stages keep their own hashes: nothing is named for it.
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "compiled_bundle.py"
            path.write_text(source)
            bundle_module = ModuleType("_test_compiled_bundle_with_fill")
            bundle_module.__file__ = str(path)
            sys.modules[bundle_module.__name__] = bundle_module
            try:
                exec(compile(source, str(path), "exec"), bundle_module.__dict__)
                bundle_module.call._helion_cute_kernels = (
                    bundle_module._helion_call,
                    bundle_module._helion_stage,
                )
                for annotated in (
                    bundle_module.call,
                    bundle_module._helion_zero_fill_0_helion_call,
                ):
                    annotated._helion_cute_source_hash = module_hash
                bundle_spec = _serialize_compiled_fn(bundle_module.call)
            finally:
                sys.modules.pop(bundle_module.__name__, None)
        self.assertEqual(bundle_spec.source_hash, module_hash)
        self.assertEqual(bundle_spec.source_hash_globals, ())

    def test_compiled_fn_unload_has_each_launcher_release_its_kernel(self) -> None:
        """A compiled launcher that owns loaded device code releases it, and
        what the kernel keeps of it, when the temporary module is released:
        the worker asks every launcher by name, with the kernel, before the
        launcher cache is cleared.  What a launcher releases is the
        launcher's to know: the worker names none of the kernel's relaunch
        state."""
        source = (
            "class Kernel:\n"
            "    pass\n"
            "class Launcher:\n"
            "    def __init__(self):\n"
            "        self.released = []\n"
            "    def release_kernel(self, kernel):\n"
            "        assert self in kernel._helion_cute_compiled_launchers.values()\n"
            "        self.released.append(kernel)\n"
            "_helion_call = Kernel()\n"
            "_helion_call._helion_cute_compiled_launchers = "
            "{'first': Launcher(), 'second': Launcher()}\n"
            "def call():\n"
            "    pass\n"
        )
        fn = _load_compiled_fn(SerializedCompiledFunction("call", source, None, None))
        kernel = fn.__globals__["_helion_call"]
        launchers = list(kernel._helion_cute_compiled_launchers.values())

        _unload_compiled_fn(fn)

        self.assertEqual(
            [launcher.released for launcher in launchers], [[kernel], [kernel]]
        )
        self.assertEqual(kernel._helion_cute_compiled_launchers, {})

    def test_compiled_fn_unload_releases_every_kernel_of_the_module_once(self) -> None:
        """A generated module can hold more kernels than the one named after
        its function (a host zero fill launches a kernel of its own), and a
        bundle can name a kernel the module also binds: each kernel's
        launchers release it once, and its caches are cleared. The module's
        kernels are the bundle's, the one named after the function and the
        zero-fill kernels: another global is none of them, whatever its name
        and whatever it holds."""
        kernels_source = (
            "class Launcher:\n"
            "    def __init__(self, kernel):\n"
            "        self.kernel = kernel\n"
            "        self.releases = 0\n"
            "    def release_kernel(self, kernel):\n"
            "        assert kernel is self.kernel\n"
            "        assert self in kernel._helion_cute_compiled_launchers.values()\n"
            "        self.releases += 1\n"
            "class Kernel:\n"
            "    def __init__(self):\n"
            "        self._helion_cute_compiled_launchers = {'launch': Launcher(self)}\n"
            "        self._helion_cute_launch_arg_cache = {'arguments': object()}\n"
            "_helion_call = Kernel()\n"
            "_helion_zero_fill_0_helion_call = Kernel()\n"
            "_helion_stage = Kernel()\n"
            "not_of_the_module = Kernel()\n"
            "def call():\n"
            "    pass\n"
        )
        names = [
            "_helion_call",
            "_helion_zero_fill_0_helion_call",
            "_helion_stage",
            "not_of_the_module",
        ]
        # The stage kernel is the module's where the bundle names it.
        for bundle, released in (
            ("", [1, 1, 0, 0]),
            (
                "call._helion_cute_kernels = (_helion_stage, _helion_stage)\n",
                [1, 1, 1, 0],
            ),
        ):
            with self.subTest(bundle=bool(bundle)):
                fn = _load_compiled_fn(
                    SerializedCompiledFunction(
                        "call", kernels_source + bundle, None, None
                    )
                )
                kernels = [fn.__globals__[name] for name in names]
                launchers = [
                    kernel._helion_cute_compiled_launchers["launch"]
                    for kernel in kernels
                ]

                _unload_compiled_fn(fn)

                self.assertEqual(
                    [launcher.releases for launcher in launchers], released
                )
                for kernel, count in zip(kernels, released, strict=True):
                    self.assertEqual(
                        kernel._helion_cute_compiled_launchers == {}, bool(count)
                    )
                    self.assertEqual(
                        kernel._helion_cute_launch_arg_cache == {}, bool(count)
                    )

    def test_compiled_fn_unload_clears_triton_fast_path_cache(self) -> None:
        source = (
            "class Kernel:\n"
            "    def __init__(self):\n"
            "        self.cleared = False\n"
            "    def clear_fast_path_caches(self):\n"
            "        self.cleared = True\n"
            "_helion_call = Kernel()\n"
            "def call():\n"
            "    pass\n"
        )
        fn_spec = SerializedCompiledFunction("call", source, None, None)
        fn = _load_compiled_fn(fn_spec)
        kernel = fn.__globals__["_helion_call"]

        _unload_compiled_fn(fn)

        self.assertTrue(kernel.cleared)

    def test_compiled_fn_load_failure_does_not_leak_module(self) -> None:
        module_prefix = "_helion_autotune_subprocess_"
        modules_before = {
            name for name in sys.modules if name.startswith(module_prefix)
        }
        fn_spec = SerializedCompiledFunction(
            function_name="call",
            source_code="raise RuntimeError('load failed')\n",
            filename=None,
            module_name=None,
        )

        with self.assertRaisesRegex(RuntimeError, "load failed"):
            _load_compiled_fn(fn_spec)

        modules_after = {name for name in sys.modules if name.startswith(module_prefix)}
        self.assertEqual(modules_after, modules_before)

    @pytest.mark.slow
    def test_benchmark_job_classifies_wrapper_load_failure(self) -> None:
        fn_spec = SerializedCompiledFunction(
            function_name="call",
            source_code="import helion_test_missing_worker_module_xyz\n",
            filename=None,
            module_name=None,
        )

        worker = BenchmarkWorker()
        try:
            with self.assertRaisesRegex(
                CompiledFunctionLoadError,
                "ModuleNotFoundError.*helion_test_missing_worker_module_xyz",
            ):
                worker.run(BenchmarkJob(fn_spec, "unused-args.pt"), timeout=30)
        finally:
            worker.shutdown()

    def test_benchmark_job_classifies_non_import_load_failures(self) -> None:
        fn_spec = SerializedCompiledFunction(
            function_name="call",
            source_code="raise RuntimeError('generated wrapper failed')\n",
            filename=None,
            module_name=None,
        )

        with self.assertRaisesRegex(
            CompiledFunctionLoadError,
            "RuntimeError.*generated wrapper failed",
        ):
            BenchmarkJob(fn_spec, "unused-args.pt")()

    def test_source_module_exec_failure_is_classified_and_cleaned_up(self) -> None:
        origin_name = "helion_test_failing_synthetic_origin_xyz"
        sys.modules.pop(origin_name, None)
        with tempfile.TemporaryDirectory() as tmpdir:
            origin_file = Path(tmpdir) / "origin.py"
            origin_file.write_text(
                "PARTIAL = True\nraise RuntimeError('origin exec failed')\n",
                encoding="utf-8",
            )
            fn_spec = SerializedCompiledFunction(
                function_name="call",
                source_code=f"import {origin_name}\ndef call():\n    return None\n",
                filename=None,
                module_name=None,
                source_modules=[(origin_name, str(origin_file))],
            )

            with self.assertRaisesRegex(
                CompiledFunctionLoadError,
                "RuntimeError.*origin exec failed",
            ):
                BenchmarkJob(fn_spec, "unused-args.pt")()

        self.assertNotIn(origin_name, sys.modules)

    def test_serialized_compiled_function_positional_compat(self) -> None:
        """Adding ``inline_source_modules`` at the end preserves 7-arg
        positional construction."""
        fn_spec = SerializedCompiledFunction(
            "call",
            "def call():\n    return 1\n",
            None,
            None,
            "abc",
            [],
            ("_helion_call",),
        )
        self.assertEqual(fn_spec.source_hash_globals, ("_helion_call",))
        self.assertEqual(fn_spec.inline_source_modules, [])

    def test_inline_source_module_serialize_and_load(self) -> None:
        """Pure ``linecache``-backed synthetic origin modules are shipped in
        ``inline_source_modules`` and re-registered by ``_load_compiled_fn``,
        preserving unrelated ``sys.modules`` entries such as ``torch.ops``."""
        origin_name = f"helion_test_inline_origin_{uuid.uuid4().hex[:10]}"
        origin_file = f"<helion-test-inline-{origin_name}>"
        origin_src = "import math\nSCALE = 7\ndef scale(v):\n    return v * SCALE\n"
        compiled_name = f"helion_test_compiled_inline_{uuid.uuid4().hex[:10]}"
        compiled_file = f"<helion-test-compiled-{compiled_name}>"
        compiled_src = (
            "import json\n"
            f"import {origin_name} as _source_module\n"
            "def call(x):\n"
            "    return _source_module.scale(x)\n"
        )
        linecache.cache[origin_file] = (
            len(origin_src),
            None,
            origin_src.splitlines(True),
            origin_file,
        )
        linecache.cache[compiled_file] = (
            len(compiled_src),
            None,
            compiled_src.splitlines(True),
            compiled_file,
        )
        origin_mod = ModuleType(origin_name)
        origin_mod.__file__ = origin_file
        sys.modules[origin_name] = origin_mod
        compiled_mod = ModuleType(compiled_name)
        compiled_mod.__file__ = compiled_file
        sys.modules[compiled_name] = compiled_mod
        try:
            exec(
                compile(origin_src, origin_file, "exec", dont_inherit=True),
                origin_mod.__dict__,
            )
            exec(compile(compiled_src, compiled_file, "exec"), compiled_mod.__dict__)
            fn_spec = _serialize_compiled_fn(compiled_mod.call)
            self.assertEqual(fn_spec.source_modules, [])
            self.assertEqual(
                fn_spec.inline_source_modules,
                [(origin_name, origin_file, origin_src, 0)],
            )

            # Unused import of the same module ships an empty stub (zero re-exec).
            unused_name = f"helion_test_compiled_unused_{uuid.uuid4().hex[:10]}"
            unused_file = f"<helion-test-unused-{unused_name}>"
            unused_src = (
                f"import {origin_name} as _source_module\ndef call(x):\n    return x\n"
            )
            linecache.cache[unused_file] = (
                len(unused_src),
                None,
                unused_src.splitlines(True),
                unused_file,
            )
            unused_mod = ModuleType(unused_name)
            unused_mod.__file__ = unused_file
            sys.modules[unused_name] = unused_mod
            try:
                exec(compile(unused_src, unused_file, "exec"), unused_mod.__dict__)
                unused_spec = _serialize_compiled_fn(unused_mod.call)
                self.assertEqual(
                    unused_spec.inline_source_modules,
                    [(origin_name, origin_file, "", 0)],
                )
            finally:
                sys.modules.pop(unused_name, None)
                linecache.cache.pop(unused_file, None)

            # Verify stub load followed by full load upgrades cleanly in the
            # same process (long-lived worker reuse).
            saved_origin = sys.modules.pop(origin_name)
            saved_lc = linecache.cache.pop(origin_file)
            try:
                loaded_stub = _load_compiled_fn(unused_spec)
                try:
                    self.assertEqual(loaded_stub(5), 5)
                finally:
                    _unload_compiled_fn(loaded_stub)
                # A later job referencing the module WITHOUT shipping it must
                # NOT silently bind to the prior job's stub (must raise
                # ModuleNotFoundError -> CompiledFunctionLoadError).
                unshipped_spec = SerializedCompiledFunction(
                    function_name="call",
                    source_code=compiled_src,
                    filename=None,
                    module_name=None,
                )
                with self.assertRaisesRegex(
                    CompiledFunctionLoadError,
                    f"ModuleNotFoundError.*{origin_name}",
                ):
                    BenchmarkJob(unshipped_spec, "unused-args.pt")()

                # Loading a stub then loading a full spec clears the stub first
                # and leaves PyTorch's dynamic sys.modules entries intact.
                loaded_stub2 = _load_compiled_fn(unused_spec)
                try:
                    self.assertEqual(loaded_stub2(5), 5)
                finally:
                    _unload_compiled_fn(loaded_stub2)
                loaded = _load_compiled_fn(fn_spec)
                try:
                    self.assertEqual(loaded(6), 42)
                    self.assertIn(origin_file, linecache.cache)
                    self.assertIn("torch.ops", sys.modules)
                    self.assertIn("torch.classes", sys.modules)
                finally:
                    _unload_compiled_fn(loaded)
                sys.modules.pop(origin_name, None)
                linecache.cache.pop(origin_file, None)
            finally:
                sys.modules[origin_name] = saved_origin
                linecache.cache[origin_file] = saved_lc
        finally:
            sys.modules.pop(compiled_name, None)
            sys.modules.pop(origin_name, None)
            linecache.cache.pop(compiled_file, None)
            linecache.cache.pop(origin_file, None)

    def test_inline_source_module_preserves_inherited_future_annotations_flag(
        self,
    ) -> None:
        """When an inline origin module inherits ``CO_FUTURE_ANNOTATIONS`` from
        its caller without declaring it in source, the validated compiler flags
        are shipped so the worker rebuilds functions with identical ``co_flags``."""
        origin_name = f"helion_test_inh_origin_{uuid.uuid4().hex[:10]}"
        origin_file = f"<helion-test-inh-{origin_name}>"
        origin_src = "def probe():\n    return compile('v: Missing', '<p>', 'exec')\n"
        compiled_name = f"helion_test_inh_comp_{uuid.uuid4().hex[:10]}"
        compiled_file = f"<helion-test-inh-comp-{compiled_name}>"
        compiled_src = (
            f"import {origin_name} as _source_module\n"
            "def call():\n"
            "    return _source_module.probe()\n"
        )
        linecache.cache[origin_file] = (
            len(origin_src),
            None,
            origin_src.splitlines(True),
            origin_file,
        )
        linecache.cache[compiled_file] = (
            len(compiled_src),
            None,
            compiled_src.splitlines(True),
            compiled_file,
        )
        origin_mod = ModuleType(origin_name)
        origin_mod.__file__ = origin_file
        sys.modules[origin_name] = origin_mod
        compiled_mod = ModuleType(compiled_name)
        compiled_mod.__file__ = compiled_file
        sys.modules[compiled_name] = compiled_mod
        try:
            # This test file has `from __future__ import annotations`, so
            # compile(..., dont_inherit=False) inherits CO_FUTURE_ANNOTATIONS.
            exec(compile(origin_src, origin_file, "exec"), origin_mod.__dict__)
            exec(compile(compiled_src, compiled_file, "exec"), compiled_mod.__dict__)
            parent_flags = origin_mod.probe.__code__.co_flags
            self.assertTrue(parent_flags & __future__.annotations.compiler_flag)
            fn_spec = _serialize_compiled_fn(compiled_mod.call)
            self.assertEqual(
                fn_spec.inline_source_modules,
                [
                    (
                        origin_name,
                        origin_file,
                        origin_src,
                        __future__.annotations.compiler_flag,
                    )
                ],
            )
            saved_origin = sys.modules.pop(origin_name)
            saved_lc = linecache.cache.pop(origin_file)
            try:
                loaded = _load_compiled_fn(fn_spec)
                try:
                    rebuilt = sys.modules[origin_name]
                    self.assertEqual(rebuilt.probe.__code__.co_flags, parent_flags)
                    exec(loaded(), {})
                finally:
                    _unload_compiled_fn(loaded)
                sys.modules.pop(origin_name, None)
                linecache.cache.pop(origin_file, None)
            finally:
                sys.modules[origin_name] = saved_origin
                linecache.cache[origin_file] = saved_lc
        finally:
            sys.modules.pop(compiled_name, None)
            sys.modules.pop(origin_name, None)
            linecache.cache.pop(compiled_file, None)
            linecache.cache.pop(origin_file, None)

    def test_inline_source_module_refuses_mutated_injected_side_effect_and_empty(
        self,
    ) -> None:
        """Modules whose live state diverges from their ``linecache`` source,
        that have top-level calls/side effects, that have empty ``linecache``
        entries, or that are freshly importable on disk are NOT shipped as
        inline source modules, preserving in-process fallback."""

        def _rebind_f_to_g(mod: ModuleType) -> None:
            mod.f = mod.g  # type: ignore[attr-defined]

        def _mutate_defaults(mod: ModuleType) -> None:
            mod.f.__defaults__ = (9,)  # type: ignore[attr-defined]

        def _set_fn_attr(mod: ModuleType) -> None:
            mod.f.extra = 1  # type: ignore[attr-defined]

        def _replace_same_name(mod: ModuleType) -> None:
            exec(
                compile("def f(x):\n    return x * 9\n", mod.__file__ or "", "exec"),
                mod.__dict__,
            )

        def _replace_different_filename(mod: ModuleType) -> None:
            exec(
                compile(
                    "def f(x):\n    return x * 7\n",
                    "<other-inline-filename>",
                    "exec",
                ),
                mod.__dict__,
            )

        def _replace_foreign_globals(mod: ModuleType) -> None:
            ns: dict[str, object] = {"__name__": mod.__name__}
            exec(
                compile("def f(x):\n    return x * 7\n", mod.__file__ or "", "exec"),
                ns,
            )
            mod.__dict__["f"] = ns["f"]

        cases: list[tuple[str, str, object]] = [
            ("mutated", "SCALE = 7\ndef f(x):\n    return x * SCALE\n", {"SCALE": 9}),
            ("injected", "SCALE = 7\ndef f(x):\n    return x * SCALE\n", {"EXTRA": 1}),
            (
                "injected_dunder",
                "def f(x):\n    return x * __factor__\n",
                {"__factor__": 3},
            ),
            ("top_call", "VAL = abs(-3)\ndef f(x):\n    return x + VAL\n", {}),
            (
                "class_body_exec",
                "class C:\n    X = abs(-3)\ndef f(x):\n    return x + C.X\n",
                {},
            ),
            (
                "non_literal_default",
                "def f(x, d=abs(-1)):\n    return x + d\n",
                {},
            ),
            (
                "eval_annotation",
                "def f(x: abs(-1)):\n    return x\n",
                {},
            ),
            (
                "rebound_fn",
                "def f(x):\n    return x * 7\ndef g(x):\n    return x * 9\n",
                _rebind_f_to_g,
            ),
            (
                "mutated_defaults",
                "def f(x, k=7):\n    return x * k\n",
                _mutate_defaults,
            ),
            (
                "fn_attr",
                "def f(x):\n    return x\n",
                _set_fn_attr,
            ),
            (
                "same_name_replacement",
                "def f(x):\n    return x * 7\n",
                _replace_same_name,
            ),
            (
                "different_filename",
                "def f(x):\n    return x * 7\n",
                _replace_different_filename,
            ),
            (
                "foreign_globals_fn",
                "def f(x):\n    return x * 7\n",
                _replace_foreign_globals,
            ),
            ("empty_lc", "SCALE = 7\ndef f(x):\n    return x * SCALE\n", None),
        ]
        for tag, origin_src, post_mutate in cases:
            origin_name = f"helion_test_refuse_{tag}_{uuid.uuid4().hex[:8]}"
            origin_file = f"<helion-test-refuse-{origin_name}>"
            compiled_name = f"helion_test_comp_{tag}_{uuid.uuid4().hex[:8]}"
            compiled_file = f"<helion-test-comp-{compiled_name}>"
            compiled_src = (
                f"import {origin_name} as _source_module\n"
                "def call(x):\n"
                "    return _source_module.f(x)\n"
            )
            if post_mutate is None:
                # Empty linecache entry must be skipped.
                linecache.cache[origin_file] = (0, None, [], origin_file)
            else:
                linecache.cache[origin_file] = (
                    len(origin_src),
                    None,
                    origin_src.splitlines(True),
                    origin_file,
                )
            linecache.cache[compiled_file] = (
                len(compiled_src),
                None,
                compiled_src.splitlines(True),
                compiled_file,
            )
            origin_mod = ModuleType(origin_name)
            origin_mod.__file__ = origin_file
            sys.modules[origin_name] = origin_mod
            compiled_mod = ModuleType(compiled_name)
            compiled_mod.__file__ = compiled_file
            sys.modules[compiled_name] = compiled_mod
            try:
                exec(compile(origin_src, origin_file, "exec"), origin_mod.__dict__)
                if isinstance(post_mutate, dict):
                    origin_mod.__dict__.update(post_mutate)
                elif callable(post_mutate):
                    post_mutate(origin_mod)
                exec(
                    compile(compiled_src, compiled_file, "exec"), compiled_mod.__dict__
                )
                fn_spec = _serialize_compiled_fn(compiled_mod.call)
                self.assertEqual(fn_spec.inline_source_modules, [], msg=tag)
            finally:
                sys.modules.pop(compiled_name, None)
                sys.modules.pop(origin_name, None)
                linecache.cache.pop(compiled_file, None)
                linecache.cache.pop(origin_file, None)

        # A real importable module (``json``) is never shipped even if present
        # in the compiled module globals alongside a synthetic linecache entry.
        comp2 = f"helion_test_comp_imp_{uuid.uuid4().hex[:8]}"
        comp2_file = f"<helion-test-comp-{comp2}>"
        comp2_src = "import json\ndef call(x):\n    return json.dumps(x)\n"
        linecache.cache[comp2_file] = (
            len(comp2_src),
            None,
            comp2_src.splitlines(True),
            comp2_file,
        )
        comp2_mod = ModuleType(comp2)
        comp2_mod.__file__ = comp2_file
        sys.modules[comp2] = comp2_mod
        try:
            exec(compile(comp2_src, comp2_file, "exec"), comp2_mod.__dict__)
            fn_spec = _serialize_compiled_fn(comp2_mod.call)
            self.assertEqual(fn_spec.source_modules, [])
            self.assertEqual(fn_spec.inline_source_modules, [])
        finally:
            sys.modules.pop(comp2, None)
            linecache.cache.pop(comp2_file, None)

    @pytest.mark.slow
    def test_inline_source_module_loads_in_spawned_benchmark_worker(self) -> None:
        """A real spawned ``BenchmarkWorker`` resolves ``import <origin>`` for
        an in-memory ``linecache``-backed synthetic origin module."""
        origin_name = f"helion_test_spawn_inline_{uuid.uuid4().hex[:10]}"
        origin_file = f"<helion-test-spawn-inline-{origin_name}>"
        origin_src = "FACTOR = 9\ndef mul(v):\n    return v * FACTOR\n"
        fn_spec = SerializedCompiledFunction(
            function_name="call",
            source_code=(
                f"import {origin_name} as _source_module\n"
                "def call(x):\n"
                "    return _source_module.mul(x)\n"
            ),
            filename=None,
            module_name=None,
            inline_source_modules=[(origin_name, origin_file, origin_src, 0)],
        )
        worker = BenchmarkWorker(device=None)
        try:
            result = worker.run(_LoadAndCallInlineJob(fn_spec, 7), timeout=30.0)
            self.assertEqual(result, 63)
        finally:
            worker.shutdown()

    def test_inline_source_module_exec_failure_is_classified_and_cleaned_up(
        self,
    ) -> None:
        origin_name = f"helion_test_failing_inline_{uuid.uuid4().hex[:10]}"
        origin_file = f"<helion-test-failing-inline-{origin_name}>"
        sys.modules.pop(origin_name, None)
        linecache.cache.pop(origin_file, None)
        fn_spec = SerializedCompiledFunction(
            function_name="call",
            source_code=f"import {origin_name}\ndef call():\n    return None\n",
            filename=None,
            module_name=None,
            inline_source_modules=[
                (
                    origin_name,
                    origin_file,
                    "PARTIAL = True\nraise RuntimeError('inline origin exec failed')\n",
                    0,
                )
            ],
        )

        with self.assertRaisesRegex(
            CompiledFunctionLoadError,
            "RuntimeError.*inline origin exec failed",
        ):
            BenchmarkJob(fn_spec, "unused-args.pt")()

        self.assertNotIn(origin_name, sys.modules)
        self.assertNotIn(origin_file, linecache.cache)

    def test_inline_source_module_reexecutes_when_source_or_flags_change(self) -> None:
        origin_name = "_helion_test_inline_reregister_origin"
        origin_file = f"<helion-test-inline-reregister-{origin_name}>"
        sys.modules.pop(origin_name, None)
        linecache.cache.pop(origin_file, None)
        _INLINE_SOURCE_MODULES.pop(origin_name, None)

        def _spec(scale_val: int | None, flags: int = 0) -> SerializedCompiledFunction:
            inline = (
                []
                if scale_val is None
                else [
                    (
                        origin_name,
                        origin_file,
                        f"SCALE = {scale_val}\ndef scale(v):\n    return v * SCALE\n",
                        flags,
                    )
                ]
            )
            return SerializedCompiledFunction(
                function_name="call",
                source_code=(
                    f"import {origin_name} as _source_module\n"
                    "def call(x):\n"
                    "    return _source_module.scale(x)\n"
                ),
                filename=None,
                module_name=None,
                inline_source_modules=inline,
            )

        try:
            fn1 = _load_compiled_fn(_spec(7))
            self.assertEqual(fn1(2), 14)
            mod1 = sys.modules[origin_name]
            _unload_compiled_fn(fn1)

            fn2 = _load_compiled_fn(_spec(9))
            self.assertEqual(fn2(2), 18)
            mod2 = sys.modules[origin_name]
            self.assertIsNot(mod2, mod1)
            _unload_compiled_fn(fn2)

            # Re-exec also triggers on changed compile flags (verifying both new
            # module identity and updated function code flags).
            ann_flag = __future__.annotations.compiler_flag
            fn3 = _load_compiled_fn(_spec(9, flags=ann_flag))
            self.assertEqual(fn3(2), 18)
            mod3 = sys.modules[origin_name]
            self.assertIsNot(mod3, mod2)
            self.assertTrue(mod3.scale.__code__.co_flags & ann_flag)
            _unload_compiled_fn(fn3)

            # A later spec that stops shipping the inline module must drop the
            # prior registration and fail to load instead of reusing stale globals.
            with self.assertRaises(ModuleNotFoundError):
                _load_compiled_fn(_spec(None))
            self.assertNotIn(origin_name, sys.modules)
            self.assertNotIn(origin_name, _INLINE_SOURCE_MODULES)
        finally:
            sys.modules.pop(origin_name, None)
            linecache.cache.pop(origin_file, None)
            _INLINE_SOURCE_MODULES.pop(origin_name, None)

    def test_loaded_function_runs_under_the_default_dtype_of_its_compile(self) -> None:
        # ``torch.ones(n)`` in the wrapper of a candidate makes in the worker what
        # the kernel was traced with in the parent.
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)
        spec = _serialize_compiled_fn(textwrap.dedent)
        self.assertIs(spec.default_dtype, torch.float64)
        torch.set_default_dtype(torch.float32)
        spec = dataclasses.replace(
            spec,
            function_name="call",
            source_code="import torch\ndef call():\n    return torch.ones(2)\n",
        )
        fn = _load_compiled_fn(spec)
        self.addCleanup(_unload_compiled_fn, fn)
        self.assertIs(fn().dtype, torch.float64)

    def test_benchmark_job_does_not_reclassify_post_load_failure(self) -> None:
        fn_spec = SerializedCompiledFunction(
            function_name="call",
            source_code="def call():\n    raise RuntimeError('kernel execution failed')\n",
            filename=None,
            module_name=None,
        )

        with (
            patch(
                "helion.autotuner.benchmark_job.load_trusted_kernel_args",
                return_value=(),
            ),
            patch(
                "helion.autotuner.benchmark_job.do_bench",
                side_effect=lambda fn, **_kwargs: fn(),
            ),
            self.assertRaisesRegex(RuntimeError, "kernel execution failed") as raised,
        ):
            BenchmarkJob(fn_spec, "unused-args.pt")()

        self.assertNotIsInstance(raised.exception, CompiledFunctionLoadError)

    def test_benchmark_job_can_use_wall_clock_bench(self) -> None:
        fn = _ReturnValue(torch.empty(()))

        with (
            patch(
                "helion.autotuner.benchmark_job._load_compiled_fn",
                return_value=fn,
            ) as load_fn,
            patch(
                "helion.autotuner.benchmark_job.load_trusted_kernel_args",
                return_value=(),
            ) as load_args,
            patch("helion.autotuner.benchmark_job.do_bench") as event_bench,
            patch(
                "helion.autotuner.benchmark_job.do_bench_generic",
                return_value=1.25,
            ) as wall_clock_bench,
        ):
            result = BenchmarkJob(
                fn_spec=cast("SerializedCompiledFunction", object()),
                args_path="/tmp/args.pt",
                use_wall_clock=True,
            )()

        self.assertEqual(result, 1.25)
        load_fn.assert_called_once()
        load_args.assert_called_once_with("/tmp/args.pt")
        event_bench.assert_not_called()
        wall_clock_bench.assert_called_once()
        self.assertIsNone(wall_clock_bench.call_args.kwargs["fixed_repetitions"])
        self.assertIs(wall_clock_bench.call_args.kwargs["probe_long_kernel"], False)

    def test_benchmark_job_warms_the_arguments_device(self) -> None:
        # The worker warms the current device before every job; a kernel
        # whose arguments live on another device gets that one warmed too.
        fn = _ReturnValue(torch.empty(()))
        args = (3, torch.empty(1, device=torch.device("meta")), torch.ones(1))
        with (
            patch("helion.autotuner.benchmark_job._load_compiled_fn", return_value=fn),
            patch(
                "helion.autotuner.benchmark_job.load_trusted_kernel_args",
                return_value=args,
            ),
            patch("helion.autotuner.benchmark_job.do_bench_generic", return_value=1.0),
            patch("helion.autotuner.benchmark_job.steady_graph_dispatch") as warmup,
        ):
            BenchmarkJob(
                fn_spec=cast("SerializedCompiledFunction", object()),
                args_path="/tmp/args.pt",
                use_wall_clock=True,
            )()
        # No CUDA tensor among the arguments: the current device.
        warmup.assert_called_once_with(device=None)
        from helion.autotuner.benchmark_job import _cuda_device_of

        self.assertEqual(
            _cuda_device_of(
                (3, torch.empty(1, device=torch.device("meta")), [{"k": "cpu"}])
            ),
            None,
        )
        cuda_like = Mock(spec=torch.Tensor)
        cuda_like.device = torch.device("cuda", 1)
        with patch(
            "helion.autotuner.benchmark_job.tree_flatten",
            return_value=([3, cuda_like], None),
        ):
            self.assertEqual(_cuda_device_of(()), torch.device("cuda", 1))

    def test_wall_clock_fixed_repetitions_run_setup_and_measurements(self) -> None:
        invocation_count = 0

        def fn() -> None:
            nonlocal invocation_count
            invocation_count += 1

        with (
            patch("helion.autotuner.benchmarking.synchronize_device"),
            patch(
                "helion.autotuner.benchmarking._make_l2_cache_clearer",
                return_value=lambda: None,
            ),
        ):
            result = do_bench_generic(
                fn,
                warmup=1,
                rep=50,
                return_mode="median",
                fixed_repetitions=3,
            )

        self.assertEqual(invocation_count, 4)
        self.assertTrue(math.isfinite(cast("float", result)))

    def test_benchmark_job_forwards_long_kernel_probe(self) -> None:
        fn = _ReturnValue(torch.empty(()))

        with (
            patch(
                "helion.autotuner.benchmark_job._load_compiled_fn",
                return_value=fn,
            ),
            patch(
                "helion.autotuner.benchmark_job.load_trusted_kernel_args",
                return_value=(),
            ),
            patch(
                "helion.autotuner.benchmark_job.do_bench_generic",
                return_value=1.25,
            ) as wall_clock_bench,
        ):
            BenchmarkJob(
                fn_spec=cast("SerializedCompiledFunction", object()),
                args_path="/tmp/args.pt",
                use_wall_clock=True,
                probe_long_kernel=True,
            )()

        self.assertIs(wall_clock_bench.call_args.kwargs["probe_long_kernel"], True)

    def test_benchmark_job_forwards_long_kernel_probe_on_event_path(self) -> None:
        fn = _ReturnValue(torch.empty(()))

        with (
            patch(
                "helion.autotuner.benchmark_job._load_compiled_fn",
                return_value=fn,
            ),
            patch(
                "helion.autotuner.benchmark_job.load_trusted_kernel_args",
                return_value=(),
            ),
            patch(
                "helion.autotuner.benchmark_job.do_bench",
                return_value=1.25,
            ) as event_bench,
            patch("helion.autotuner.benchmark_job.do_bench_generic") as wall_bench,
        ):
            BenchmarkJob(
                fn_spec=cast("SerializedCompiledFunction", object()),
                args_path="/tmp/args.pt",
                use_wall_clock=False,
                probe_long_kernel=True,
            )()

        wall_bench.assert_not_called()
        self.assertIs(event_bench.call_args.kwargs["probe_long_kernel"], True)

    @pytest.mark.cuda
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_event_timed_long_kernel_skips_redundant_estimates(self) -> None:
        # A kernel longer than both timing windows needs only a setup launch and
        # one cache-cleared probe. The probe itself is the timing sample.
        invocation_count = 0
        sleep_cycles = int(50e6)  # tens of ms at ~GHz clocks

        def fn() -> None:
            nonlocal invocation_count
            invocation_count += 1
            torch.cuda._sleep(sleep_cycles)

        result = do_bench(
            fn,
            warmup=1,
            rep=1,
            return_mode="median",
            probe_long_kernel=True,
        )

        self.assertEqual(invocation_count, 2)
        self.assertGreater(cast("float", result), 1.0)

    def test_wall_clock_long_kernel_skips_redundant_estimates(self) -> None:
        invocation_count = 0

        def fn() -> None:
            nonlocal invocation_count
            invocation_count += 1

        with (
            patch("helion.autotuner.benchmarking.synchronize_device"),
            patch(
                "helion.autotuner.benchmarking._make_l2_cache_clearer",
                return_value=lambda: None,
            ),
            patch(
                "helion.autotuner.benchmarking.time.perf_counter",
                side_effect=(0.0, 0.1, 0.1, 0.2),
            ),
        ):
            result = do_bench_generic(
                fn,
                warmup=1,
                rep=50,
                return_mode="median",
                probe_long_kernel=True,
            )

        self.assertEqual(invocation_count, 2)
        self.assertAlmostEqual(cast("float", result), 100.0)

    def test_wall_clock_long_kernel_reuses_caller_warmup(self) -> None:
        invocation_count = 0

        def fn() -> None:
            nonlocal invocation_count
            invocation_count += 1

        with (
            patch("helion.autotuner.benchmarking.synchronize_device"),
            patch(
                "helion.autotuner.benchmarking._make_l2_cache_clearer",
                return_value=lambda: None,
            ),
            patch(
                "helion.autotuner.benchmarking.time.perf_counter",
                side_effect=(0.0, 0.1),
            ),
        ):
            result = do_bench_generic(
                fn,
                warmup=1,
                rep=50,
                return_mode="median",
                probe_long_kernel=True,
                pre_warmed=True,
            )

        self.assertEqual(invocation_count, 1)
        self.assertAlmostEqual(cast("float", result), 100.0)

    def test_wall_clock_default_does_not_enable_long_kernel_probe(self) -> None:
        invocation_count = 0

        def fn() -> None:
            nonlocal invocation_count
            invocation_count += 1

        with (
            patch("helion.autotuner.benchmarking.synchronize_device"),
            patch(
                "helion.autotuner.benchmarking._make_l2_cache_clearer",
                return_value=lambda: None,
            ),
            patch(
                "helion.autotuner.benchmarking.time.perf_counter",
                side_effect=(0.0, 0.1, 0.1, 0.2, 0.2, 0.3),
            ),
        ):
            result = do_bench_generic(
                fn,
                warmup=1,
                rep=50,
                return_mode="median",
            )

        self.assertEqual(invocation_count, 9)
        self.assertAlmostEqual(cast("float", result), 100.0)

    def test_wall_clock_short_kernel_keeps_five_call_estimate(self) -> None:
        invocation_count = 0

        def fn() -> None:
            nonlocal invocation_count
            invocation_count += 1

        clock = (
            0.0,
            0.001,
            0.001,
            0.005,
            0.005,
            0.006,
            0.006,
            0.007,
            0.007,
            0.008,
        )
        with (
            patch("helion.autotuner.benchmarking.synchronize_device"),
            patch(
                "helion.autotuner.benchmarking._make_l2_cache_clearer",
                return_value=lambda: None,
            ),
            patch(
                "helion.autotuner.benchmarking.time.perf_counter",
                side_effect=clock,
            ),
        ):
            result = do_bench_generic(
                fn,
                warmup=1,
                rep=3,
                return_mode="median",
                probe_long_kernel=True,
            )

        self.assertEqual(invocation_count, 10)
        self.assertAlmostEqual(cast("float", result), 1.0)

    def test_event_benchmark_keeps_five_call_estimate(self) -> None:
        invocation_count = 0
        elapsed_times = [5.0, 1.0, 1.0, 1.0]

        def fn() -> None:
            nonlocal invocation_count
            invocation_count += 1

        with _scripted_event_timer(elapsed_times):
            result = do_bench(fn, warmup=1, rep=3, return_mode="median")

        self.assertEqual(invocation_count, 10)
        self.assertAlmostEqual(cast("float", result), 1.0)

    def test_event_probe_is_taken_again_after_a_device_allocation(self) -> None:
        """A benchmark worker's first candidates: the probe's call waits
        97 ms on the host for the allocator to take its output's block from
        the device. The probe is launched again and is no sample: the kernel
        takes 1 ms and is timed over its window."""
        invocation_count = 0

        def fn() -> None:
            nonlocal invocation_count
            invocation_count += 1

        # the probe, the probe again, the estimate's other four launches and
        # the window's samples
        elapsed_times = [98.0, 1.0, 4.0, *[1.0] * 50]
        # read around the probe, during which the allocator took 1 GB, and
        # around the four launches
        taken = Mock(side_effect=[0, 1 << 30, 1 << 30, 1 << 30])
        with (
            _scripted_event_timer(elapsed_times),
            patch("helion.autotuner.benchmarking._bytes_taken_from_device", taken),
        ):
            result = do_bench(
                fn,
                warmup=1,
                rep=50,
                return_mode="median",
                probe_long_kernel=True,
                pre_warmed=True,
            )

        self.assertAlmostEqual(cast("float", result), 1.0)
        self.assertEqual(elapsed_times, [])
        # two probes, four launches, one warm-up call and fifty samples
        self.assertEqual(invocation_count, 2 + 4 + 1 + 50)

    def test_event_probe_of_a_long_kernel_is_its_sample(self) -> None:
        """A launch longer than the windows is its own sample: the first one
        where the allocator held the call's blocks, the one after it where
        the allocator took memory from the device during the first."""
        for allocated, launches in ((0, 1), (1 << 30, 2)):
            with self.subTest(allocated=allocated):
                fn = Mock()
                elapsed_times = [150.0, 98.0][-launches:]
                with (
                    _scripted_event_timer(elapsed_times),
                    patch(
                        "helion.autotuner.benchmarking._bytes_taken_from_device",
                        Mock(side_effect=[0, allocated]),
                    ),
                ):
                    result = do_bench(
                        fn,
                        warmup=1,
                        rep=50,
                        return_mode="median",
                        probe_long_kernel=True,
                        pre_warmed=True,
                    )

                self.assertAlmostEqual(cast("float", result), 98.0)
                self.assertEqual(fn.call_count, launches)

    def test_event_estimate_is_taken_again_after_a_device_allocation(self) -> None:
        """Without the probe: five launches that waited 100 ms for the
        allocator would read 21 ms a launch and leave the window one sample.
        They are taken again and the window has its three."""
        invocation_count = 0

        def fn() -> None:
            nonlocal invocation_count
            invocation_count += 1

        elapsed_times = [105.0, 5.0, 1.0, 1.0, 1.0]
        with (
            _scripted_event_timer(elapsed_times),
            patch(
                "helion.autotuner.benchmarking._bytes_taken_from_device",
                Mock(side_effect=[0, 1 << 30]),
            ),
        ):
            result = do_bench(fn, warmup=1, rep=3, return_mode="median")

        self.assertAlmostEqual(cast("float", result), 1.0)
        self.assertEqual(elapsed_times, [])
        # the setup call, the five launches twice, one warm-up call and
        # three samples
        self.assertEqual(invocation_count, 1 + 5 + 5 + 1 + 3)

    def test_ranks_take_the_probe_again_together(self) -> None:
        """The ranks of a process group launch in lockstep: where a peer's
        allocator took memory from the device during the probe, a rank whose
        own allocator held its blocks launches again with it."""
        fn = Mock()
        elapsed_times = [98.0, 1.0, 4.0, 1.0, 1.0, 1.0]
        with (
            _scripted_event_timer(elapsed_times),
            patch(
                "helion.autotuner.benchmarking._bytes_taken_from_device",
                return_value=0,
            ),
            patch(
                "helion.autotuner.benchmarking.all_ranks_agree",
                side_effect=[False, True],
            ) as settled,
        ):
            result = do_bench(
                fn,
                warmup=1,
                rep=3,
                return_mode="median",
                probe_long_kernel=True,
                pre_warmed=True,
                process_group_name="workers",
            )

        self.assertEqual(settled.call_args_list, [call(True, "workers")] * 2)
        self.assertAlmostEqual(cast("float", result), 1.0)
        # two probes, four launches, one warm-up call and three samples
        self.assertEqual(fn.call_count, 2 + 4 + 1 + 3)

    def test_timer_reads_only_aggregate_allocator_counters(self) -> None:
        """Read current and cumulative bytes without expanding per-pool statistics."""
        stats = {
            "allocated_bytes": {"all": {"current": 13, "allocated": 29}},
            "reserved_bytes": {"all": {"current": 31, "allocated": 47}},
        }
        with (
            patch("torch.cuda.is_initialized", return_value=True),
            patch("torch.cuda.get_allocator_backend", return_value="native"),
            patch("torch.cuda.memory_stats", side_effect=AssertionError),
            patch("torch.cuda.memory_stats_as_nested_dict", return_value=stats),
        ):
            self.assertEqual(_allocated_bytes(), (13, 29))
            self.assertEqual(_bytes_taken_from_device(), 47)

    def test_bytes_taken_from_device_ask_the_native_allocator_only(self) -> None:
        """CUDA before it is initialized has no count, and neither has
        another allocator, which is not asked for its statistics: a
        pluggable one raises."""
        unsupported = RuntimeError(
            "CUDAPluggableAllocator does not yet support getDeviceStats."
        )
        for initialized, backend in (
            (False, "native"),
            (True, "pluggable"),
            (True, "cudaMallocAsync"),
        ):
            with (
                self.subTest(initialized=initialized, backend=backend),
                patch("torch.cuda.is_initialized", return_value=initialized),
                patch(
                    "torch.cuda.get_allocator_backend", return_value=backend
                ) as asked,
                patch(
                    "torch.cuda.memory_stats_as_nested_dict", side_effect=unsupported
                ) as stats,
            ):
                self.assertEqual(_bytes_taken_from_device(), 0)
                stats.assert_not_called()
                # (a build without CUDA has no backend to ask)
                self.assertEqual(asked.called, initialized)
        with (
            patch("torch.cuda.is_initialized", return_value=True),
            patch("torch.cuda.get_allocator_backend", return_value="native"),
            patch(
                "torch.cuda.memory_stats_as_nested_dict",
                return_value={"reserved_bytes": {"all": {"allocated": 1 << 30}}},
            ),
        ):
            self.assertEqual(_bytes_taken_from_device(), 1 << 30)

    def test_event_benchmark_under_another_allocator_launches_once(self) -> None:
        """Under an allocator without the count the timer launches what it
        always launched, and asks that allocator nothing."""
        fn = Mock()
        elapsed_times = [5.0, 1.0, 1.0, 1.0]
        with (
            _scripted_event_timer(elapsed_times),
            patch("torch.cuda.is_initialized", return_value=True),
            patch("torch.cuda.get_allocator_backend", return_value="pluggable"),
            patch(
                "torch.cuda.memory_stats_as_nested_dict", side_effect=RuntimeError
            ) as stats,
        ):
            result = do_bench(fn, warmup=1, rep=3, return_mode="median")

        stats.assert_not_called()
        self.assertAlmostEqual(cast("float", result), 1.0)
        # the setup call, five launches, one warm-up call and three samples
        self.assertEqual(fn.call_count, 1 + 5 + 1 + 3)

    @pytest.mark.cuda
    @unittest.skipUnless(_HAS_CACHING_ALLOCATOR, "requires PyTorch's CUDA allocator")
    def test_bytes_taken_from_device_rise_with_a_new_segment_only(self) -> None:
        # In a pool of its own, whose blocks no other test left or takes.
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            before = _bytes_taken_from_device()
            block = torch.empty(32 << 20, dtype=torch.uint8, device=DEVICE)
            taken = _bytes_taken_from_device()
            self.assertGreaterEqual(taken - before, 32 << 20)
            del block
            # served by the block just given back
            again = torch.empty(32 << 20, dtype=torch.uint8, device=DEVICE)
            self.assertEqual(_bytes_taken_from_device(), taken)
            self.assertEqual(again.numel(), 32 << 20)

    @pytest.mark.cuda
    @unittest.skipUnless(_HAS_CACHING_ALLOCATOR, "requires PyTorch's CUDA allocator")
    def test_event_probe_is_taken_again_when_its_call_allocates(self) -> None:
        """A benchmark worker's candidate on the caching allocator: the flush
        buffer, taken after the setup call, takes the block that call's
        output gave back, so the probe's call takes a block from the device,
        and the probe is launched again."""
        invocation_count = 0

        def block() -> torch.Tensor:
            return torch.empty(64 << 20, dtype=torch.uint8, device=DEVICE)

        def fn() -> None:
            nonlocal invocation_count
            invocation_count += 1
            block()  # the kernel's output

        # the probe (which waited for the device), the probe again, the
        # estimate's other four launches and the window's samples
        elapsed_times = [98.0, 1.0, 4.0, *[1.0] * 50]
        # In a pool of its own, whose blocks no other test left or takes. The
        # flush buffer is as large as the output, so that it takes the
        # output's block whole whatever the allocator's rule for cutting one.
        pool = torch.cuda.MemPool()
        with (
            torch.cuda.use_mem_pool(pool),
            _scripted_event_timer(elapsed_times, block),
        ):
            fn()  # the worker's setup call
            result = do_bench(
                fn,
                warmup=1,
                rep=50,
                return_mode="median",
                probe_long_kernel=True,
                pre_warmed=True,
                l2_flush_mode="call",
            )

        self.assertAlmostEqual(cast("float", result), 1.0)
        self.assertEqual(elapsed_times, [])
        self.assertEqual(invocation_count, 1 + 2 + 4 + 1 + 50)

    def test_long_kernel_branch_uses_synchronized_probe(self) -> None:
        run_batch = Mock(return_value=0.1)

        with patch(
            "helion.autotuner.benchmarking.sync_object", return_value=100.0
        ) as sync:
            estimate_ms, n_warmup, probe_is_sample = _estimate_runtime_and_warmup(
                run_batch,
                warmup=1,
                rep=50,
                process_group_name="workers",
            )

        run_batch.assert_called_once_with(1)
        sync.assert_called_once_with(0.1, process_group_name="workers")
        self.assertEqual(estimate_ms, 100.0)
        self.assertEqual(n_warmup, 0)
        self.assertTrue(probe_is_sample)

    def test_benchmark_job_forwards_fixed_repetitions(self) -> None:
        fn = _ReturnValue(torch.empty(()))

        with (
            patch(
                "helion.autotuner.benchmark_job._load_compiled_fn",
                return_value=fn,
            ),
            patch(
                "helion.autotuner.benchmark_job.load_trusted_kernel_args",
                return_value=(),
            ),
            patch(
                "helion.autotuner.benchmark_job.do_bench_generic",
                return_value=1.25,
            ) as wall_clock_bench,
        ):
            result = BenchmarkJob(
                fn_spec=cast("SerializedCompiledFunction", object()),
                args_path="/tmp/args.pt",
                use_wall_clock=True,
                fixed_repetitions=1,
            )()

        self.assertEqual(result, 1.25)
        self.assertEqual(wall_clock_bench.call_args.kwargs["fixed_repetitions"], 1)

    def test_benchmark_job_unloads_module_after_failure(self) -> None:
        fn = _ReturnValue(torch.empty(()))

        with (
            patch(
                "helion.autotuner.benchmark_job._load_compiled_fn",
                return_value=fn,
            ),
            patch(
                "helion.autotuner.benchmark_job.load_trusted_kernel_args",
                return_value=(),
            ),
            patch(
                "helion.autotuner.benchmark_job.do_bench",
                side_effect=RuntimeError("benchmark failed"),
            ),
            patch("helion.autotuner.benchmark_job._unload_compiled_fn") as unload_fn,
            self.assertRaisesRegex(RuntimeError, "benchmark failed"),
        ):
            BenchmarkJob(
                fn_spec=cast("SerializedCompiledFunction", object()),
                args_path="/tmp/args.pt",
            )()

        unload_fn.assert_called_once_with(fn)

    def test_accuracy_check_job_passes(self) -> None:
        fn = _ReturnValue(torch.tensor([1.0]))

        with tempfile.TemporaryDirectory() as tmpdir:
            args_path = Path(tmpdir) / "args.pt"
            baseline_path = Path(tmpdir) / "baseline.pt"
            torch.save((), args_path)
            torch.save(torch.tensor([1.0]), baseline_path)

            with patch(
                "helion.autotuner.benchmark_job._load_compiled_fn",
                return_value=fn,
            ):
                result = AccuracyCheckJob(
                    fn_spec=cast("SerializedCompiledFunction", object()),
                    args_path=str(args_path),
                    baseline_path=str(baseline_path),
                    atol=0.0,
                    rtol=0.0,
                )()

        self.assertTrue(result.ok)
        self.assertEqual(result.message, "")

    def test_accuracy_check_job_reports_mismatch(self) -> None:
        fn = _ReturnValue(torch.tensor([2.0]))

        with tempfile.TemporaryDirectory() as tmpdir:
            args_path = Path(tmpdir) / "args.pt"
            baseline_path = Path(tmpdir) / "baseline.pt"
            torch.save((), args_path)
            torch.save(torch.tensor([1.0]), baseline_path)

            with patch(
                "helion.autotuner.benchmark_job._load_compiled_fn",
                return_value=fn,
            ):
                result = AccuracyCheckJob(
                    fn_spec=cast("SerializedCompiledFunction", object()),
                    args_path=str(args_path),
                    baseline_path=str(baseline_path),
                    atol=0.0,
                    rtol=0.0,
                )()

        self.assertFalse(result.ok)
        self.assertIn("Tensor-likes are not equal", result.message)

    @pytest.mark.cuda
    @unittest.skipIf(torch.cuda.device_count() < 2, "needs two CUDA devices")
    def test_accuracy_check_job_runs_on_the_arguments_device(self) -> None:
        # The worker's current device is cuda:0. A candidate whose arguments
        # are on cuda:1 runs on cuda:1, where its kernel finds them: on cuda:0
        # every candidate's kernel faulted (an illegal memory access).
        devices = []

        def fn(x: torch.Tensor) -> torch.Tensor:
            devices.append(torch.cuda.current_device())
            return x + 1

        x = torch.ones(4, device=torch.device(DEVICE.type, 1))
        with tempfile.TemporaryDirectory() as tmpdir:
            args_path = Path(tmpdir) / "args.pt"
            baseline_path = Path(tmpdir) / "baseline.pt"
            torch.save((x,), args_path)
            torch.save(x + 1, baseline_path)

            with patch(
                "helion.autotuner.benchmark_job._load_compiled_fn",
                return_value=fn,
            ):
                result = AccuracyCheckJob(
                    fn_spec=cast("SerializedCompiledFunction", object()),
                    args_path=str(args_path),
                    baseline_path=str(baseline_path),
                    atol=0.0,
                    rtol=0.0,
                )()

        self.assertTrue(result.ok, result.message)
        self.assertEqual(devices, [1])

    def test_accuracy_check_job_reports_shape_mismatch(self) -> None:
        fn = _ReturnValue(torch.zeros(2, 3))

        with tempfile.TemporaryDirectory() as tmpdir:
            args_path = Path(tmpdir) / "args.pt"
            baseline_path = Path(tmpdir) / "baseline.pt"
            torch.save((), args_path)
            torch.save(torch.zeros(3, 2), baseline_path)

            with patch(
                "helion.autotuner.benchmark_job._load_compiled_fn",
                return_value=fn,
            ):
                result = AccuracyCheckJob(
                    fn_spec=cast("SerializedCompiledFunction", object()),
                    args_path=str(args_path),
                    baseline_path=str(baseline_path),
                    atol=0.0,
                    rtol=0.0,
                )()

        self.assertFalse(result.ok)
        self.assertIn("Tensor shape mismatch", result.message)

    def test_accuracy_check_job_reports_tensor_leaf_type_mismatch(self) -> None:
        fn = _ReturnValue(torch.tensor([1.0]))

        with tempfile.TemporaryDirectory() as tmpdir:
            args_path = Path(tmpdir) / "args.pt"
            baseline_path = Path(tmpdir) / "baseline.pt"
            torch.save((), args_path)
            torch.save(1.0, baseline_path)

            with patch(
                "helion.autotuner.benchmark_job._load_compiled_fn",
                return_value=fn,
            ):
                result = AccuracyCheckJob(
                    fn_spec=cast("SerializedCompiledFunction", object()),
                    args_path=str(args_path),
                    baseline_path=str(baseline_path),
                    atol=0.0,
                    rtol=0.0,
                )()

        self.assertFalse(result.ok)
        self.assertIn("Output leaf type mismatch", result.message)

    def test_subprocess_accuracy_check_uses_benchmark_timeout(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(
            autotune_compile_timeout=3,
            autotune_benchmark_timeout=17,
        )
        provider.mutated_arg_indices = []
        provider._precompile_baseline_post_args_path = None
        provider._precompile_args_path = "/tmp/args.pt"
        provider._precompile_baseline_path = "/tmp/baseline.pt"
        provider._effective_atol = 0.0
        provider._effective_rtol = 0.0
        provider._scale_atol = True
        provider._benchmark_worker = Mock()
        provider._benchmark_worker.run.return_value = Mock(ok=True)
        provider._subprocess_accuracy_check_enabled = lambda: True

        with patch(
            "helion.autotuner.benchmark_provider._serialize_compiled_fn",
            return_value=cast("SerializedCompiledFunction", object()),
        ):
            provider._run_subprocess_accuracy_check_job(
                cast("CompiledConfig", object())
            )

        provider._benchmark_worker.run.assert_called_once()
        _, kwargs = provider._benchmark_worker.run.call_args
        self.assertEqual(kwargs["timeout"], 17.0)

    @pytest.mark.cpu_only
    def test_accuracy_wrapper_load_failure_falls_back_and_disables_worker(
        self,
    ) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(autotune_benchmark_timeout=17)
        provider.mutated_arg_indices = []
        provider._precompile_baseline_post_args_path = None
        provider._precompile_args_path = "/tmp/args.pt"
        provider._precompile_baseline_path = "/tmp/baseline.pt"
        provider._effective_atol = 0.0
        provider._effective_rtol = 0.0
        provider._scale_atol = False
        provider.log = Mock()
        worker = Mock()
        provider._benchmark_worker = worker
        provider._subprocess_wrapper_unloadable = False
        provider._subprocess_accuracy_check_enabled = lambda: True
        worker.run.side_effect = CompiledFunctionLoadError("origin exec failed")

        with patch(
            "helion.autotuner.benchmark_provider._serialize_compiled_fn",
            return_value=cast("SerializedCompiledFunction", object()),
        ):
            result = provider._run_subprocess_accuracy_check_job(
                cast("CompiledConfig", object())
            )

        self.assertIsNone(result)
        self.assertTrue(provider._subprocess_wrapper_unloadable)
        worker.shutdown.assert_called_once()
        self.assertIsNone(provider._benchmark_worker)

    def test_benchmark_timeout_has_worker_metric_and_status(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=None
        )
        provider.log = Mock()
        provider._autotune_metrics = AutotuneMetrics()
        provider._worker_failure_config_ids = []

        with patch.object(
            provider,
            "_run_subprocess_benchmark_job",
            side_effect=BenchmarkTimeout("timed out"),
        ) as run_job:
            result = provider._benchmark_function_subprocess(
                Config(), cast("CompiledConfig", object())
            )

        self.assertEqual(result, math.inf)
        self.assertEqual(provider._last_benchmark_failure_status, "timeout")
        self.assertEqual(provider._autotune_metrics.num_worker_failures, 1)
        self.assertEqual(provider._autotune_metrics.num_compile_failures, 0)
        run_job.assert_called_once()

    def test_unkillable_worker_aborts_subprocess_benchmark(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=None
        )
        provider.log = Mock()
        provider._autotune_metrics = AutotuneMetrics()
        provider._worker_failure_config_ids = []
        provider._compile_failure_config_ids = []

        for failure in (
            BenchmarkWorkerUnkillable("worker remained alive"),
            _PrecompileWorkerUnkillable("compiler remained alive"),
        ):
            with self.subTest(failure=type(failure)):
                with (
                    patch.object(
                        provider, "_run_subprocess_benchmark_job", side_effect=failure
                    ),
                    self.assertRaisesRegex(type(failure), "remained alive") as caught,
                ):
                    provider._benchmark_function_subprocess(
                        Config(), cast("CompiledConfig", object())
                    )
                self.assertIs(caught.exception, failure)

        self.assertEqual(provider._autotune_metrics.num_worker_failures, 0)
        self.assertEqual(provider._autotune_metrics.num_compile_failures, 0)

    def test_unkillable_worker_aborts_subprocess_accuracy_check(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(autotune_accuracy_check=True)
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=None
        )
        provider.log = Mock()
        provider._autotune_metrics = AutotuneMetrics()
        provider._worker_failure_config_ids = []

        with (
            patch.object(provider, "_run_subprocess_benchmark_job", return_value=1.0),
            patch.object(
                provider,
                "_run_subprocess_accuracy_check_job",
                side_effect=BenchmarkWorkerUnkillable("worker remained alive"),
            ),
            self.assertRaisesRegex(BenchmarkWorkerUnkillable, "remained alive"),
        ):
            provider._benchmark_function_subprocess(
                Config(), cast("CompiledConfig", object())
            )

        self.assertEqual(provider._autotune_metrics.num_worker_failures, 0)

    def test_unkillable_worker_is_not_skippable_for_multi_shape(self) -> None:
        child = SimpleNamespace(
            config_spec=SimpleNamespace(backend=None),
            settings=SimpleNamespace(autotune_ignore_errors=True),
        )

        self.assertFalse(
            MultiShapeBenchmarkProvider._is_skippable_child_failure(
                cast("LocalBenchmarkProvider", child),
                BenchmarkWorkerUnkillable("worker remained alive"),
            )
        )
        self.assertFalse(
            MultiShapeBenchmarkProvider._is_skippable_child_failure(
                cast("LocalBenchmarkProvider", child),
                _PrecompileWorkerUnkillable("compiler remained alive"),
            )
        )

    def test_compiler_seed_timeout_retries_with_three_repetitions(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(autotune_accuracy_check=False)
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=3
        )
        provider.log = Mock()
        provider._autotune_metrics = AutotuneMetrics()
        fn = cast("CompiledConfig", object())
        config = Config()
        provider.set_compiler_seed_configs([config])

        with patch.object(
            provider,
            "_run_subprocess_benchmark_job",
            side_effect=(BenchmarkTimeout("timed out"), 2.75),
        ) as run_job:
            result = provider._benchmark_function_subprocess(config, fn)

        self.assertEqual(result, 2.75)
        self.assertEqual(
            run_job.call_args_list,
            [
                unittest.mock.call(fn, warmup=1, rep=50, candidate=True),
                unittest.mock.call(
                    fn,
                    warmup=1,
                    rep=50,
                    fixed_repetitions=3,
                    candidate=True,
                ),
            ],
        )
        self.assertEqual(provider._autotune_metrics.num_worker_failures, 0)

    def test_compiler_seed_timeout_retry_is_bounded_per_seed(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(autotune_accuracy_check=False)
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=3
        )
        provider.log = Mock()
        provider._autotune_metrics = AutotuneMetrics()
        provider._worker_failure_config_ids = []
        provider.budget_exceeded_fn = Mock(return_value=False)
        first = Config(num_warps=4)
        second = Config(num_warps=8)
        provider.set_compiler_seed_configs([first, second])
        fn = cast("CompiledConfig", object())

        with patch.object(
            provider,
            "_run_subprocess_benchmark_job",
            side_effect=(
                BenchmarkTimeout("first timeout"),
                2.75,
                BenchmarkTimeout("second timeout"),
                3.25,
            ),
        ) as run_job:
            first_result = provider._benchmark_function_subprocess(first, fn)
            second_result = provider._benchmark_function_subprocess(second, fn)

        self.assertEqual(first_result, 2.75)
        self.assertEqual(second_result, 3.25)
        self.assertEqual(run_job.call_count, 4)
        self.assertEqual(provider.budget_exceeded_fn.call_count, 2)
        self.assertEqual(provider._autotune_metrics.num_worker_failures, 0)

    def test_compiler_seed_timeout_retry_is_shared_by_source_aliases(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(autotune_accuracy_check=False)
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=3
        )
        provider.log = Mock()
        provider._autotune_metrics = AutotuneMetrics()
        provider._worker_failure_config_ids = []
        provider.budget_exceeded_fn = Mock(return_value=False)
        first = Config(num_warps=4)
        second = Config(num_warps=8)
        provider.set_compiler_seed_configs([first, second])
        fn = cast("CompiledConfig", object())

        with patch.object(
            provider,
            "_run_subprocess_benchmark_job",
            side_effect=(
                BenchmarkTimeout("first timeout"),
                2.75,
                BenchmarkTimeout("alias timeout"),
            ),
        ) as run_job:
            first_result = provider._benchmark_function_subprocess(
                first, fn, effective_source_hash="shared"
            )
            second_result = provider._benchmark_function_subprocess(
                second, fn, effective_source_hash="shared"
            )

        self.assertEqual(first_result, 2.75)
        self.assertEqual(second_result, math.inf)
        self.assertEqual(run_job.call_count, 3)
        provider.budget_exceeded_fn.assert_called_once_with()
        self.assertEqual(provider._autotune_metrics.num_worker_failures, 1)

    def test_compiler_seed_retry_timeout_is_one_worker_failure(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=3
        )
        provider.log = Mock()
        provider._autotune_metrics = AutotuneMetrics()
        provider._worker_failure_config_ids = []
        config = Config()
        provider.set_compiler_seed_configs([config])

        with patch.object(
            provider,
            "_run_subprocess_benchmark_job",
            side_effect=(
                BenchmarkTimeout("first timeout"),
                BenchmarkTimeout("retry timeout"),
            ),
        ) as run_job:
            result = provider._benchmark_function_subprocess(
                config,
                cast("CompiledConfig", object()),
            )

        self.assertEqual(result, math.inf)
        self.assertEqual(run_job.call_count, 2)
        self.assertEqual(provider._last_benchmark_failure_status, "timeout")
        self.assertEqual(provider._autotune_metrics.num_worker_failures, 1)
        self.assertEqual(provider._autotune_metrics.num_compile_failures, 0)

    def test_compiler_seed_timeout_does_not_retry_after_budget(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=3
        )
        provider.log = Mock()
        provider._autotune_metrics = AutotuneMetrics()
        provider._worker_failure_config_ids = []
        provider.budget_exceeded_fn = Mock(return_value=True)
        config = Config()
        provider.set_compiler_seed_configs([config])

        with patch.object(
            provider,
            "_run_subprocess_benchmark_job",
            side_effect=BenchmarkTimeout("timed out"),
        ) as run_job:
            result = provider._benchmark_function_subprocess(
                config,
                cast("CompiledConfig", object()),
            )

        self.assertEqual(result, math.inf)
        run_job.assert_called_once()
        provider.budget_exceeded_fn.assert_called_once_with()
        self.assertEqual(provider._last_benchmark_failure_status, "timeout")

    def test_disabled_compiler_seed_timeout_retry_does_not_run(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=None
        )
        provider.log = Mock()
        provider._autotune_metrics = AutotuneMetrics()
        provider._worker_failure_config_ids = []
        config = Config()
        provider.set_compiler_seed_configs([config])

        with patch.object(
            provider,
            "_run_subprocess_benchmark_job",
            side_effect=BenchmarkTimeout("timed out"),
        ) as run_job:
            result = provider._benchmark_function_subprocess(
                config,
                cast("CompiledConfig", object()),
            )

        self.assertEqual(result, math.inf)
        run_job.assert_called_once()
        self.assertEqual(provider._last_benchmark_failure_status, "timeout")

    def test_benchmark_worker_death_has_error_status(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=None
        )
        provider.log = Mock()
        provider._autotune_metrics = AutotuneMetrics()
        provider._worker_failure_config_ids = []

        with patch.object(
            provider,
            "_run_subprocess_benchmark_job",
            side_effect=BenchmarkWorkerDied("worker exited"),
        ) as run_job:
            result = provider._benchmark_function_subprocess(
                Config(), cast("CompiledConfig", object())
            )

        self.assertEqual(result, math.inf)
        self.assertEqual(provider._last_benchmark_failure_status, "error")
        self.assertEqual(provider._autotune_metrics.num_worker_failures, 1)
        self.assertEqual(provider._autotune_metrics.num_compile_failures, 0)
        run_job.assert_called_once()

    @pytest.mark.cpu_only
    def test_wrapper_load_failure_falls_back_and_disables_worker(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                name="cute",
                get_do_bench=lambda: None,
                prefers_wall_clock_bench=lambda: True,
                probe_long_autotune_kernels=lambda _config_spec: False,
            ),
            cute_flash_search_enabled=False,
        )
        provider.settings = Settings(autotune_benchmark_subprocess=True)
        provider.log = Mock()
        provider.kernel = SimpleNamespace(supports_subprocess_benchmark=lambda: True)
        provider.mutated_arg_indices = []
        provider._args_unpicklable = False
        provider._precompile_args_path = "args.pt"
        worker = Mock()
        provider._benchmark_worker = worker
        provider._compiler_seed_configs = set()
        provider._compiler_seed_source_hashes = set()
        provider._subprocess_wrapper_unloadable = False
        worker.run.side_effect = CompiledFunctionLoadError("missing source module")

        with patch(
            "helion.autotuner.benchmark_provider._serialize_compiled_fn",
            return_value=cast("SerializedCompiledFunction", object()),
        ):
            first = provider._run_subprocess_benchmark_job(
                cast("CompiledConfig", object()), warmup=1, rep=50
            )
            second = provider._run_subprocess_benchmark_job(
                cast("CompiledConfig", object()), warmup=1, rep=50
            )

        self.assertIsNone(first)
        self.assertIsNone(second)
        self.assertTrue(provider._subprocess_wrapper_unloadable)
        self.assertFalse(provider._subprocess_benchmark_enabled())
        provider.log.debug.assert_called_once()
        worker.run.assert_called_once()
        worker.shutdown.assert_called_once()
        self.assertIsNone(provider._benchmark_worker)

    def test_fixed_repetition_job_uses_existing_benchmark_timeout(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(autotune_benchmark_timeout=17)
        provider.mutated_arg_indices = []
        provider.config_spec = SimpleNamespace(cute_flash_search_enabled=True)
        provider._precompile_args_path = "/tmp/args.pt"
        provider._benchmark_worker = Mock()
        provider._benchmark_worker.run.return_value = 1.25
        provider._subprocess_benchmark_uses_wall_clock = lambda: True

        with patch(
            "helion.autotuner.benchmark_provider._serialize_compiled_fn",
            return_value=cast("SerializedCompiledFunction", object()),
        ):
            result = provider._run_subprocess_benchmark_job(
                cast("CompiledConfig", object()),
                warmup=1,
                rep=50,
                fixed_repetitions=3,
            )

        self.assertEqual(result, 1.25)
        provider._benchmark_worker.run.assert_called_once()
        job = provider._benchmark_worker.run.call_args.args[0]
        self.assertEqual(job.fixed_repetitions, 3)
        self.assertTrue(job.probe_long_kernel)
        self.assertEqual(provider._benchmark_worker.run.call_args.kwargs["timeout"], 17)

    @staticmethod
    def _job_recording_provider() -> LocalBenchmarkProvider:
        """A provider whose worker is a mock: ``run`` records the job."""
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(autotune_benchmark_timeout=17)
        provider.mutated_arg_indices = []
        provider.config_spec = SimpleNamespace(cute_flash_search_enabled=True)
        provider._precompile_args_path = "/tmp/args.pt"
        provider._benchmark_worker = Mock()
        provider._benchmark_worker.run.return_value = 1.25
        provider._subprocess_benchmark_uses_wall_clock = lambda: False
        provider._subprocess_benchmark_enabled = lambda: True
        return provider

    @staticmethod
    def _retiming_search(
        provider: LocalBenchmarkProvider, *, collapse: bool = False
    ) -> PopulationBasedSearch:
        """A bare search that re-times members through ``provider``'s worker
        and reads its candidates on the timer the provider's jobs follow;
        with ``collapse`` its backend drops the source aliases its provider
        reports."""
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0,
        )
        search = PopulationBasedSearch.__new__(PopulationBasedSearch)
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 0.012
        search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
        search.config_spec = SimpleNamespace(
            backend=SimpleNamespace(
                collapses_generated_source_aliases=lambda config_spec: collapse
            )
        )
        provider.settles_source_aliases = lambda: collapse
        search.benchmark_provider = provider
        search.population = []
        search.traces_candidates = provider.trace_search_candidates
        return search

    @staticmethod
    def _two_members() -> list[PopulationMember]:
        return [
            PopulationMember(lambda: None, [perf], (), helion.Config())
            for perf in (0.012, 0.013)
        ]

    @pytest.mark.cpu_only
    def test_search_jobs_follow_the_searchs_timer(self) -> None:
        """A candidate or re-timing of the search (no regime named) is
        traced once the search settled on the trace timer
        (``trace_search_candidates``); the final selection's windows, which
        name their regime, and every job of a search on the event timer are
        not."""
        provider = self._job_recording_provider()

        def job(**kwargs: object) -> BenchmarkJob:
            with patch(
                "helion.autotuner.benchmark_provider._serialize_compiled_fn",
                return_value=cast("SerializedCompiledFunction", object()),
            ):
                provider._run_subprocess_benchmark_job(
                    cast("CompiledConfig", object()),
                    warmup=1,
                    rep=50,
                    **kwargs,  # pyrefly: ignore[bad-argument-type]
                )
            return provider._benchmark_worker.run.call_args.args[0]

        self.assertFalse(job().trace_kernel_durations)
        provider.trace_search_candidates = True
        self.assertTrue(job().trace_kernel_durations)
        self.assertFalse(job(l2_flush_mode="kernel").trace_kernel_durations)
        self.assertFalse(job(l2_flush_mode="call").trace_kernel_durations)

    @pytest.mark.cpu_only
    def test_a_profiled_worker_gets_a_new_process_once(self) -> None:
        """A profiling session leaves the activity API attached to the
        worker's process, where CUDA events read every later launch longer.
        The provider notes each session it asks of the worker (the trace
        probe, a traced window of the search, a ``kernel`` window of the
        final selection; not a job timed with CUDA events or by wall-clock),
        and ``restart_profiled_benchmark_worker`` shuts that process down
        once: the worker stays, for the next job to start its process, and
        so does the probe's answer.  A worker that ran no session keeps its
        process."""

        def after_job(
            traced: bool = False, wall_clock: bool = False, **kwargs: object
        ) -> LocalBenchmarkProvider:
            provider = self._job_recording_provider()
            provider.trace_search_candidates = traced
            provider._subprocess_benchmark_uses_wall_clock = lambda: wall_clock
            with patch(
                "helion.autotuner.benchmark_provider._serialize_compiled_fn",
                return_value=cast("SerializedCompiledFunction", object()),
            ):
                provider._run_subprocess_benchmark_job(
                    cast("CompiledConfig", object()),
                    warmup=1,
                    rep=50,
                    **kwargs,  # pyrefly: ignore[bad-argument-type]
                )
            return provider

        for provider in (
            after_job(),
            after_job(l2_flush_mode="call"),
            after_job(traced=True, wall_clock=True),
            after_job(wall_clock=True, l2_flush_mode="kernel"),
        ):
            self.assertFalse(provider.worker_profiled)
            provider.restart_profiled_benchmark_worker()
            provider._benchmark_worker.shutdown.assert_not_called()

        for provider in (after_job(traced=True), after_job(l2_flush_mode="kernel")):
            self.assertTrue(provider.worker_profiled)
            provider.restart_profiled_benchmark_worker()
            provider.restart_profiled_benchmark_worker()
            provider._benchmark_worker.shutdown.assert_called_once_with()
            self.assertFalse(provider.worker_profiled)
            self.assertTrue(provider.benchmark_worker_started())

        # the probe, whatever it answers; its answer outlives the process
        for reason in (None, "the CUDA activity trace is held by another tool"):
            provider = self._job_recording_provider()
            provider.args = ()
            provider.log = Mock()
            provider._worker_kernel_timer = None
            provider._benchmark_worker.run.return_value = reason
            self.assertEqual(provider.worker_kernel_timer_available(), reason is None)
            self.assertTrue(provider.worker_profiled)
            provider.restart_profiled_benchmark_worker()
            provider._benchmark_worker.shutdown.assert_called_once_with()
            self.assertEqual(provider.worker_kernel_timer_available(), reason is None)
            provider._benchmark_worker.run.assert_called_once()
            self.assertFalse(provider.worker_profiled)

        # no worker to restart: only the note goes
        provider = self._job_recording_provider()
        provider._benchmark_worker = None
        provider.worker_profiled = True
        provider.restart_profiled_benchmark_worker()
        self.assertFalse(provider.worker_profiled)

    @pytest.mark.slow
    def test_a_restarted_worker_runs_the_next_job_in_a_new_process(self) -> None:
        """``restart_profiled_benchmark_worker`` on a real worker: the
        process that ran the session exits, the next job starts another
        one, and a worker that was not profiled since keeps it."""
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        worker = provider._benchmark_worker = BenchmarkWorker()
        try:
            first_pid = worker.run(_ReturnPid(), timeout=30.0)
            provider.worker_profiled = True
            provider.restart_profiled_benchmark_worker()
            self.assertFalse(worker.alive())
            self.assertTrue(provider.benchmark_worker_started())
            second_pid = worker.run(_ReturnPid(), timeout=30.0)
            self.assertNotEqual(second_pid, first_pid)
            provider.restart_profiled_benchmark_worker()
            self.assertEqual(worker.run(_ReturnPid(), timeout=30.0), second_pid)
        finally:
            worker.shutdown()

    @pytest.mark.cpu_only
    def test_search_retimings_follow_the_searchs_timer(self) -> None:
        """The re-timing after a generation (``PopulationBasedSearch.rebenchmark``
        through ``benchmark_isolated``) names no regime: its jobs are traced
        like the candidates' when the search settled on the trace timer, so a
        member's two readings are on one scale. A final-selection window
        through the same method names its regime and is not."""
        provider = self._job_recording_provider()
        provider.trace_search_candidates = True
        search = self._retiming_search(provider)
        members = self._two_members()
        with patch(
            "helion.autotuner.benchmark_provider._serialize_compiled_fn",
            return_value=cast("SerializedCompiledFunction", object()),
        ):
            search.rebenchmark(members)
            jobs = [
                call.args[0] for call in provider._benchmark_worker.run.call_args_list
            ]
            self.assertEqual(len(jobs), 2)
            self.assertTrue(all(job.trace_kernel_durations for job in jobs))
            self.assertEqual([member.perfs[-1] for member in members], [1.25, 1.25])
            provider.benchmark_isolated(
                [members[0].fn], warmup=500, rep=500, l2_flush_mode="kernel"
            )
        final = provider._benchmark_worker.run.call_args.args[0]
        self.assertEqual(final.l2_flush_mode, "kernel")
        self.assertFalse(final.trace_kernel_durations)

    @pytest.mark.cpu_only
    def test_search_retimings_time_a_kernel_once(self) -> None:
        """Where the backend drops source aliases, the verification after a
        generation sends one job per kernel, traced or not as the search's
        timer says: a source alias in the population (an initial population
        keeps its own) is neither timed nor traced again, and takes its
        kernel's reading. Without the drop every member is a job."""
        for traces, collapse in (
            (True, True),
            (False, True),
            (True, False),
        ):
            with self.subTest(traces=traces, collapse=collapse):
                provider = self._job_recording_provider()
                provider.trace_search_candidates = traces
                search = self._retiming_search(provider, collapse=collapse)
                kernel, other = self._two_members()
                alias = PopulationMember(
                    kernel.fn, [0.012], (), helion.Config(), status="deduplicated"
                )
                provider._benchmark_worker.run.side_effect = [1.25, 1.5, 1.75]
                with patch(
                    "helion.autotuner.benchmark_provider._serialize_compiled_fn",
                    return_value=cast("SerializedCompiledFunction", object()),
                ):
                    search.rebenchmark_population([kernel, alias, other])
                jobs = [
                    call.args[0]
                    for call in provider._benchmark_worker.run.call_args_list
                ]
                self.assertEqual(len(jobs), 2 if collapse else 3)
                self.assertTrue(
                    all(job.trace_kernel_durations is traces for job in jobs)
                )
                self.assertEqual(
                    [member.perfs[-1] for member in (kernel, alias, other)],
                    [1.25, 1.25, 1.5] if collapse else [1.25, 1.5, 1.75],
                )

    @pytest.mark.cpu_only
    def test_an_unreadable_trace_window_is_no_reading(self) -> None:
        """A window the worker was to read from the trace and could not
        (``KernelTraceUnreadable``) is not timed with CUDA events, whose
        readings sit on another scale than the search's. A member the
        search re-times keeps the reading it had and takes none; a new
        candidate has no reading and counts as a job that failed in the
        worker, not as a config that does not compile."""
        provider = self._job_recording_provider()
        provider.trace_search_candidates = True
        provider.log = Mock()
        provider._benchmark_worker.run.side_effect = KernelTraceUnreadable(
            "kernel timer could not split 0 trace events into 12 flushed calls"
        )
        search = self._retiming_search(provider)
        members = self._two_members()
        with patch(
            "helion.autotuner.benchmark_provider._serialize_compiled_fn",
            return_value=cast("SerializedCompiledFunction", object()),
        ):
            search.rebenchmark(members)
            self.assertEqual(provider._benchmark_worker.run.call_count, 2)
            self.assertEqual([member.perfs for member in members], [[0.012], [0.013]])
            self.assertEqual(provider.log.warning.call_count, 2)
            self.assertIn("could not split", provider.log.warning.call_args.args[0])

            provider.config_spec.compiler_seed_timeout_retry_repetitions = None
            provider._autotune_metrics = AutotuneMetrics()
            provider._worker_failure_config_ids = []
            provider._worker_compile_timeout = lambda: 17.0
            provider.budget_exceeded_fn = lambda: False
            result = provider._benchmark_function_subprocess(
                Config(), cast("CompiledConfig", object())
            )
        self.assertEqual(result, math.inf)
        self.assertEqual(provider._last_benchmark_failure_status, "error")
        self.assertEqual(provider._autotune_metrics.num_worker_failures, 1)
        self.assertEqual(provider._autotune_metrics.num_compile_failures, 0)
        self.assertIn("No reading of", provider.log.warning.call_args.args[0])

    @pytest.mark.cpu_only
    def test_a_traced_search_takes_no_in_process_reading(self) -> None:
        """A search that settled on the trace reads every candidate and
        every re-timing in the benchmark worker.  Where the worker cannot
        take a job (a wrapper that does not cross the process boundary, a
        worker that was disabled) the search timed with CUDA events falls
        back to the in-process timers; the traced one takes no reading
        there, because an event reading sits on another scale than its
        other readings: a new candidate counts as a failed job, and
        re-timed members keep the readings they have."""
        for traces in (True, False):
            with self.subTest(traces=traces):
                provider = self._job_recording_provider()
                provider.trace_search_candidates = traces
                provider.log = Mock()
                provider._autotune_metrics = AutotuneMetrics()
                provider._worker_failure_config_ids = []
                # (the in-process path is the one that refuses input banks)
                provider._input_bank_count = 2
                with patch.object(
                    provider, "_benchmark_function_subprocess", return_value=None
                ):
                    if traces:
                        result = provider._benchmark_function(
                            Config(), cast("CompiledConfig", object())
                        )
                        self.assertEqual(result, math.inf)
                        self.assertEqual(
                            provider._autotune_metrics.num_worker_failures, 1
                        )
                        self.assertIn(
                            "No reading of", provider.log.warning.call_args.args[0]
                        )
                    else:
                        with self.assertRaisesRegex(
                            exc.InvalidAPIUsage, "in-process benchmarking"
                        ):
                            provider._benchmark_function(
                                Config(), cast("CompiledConfig", object())
                            )

                search = self._retiming_search(provider)
                search.log = Mock()
                search._input_bank_count = 2
                members = self._two_members()
                with patch.object(
                    search, "_isolated_rebenchmark_results", return_value=None
                ):
                    if traces:
                        search.rebenchmark(members)
                        self.assertIn(
                            "keep their readings", search.log.warning.call_args.args[0]
                        )
                    else:
                        with self.assertRaisesRegex(
                            exc.InvalidAPIUsage, "isolated rebenchmarking"
                        ):
                            search.rebenchmark(members)
                self.assertEqual(
                    [member.perfs for member in members], [[0.012], [0.013]]
                )

    @pytest.mark.cpu_only
    def test_a_traced_search_retimes_in_the_worker_whatever_the_caller_asks(
        self,
    ) -> None:
        """The single-pass final verification asks for the in-process
        interleaved timer under ``HELION_AUTOTUNE_FINAL_REBENCHMARK_ISOLATED=0``
        (``rebenchmark(use_isolated=False)``).  That timer reads with CUDA
        events: in a search that settled on the trace it would put the
        finalists it re-reads on another scale than a finalist whose
        re-reading fails and keeps its trace reading.  A traced search sends
        the jobs to the worker, traced; a search on the event timer takes
        the in-process path it was asked for."""
        for traces in (True, False):
            with self.subTest(traces=traces):
                provider = self._job_recording_provider()
                provider.trace_search_candidates = traces
                search = self._retiming_search(provider)
                if not traces:
                    # (the in-process path is the one that refuses input
                    # banks; a search with banks does not read the trace)
                    search._input_bank_count = 2
                members = self._two_members()
                with patch(
                    "helion.autotuner.benchmark_provider._serialize_compiled_fn",
                    return_value=cast("SerializedCompiledFunction", object()),
                ):
                    if traces:
                        search.rebenchmark(
                            members, use_isolated=False, use_interleaved=True
                        )
                        jobs = [
                            call.args[0]
                            for call in provider._benchmark_worker.run.call_args_list
                        ]
                        self.assertEqual(len(jobs), 2)
                        self.assertTrue(all(job.trace_kernel_durations for job in jobs))
                        self.assertEqual(
                            [member.perfs[-1] for member in members], [1.25, 1.25]
                        )
                    else:
                        with self.assertRaisesRegex(
                            exc.InvalidAPIUsage, "isolated rebenchmarking"
                        ):
                            search.rebenchmark(
                                members, use_isolated=False, use_interleaved=True
                            )
                        provider._benchmark_worker.run.assert_not_called()

    @pytest.mark.cpu_only
    def test_the_worker_is_asked_whether_it_reads_graph_replays(self) -> None:
        """Before a search on ROCm settles on graph replays in the benchmark
        worker, it asks the worker for one re-timing window of the best
        config on them (``worker_graph_replay_window``). A window that no
        batch reads (the launch or the batch cannot be captured) and a job
        that fails give no reading; a sticky device error is reported as
        one, for the search to fail the config; the provider's timer is
        left as it was."""
        provider = self._job_recording_provider()
        provider.log = Mock()
        fn = cast("CompiledConfig", object())
        run = provider._benchmark_worker.run
        with patch(
            "helion.autotuner.benchmark_provider._serialize_compiled_fn",
            return_value=cast("SerializedCompiledFunction", object()),
        ):
            self.assertEqual(provider.worker_graph_replay_window(fn), 1.25)
            (job,) = [call.args[0] for call in run.call_args_list]
            self.assertEqual(job.replay_batch_us, SEARCH_REPLAY_BATCH_US)
            self.assertTrue(job.replay_batch_only)
            self.assertEqual(job.rep, CANDIDATE_WINDOW_MS)
            self.assertFalse(provider.replay_search_candidates)
            run.return_value = math.inf
            self.assertIsNone(provider.worker_graph_replay_window(fn))
            run.side_effect = BenchmarkWorkerDied("the worker died")
            self.assertIsNone(provider.worker_graph_replay_window(fn))
            self.assertFalse(provider.replay_search_candidates)
            provider.log.warning.assert_called_once()
            run.side_effect = RuntimeError("an illegal memory access was encountered")
            self.assertEqual(
                provider.worker_graph_replay_window(fn),
                IsolatedBenchmarkFailure("error"),
            )
            self.assertFalse(provider.replay_search_candidates)
            # (a search that settled already keeps its timer)
            run.side_effect = None
            run.return_value = 1.25
            provider.replay_search_candidates = True
            self.assertEqual(provider.worker_graph_replay_window(fn), 1.25)
            self.assertTrue(provider.replay_search_candidates)

    def test_long_kernel_probe_uses_search_or_backend_policy(self) -> None:
        # The probe applies to flash searches on both timer paths: the
        # event-timed do_bench now short-circuits its estimate loop the same
        # way do_bench_generic does for multi-second candidates.
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.config_spec = SimpleNamespace(
            cute_flash_search_enabled=False,
            backend=SimpleNamespace(
                probe_long_autotune_kernels=lambda _config_spec: False
            ),
        )
        self.assertFalse(provider._probe_long_kernel())

        provider.config_spec.backend.probe_long_autotune_kernels = (
            lambda _config_spec: True  # pyrefly: ignore[bad-assignment]
        )
        self.assertTrue(provider._probe_long_kernel())

        provider.config_spec.cute_flash_search_enabled = True
        provider.config_spec.backend.probe_long_autotune_kernels = (
            lambda _config_spec: False  # pyrefly: ignore[bad-assignment]
        )
        self.assertTrue(provider._probe_long_kernel())

    def test_subprocess_paths_take_mutated_arg_kernels(self) -> None:
        # A kernel that writes into an input is timed and checked in the
        # killable worker like any other (the jobs clone its mutated
        # arguments per candidate); only a custom accuracy callback keeps the
        # check in-process. In-process, a candidate's device-side fault
        # poisons the autotuning process's CUDA context and ends the search
        # (the kda WY transform's k_state_out made it an in-process kernel).
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings()
        provider.mutated_arg_indices = [5]
        provider._args_unpicklable = False
        provider._subprocess_wrapper_unloadable = False
        provider.kernel = SimpleNamespace(
            env=SimpleNamespace(device=torch.device("cpu")),
            supports_subprocess_benchmark=lambda: True,
        )
        provider.config_spec = SimpleNamespace(backend=None)

        self.assertTrue(provider._subprocess_benchmark_enabled())
        self.assertTrue(provider._subprocess_accuracy_check_enabled())
        provider.settings.autotune_baseline_accuracy_check_fn = lambda out, ref: None
        self.assertFalse(provider._subprocess_accuracy_check_enabled())
        self.assertIn(
            "autotune_baseline_accuracy_check_fn",
            provider._in_process_benchmark_reason(),
        )
        provider.settings.autotune_benchmark_subprocess = False
        self.assertFalse(provider._subprocess_benchmark_enabled())
        self.assertIn(
            "HELION_AUTOTUNE_BENCHMARK_SUBPROCESS=0",
            provider._in_process_benchmark_reason(),
        )

    def test_subprocess_accuracy_job_carries_mutated_arg_baseline(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(autotune_benchmark_timeout=17)
        provider.mutated_arg_indices = [1]
        provider._subprocess_accuracy_check_enabled = lambda: True
        provider._precompile_args_path = "/tmp/args.pt"
        provider._precompile_baseline_path = "/tmp/baseline.pt"
        provider._effective_atol = 0.0
        provider._effective_rtol = 0.0
        provider._scale_atol = False
        provider._benchmark_worker = Mock()
        provider._benchmark_worker.run.return_value = AccuracyCheckResult(ok=True)

        with patch(
            "helion.autotuner.benchmark_provider._serialize_compiled_fn",
            return_value=cast("SerializedCompiledFunction", object()),
        ):
            # Without the baseline's post-call arguments the worker cannot
            # check the mutation: fall back to the in-process check.
            provider._precompile_baseline_post_args_path = None
            self.assertIsNone(
                provider._run_subprocess_accuracy_check_job(
                    cast("CompiledConfig", object())
                )
            )
            provider._benchmark_worker.run.assert_not_called()

            provider._precompile_baseline_post_args_path = "/tmp/post_args.pt"
            result = provider._run_subprocess_accuracy_check_job(
                cast("CompiledConfig", object())
            )

        assert result is not None
        self.assertTrue(result.ok)
        job = provider._benchmark_worker.run.call_args.args[0]
        self.assertEqual(job.mutated_arg_indices, (1,))
        self.assertEqual(job.baseline_post_args_path, "/tmp/post_args.pt")
        self.assertTrue(job.check_input_accuracy)

    def test_accuracy_stages_post_args_once_after_oom(self) -> None:
        # Exercise staging on CPU, including the actual mmap and the view
        # descriptors passed back to the existing device comparison.
        device = torch.device("cpu")
        job = AccuracyCheckJob(
            cast("SerializedCompiledFunction", object()),
            "args",
            "output",
            atol=0.01,
            rtol=0,
            scale_atol=True,
        )
        x = torch.arange(39.0).reshape(3, 13)[:, 1::2]
        y = torch.arange(5, dtype=torch.int32).expand(3, -1)
        args = (x, x.T, y)
        attempts = []

        def out_of_memory(path: str) -> None:
            partial = torch.empty(1)
            attempts.append(weakref.ref(partial))
            raise torch.OutOfMemoryError("partial load")

        self.addCleanup(benchmark_job._staged_post_args.cache_clear)
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.object(benchmark_job, "_load_trusted_baseline_output", out_of_memory),
        ):
            path = os.path.join(tmpdir, "post.pt")
            torch.save(args, path)
            # Below the RMS-scaled tolerance, above the unscaled one.
            x[0, 0] += 0.1
            job._check_post_args(args, path, device)
            self.assertIsNone(attempts[0]())
            host = benchmark_job._staged_post_args(path, device)
            assert host is not None
            self.assertEqual(host[0].data_ptr(), host[1].data_ptr())
            for actual, ref in zip(args, host, strict=True):
                restored = benchmark_job._restore_view(ref, device)
                self.assertEqual(actual.stride(), restored.stride())
                self.assertEqual(actual.storage_offset(), restored.storage_offset())
            y[0, -1] += 1
            with self.assertRaises(AssertionError):
                job._check_post_args(args, path, device)
            self.assertEqual(len(attempts), 1)

    def test_accuracy_staging_keeps_device_and_structure_checks(self) -> None:
        device = torch.device("cpu")
        job = AccuracyCheckJob(
            cast("SerializedCompiledFunction", object()),
            "args",
            "output",
            atol=0,
            rtol=0,
        )
        x = torch.ones(7)
        self.addCleanup(benchmark_job._staged_post_args.cache_clear)
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.object(
                benchmark_job,
                "_load_trusted_baseline_output",
                side_effect=torch.OutOfMemoryError("full load"),
            ),
        ):
            path = os.path.join(tmpdir, "post.pt")
            torch.save((x,), path)
            with self.assertRaisesRegex(torch.OutOfMemoryError, "full load"):
                benchmark_job._staged_post_args(path, torch.device("cuda", 0))
            for args in (
                [x],
                (x, x),
                (x[:-1],),
                (x.double(),),
                (x, lambda: x),
                (x.cfloat(),),
            ):
                with self.assertRaisesRegex(torch.OutOfMemoryError, "full load"):
                    job._check_post_args(args, path, device)
            job.primary_baseline_path = "different"
            with self.assertRaisesRegex(torch.OutOfMemoryError, "full load"):
                job._check_post_args((x,), path, device)

    @pytest.mark.cuda
    @unittest.skipUnless(DEVICE.type == "cuda", "needs CUDA")
    def test_accuracy_stages_all_cuda_post_args(self) -> None:
        x = torch.arange(27, dtype=torch.bfloat16, device=DEVICE).reshape(3, 9)
        y = torch.ones(7, device=DEVICE)
        corrupt = -1

        def candidate(a: torch.Tensor, alias: torch.Tensor, b: torch.Tensor) -> None:
            a.add_(1)
            self.assertEqual(a.data_ptr(), alias.data_ptr())
            if corrupt == 0:
                a.zero_()
            elif corrupt == 2:
                b.zero_()

        self.addCleanup(benchmark_job._staged_post_args.cache_clear)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "post.pt")
            post = x + 1
            torch.save((post, post.T, y), path)
            job = AccuracyCheckJob(
                cast("SerializedCompiledFunction", object()),
                "args",
                "output",
                atol=0,
                rtol=0,
                mutated_arg_indices=(0,),
                baseline_post_args_path=path,
            )

            def limited_load(name: str) -> None:
                if name == path:
                    raise torch.OutOfMemoryError("full load")

            with (
                patch.object(
                    benchmark_job, "_load_compiled_fn", return_value=candidate
                ),
                patch.object(
                    benchmark_job, "load_trusted_kernel_args", return_value=(x, x.T, y)
                ),
                patch.object(
                    benchmark_job, "_load_trusted_baseline_output", limited_load
                ),
            ):
                result = job()
                self.assertTrue(result.ok, result.message)
                for corrupt in (0, 2):
                    self.assertFalse(
                        job().ok, f"missed corruption of argument {corrupt}"
                    )

    def _run_mutating_accuracy_job(
        self,
        fn: object,
        *,
        baseline_b: float,
        check_input_accuracy: bool = True,
    ) -> tuple[AccuracyCheckResult, torch.Tensor]:
        """Run ``fn(a, b)`` as a mutated-``b`` accuracy job; return the result
        and the worker's cached ``b`` (which the job must leave untouched)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            args_path = Path(tmpdir) / "args.pt"
            baseline_path = Path(tmpdir) / "baseline.pt"
            post_args_path = Path(tmpdir) / "baseline_post_args.pt"
            torch.save((torch.tensor([1.0]), torch.tensor([1.0])), args_path)
            torch.save(torch.tensor([2.0]), baseline_path)
            torch.save(
                (torch.tensor([1.0]), torch.tensor([baseline_b])), post_args_path
            )
            load_trusted_kernel_args.cache_clear()
            with patch(
                "helion.autotuner.benchmark_job._load_compiled_fn",
                return_value=fn,
            ):
                result = AccuracyCheckJob(
                    fn_spec=cast("SerializedCompiledFunction", object()),
                    args_path=str(args_path),
                    baseline_path=str(baseline_path),
                    atol=0.0,
                    rtol=0.0,
                    mutated_arg_indices=(1,),
                    baseline_post_args_path=str(post_args_path),
                    check_input_accuracy=check_input_accuracy,
                )()
            cached_b = cast("torch.Tensor", load_trusted_kernel_args(str(args_path))[1])
            load_trusted_kernel_args.cache_clear()
        return result, cached_b

    def test_accuracy_check_job_clones_and_checks_mutated_args(self) -> None:
        result, cached_b = self._run_mutating_accuracy_job(
            _AddInPlace(), baseline_b=2.0
        )
        self.assertTrue(result.ok, result.message)
        # The kernel ran on a clone: the worker's shared arguments still hold
        # the original values for the next candidate.
        torch.testing.assert_close(cached_b, torch.tensor([1.0]))

    def test_accuracy_check_job_rejects_wrong_mutation(self) -> None:
        # Right output, wrong in-place result: only the post-call argument
        # comparison can catch this config.
        result, _ = self._run_mutating_accuracy_job(
            _AddInPlace(extra=1.0), baseline_b=2.0
        )
        self.assertFalse(result.ok)
        self.assertIn("Tensor-likes are not equal", result.message)

        result, _ = self._run_mutating_accuracy_job(
            _AddInPlace(extra=1.0), baseline_b=2.0, check_input_accuracy=False
        )
        self.assertTrue(result.ok, result.message)

    @pytest.mark.cpu_only
    def test_benchmark_job_times_mutated_args_on_a_clone(self) -> None:
        # Timing repeats the kernel many times; the worker's cached arguments
        # must still hold the original values for the accuracy job that
        # follows (and for every later config). These arguments live on CPU.
        with tempfile.TemporaryDirectory() as tmpdir:
            args_path = Path(tmpdir) / "args.pt"
            torch.save((torch.tensor([1.0]), torch.tensor([1.0])), args_path)
            load_trusted_kernel_args.cache_clear()
            with patch(
                "helion.autotuner.benchmark_job._load_compiled_fn",
                return_value=_AddInPlace(),
            ):
                BenchmarkJob(
                    fn_spec=cast("SerializedCompiledFunction", object()),
                    args_path=str(args_path),
                    warmup=1,
                    rep=1,
                    fixed_repetitions=3,
                    mutated_arg_indices=(1,),
                    use_wall_clock=True,
                )()
            cached_b = cast("torch.Tensor", load_trusted_kernel_args(str(args_path))[1])
            load_trusted_kernel_args.cache_clear()
        torch.testing.assert_close(cached_b, torch.tensor([1.0]))

    def test_load_trusted_kernel_args_accepts_python_objects(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "args.pt"
            torch.save((_ReturnValue(3),), path)

            load_trusted_kernel_args.cache_clear()
            loaded = load_trusted_kernel_args(str(path))

        self.assertIsInstance(loaded[0], _ReturnValue)
        self.assertEqual(loaded[0].value, 3)

    @pytest.mark.slow
    @skipIfPallasTpu("spawned workers cannot acquire an initialized TPU device")
    def test_spawn_precompile_loads_trusted_python_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            args_path = tmp_path / "args.pt"
            result_path = tmp_path / "result.pkl"
            torch.save((_ReturnValue(3),), args_path)
            fn_spec = SerializedCompiledFunction(
                function_name="call_arg",
                source_code="def call_arg(fn):\n    return fn()\n",
                filename="<test_spawn_precompile_loads_trusted_python_args>",
                module_name=None,
            )

            self.assertEqual(
                _run_spawned_precompile(fn_spec, args_path, result_path), 0
            )
            with result_path.open("rb") as f:
                result = pickle.load(f)
            self.assertEqual(result, {"status": "ok"})

    @pytest.mark.slow
    @pytest.mark.cuda
    @unittest.skipIf(torch.cuda.device_count() < 2, "needs two CUDA devices")
    def test_spawn_precompile_runs_on_the_arguments_device(self) -> None:
        # The spawned process's current device is cuda:0. A candidate whose
        # arguments are on cuda:1 runs on cuda:1, where a Triton kernel can
        # launch on them: on cuda:0 every Triton candidate failed ("Pointer
        # argument cannot be accessed from Triton").
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            args_path = tmp_path / "args.pt"
            result_path = tmp_path / "result.pkl"
            x = torch.ones(4, device=torch.device(DEVICE.type, 1))
            torch.save((x,), args_path)
            fn_spec = SerializedCompiledFunction(
                function_name="on_its_device",
                source_code=(
                    "import torch\n"
                    "def on_its_device(x):\n"
                    "    assert torch.cuda.current_device() == x.device.index\n"
                    "    return x + 1\n"
                ),
                filename="<test_spawn_precompile_runs_on_the_arguments_device>",
                module_name=None,
            )
            self.assertEqual(
                _run_spawned_precompile(fn_spec, args_path, result_path), 0
            )
            with result_path.open("rb") as f:
                result = pickle.load(f)
            self.assertEqual(result, {"status": "ok"})

    @pytest.mark.slow
    @skipIfPallasTpu("spawned workers cannot acquire an initialized TPU device")
    def test_spawn_loads_source_module_from_file(self) -> None:
        # Regression: a kernel loaded by path / notebook / exec lives under a
        # synthetic module name that only the parent's sys.modules knows about.
        # The generated code does `import <synthetic> as _source_module` for its
        # module-globals; a fresh spawn worker cannot import that name. The
        # serializer ships the origin module's real file in `source_modules` and
        # the worker re-registers it before exec, so the import resolves.
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            # The "origin" kernel module (only present here on disk, never on the
            # worker's import path under this name).
            origin_name = "helion_test_synthetic_origin_xyz"
            origin_file = tmp_path / "origin.py"
            origin_file.write_text("MAGIC = 4321\n", encoding="utf-8")
            args_path = tmp_path / "args.pt"
            result_path = tmp_path / "result.pkl"
            torch.save((), args_path)
            # Generated code references the origin via `_source_module`, exactly
            # like Helion codegen emits for a module-global.
            source_code = (
                f"import {origin_name} as _source_module\n"
                "def call_arg():\n"
                "    assert _source_module.MAGIC == 4321\n"
                "    return _source_module.MAGIC\n"
            )
            fn_spec = SerializedCompiledFunction(
                function_name="call_arg",
                source_code=source_code,
                filename="<test_spawn_loads_source_module_from_file>",
                module_name=None,
                source_modules=[(origin_name, str(origin_file))],
            )
            self.assertEqual(
                _run_spawned_precompile(fn_spec, args_path, result_path), 0
            )
            with result_path.open("rb") as f:
                result = pickle.load(f)
            self.assertEqual(result, {"status": "ok"})

    # The one real worker spawn outside the slow tier: the smoke test of the
    # killable worker (its timeout, kill and respawn). The other spawning
    # tests below carry @pytest.mark.slow.
    def test_timeout_kills_worker(self) -> None:
        worker = BenchmarkWorker()
        try:
            # Warm the worker: its start precedes the job's deadline and
            # takes seconds, which the promptness bound below is not about.
            self.assertEqual(worker.run(_ReturnValue(0), timeout=60.0), 0)
            t0 = time.time()
            with self.assertRaises(BenchmarkTimeout):
                worker.run(_Sleep(60), timeout=0.5)
            self.assertLess(time.time() - t0, 15.0)
            self.assertFalse(worker.alive())
            # Next call respawns.
            self.assertEqual(worker.run(_ReturnValue(7), timeout=30.0), 7)
        finally:
            worker.shutdown()

    @pytest.mark.cpu_only
    def test_timeout_with_unkillable_worker_prevents_respawn(self) -> None:
        worker = BenchmarkWorker()
        process = Mock(pid=123)
        process.is_alive.return_value = True
        connection = Mock()
        worker._process = process
        worker._parent_connection = connection

        with (
            patch("helion.autotuner.benchmark_worker.threading.Timer") as timer,
            patch("helion.autotuner.benchmark_worker.time.monotonic", return_value=0.0),
            patch.object(process, "kill") as kill,
            patch(
                "helion.autotuner.benchmark_worker._wait_for_exit", return_value=False
            ) as wait_for_exit,
            self.assertRaisesRegex(
                BenchmarkWorkerUnkillable,
                "refusing to launch another worker",
            ),
        ):
            # Fire the real watchdog callback before the mocked reply. This
            # checks fatal-state handling without a thread-scheduling deadline.
            def poll_after_watchdog(_timeout: float) -> bool:
                # The ordinary poll-timeout path also kills. Check before that
                # path runs so a missing or ineffective watchdog cannot pass.
                kill.assert_called_once_with()
                self.assertIsNotNone(worker._fatal_error)
                return False

            connection.send.side_effect = lambda _job: timer.call_args.args[1]()
            connection.poll.side_effect = poll_after_watchdog
            worker.run(_ReturnValue(7), timeout=0.01)

        connection.poll.assert_called_once_with(0.01)
        timer.assert_called_once()
        self.assertEqual(timer.call_args.args[0], 0.01)
        timer.return_value.start.assert_called_once_with()
        timer.return_value.cancel.assert_called_once_with()
        kill.assert_called_once_with()
        wait_for_exit.assert_called_once_with(process, _REAP_TIMEOUT_SECONDS)
        connection.close.assert_called_once_with()
        self.assertIs(worker._process, process)
        self.assertIs(worker._parent_connection, connection)

        with (
            patch.object(worker, "_start") as start,
            self.assertRaises(BenchmarkWorkerUnkillable),
        ):
            worker.run(_ReturnValue(8), timeout=30.0)
        start.assert_not_called()

    def test_watchdog_claim_cannot_race_successful_completion(self) -> None:
        worker = BenchmarkWorker()
        process = Mock(pid=123)
        process.is_alive.side_effect = (True,)
        connection = Mock()
        event_type = threading.Event
        watchdog_checked_done = event_type()
        release_watchdog = event_type()

        class PausingDoneEvent:
            def __init__(self) -> None:
                self._event = event_type()

            def is_set(self) -> bool:
                result = self._event.is_set()
                if not result:
                    watchdog_checked_done.set()
                    self.assert_released()
                return result

            def assert_released(self) -> None:
                if not release_watchdog.wait(timeout=2.0):
                    raise AssertionError("watchdog release timed out")

            def set(self) -> None:
                self._event.set()

        timeout_event = event_type()
        done_event = PausingDoneEvent()
        event_calls = 0

        def event_factory():
            nonlocal event_calls
            event_calls += 1
            if event_calls == 1:
                return timeout_event
            if event_calls == 2:
                return done_event
            return event_type()

        def receive_after_watchdog_check() -> int:
            if not watchdog_checked_done.wait(timeout=2.0):
                raise AssertionError("watchdog did not inspect completion state")
            return 7

        connection.poll.return_value = True
        connection.recv.side_effect = receive_after_watchdog_check
        worker._process = process
        worker._parent_connection = connection
        outcome: dict[str, object] = {}

        def run_worker() -> None:
            try:
                outcome["result"] = worker.run(_ReturnValue(7), timeout=0.01)
            except BaseException as error:
                outcome["error"] = error

        runner = threading.Thread(target=run_worker)
        with (
            patch(
                "helion.autotuner.benchmark_worker.threading.Event",
                side_effect=event_factory,
            ),
            patch.object(process, "kill"),
            patch(
                "helion.autotuner.benchmark_worker._wait_for_exit", return_value=True
            ),
        ):
            runner.start()
            self.assertTrue(watchdog_checked_done.wait(timeout=2.0))
            runner.join(timeout=0.1)
            self.assertTrue(runner.is_alive())
            release_watchdog.set()
            runner.join(timeout=2.0)

        self.assertFalse(runner.is_alive())
        self.assertNotIn("result", outcome)
        self.assertIsInstance(outcome.get("error"), BenchmarkTimeout)

    def test_shutdown_surfaces_unkillable_worker(self) -> None:
        worker = BenchmarkWorker()
        process = Mock(pid=123)
        process.is_alive.return_value = True
        connection = Mock()
        worker._process = process
        worker._parent_connection = connection

        with (
            patch.object(process, "kill"),
            patch(
                "helion.autotuner.benchmark_worker._wait_for_exit", return_value=False
            ),
            self.assertRaisesRegex(
                BenchmarkWorkerUnkillable,
                "refusing to launch another worker",
            ),
        ):
            worker.shutdown()

        self.assertIs(worker._process, process)
        self.assertIs(worker._parent_connection, connection)

    def _exiting_worker(
        self, release: int | None = None
    ) -> tuple[BenchmarkWorker, mp.process.BaseProcess]:
        """A worker whose process has closed its descriptors and sleeps on
        (``_close_descriptors_and_sleep``), once its sentinel reads EOF."""
        context = mp.get_context("fork")
        connection, child_connection = context.Pipe(duplex=True)
        # Ten minutes outlast the slow tests' worker starts on a loaded host;
        # the cleanups below end it.
        process = context.Process(
            target=_close_descriptors_and_sleep,
            args=(child_connection, 600.0, release),
            daemon=True,
        )
        process.start()
        child_connection.close()
        self.addCleanup(self._forget_exiting, process)
        self.addCleanup(process.join, 5)
        self.addCleanup(process.kill)
        self.assertTrue(mp_connection.wait([process.sentinel], 30))
        self.assertTrue(process.is_alive())
        worker = BenchmarkWorker()
        worker._process = process
        worker._parent_connection = connection
        return worker, process

    @staticmethod
    def _forget_exiting(process: mp.process.BaseProcess | SupervisedWorker) -> None:
        """Take ``process`` out of the module's exiting workers, which every
        ``BenchmarkWorker`` of the test process shares."""
        with benchmark_worker_module._exiting_lock:
            if process in benchmark_worker_module._exiting:
                benchmark_worker_module._exiting.remove(process)

    def test_shutdown_is_bounded_while_the_worker_finishes_exiting(self) -> None:
        # process.join(timeout) waits for the sentinel only, then reaps with a
        # blocking waitpid: here it would wait out the minute-long sleep, as
        # it waited out a CUDA teardown on a loaded GPU.
        worker, process = self._exiting_worker()
        started = time.monotonic()
        with patch("helion.autotuner.benchmark_worker._SHUTDOWN_TIMEOUT_SECONDS", 0.5):
            worker.shutdown()
        self.assertLess(time.monotonic() - started, 30.0)
        self.assertEqual(process.exitcode, -signal.SIGKILL)
        self.assertIsNone(worker._process)

    def test_a_worker_past_closing_its_descriptors_is_not_unkillable(self) -> None:
        # SIGKILL cannot cut a CUDA teardown short (modeled by a SIGKILL that
        # does not arrive). A worker whose sentinel closed runs no more code
        # and the next one may start, as when join() eventually reaped it.
        worker, process = self._exiting_worker()
        with (
            patch.object(process, "kill"),
            patch("helion.autotuner.benchmark_worker._REAP_TIMEOUT_SECONDS", 0.5),
        ):
            worker._kill()
        self.assertTrue(process.is_alive())
        self.assertIsNone(worker._fatal_error)
        self.assertIsNone(worker._process)
        self.assertIn(process, benchmark_worker_module._exiting)

    def test_a_reaped_worker_is_not_waited_for(self) -> None:
        # Its sentinel can stay open past the exit, here held by a descendant
        # outside the killed process group: shutdown must not wait on it.
        release, release_writer = os.pipe()
        context = mp.get_context("fork")
        process = context.Process(
            target=_exit_leaving_the_sentinel_open,
            args=(release, release_writer),
            daemon=True,
        )
        process.start()
        os.close(release)
        self.addCleanup(os.close, release_writer)
        benchmark_worker_module._wait_for_exit(process, 30.0)
        self.assertEqual(process.exitcode, 0)
        self.assertFalse(mp_connection.wait([process.sentinel], 0))
        worker = BenchmarkWorker()
        worker._process = process
        worker._parent_connection, child_connection = context.Pipe(duplex=True)
        child_connection.close()
        started = time.monotonic()
        with patch("helion.autotuner.benchmark_worker._REAP_TIMEOUT_SECONDS", 30.0):
            worker.shutdown()
        self.assertLess(time.monotonic() - started, 10.0)
        self.assertIsNone(worker._process)

    def test_a_killed_worker_is_not_waited_for_once_reaped(self) -> None:
        # Alive when killed, its sentinel held open by a descendant outside
        # its process group: it is reaped as soon as it dies, so the kill
        # does not wait the deadline out on the sentinel.
        release, release_writer = os.pipe()
        context = mp.get_context("fork")
        connection, child_connection = context.Pipe(duplex=True)
        process = context.Process(
            target=_sleep_leaving_the_sentinel_open,
            args=(child_connection, release, release_writer),
            daemon=True,
        )
        process.start()
        os.close(release)
        child_connection.close()
        self.addCleanup(os.close, release_writer)
        self.addCleanup(process.join, 5)
        self.addCleanup(process.kill)
        self.assertTrue(connection.poll(30))
        self.assertEqual(connection.recv(), "forked")
        worker = BenchmarkWorker()
        worker._process = process
        worker._parent_connection = connection
        started = time.monotonic()
        with patch("helion.autotuner.benchmark_worker._REAP_TIMEOUT_SECONDS", 30.0):
            worker._kill()
        self.assertLess(time.monotonic() - started, 10.0)
        self.assertEqual(process.exitcode, -signal.SIGKILL)
        self.assertIsNone(worker._process)

    def test_a_worker_that_has_not_begun_to_exit_is_unkillable(self) -> None:
        # Past the deadline with its sentinel still open (a SIGKILL that does
        # not arrive, here) the worker may still run code: it is reported
        # unkillable, kept and not remembered as exiting.
        context = mp.get_context("fork")
        connection, child_connection = context.Pipe(duplex=True)
        process = context.Process(target=time.sleep, args=(60,), daemon=True)
        process.start()
        child_connection.close()
        self.addCleanup(process.join, 5)
        self.addCleanup(process.kill)
        worker = BenchmarkWorker()
        worker._process = process
        worker._parent_connection = connection
        with (
            patch.object(process, "kill"),
            patch("helion.autotuner.benchmark_worker._REAP_TIMEOUT_SECONDS", 0.5),
        ):
            worker._kill()
        self.assertTrue(process.is_alive())
        self.assertIs(worker._process, process)
        self.assertNotIn(process, benchmark_worker_module._exiting)
        with self.assertRaisesRegex(
            BenchmarkWorkerUnkillable, "refusing to launch another worker"
        ):
            worker._raise_if_unusable()

    def _brief_reap_of(
        self, process: mp.process.BaseProcess
    ) -> contextlib.AbstractContextManager[object]:
        """Cut to 2 s a worker start's wait for the killed workers while
        ``process`` is one of them (``_reap_exiting``); a real worker's kill,
        and a start's wait for that worker alone, keep their deadline, which
        its CUDA teardown may need on a loaded host."""
        reap_exiting = benchmark_worker_module._reap_exiting

        def reap() -> bool:
            if process not in benchmark_worker_module._exiting:
                return reap_exiting()
            with patch("helion.autotuner.benchmark_worker._REAP_TIMEOUT_SECONDS", 2.0):
                return reap_exiting()

        return patch(
            "helion.autotuner.benchmark_worker._reap_exiting", side_effect=reap
        )

    def _killed_while_exiting(
        self, release: int | None = None
    ) -> mp.process.BaseProcess:
        """The process of an ``_exiting_worker``, killed by a SIGKILL that
        does not arrive (as a CUDA teardown outlasts it) and remembered as
        exiting."""
        worker, process = self._exiting_worker(release)
        with (
            patch.object(process, "kill"),
            patch("helion.autotuner.benchmark_worker._REAP_TIMEOUT_SECONDS", 0.5),
        ):
            worker._kill()
        self.assertIn(process, benchmark_worker_module._exiting)
        return process

    @pytest.mark.slow
    def test_a_new_worker_starts_once_a_killed_one_has_been_reaped(self) -> None:
        # A killed worker counts as exited once its descriptors close, though
        # its CUDA teardown may still run the kernel it was killed in: a
        # worker timing candidates beside it would measure them slow.  The
        # next worker, also in a new BenchmarkWorker as the provider makes
        # one after a shutdown, starts once the killed one is reaped: its
        # first job finds it gone and runs out of no memory.
        release, release_writer = os.pipe()
        process = self._killed_while_exiting(release)
        os.close(release)
        writers = [release_writer]
        reap_exiting = benchmark_worker_module._reap_exiting

        def finish_exit_while_waited_for() -> bool:
            # The teardown ends while the parent waits for it.
            if writers:
                os.close(writers.pop())
            return reap_exiting()

        self.addCleanup(finish_exit_while_waited_for)
        warnings: list[str] = []
        fresh = BenchmarkWorker(log_warning=warnings.append)
        try:
            with patch(
                "helion.autotuner.benchmark_worker._reap_exiting",
                side_effect=finish_exit_while_waited_for,
            ):
                pid = fresh.run(_OutOfMemoryWhileAlive(process.pid), timeout=30.0)
            self.assertNotEqual(pid, process.pid)
            self.assertIsNotNone(process.exitcode)
            self.assertNotIn(process, benchmark_worker_module._exiting)
            self.assertEqual(warnings, [])
        finally:
            fresh.shutdown()

    @pytest.mark.slow
    def test_out_of_memory_beside_a_worker_still_exiting_is_retried(self) -> None:
        # A worker that completed a job runs out of memory while a killed
        # one, here of another BenchmarkWorker, is still exiting and may hold
        # that memory: the job reruns once the killed one has been reaped,
        # whatever the worker's back-off, which the rerun leaves alone.
        warnings: list[str] = []
        writers: list[int] = []

        def finish_exit(message: str | None = None) -> None:
            if message is not None:
                warnings.append(message)
            if writers:
                os.close(writers.pop())

        self.addCleanup(finish_exit)
        fresh = BenchmarkWorker(log_warning=finish_exit)
        # back-off from jobs that ran out of memory on their own
        fresh._retry_after_jobs = 4
        try:
            first = fresh.run(_ReturnPid(), timeout=30.0)
            release, release_writer = os.pipe()
            writers.append(release_writer)
            process = self._killed_while_exiting(release)
            os.close(release)
            pid = fresh.run(_OutOfMemoryWhileAlive(process.pid), timeout=30.0)
            self.assertNotIn(pid, (first, process.pid))
            self.assertIsNotNone(process.exitcode)
            self.assertNotIn(process, benchmark_worker_module._exiting)
            self.assertEqual(len(warnings), 1)
            self.assertIn("while a killed worker was still exiting", warnings[0])
            self.assertEqual(fresh._retry_after_jobs, 4)
        finally:
            fresh.shutdown()

    @pytest.mark.slow
    def test_a_worker_exiting_past_the_reap_deadline_is_forgotten(self) -> None:
        # The next worker's start waits for the killed worker only up to the
        # deadline, says so, and forgets it: the job's out-of-memory error is
        # raised without a rerun, and the worker started to replace it waits
        # for the killed one no more.  The back-off stays as it was.
        process = self._killed_while_exiting()
        warnings: list[str] = []
        fresh = BenchmarkWorker(log_warning=warnings.append)
        try:
            with (
                self._brief_reap_of(process),
                self.assertRaisesRegex(RuntimeError, "CUDA out of memory"),
            ):
                fresh.run(_OutOfMemoryWhileAlive(process.pid), timeout=30.0)
            self.assertTrue(process.is_alive())
            self.assertNotIn(process, benchmark_worker_module._exiting)
            self.assertEqual(fresh._retry_after_jobs, 1)
            self.assertEqual(len(warnings), 1)
            self.assertIn("may measure slow", warnings[0])
        finally:
            fresh.shutdown()

    @pytest.mark.slow
    def test_a_rerun_beside_a_worker_exiting_past_the_reap_deadline_says_so(
        self,
    ) -> None:
        # A job runs out of memory beside a killed worker that is still
        # exiting: the rerun's worker starts once the wait for it runs out,
        # forgets it and says the candidates it times may measure slow.
        warnings: list[str] = []
        fresh = BenchmarkWorker(log_warning=warnings.append)
        try:
            first = fresh.run(_ReturnPid(), timeout=30.0)
            process = self._killed_while_exiting()
            with self._brief_reap_of(process):
                pid = fresh.run(_OutOfMemoryInProcess(first), timeout=30.0)
            self.assertNotEqual(pid, first)
            self.assertNotIn(process, benchmark_worker_module._exiting)
            self.assertEqual(len(warnings), 2)
            self.assertIn("while a killed worker was still exiting", warnings[0])
            self.assertIn("may measure slow", warnings[1])
        finally:
            fresh.shutdown()

    def test_provider_cleanup_retains_unkillable_worker(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        worker = Mock()
        worker.shutdown.side_effect = BenchmarkWorkerUnkillable("worker remained alive")
        provider._benchmark_worker = worker

        with self.assertRaisesRegex(BenchmarkWorkerUnkillable, "remained alive"):
            provider.cleanup()

        self.assertIs(provider._benchmark_worker, worker)

    def test_multi_shape_cleanup_attempts_every_child(self) -> None:
        provider = MultiShapeBenchmarkProvider.__new__(MultiShapeBenchmarkProvider)
        first = Mock()
        second = Mock()
        first.cleanup.side_effect = BenchmarkWorkerUnkillable("worker remained alive")
        second.cleanup.side_effect = OSError("ordinary cleanup failure")
        provider.children = [first, second]
        provider._original_configs_by_materialized_key = {"a": []}
        provider._anchor_fns_by_materialized_key = {"a": Mock()}
        provider._effective_source_repairs = {Config(): Mock()}
        provider.budget_exceeded_fn = Mock()

        with self.assertRaisesRegex(BenchmarkWorkerUnkillable, "remained alive"):
            provider.cleanup()

        second.cleanup.assert_called_once_with()
        first.cleanup.assert_called_once_with()
        self.assertEqual(provider._original_configs_by_materialized_key, {})
        self.assertEqual(provider._anchor_fns_by_materialized_key, {})
        self.assertEqual(provider._effective_source_repairs, {})

    @pytest.mark.slow
    @unittest.skipUnless(os.name == "posix", "requires fork")
    def test_benchmark_supervisor_releases_unrelated_pipe_writers(self) -> None:
        worker = BenchmarkWorker()
        read, write = os.pipe()
        self.addCleanup(worker.shutdown)
        self.addCleanup(os.close, read)
        try:
            self.assertEqual(worker.run(_ReturnValue(7), timeout=30.0), 7)
        finally:
            os.close(write)
        self.assertTrue(select.select([read], [], [], 5)[0])
        self.assertEqual(os.read(read, 1), b"")
        self.assertTrue(worker.alive())

    @pytest.mark.slow
    @unittest.skipUnless(os.name == "posix", "requires fork")
    def test_stalled_fork_hook_does_not_block_other_workers_shutdown(self) -> None:
        # Register a hook before Helion's without affecting later tests.
        script = textwrap.dedent(
            """
            import gc
            import os
            import threading

            launchers = []
            resumed = threading.Event()
            resume = threading.Event()

            def stall():
                launchers.append(threading.current_thread())
                resume.wait(30)
                resumed.set()

            # Fork hooks run in reverse registration order.
            active = False
            read, write = os.pipe()

            def check_collection():
                if not active:
                    os.write(write, b"on" if gc.isenabled() else b"off")

            os.register_at_fork(
                before=lambda: active and stall(), after_in_child=check_collection
            )
            from helion.autotuner.benchmark_worker import BenchmarkWorker, BenchmarkWorkerDied

            gc.enable()
            first = BenchmarkWorker()
            first._start()
            os.close(write)
            assert os.read(read, 3) == b"off", "GC enabled in early child hook"
            os.close(read)
            active = True
            try:
                try:
                    BenchmarkWorker(start_timeout=1)._start()
                except BenchmarkWorkerDied as error:
                    assert "did not start" in str(error)
                else:
                    raise AssertionError("start should time out")
                assert launchers
                assert gc.isenabled(), "fork timeout left garbage collection off"
                first.shutdown()
                assert not resumed.is_set(), "shutdown waited for the stalled fork"
            finally:
                resume.set()
                for launcher in launchers:
                    launcher.join(10)
                first.shutdown()
            """
        )
        subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            timeout=90,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        )

    @pytest.mark.slow
    @unittest.skipUnless(os.name == "posix", "requires fork")
    def test_benchmark_start_timeout_cancels_a_stalled_spawn(self) -> None:
        worker = BenchmarkWorker(start_timeout=0.5)
        self.addCleanup(worker.shutdown)
        started = time.monotonic()
        with (
            patch(
                "helion.autotuner.process_utils._spawn_worker",
                side_effect=lambda *_: time.sleep(60),
            ),
            self.assertRaisesRegex(BenchmarkWorkerDied, "did not start"),
        ):
            worker.run(_ReturnValue(7), timeout=30.0)
        self.assertLess(time.monotonic() - started, 15.0)
        self.assertIsNone(worker._fatal_error)
        self.assertIsNone(worker._process)

    @pytest.mark.slow
    def test_abandoned_reply_cannot_reach_the_next_job(self) -> None:
        worker = BenchmarkWorker()
        self.addCleanup(worker.shutdown)
        worker.run(_ReturnValue(None), timeout=30)
        assert worker._parent_connection is not None
        with (
            patch.object(
                worker._parent_connection, "poll", side_effect=KeyboardInterrupt
            ),
            self.assertRaises(KeyboardInterrupt),
        ):
            worker.run(_ReturnValue(7), timeout=30)
        self.assertEqual(worker.run(_ReturnValue(8), timeout=30), 8)

    @pytest.mark.slow
    @unittest.skipUnless(os.name == "posix", "requires fork")
    def test_monitor_start_failure_allows_another_worker(self) -> None:
        worker = BenchmarkWorker()
        self.addCleanup(worker.shutdown)
        with (
            patch(
                "helion.autotuner.process_utils._exec_monitor",
                side_effect=lambda *_: os._exit(1),
            ),
            self.assertRaisesRegex(
                BenchmarkWorkerDied, "monitor exited during startup"
            ),
        ):
            worker.run(_ReturnValue(7), timeout=30)
        self.assertEqual(worker.run(_ReturnValue(8), timeout=30), 8)

    def test_watchdog_closes_pipe_after_serialization_error(self) -> None:
        worker = BenchmarkWorker()
        process = Mock(pid=123, exitcode=-9)
        process.is_alive.return_value = True
        connection = Mock()
        worker._process = process
        worker._parent_connection = connection
        with (
            patch("helion.autotuner.benchmark_worker.threading.Timer") as timer,
            patch(
                "helion.autotuner.benchmark_worker._wait_for_exit", return_value=True
            ),
            self.assertRaisesRegex(ValueError, "serialization failed"),
        ):

            def send(job: object) -> None:
                timer.call_args.args[1]()
                raise ValueError("serialization failed")

            connection.send.side_effect = send
            worker.run(_ReturnValue(7), timeout=30.0)
        connection.close.assert_called_once()

    def test_lost_supervisor_prevents_respawn(self) -> None:
        worker = BenchmarkWorker()
        process = Mock(spec=SupervisedWorker, state="lost", pid=123)
        process.wait.return_value = True
        worker._process = process
        worker._parent_connection = Mock()
        with self.assertRaisesRegex(BenchmarkWorkerUnkillable, "lost the supervisor"):
            worker.run(_ReturnValue(7), timeout=30.0)
        process.close.assert_called_once()
        with self.assertRaises(BenchmarkWorkerUnkillable):
            worker.run(_ReturnValue(7), timeout=30.0)

    @pytest.mark.slow
    def test_interrupted_ready_wait_releases_the_worker(self) -> None:
        worker = BenchmarkWorker()
        pipe, other = mp.Pipe()
        with (
            pipe,
            other,
            patch.object(type(pipe), "poll", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            worker.run(_ReturnValue(7), timeout=30.0)
        self.assertIsNone(worker._process)
        self.assertIsNone(worker._parent_connection)

    @pytest.mark.slow
    @unittest.skipUnless(
        sys.platform == "linux" and hasattr(os, "waitid"), "uses procfs and waitid"
    )
    def test_shutdown_kills_descendants_before_releasing_the_group(self) -> None:
        owner = os.getpid()
        killpg = os.killpg
        owner_signals: list[int] = []

        def record(group: int, sig: int) -> None:
            if os.getpid() == owner:
                # The owner has no way to know that this ID is still safe.
                owner_signals.append(group)
                return
            killpg(group, sig)

        worker = BenchmarkWorker()
        with tempfile.TemporaryDirectory() as tmpdir, patch("os.killpg", record):
            pid_path = Path(tmpdir) / "child.pid"
            try:
                worker.run(_SpawnChild(str(pid_path), sleep=False), timeout=30.0)
            finally:
                worker.shutdown()
            self.assertEqual(owner_signals, [])
            self._assert_child_gone(pid_path)

    def _assert_child_gone(self, pid_path: Path) -> None:
        child_pid = int(pid_path.read_text())
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                state = Path(f"/proc/{child_pid}/stat").read_text().split()[2]
            except (FileNotFoundError, ProcessLookupError):
                state = "gone"
            if state in {"gone", "Z"}:
                break
            time.sleep(0.1)
        self.assertIn(state, {"gone", "Z"})

    @pytest.mark.slow
    @unittest.skipUnless(os.name == "posix", "requires fork")
    def test_supervisor_reports_closed_sentinel_before_exit(self) -> None:
        worker = BenchmarkWorker()
        with worker_pipe() as (parent, child):
            process = SupervisedWorker(
                "spawn", _close_descriptors_and_sleep, (600.0, None), job_pipe=child
            )
            process.start()
        worker._process = process
        worker._parent_connection = parent
        try:
            deadline = time.monotonic() + 60
            while not process.exiting and time.monotonic() < deadline:
                self.assertFalse(process.wait(0.1))
            self.assertTrue(process.exiting)
            with (
                patch.object(process, "kill"),
                patch("helion.autotuner.benchmark_worker._REAP_TIMEOUT_SECONDS", 0.1),
            ):
                worker._kill()
            self.assertIn(process, benchmark_worker_module._exiting)
            process.kill()
            self.assertFalse(benchmark_worker_module._reap_exiting())
            self.assertEqual(process.exitcode, -signal.SIGKILL)
        finally:
            worker.shutdown()
            process.close()
            self._forget_exiting(process)

    @pytest.mark.slow
    def test_timeout_kills_worker_process_group(self) -> None:
        worker = BenchmarkWorker()
        with tempfile.TemporaryDirectory() as tmpdir:
            pid_path = Path(tmpdir) / "child.pid"
            try:
                worker.run(_ReturnValue(None), timeout=30.0)
                with self.assertRaises(BenchmarkTimeout):
                    worker.run(_SpawnChild(str(pid_path), sleep=True), timeout=1.0)
                self._assert_child_gone(pid_path)
            finally:
                worker.shutdown()

    @pytest.mark.slow
    def test_watchdog_kills_worker_when_poll_timeout_is_ignored(self) -> None:
        original_poll = Connection.poll

        def poll_until_ready(
            self: Connection,
            timeout: float | None = None,
        ) -> bool:
            return original_poll(self, None)

        worker = BenchmarkWorker()
        try:
            self.assertEqual(worker.run(_ReturnValue(0), timeout=60.0), 0)
            t0 = time.time()
            with (
                patch.object(Connection, "poll", poll_until_ready),
                self.assertRaises(BenchmarkTimeout),
            ):
                worker.run(_Sleep(60), timeout=0.5)
            self.assertLess(time.time() - t0, 15.0)
            self.assertFalse(worker.alive())
            self.assertEqual(worker.run(_ReturnValue(7), timeout=30.0), 7)
        finally:
            worker.shutdown()

    def test_watchdog_keeps_connection_open_until_poll_returns(self) -> None:
        worker = BenchmarkWorker()
        connection, child_connection = mp.Pipe()
        process = Mock(pid=123)
        process.is_alive.side_effect = (True,)
        worker._process = process
        worker._parent_connection = connection
        watchdog_finished = threading.Event()
        original_kill = worker._kill_if_current
        original_poll = connection.poll

        def kill_then_notify(*args: Any, **kwargs: Any) -> None:
            try:
                original_kill(*args, **kwargs)
            finally:
                watchdog_finished.set()

        def poll_after_watchdog(timeout: float | None = None) -> bool:
            # Force the watchdog to finish before the waiting thread handles
            # EOF. Closing this descriptor from the watchdog can lose the
            # poll wakeup on macOS and hang the caller indefinitely.
            self.assertTrue(watchdog_finished.wait(timeout=5))
            self.assertFalse(connection.closed)
            return original_poll(1.0)

        try:
            with (
                patch.object(process, "kill", side_effect=child_connection.close),
                patch(
                    "helion.autotuner.benchmark_worker._wait_for_exit",
                    return_value=True,
                ),
                patch.object(worker, "_kill_if_current", kill_then_notify),
                patch.object(connection, "poll", poll_after_watchdog),
                self.assertRaises(BenchmarkTimeout),
            ):
                worker.run(_ReturnValue(7), timeout=0.1)
            self.assertTrue(connection.closed)
            self.assertFalse(worker.alive())
        finally:
            connection.close()
            child_connection.close()
            worker.shutdown()

    @pytest.mark.slow
    def test_sticky_error_kills_worker(self) -> None:
        # Errors matching _UNRECOVERABLE_RUNTIME_ERROR_RE force the worker
        # to be killed so the next call spawns a fresh CUDA context.
        worker = BenchmarkWorker()
        try:
            for job, error_type, message in [
                (
                    _RaiseRuntimeError("illegal memory access"),
                    RuntimeError,
                    "illegal memory access",
                ),
                (_raise_assertion_with_tensor, RuntimeError, "CUDA_ERROR_ASSERT"),
                (
                    _RaiseRuntimeError("cudaErrorIllegalAddress"),
                    RuntimeError,
                    "cudaErrorIllegalAddress",
                ),
                (
                    _raise_device_assertion,
                    RuntimeError,
                    "710: cudaErrorAssert",
                ),
            ]:
                with self.subTest(message=message):
                    previous = worker.run(_ReturnPid(), timeout=30.0)
                    with self.assertRaisesRegex(error_type, message) as ctx:
                        worker.run(job, timeout=30.0)
                    self.assertIs(type(ctx.exception), error_type)
                    if job is _raise_assertion_with_tensor:
                        torch.testing.assert_close(ctx.exception.args[1], torch.ones(1))
                    self.assertFalse(worker.alive())
                    self.assertNotEqual(
                        worker.run(_ReturnPid(), timeout=30.0), previous
                    )
        finally:
            worker.shutdown()

    @pytest.mark.slow
    def test_xpu_device_lost_kills_worker(self) -> None:
        message = (
            "level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)"
        )
        worker = BenchmarkWorker()
        try:
            with self.assertRaises(RuntimeError) as ctx:
                worker.run(_RaiseRuntimeError(message), timeout=30.0)
            self.assertIn("UR_RESULT_ERROR_DEVICE_LOST", str(ctx.exception))
            self.assertFalse(worker.alive())
            self.assertEqual(worker.run(_ReturnValue(42), timeout=30.0), 42)
        finally:
            worker.shutdown()

    @pytest.mark.slow
    def test_worker_crash_raises_died(self) -> None:
        worker = BenchmarkWorker()
        try:
            with self.assertRaises(BenchmarkWorkerDied):
                worker.run(_Crash(), timeout=30.0)
            self.assertFalse(worker.alive())
        finally:
            worker.shutdown()

    @pytest.mark.slow
    def test_unpickleable_worker_exception_is_serialized(self) -> None:
        worker = BenchmarkWorker()
        try:
            with self.assertRaises(BenchmarkSubprocessError) as ctx:
                worker.run(_RaiseUnpickleableLocalException(), timeout=30.0)
            self.assertIn("could not restore the worker exception", str(ctx.exception))
            self.assertIn("LocalError: local exception", str(ctx.exception))
            self.assertTrue(worker.alive())
            self.assertEqual(worker.run(_ReturnValue(7), timeout=30.0), 7)
        finally:
            worker.shutdown()

    def test_job_exception_carries_the_last_phase_the_job_reported(self) -> None:
        """The search tells a candidate that fails in its compile and first
        call from one that fails afterwards by the phase ``run`` notes on
        the exception it re-raises, whatever deadlines the job is held to."""
        self.assertIsNone(job_phase(RuntimeError("not a job's")))
        for reports, phase in (
            ((), None),
            ((_PhaseReport(PHASE_COMPILED),), PHASE_COMPILED),
        ):
            with self.subTest(phase=phase):
                worker = BenchmarkWorker()
                process = Mock(pid=123)
                process.is_alive.return_value = True
                connection = Mock()
                connection.poll.return_value = True
                # (what the worker's loop sends for a job that raises)
                failure = benchmark_worker_module._WorkerFailure.capture(
                    RuntimeError("the job's")
                )
                replies = iter([*reports, failure])
                connection.recv.side_effect = lambda replies=replies: next(replies)
                worker._process = process
                worker._parent_connection = connection

                with self.assertRaisesRegex(RuntimeError, "the job's") as raised:
                    worker.run(_ReturnValue(0), timeout=30.0)

                self.assertEqual(job_phase(raised.exception), phase)
                self.assertIs(worker._process, process)

    def _job_error_in_the_parent(
        self, error: BaseException
    ) -> tuple[BaseException, bool]:
        """What ``BenchmarkWorker.run`` raises for a job that raised
        ``error``, an exception the parent cannot restore, after its compile
        phase, and whether it then killed the worker, so that the next job
        starts a fresh one."""
        worker = BenchmarkWorker()
        process = Mock(pid=123)
        process.is_alive.return_value = True
        parent_connection, child_connection = mp.Pipe(duplex=True)
        worker._process = process
        worker._parent_connection = parent_connection
        try:
            # What the worker's loop sends.
            child_connection.send(_PhaseReport(PHASE_COMPILED))
            child_connection.send(benchmark_worker_module._WorkerFailure.capture(error))
            with (
                patch.object(process, "kill") as kill,
                patch(
                    "helion.autotuner.benchmark_worker._wait_for_exit",
                    return_value=True,
                ),
                self.assertRaises(Exception) as raised,
            ):
                worker.run(_ReturnValue(0), timeout=30.0)
        finally:
            parent_connection.close()
            child_connection.close()
        self.assertEqual(job_phase(raised.exception), PHASE_COMPILED)
        killed = worker._process is None
        if killed:
            kill.assert_called_once_with()
        else:
            kill.assert_not_called()
        # It arrives by the worker's text: as a ``RuntimeError`` where the
        # worker read a sticky error in it, which is what killed the worker.
        self.assertIs(
            type(raised.exception),
            RuntimeError if killed else BenchmarkSubprocessError,
        )
        return raised.exception, killed

    def test_sticky_error_under_the_drivers_name_replaces_the_worker(self) -> None:
        """A launcher that calls the CUDA driver itself raises an error by
        the driver's name for it (``CUDA_ERROR_ILLEGAL_ADDRESS (error code:
        700)``), not by the runtime's wording that PyTorch raises (``an
        illegal memory access was encountered``). The context is as poisoned
        under either: the worker is replaced, for every error CUDA documents
        as fatal to the context. An error that leaves the context usable
        keeps it."""
        for errors, sticky in (
            (_STICKY_CUDA_ERRORS, True),
            (_RECOVERABLE_CUDA_ERRORS, False),
        ):
            for code, name, _text in errors:
                with self.subTest(name=name):
                    raised, killed = self._job_error_in_the_parent(
                        _CodedError(code, name)
                    )

                    self.assertEqual(
                        str(raised),
                        "the parent could not restore the worker exception: "
                        f"{_CodedError.__module__}._CodedError: "
                        f"\n{name} (error code: {code})\n- note: error code {code}",
                    )
                    self.assertEqual(match_unrecoverable_runtime_error(raised), sticky)
                    self.assertEqual(killed, sticky)

    def test_sticky_error_in_pytorchs_wording_replaces_the_worker(self) -> None:
        """The same errors as PyTorch raises them: the runtime's error
        string behind ``CUDA error: ``, with PyTorch's hints after it. In a
        job's error the worker is replaced, and an error of this process
        reads the same (what the in-process paths ask). The hints alone,
        after an error that leaves the context usable, replace nothing."""
        for errors, sticky in (
            (_STICKY_CUDA_ERRORS, True),
            (_RECOVERABLE_CUDA_ERRORS, False),
        ):
            for code, _name, text in errors:
                with self.subTest(text=text):
                    wording = f"CUDA error: {text}{_PYTORCH_CUDA_ERROR_HINTS}"
                    raised, killed = self._job_error_in_the_parent(
                        _CodedError(code, wording)
                    )

                    prefix, wording_line = str(raised).splitlines()[:2]
                    self.assertEqual(
                        prefix,
                        "the parent could not restore the worker exception: "
                        f"{_CodedError.__module__}._CodedError: ",
                    )
                    self.assertEqual(wording_line, f"CUDA error: {text}")
                    self.assertEqual(match_unrecoverable_runtime_error(raised), sticky)
                    self.assertEqual(killed, sticky)
                    self.assertEqual(
                        match_unrecoverable_runtime_error(RuntimeError(wording)),
                        sticky,
                    )

    @skipUnlessCuteAvailable("raises the CuTe DSL's own CUDA runtime error")
    def test_sticky_cuda_error_of_the_cute_dsl_replaces_the_worker(self) -> None:
        """The same with the exception the DSL raises for a launch, under
        both names it gives the error: the runtime's
        (``cudaErrorIllegalAddress``) for a launch it makes itself, whose
        result ``JitExecutor.run_compiled_program`` reads as a
        ``cudaError_t``, and the driver's, its helper's default, for a fast
        relaunch. The parent cannot rebuild that exception from its pickle
        (its constructor takes a code and a name), so it arrives by the
        worker's text, which names the error. An error of this process
        reads the same."""
        from cuda.bindings import driver
        from cuda.bindings import runtime
        from cutlass.base_dsl.runtime import cuda as dsl_cuda

        # The DSL ends the text of some errors with a listing of the devices,
        # for which it initializes the CUDA driver: on a busy host that call
        # has stalled this test for minutes. Nothing here reads the listing,
        # so the errors get the one of a host without a device.
        no_device = dsl_cuda.DeviceInfo()
        no_device.initialization_failed = True

        def driver_error_name(error: driver.CUresult) -> tuple[driver.CUresult, bytes]:
            """``cuGetErrorName`` without the driver library, which the call
            loads and a host without a GPU (the CPU lane of CI) does not
            have: the driver's name of an error is its enumerator's."""
            return driver.CUresult.CUDA_SUCCESS, error.name.encode()

        with (
            patch.object(dsl_cuda, "get_device_info", return_value=no_device),
            patch.object(dsl_cuda.cuda, "cuGetErrorName", driver_error_name),
        ):
            for errors, sticky in (
                (_STICKY_CUDA_ERRORS, True),
                (_RECOVERABLE_CUDA_ERRORS, False),
            ):
                for code, driver_name, _text in errors:
                    for spelling, name in (
                        (driver.CUresult, driver_name),
                        (runtime.cudaError_t, runtime.cudaError_t(code).name),
                    ):
                        with self.subTest(name=name):
                            error = dsl_cuda.create_cuda_runtime_error(code, spelling)
                            raised, killed = self._job_error_in_the_parent(error)

                            self.assertIn(name, str(error))
                            self.assertEqual(
                                str(raised),
                                "the parent could not restore the worker exception: "
                                f"cutlass.base_dsl.common.DSLCudaRuntimeError: {error}",
                            )
                            self.assertEqual(killed, sticky)
                            self.assertEqual(
                                match_unrecoverable_runtime_error(error), sticky
                            )

    @skipUnlessCuteAvailable("reads CUDA's errors from the DSL's CUDA bindings")
    def test_sticky_pattern_matches_the_installed_cudas_fatal_errors_alone(
        self,
    ) -> None:
        """Every error the installed CUDA has, under the driver's name for
        it, under the runtime's name and in the runtime's own error string:
        the pattern matches the ones listed as sticky and, but for the
        string of one error CUDA retired, no other. An error CUDA rewords
        or renames is missed here before it is missed in a search."""
        from cuda.bindings import driver
        from cuda.bindings import runtime

        sticky = {code for code, _name, _text in _STICKY_CUDA_ERRORS}
        for error in driver.CUresult:
            with self.subTest(name=error.name):
                self.assertEqual(
                    match_unrecoverable_runtime_error(RuntimeError(error.name)),
                    int(error) in sticky,
                )
        for error in runtime.cudaError_t:
            # (what the DSL reads to name a launch's error)
            name = runtime.cudaGetErrorName(error)[1].decode()
            with self.subTest(name=name):
                self.assertEqual(
                    match_unrecoverable_runtime_error(RuntimeError(name)),
                    int(error) in sticky,
                )
        # One more string reads as sticky: "unspecified launch failure in
        # prior launch", which holds the launch failure's. It belongs to
        # ``cudaErrorPriorLaunchFailure``, an error of the device emulation
        # that CUDA 3.1 removed; the driver has no such error.
        prior_launch_failure = int(runtime.cudaError_t.cudaErrorPriorLaunchFailure)
        for error in runtime.cudaError_t:
            text = runtime.cudaGetErrorString(error)[1].decode()
            with self.subTest(code=int(error), text=text):
                self.assertEqual(
                    match_unrecoverable_runtime_error(
                        RuntimeError(f"CUDA error: {text}")
                    ),
                    int(error) in sticky or int(error) == prior_launch_failure,
                )

    def test_job_exception_that_refuses_attributes_carries_the_phase_note(
        self,
    ) -> None:
        """An exception class can refuse attributes it does not define. The
        phase note is kept in the instance's own dict, past the class: the
        job's error is the one raised, it carries the job's phase, and a
        sticky one still replaces the worker."""
        with self.assertRaisesRegex(AttributeError, "is sealed"):
            _SealedError("refuses").note = PHASE_COMPILED
        for text, sticky in (
            ("ordinary failure", False),
            ("CUDA error: an illegal memory access was encountered", True),
        ):
            with self.subTest(sticky=sticky):
                worker = BenchmarkWorker()
                process = Mock(pid=123)
                process.is_alive.return_value = True
                parent_connection, child_connection = mp.Pipe(duplex=True)
                worker._process = process
                worker._parent_connection = parent_connection
                try:
                    # What the worker's loop sends for a job that raises
                    # a ``_SealedError`` after its compile phase.
                    child_connection.send(_PhaseReport(PHASE_COMPILED))
                    child_connection.send(
                        benchmark_worker_module._WorkerFailure.capture(
                            _SealedError(text)
                        )
                    )
                    with (
                        patch.object(process, "kill") as kill,
                        patch(
                            "helion.autotuner.benchmark_worker._wait_for_exit",
                            return_value=True,
                        ),
                        self.assertRaisesRegex(_SealedError, text) as raised,
                    ):
                        worker.run(_ReturnValue(0), timeout=30.0)
                finally:
                    parent_connection.close()
                    child_connection.close()

                self.assertEqual(job_phase(raised.exception), PHASE_COMPILED)
                if sticky:
                    kill.assert_called_once_with()
                    self.assertIsNone(worker._process)
                else:
                    kill.assert_not_called()
                    self.assertIs(worker._process, process)

    @pytest.mark.slow
    def test_unrebuildable_job_exception_crosses_the_pipe_with_text_and_phase(
        self,
    ) -> None:
        worker = BenchmarkWorker()
        try:
            pid = worker.run(_ReturnPid(), timeout=30.0)
            for phase in (None, PHASE_COMPILED):
                with self.assertRaises(BenchmarkSubprocessError) as raised:
                    worker.run(
                        _RaiseCodedError(
                            901, "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED", phase
                        ),
                        timeout=30.0,
                    )
                self.assertEqual(
                    str(raised.exception),
                    "the parent could not restore the worker exception: "
                    f"{_CodedError.__module__}._CodedError: "
                    "\nCUDA_ERROR_STREAM_CAPTURE_INVALIDATED (error code: 901)\n"
                    "- note: error code 901",
                )
                self.assertEqual(job_phase(raised.exception), phase)
            # The worker lived through both ...
            self.assertEqual(worker.run(_ReturnPid(), timeout=30.0), pid)
            # ... and is replaced after a sticky error raised this way.
            with self.assertRaisesRegex(
                RuntimeError, "illegal memory access"
            ) as raised:
                worker.run(
                    _RaiseCodedError(
                        700,
                        "CUDA error: an illegal memory access was encountered",
                        PHASE_COMPILED,
                    ),
                    timeout=30.0,
                )
            self.assertIs(type(raised.exception), RuntimeError)
            self.assertEqual(job_phase(raised.exception), PHASE_COMPILED)
            self.assertFalse(worker.alive())
            self.assertNotEqual(worker.run(_ReturnPid(), timeout=30.0), pid)
        finally:
            worker.shutdown()

    @pytest.mark.slow
    def test_unreadable_trace_error_reaches_the_parent_as_itself(self) -> None:
        # The provider tells a window the trace could not read from a config
        # that does not run by the error's type: it crosses the process
        # boundary as itself, and the worker lives on for the next job.
        worker = BenchmarkWorker()
        try:
            first_pid = worker.run(_ReturnPid(), timeout=30.0)
            with self.assertRaises(KernelTraceUnreadable) as ctx:
                worker.run(
                    _RaiseKernelTraceUnreadable("kernel timer could not split"),
                    timeout=30.0,
                )
            self.assertIn("could not split", str(ctx.exception))
            self.assertTrue(worker.alive())
            self.assertEqual(worker.run(_ReturnPid(), timeout=30.0), first_pid)
            with self.assertRaises(KeyboardInterrupt):
                worker.run(_raise_interrupted_formatter, timeout=30)
            with self.assertRaises(asyncio.CancelledError):
                worker.run(_raise_cancelled_formatter, timeout=30)
            for job in (_raise_unpickleable_exit, _raise_wrongly_restored_exit):
                with self.assertRaises(SystemExit):
                    worker.run(job, timeout=30)
            self.assertEqual(worker.run(_ReturnPid(), timeout=30), first_pid)
            with self.assertRaises(asyncio.CancelledError):
                worker.run(_raise_interrupted_reduction, timeout=30)
            self.assertFalse(worker.alive())
        finally:
            worker.shutdown()

    @pytest.mark.slow
    def test_out_of_memory_after_successful_jobs_retries_on_a_fresh_worker(
        self,
    ) -> None:
        # A worker that has run jobs can hold the memory a job needs itself
        # (free blocks of its caching allocator, which a driver allocation
        # cannot use; the modules it loaded): every later job would fail the
        # same way while it lives, so the job reruns on a fresh worker.
        warnings: list[str] = []
        worker = BenchmarkWorker(log_warning=warnings.append)
        try:
            first_pid = worker.run(_ReturnPid(), timeout=30.0)
            retried_pid = worker.run(_OutOfMemoryInProcess(first_pid), timeout=30.0)
            self.assertNotEqual(retried_pid, first_pid)
            self.assertTrue(worker.alive())
            self.assertEqual(len(warnings), 1)
            self.assertIn(
                "ran out of device memory after 1 successful job(s)", warnings[0]
            )
            self.assertIn("Triton Error [CUDA]: out of memory", warnings[0])
        finally:
            worker.shutdown()

    def _run_out_of_memory(self, worker: BenchmarkWorker) -> int:
        """Run a job that runs out of memory wherever it runs; the pid of the
        worker that raised (the retry's, when retried)."""
        with self.assertRaisesRegex(RuntimeError, "out of memory") as ctx:
            worker.run(_OutOfMemory(), timeout=30.0)
        return int(str(ctx.exception).rsplit(" ", 1)[1])

    @pytest.mark.slow
    def test_out_of_memory_replaces_the_worker_and_backs_off_retries(self) -> None:
        # Every out-of-memory error replaces the worker that raised it, the
        # retry's included: the failing kernel can itself raise the
        # local-memory high-water mark the process keeps. A fresh worker's
        # error is the job's own and is not retried; one that recurs on the
        # retry doubles the successful jobs required before the next retry.
        warnings: list[str] = []
        worker = BenchmarkWorker(log_warning=warnings.append)
        try:
            failed = self._run_out_of_memory(worker)
            self.assertEqual(warnings, [])
            self.assertNotEqual(worker.run(_ReturnPid(), timeout=30.0), failed)
            failed = self._run_out_of_memory(worker)  # retried, runs out again
            self.assertEqual(len(warnings), 2)
            self.assertIn("in a fresh benchmark worker too", warnings[1])
            self.assertIn("the next retry needs 2 successful job(s)", warnings[1])
            self.assertNotEqual(worker.run(_ReturnPid(), timeout=30.0), failed)
            failed = self._run_out_of_memory(worker)  # 1 of 2 jobs: not retried
            self.assertEqual(len(warnings), 2)
            self.assertNotEqual(worker.run(_ReturnPid(), timeout=30.0), failed)
        finally:
            worker.shutdown()

    @pytest.mark.slow
    def test_out_of_memory_retry_that_succeeds_resets_the_back_off(self) -> None:
        warnings: list[str] = []
        worker = BenchmarkWorker(log_warning=warnings.append)
        try:
            worker.run(_ReturnPid(), timeout=30.0)
            self._run_out_of_memory(worker)  # retried in vain: 2 jobs from now on
            worker.run(_ReturnPid(), timeout=30.0)
            pid = worker.run(_ReturnPid(), timeout=30.0)
            retried = worker.run(_OutOfMemoryInProcess(pid), timeout=30.0)
            self.assertNotEqual(retried, pid)
            # 1 job (the retry) in the new worker suffices again
            self.assertNotEqual(
                worker.run(_OutOfMemoryInProcess(retried), timeout=30.0), retried
            )
            self.assertEqual(len(warnings), 4)
        finally:
            worker.shutdown()

    def test_device_out_of_memory_matches_allocator_runtime_and_driver(self) -> None:
        for message in (
            "CUDA out of memory. Tried to allocate 384.00 MiB.",
            "HIP out of memory. Tried to allocate 2.00 MiB.",
            "CUDA error: out of memory",
            "CUDA driver error: out of memory",
            "Triton Error [CUDA]: out of memory",
            "Triton Error [HIP]:  Code: 2, Message: out of memory",
        ):
            self.assertTrue(match_device_out_of_memory(RuntimeError(message)), message)
        self.assertTrue(match_device_out_of_memory(torch.OutOfMemoryError()))
        for message in (
            "out of resource: shared memory, Required: 262184",
            "Triton Error [CUDA]: invalid argument",
            "CUDA error: an illegal memory access was encountered",
        ):
            self.assertFalse(match_device_out_of_memory(RuntimeError(message)), message)

    def test_unrecoverable_runtime_error_matches_xpu_device_lost(self) -> None:
        for message in (
            "level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)",
            "ZE_RESULT_ERROR_DEVICE_LOST",
        ):
            self.assertTrue(
                match_unrecoverable_runtime_error(RuntimeError(message)), message
            )
        self.assertFalse(
            match_unrecoverable_runtime_error(
                RuntimeError(
                    "Error during Intel kernel launch: level_zero backend failed "
                    "with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)"
                )
            )
        )


@pytest.mark.cpu_only
class TestSuspiciousRebenchmark(unittest.TestCase):
    @pytest.mark.slow
    def test_unrestorable_assertion_retires_the_finalist(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(autotune_benchmark_subprocess=True)
        provider.log = Mock()
        # (counts the re-timing that raises and keeps its worker)
        provider._autotune_metrics = AutotuneMetrics()
        worker = BenchmarkWorker()
        try:
            with (
                patch.object(
                    provider, "_subprocess_benchmark_enabled", return_value=True
                ),
                patch.object(
                    provider,
                    "_run_subprocess_benchmark_job",
                    side_effect=lambda fn, **kwargs: worker.run(fn, timeout=30),
                ),
            ):
                results = provider.benchmark_isolated(
                    [
                        _raise_device_assertion,
                        _ReturnPid(),
                        _raise_unprintable_assertion,
                        _ReturnPid(),
                        _raise_process_local_assertion,
                        _raise_parent_only_assertion,
                        _raise_prelude_assertion,
                        _raise_local_string_assertion,
                    ],
                    warmup=1,
                    rep=1,
                )
            assert results is not None
            (
                unrestorable,
                first_pid,
                unprintable,
                next_pid,
                process_local,
                parent_only,
                prelude,
                local_string,
            ) = results
            self.assertIsNone(prelude)
            self.assertEqual(local_string, IsolatedBenchmarkFailure("error"))
            self.assertEqual(unrestorable, IsolatedBenchmarkFailure("error"))
            self.assertEqual(unprintable, IsolatedBenchmarkFailure("error"))
            self.assertEqual(process_local, IsolatedBenchmarkFailure("error"))
            self.assertIsNone(parent_only)
            self.assertIsInstance(first_pid, float)
            self.assertIsInstance(next_pid, float)
            self.assertNotEqual(first_pid, next_pid)
            self.assertTrue(
                any(
                    "CUDA_ERROR_ASSERT: child status 710" in call.args[0]
                    for call in provider.log.warning.call_args_list
                )
            )
        finally:
            worker.shutdown()

    def test_isolated_unkillable_worker_is_fatal(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(autotune_benchmark_subprocess=True)
        provider.log = Mock()
        provider._autotune_metrics = AutotuneMetrics()

        with (
            patch.object(provider, "_subprocess_benchmark_enabled", return_value=True),
            patch.object(
                provider,
                "_run_subprocess_benchmark_job",
                side_effect=BenchmarkWorkerUnkillable("worker remained alive"),
            ),
            self.assertRaisesRegex(BenchmarkWorkerUnkillable, "remained alive"),
        ):
            provider.benchmark_isolated(
                [cast("CompiledConfig", object())],
                warmup=1,
                rep=100,
            )

        self.assertEqual(
            provider._autotune_metrics.num_isolated_rebenchmark_timeouts, 0
        )

    def test_isolated_timeout_is_distinct_from_unavailable_timing(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(autotune_benchmark_subprocess=True)
        provider.log = Mock()
        provider._autotune_metrics = AutotuneMetrics()

        with (
            patch.object(provider, "_subprocess_benchmark_enabled", return_value=True),
            patch.object(
                provider,
                "_run_subprocess_benchmark_job",
                side_effect=BenchmarkTimeout("timed out"),
            ),
        ):
            results = provider.benchmark_isolated(
                [cast("CompiledConfig", object())],
                warmup=1,
                rep=100,
            )

        self.assertEqual(results, [IsolatedBenchmarkFailure("timeout")])
        self.assertEqual(
            provider._autotune_metrics.num_isolated_rebenchmark_timeouts, 1
        )
        self.assertEqual(
            provider._autotune_metrics.to_dict()["num_isolated_rebenchmark_timeouts"],
            1,
        )

        with (
            patch.object(provider, "_subprocess_benchmark_enabled", return_value=True),
            patch.object(
                provider,
                "_run_subprocess_benchmark_job",
                side_effect=BenchmarkWorkerDied("worker exited"),
            ),
        ):
            results = provider.benchmark_isolated(
                [cast("CompiledConfig", object())],
                warmup=1,
                rep=100,
            )

        self.assertEqual(results, [None])
        self.assertEqual(
            provider._autotune_metrics.num_isolated_rebenchmark_timeouts, 1
        )

    def _provider_with_fakes(self) -> LocalBenchmarkProvider:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(
            autotune_benchmark_subprocess=True, autotune_accuracy_check=True
        )
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=None
        )
        provider.log = Mock()
        provider._autotune_metrics = AutotuneMetrics()
        provider._compile_failure_config_ids = []
        provider._worker_failure_config_ids = []
        return provider

    def _retime(
        self, provider: LocalBenchmarkProvider, errors: list[Exception]
    ) -> list[object]:
        fns = [cast("CompiledConfig", object()) for _ in errors]
        with (
            patch.object(provider, "_subprocess_benchmark_enabled", return_value=True),
            patch.object(provider, "_run_subprocess_benchmark_job", side_effect=errors),
        ):
            timings = provider.benchmark_isolated(
                fns, warmup=1, rep=100, desc="Generation 3: verifying top configs"
            )
        assert timings is not None
        return list(timings)

    def test_retiming_that_raises_in_the_worker_is_warned_about_and_counted(
        self,
    ) -> None:
        """A re-timing whose job raises in a worker that survives gives no
        reading: the search hears the error and its metrics count it."""
        provider = self._provider_with_fakes()
        fn = cast("CompiledConfig", object())
        config = Config(block_sizes=[4])
        provider.register_isolated_candidates([fn], [config])
        error = RuntimeError(
            "CUDA error: operation failed due to a previous error during capture"
        )

        with (
            patch.object(provider, "_subprocess_benchmark_enabled", return_value=True),
            patch.object(provider, "_run_subprocess_benchmark_job", side_effect=error),
        ):
            timings = provider.benchmark_isolated(
                [fn], warmup=1, rep=100, desc="Generation 3: verifying top configs"
            )

        self.assertEqual(timings, [None])
        provider.log.warning.assert_called_once_with(
            f"Generation 3: verifying top configs subprocess raised for {config!r}: "
            "RuntimeError: CUDA error: operation failed due to a previous error "
            "during capture"
        )
        metrics = provider._autotune_metrics
        self.assertEqual(metrics.num_worker_job_exceptions, 1)
        self.assertEqual(metrics.num_isolated_rebenchmark_exceptions, 1)
        self.assertEqual(metrics.num_isolated_rebenchmark_timeouts, 0)
        self.assertEqual(metrics.to_dict()["num_worker_job_exceptions"], 1)
        self.assertEqual(metrics.to_dict()["num_isolated_rebenchmark_exceptions"], 1)

    def test_repeated_worker_exception_is_warned_about_as_its_count_doubles(
        self,
    ) -> None:
        """The count line quotes the first line of the error it counts, so
        two errors of one type are told apart."""
        provider = self._provider_with_fakes()
        capture = "operation failed due to a previous error during capture"
        # (the text of a CuTe DSL error opens with a blank line)
        launch = "\nCUDA_ERROR_INVALID_VALUE (error code: 1)\n- note: error code 1"
        # An exception the parent restores is reported by the text it had
        # in the worker, whatever its own formatter does in this process:
        # two errors of one such class are told apart by that text too.
        names = {
            901: "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED",
            1: "CUDA_ERROR_INVALID_VALUE",
        }

        def sent(code: int) -> str:
            """The first line of its text."""
            return f"{names[code]} (error code: {code})"

        def restored(code: int) -> Exception:
            """An ``_UnprintableError`` as ``BenchmarkWorker.run`` restores
            it for a job that raised it."""
            error = benchmark_worker_module._WorkerFailure.capture(
                _UnprintableError(f"{sent(code)}\n- note: error code {code}")
            ).restore()
            assert isinstance(error, _UnprintableError)
            return error

        timings = self._retime(
            provider,
            [RuntimeError(capture) for _ in range(5)]
            + [RuntimeError(launch) for _ in range(2)]
            + [ValueError("Invalid GPU-only timing: 0.0")]
            + [restored(901), restored(901), restored(1), restored(1)],
        )

        self.assertEqual(timings, [None] * 12)
        subject = "Generation 3: verifying top configs subprocess raised"

        def again(retimings: int, first_line: str, name: str = "RuntimeError") -> str:
            return (
                f"{subject} an error again, {retimings} re-timings so far: "
                f"{name}: {first_line}"
            )

        def first(code: int) -> str:
            return (
                f"{subject}: _UnprintableError: {sent(code)}\n- note: error code {code}"
            )

        self.assertEqual(
            [call.args[0] for call in provider.log.warning.call_args_list],
            [
                f"{subject}: RuntimeError: {capture}",
                again(2, capture),
                again(4, capture),
                f"{subject}: RuntimeError: {launch}",
                again(2, "CUDA_ERROR_INVALID_VALUE (error code: 1)"),
                f"{subject}: ValueError: Invalid GPU-only timing: 0.0",
                first(901),
                again(2, sent(901), "_UnprintableError"),
                first(1),
                again(2, sent(1), "_UnprintableError"),
            ],
        )
        # Every repeat keeps its own line in the debug log.
        self.assertEqual(
            [call.args[0] for call in provider.log.debug.call_args_list],
            [f"{subject}: RuntimeError: {capture}"] * 4
            + [f"{subject}: RuntimeError: {launch}", first(901), first(1)],
        )
        self.assertEqual(provider._autotune_metrics.num_worker_job_exceptions, 12)
        self.assertEqual(
            provider._autotune_metrics.num_isolated_rebenchmark_exceptions, 12
        )

    def _time_candidates(
        self, provider: LocalBenchmarkProvider, errors: list[Exception]
    ) -> None:
        """One candidate's timing job per error, which raises it."""
        for index, error in enumerate(errors):
            with patch.object(
                provider, "_run_subprocess_benchmark_job", side_effect=[error]
            ):
                result = provider._benchmark_function_subprocess(
                    Config(block_sizes=[2**index]), cast("CompiledConfig", object())
                )
            self.assertEqual(result, math.inf)

    def test_many_distinct_candidate_exceptions_are_warned_about_up_to_a_limit(
        self,
    ) -> None:
        """Errors that quote their config are all different: a search warns
        about the first of them in full, says once that it stops, and keeps
        counting the errors it has warned about."""
        provider = self._provider_with_fakes()
        limit = 3

        with patch(
            "helion.autotuner.benchmark_provider._WORKER_EXCEPTION_WARNINGS", limit
        ):
            self._time_candidates(
                provider,
                [
                    _after_compile(RuntimeError(f"error {index}"))
                    for index in [*range(limit + 3), 0]
                ],
            )

        def raised(index: int) -> str:
            config = Config(block_sizes=[2**index])
            return f"Benchmark subprocess raised for {config!r}"

        warnings = [call.args[0] for call in provider.log.warning.call_args_list]
        self.assertEqual(
            warnings[:limit],
            [f"{raised(index)}: RuntimeError: error {index}" for index in range(limit)],
        )
        self.assertEqual(len(warnings), limit + 2)
        self.assertTrue(
            warnings[limit].startswith(
                f"{raised(limit)}: RuntimeError: error {limit}\n"
            )
        )
        self.assertIn(f"more than {limit} different errors", warnings[limit])
        self.assertEqual(
            warnings[-1],
            "Benchmark subprocess raised an error again, 2 candidate jobs so "
            "far: RuntimeError: error 0",
        )
        self.assertEqual(
            [call.args[0] for call in provider.log.debug.call_args_list],
            [
                f"{raised(limit + 1)}: RuntimeError: error {limit + 1}",
                f"{raised(limit + 2)}: RuntimeError: error {limit + 2}",
                f"{raised(limit + 3)}: RuntimeError: error 0",
            ],
        )
        self.assertEqual(
            provider._autotune_metrics.num_worker_job_exceptions, limit + 4
        )

    def test_retiming_exception_is_warned_about_past_the_limit_of_candidates(
        self,
    ) -> None:
        """The limit on different errors is the candidates': once they have
        filled it, a re-timing that loses its reading is still warned about,
        with an error the candidates raised before or with a new one."""
        provider = self._provider_with_fakes()
        limit = 2
        capture = "operation failed due to a previous error during capture"
        subject = "Generation 3: verifying top configs subprocess raised"

        with patch(
            "helion.autotuner.benchmark_provider._WORKER_EXCEPTION_WARNINGS", limit
        ):
            self._time_candidates(
                provider,
                [
                    _after_compile(RuntimeError(f"error {index}"))
                    for index in range(limit + 2)
                ],
            )
            provider.log.warning.reset_mock()
            timings = self._retime(
                provider,
                [RuntimeError(capture), RuntimeError("error 0")]
                + [RuntimeError(f"other error {index}") for index in range(limit + 1)],
            )

        self.assertEqual(timings, [None] * (limit + 3))
        self.assertEqual(
            [call.args[0] for call in provider.log.warning.call_args_list],
            [f"{subject}: RuntimeError: {capture}", f"{subject}: RuntimeError: error 0"]
            + [
                f"{subject}: RuntimeError: other error {index}"
                for index in range(limit + 1)
            ],
        )
        metrics = provider._autotune_metrics
        self.assertEqual(metrics.num_worker_job_exceptions, 2 * limit + 5)
        self.assertEqual(metrics.num_isolated_rebenchmark_exceptions, limit + 3)

    def test_candidate_job_that_raises_past_its_compile_is_warned_about_and_counted(
        self,
    ) -> None:
        """The candidate's timing job once the candidate has compiled and
        run, and its accuracy check: the candidate is dropped as before, and
        the error is no longer only in the debug log."""
        config = Config(block_sizes=[8])
        fn = cast("CompiledConfig", object())
        text = "operation failed due to a previous error during capture"
        for job, timing, accuracy in (
            ("Benchmark", _after_compile(RuntimeError(text)), None),
            ("Accuracy check", 1.5, RuntimeError(text)),
            # (a class that refuses attributes carries its job's phase too)
            ("Benchmark", _after_compile(_SealedError(text)), None),
        ):
            error = accuracy if accuracy is not None else timing
            with self.subTest(job=job, error=type(error).__name__):
                provider = self._provider_with_fakes()
                with (
                    patch.object(
                        provider, "_run_subprocess_benchmark_job", side_effect=[timing]
                    ),
                    patch.object(
                        provider,
                        "_run_subprocess_accuracy_check_job",
                        side_effect=[accuracy],
                    ),
                ):
                    result = provider._benchmark_function_subprocess(config, fn)

                self.assertEqual(result, math.inf)
                provider.log.warning.assert_called_once_with(
                    f"{job} subprocess raised for {config!r}: "
                    f"{type(error).__name__}: {error}"
                )
                metrics = provider._autotune_metrics
                self.assertEqual(metrics.num_worker_job_exceptions, 1)
                self.assertEqual(metrics.num_isolated_rebenchmark_exceptions, 0)
                self.assertEqual(metrics.num_compile_failures, 1)
                self.assertEqual(metrics.num_worker_failures, 0)

        # An exception the parent cannot restore (the CuTe DSL's CUDA runtime
        # error, one that does not pickle) arrives as a
        # ``BenchmarkSubprocessError`` with the worker's text. The candidate
        # then has no reading: the search warns about it and counts it with
        # the worker failures, not with the jobs that raised.
        unrestored = benchmark_worker_module._WorkerFailure.capture(
            _CodedError(901, "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED")
        ).restore()
        self.assertIs(type(unrestored), BenchmarkSubprocessError)
        for job, timing, accuracy in (
            ("Benchmark", _after_compile(unrestored), None),
            ("Accuracy check", 1.5, unrestored),
        ):
            with self.subTest(job=job, error="unrestored"):
                provider = self._provider_with_fakes()
                with (
                    patch.object(
                        provider, "_run_subprocess_benchmark_job", side_effect=[timing]
                    ),
                    patch.object(
                        provider,
                        "_run_subprocess_accuracy_check_job",
                        side_effect=[accuracy],
                    ),
                ):
                    result = provider._benchmark_function_subprocess(config, fn)

                self.assertEqual(result, math.inf)
                provider.log.warning.assert_called_once_with(
                    f"{job} subprocess failed for {config!r}: "
                    "the parent could not restore the worker exception: "
                    f"{_CodedError.__module__}._CodedError: "
                    "\nCUDA_ERROR_STREAM_CAPTURE_INVALIDATED (error code: 901)\n"
                    "- note: error code 901"
                )
                metrics = provider._autotune_metrics
                self.assertEqual(metrics.num_worker_job_exceptions, 0)
                self.assertEqual(metrics.num_compile_failures, 0)
                self.assertEqual(metrics.num_worker_failures, 1)

    def test_worker_job_errors_are_counted_and_not_warned_about_under_ignore_errors(
        self,
    ) -> None:
        """``autotune_ignore_errors`` skips the logging of autotune errors:
        a re-timing, a candidate's timing job past its compile and its
        accuracy check that raise in the worker are counted for the
        end-of-search summary and warned about nowhere, however often an
        error repeats and however many different ones there are. Each job's
        error is a DEBUG line, as before the report."""
        text = "operation failed due to a previous error during capture"
        config = Config(block_sizes=[8])
        fn = cast("CompiledConfig", object())

        def quiet() -> LocalBenchmarkProvider:
            provider = self._provider_with_fakes()
            provider.settings = Settings(
                autotune_benchmark_subprocess=True,
                autotune_accuracy_check=True,
                autotune_ignore_errors=True,
            )
            return provider

        # A candidate's timing job and its accuracy check.
        for job, timing, accuracy in (
            ("Benchmark", _after_compile(RuntimeError(text)), None),
            ("Accuracy check", 1.5, RuntimeError(text)),
        ):
            with self.subTest(job=job):
                provider = quiet()
                with (
                    patch.object(
                        provider, "_run_subprocess_benchmark_job", side_effect=[timing]
                    ),
                    patch.object(
                        provider,
                        "_run_subprocess_accuracy_check_job",
                        side_effect=[accuracy],
                    ),
                ):
                    result = provider._benchmark_function_subprocess(config, fn)

                self.assertEqual(result, math.inf)
                provider.log.warning.assert_not_called()
                provider.log.debug.assert_called_once_with(
                    f"{job} subprocess raised for {config!r}: RuntimeError: {text}"
                )
                metrics = provider._autotune_metrics
                self.assertEqual(metrics.num_worker_job_exceptions, 1)
                self.assertEqual(metrics.num_isolated_rebenchmark_exceptions, 0)
                self.assertEqual(metrics.num_compile_failures, 1)

        # Re-timings: an error that repeats past two counts, which without
        # the setting is one warning in full and one per doubling.
        provider = quiet()
        timings = self._retime(provider, [RuntimeError(text) for _ in range(5)])
        self.assertEqual(timings, [None] * 5)
        provider.log.warning.assert_not_called()
        subject = "Generation 3: verifying top configs subprocess raised"
        self.assertEqual(
            [call.args[0] for call in provider.log.debug.call_args_list],
            [f"{subject}: RuntimeError: {text}"] * 5,
        )
        metrics = provider._autotune_metrics
        self.assertEqual(metrics.num_worker_job_exceptions, 5)
        self.assertEqual(metrics.num_isolated_rebenchmark_exceptions, 5)

        # Candidates past the limit on different errors, which without the
        # setting says once that it stops.
        provider = quiet()
        limit = 2
        with patch(
            "helion.autotuner.benchmark_provider._WORKER_EXCEPTION_WARNINGS", limit
        ):
            self._time_candidates(
                provider,
                [
                    _after_compile(RuntimeError(f"error {index}"))
                    for index in range(limit + 2)
                ],
            )
        provider.log.warning.assert_not_called()
        self.assertEqual(provider.log.debug.call_count, limit + 2)
        self.assertEqual(
            provider._autotune_metrics.num_worker_job_exceptions, limit + 2
        )

        # The control: the same re-timings without the setting.
        provider = self._provider_with_fakes()
        self._retime(provider, [RuntimeError(text) for _ in range(5)])
        self.assertEqual(provider.log.warning.call_count, 3)

    def test_candidate_error_is_reported_by_the_phase_its_job_reported(self) -> None:
        """A candidate's timing job from the provider to a worker whose pipe
        is a stand-in: an exception the job raises before it reports its
        compile phase is a compile failure in the debug log, one after the
        report a warning the search counts."""
        config = Config(block_sizes=[8])
        for reports, reported in (((), 0), ((_PhaseReport(PHASE_COMPILED),), 1)):
            with self.subTest(reports=len(reports)):
                provider = self._provider_with_fakes()
                provider.settings = Settings(
                    autotune_benchmark_subprocess=True, autotune_accuracy_check=False
                )
                provider._precompile_args_path = "args.pt"
                provider.mutated_arg_indices = ()
                worker = BenchmarkWorker()
                process = Mock(pid=123)
                process.is_alive.return_value = True
                connection = Mock()
                connection.poll.return_value = True
                # (what the worker's loop sends for a job that raises)
                failure = benchmark_worker_module._WorkerFailure.capture(
                    RuntimeError("the job's")
                )
                replies = iter([*reports, failure])
                connection.recv.side_effect = lambda replies=replies: next(replies)
                worker._process = process
                worker._parent_connection = connection
                provider._benchmark_worker = worker

                with (
                    patch(
                        "helion.autotuner.benchmark_provider._serialize_compiled_fn",
                        return_value=SerializedCompiledFunction("call", "", None, None),
                    ),
                    patch.object(
                        provider,
                        "_subprocess_benchmark_uses_wall_clock",
                        return_value=False,
                    ),
                    patch.object(provider, "_probe_long_kernel", return_value=False),
                ):
                    result = provider._benchmark_function_subprocess(
                        config, cast("CompiledConfig", object())
                    )

                self.assertEqual(result, math.inf)
                (job,), _ = connection.send.call_args
                self.assertIsInstance(job, BenchmarkJob)
                raised = f"Benchmark subprocess raised for {config!r}: RuntimeError: the job's"
                log = provider.log.warning if reported else provider.log.debug
                self.assertEqual(
                    [call.args[0] for call in log.call_args_list], [raised]
                )
                self.assertEqual(provider.log.warning.call_count, reported)
                metrics = provider._autotune_metrics
                self.assertEqual(metrics.num_worker_job_exceptions, reported)
                self.assertEqual(metrics.num_compile_failures, 1)

    def test_out_of_memory_past_the_compile_is_reported_beside_a_replaced_worker(
        self,
    ) -> None:
        """A device out-of-memory error is no sticky error: a candidate's
        timing job that raises one after its compile phase is reported and
        counted as a job that raised, with its phase, although
        ``BenchmarkWorker.run`` replaced the worker before it raised the
        error. The worker here had completed no job, so the job is not run
        again."""
        config = Config(block_sizes=[8])
        text = "CUDA out of memory. Tried to allocate 384.00 MiB."
        provider = self._provider_with_fakes()
        provider.settings = Settings(
            autotune_benchmark_subprocess=True, autotune_accuracy_check=False
        )
        provider._precompile_args_path = "args.pt"
        provider.mutated_arg_indices = ()
        worker = BenchmarkWorker()
        process = Mock(pid=123)
        process.is_alive.return_value = True
        connection = Mock()
        connection.poll.return_value = True
        # (what the worker's loop sends for a job that raises)
        failure = benchmark_worker_module._WorkerFailure.capture(RuntimeError(text))
        self.assertFalse(failure.sticky)
        connection.recv.side_effect = [_PhaseReport(PHASE_COMPILED), failure]
        worker._process = process
        worker._parent_connection = connection
        provider._benchmark_worker = worker

        with (
            patch(
                "helion.autotuner.benchmark_provider._serialize_compiled_fn",
                return_value=SerializedCompiledFunction("call", "", None, None),
            ),
            patch.object(
                provider, "_subprocess_benchmark_uses_wall_clock", return_value=False
            ),
            patch.object(provider, "_probe_long_kernel", return_value=False),
            # (no killed worker of another test is still exiting)
            patch(
                "helion.autotuner.benchmark_worker._prune_exiting", return_value=False
            ),
            patch.object(process, "kill") as kill,
            patch(
                "helion.autotuner.benchmark_worker._wait_for_exit", return_value=True
            ),
            patch.object(worker, "_start", return_value=0.0) as start,
        ):
            result = provider._benchmark_function_subprocess(
                config, cast("CompiledConfig", object())
            )

        self.assertEqual(result, math.inf)
        # The worker that ran out of memory was killed and a new one started ...
        kill.assert_called_once_with()
        start.assert_called_once_with()
        # ... and the job is reported as one that raised past its compile.
        provider.log.warning.assert_called_once_with(
            f"Benchmark subprocess raised for {config!r}: RuntimeError: {text}"
        )
        metrics = provider._autotune_metrics
        self.assertEqual(metrics.num_worker_job_exceptions, 1)
        self.assertEqual(metrics.num_compile_failures, 1)
        self.assertEqual(metrics.num_worker_failures, 0)

    def test_candidate_that_raises_in_its_compile_and_first_call_stays_at_debug(
        self,
    ) -> None:
        """A backend that does not precompile compiles a candidate in the
        worker's first call, where an invalid config is expected to fail:
        such an error (the job had not reported its compile phase) is a
        compile failure in the debug log, as before, and is not counted
        with the jobs that raised afterwards."""
        config = Config(block_sizes=[8])
        provider = self._provider_with_fakes()
        error = RuntimeError("DSL error: the config does not compile")
        _set_job_phase(error, None)

        with patch.object(
            provider, "_run_subprocess_benchmark_job", side_effect=[error]
        ):
            result = provider._benchmark_function_subprocess(
                config, cast("CompiledConfig", object())
            )

        self.assertEqual(result, math.inf)
        provider.log.warning.assert_not_called()
        provider.log.debug.assert_called_once_with(
            f"Benchmark subprocess raised for {config!r}: RuntimeError: "
            "DSL error: the config does not compile"
        )
        metrics = provider._autotune_metrics
        self.assertEqual(metrics.num_worker_job_exceptions, 0)
        self.assertEqual(metrics.num_isolated_rebenchmark_exceptions, 0)
        self.assertEqual(metrics.num_compile_failures, 1)

    def test_helion_error_of_a_worker_job_arrives_with_its_type(self) -> None:
        """A ``helion.exc`` error that a candidate's timing job raises in the
        worker (the CuTe launcher's SASS check refusing a cubin before its
        first launch, a config that code generation declines) crosses the
        pipe with its type and is handled as that same error raised in this
        process: before the compile phase a compile failure in the debug
        log, after it a job that raised. It is no worker failure that the
        parent could not restore."""
        config = Config(block_sizes=[8], indexing="pointer")
        make_errors: tuple[Callable[[], Exception], ...] = (
            lambda: exc.CuteSassCheckFailed(
                "_helion_kernel",
                "hinted_cp_async",
                "hinted_cp_async: LDGSTS.E.BYPASS.128 [R19+UR12], desc[UR13]"
                "[R12.64] keeps a uniform register in its shared address beside "
                "the cache-policy descriptor",
            ),
            lambda: exc.BackendUnsupported("cute", "no lowering of this config"),
            lambda: exc.InvalidConfig("the config needs too much shared memory"),
        )

        def provider_with_worker() -> LocalBenchmarkProvider:
            provider = self._provider_with_fakes()
            provider.settings = Settings(
                autotune_benchmark_subprocess=True,
                autotune_accuracy_check=False,
                # (the warning a job that raised past its compile gets)
                autotune_ignore_errors=False,
            )
            provider._precompile_args_path = "args.pt"
            provider.mutated_arg_indices = ()
            provider._compile_failure_values = None
            return provider

        def restored(
            error: Exception, reports: tuple[_PhaseReport, ...]
        ) -> LocalBenchmarkProvider:
            """The provider after the worker's loop sent ``reports`` and then
            the failure of a job that raised ``error``, through a pipe."""
            provider = provider_with_worker()
            worker = BenchmarkWorker()
            process = Mock(pid=123)
            process.is_alive.return_value = True
            parent_connection, child_connection = mp.Pipe(duplex=True)
            worker._process = process
            worker._parent_connection = parent_connection
            provider._benchmark_worker = worker
            try:
                for report in reports:
                    child_connection.send(report)
                child_connection.send(
                    benchmark_worker_module._WorkerFailure.capture(error)
                )
                with (
                    patch(
                        "helion.autotuner.benchmark_provider._serialize_compiled_fn",
                        return_value=SerializedCompiledFunction("call", "", None, None),
                    ),
                    patch.object(
                        provider,
                        "_subprocess_benchmark_uses_wall_clock",
                        return_value=False,
                    ),
                    patch.object(provider, "_probe_long_kernel", return_value=False),
                    patch.object(process, "kill") as kill,
                    patch(
                        "helion.autotuner.benchmark_worker._wait_for_exit",
                        return_value=True,
                    ),
                ):
                    result = provider._benchmark_function_subprocess(
                        config, cast("CompiledConfig", object())
                    )
                # (``poll`` first: ``recv`` waits forever for a job never sent)
                self.assertTrue(child_connection.poll(0))
                self.assertIsInstance(child_connection.recv(), BenchmarkJob)
            finally:
                parent_connection.close()
                child_connection.close()
            self.assertEqual(result, math.inf)
            kill.assert_not_called()
            self.assertIs(worker._process, process)
            return provider

        def raised_here(error: Exception, phase: str | None) -> LocalBenchmarkProvider:
            """The provider after ``error`` was raised in this process, as
            ``BenchmarkWorker.run`` re-raises a job's error with its phase."""
            provider = provider_with_worker()
            _set_job_phase(error, phase)
            with patch.object(
                provider, "_run_subprocess_benchmark_job", side_effect=[error]
            ):
                result = provider._benchmark_function_subprocess(
                    config, cast("CompiledConfig", object())
                )
            self.assertEqual(result, math.inf)
            return provider

        def outcome(provider: LocalBenchmarkProvider) -> tuple[object, ...]:
            log = cast("Mock", provider.log)
            counters = {
                name: value
                for name, value in dataclasses.asdict(
                    provider._autotune_metrics
                ).items()
                if name.startswith("num_")
            }
            return (
                log.warning.call_args_list,
                log.debug.call_args_list,
                counters,
                provider._compile_failure_values,
            )

        for make_error in make_errors:
            for phase in (None, PHASE_COMPILED):
                error = make_error()
                with self.subTest(error=type(error).__name__, phase=phase):
                    reports = () if phase is None else (_PhaseReport(phase),)
                    provider = restored(error, reports)
                    message = (
                        f"Benchmark subprocess raised for {config!r}: "
                        f"{type(error).__name__}: {error}"
                    )
                    log = cast("Mock", provider.log)
                    if phase is None:
                        log.warning.assert_not_called()
                        log.debug.assert_called_once_with(message)
                    else:
                        log.warning.assert_called_once_with(message)
                    metrics = provider._autotune_metrics
                    self.assertEqual(metrics.num_compile_failures, 1)
                    self.assertEqual(metrics.num_worker_failures, 0)
                    self.assertEqual(metrics.num_worker_job_exceptions, len(reports))
                    values = provider._compile_failure_values
                    assert values is not None
                    ((key, (count, first)),) = values.items()
                    self.assertEqual((key, count), (("indexing", "pointer"), 1))
                    self.assertTrue(first.startswith(f"{type(error).__name__}: "))
                    self.assertEqual(
                        outcome(provider), outcome(raised_here(make_error(), phase))
                    )

    def test_unrecoverable_error_of_a_worker_accuracy_check_skips_the_candidate(
        self,
    ) -> None:
        """A ``TritonUnrecoverableRuntimeError`` that a candidate's accuracy
        check raised in the worker arrives with its type, but the CUDA
        context it poisoned was the worker's, which was retired: the
        candidate is skipped and the search goes on, as when the parent could
        not restore that error. Raised in this process, it ends the search."""
        reason = "CUDA error: an illegal memory access was encountered"
        config = Config(block_sizes=[8])
        fn = cast("CompiledConfig", object())

        def unrecoverable() -> exc.TritonUnrecoverableRuntimeError:
            return exc.TritonUnrecoverableRuntimeError(
                reason=reason,
                decorator="@helion.kernel(config=...)",
                error=f"RuntimeError: {reason}",
                isolation="the search ran in a benchmark worker",
            )

        def check(error: Exception) -> tuple[LocalBenchmarkProvider, float | None]:
            provider = self._provider_with_fakes()
            provider.kernel = Mock()
            provider.kernel.format_kernel_decorator.return_value = "@helion.kernel(...)"
            provider.args = ()
            with (
                patch.object(
                    provider, "_run_subprocess_benchmark_job", side_effect=[1.5]
                ),
                patch.object(
                    provider, "_run_subprocess_accuracy_check_job", side_effect=[error]
                ),
            ):
                return provider, provider._benchmark_function_subprocess(config, fn)

        failure = benchmark_worker_module._WorkerFailure.capture(unrecoverable())
        self.assertTrue(failure.sticky)
        restored = failure.restore()
        self.assertIs(type(restored), exc.TritonUnrecoverableRuntimeError)
        provider, result = check(restored)
        self.assertEqual(result, math.inf)
        provider.log.warning.assert_called_once_with(
            "Skipping config that triggered an unrecoverable runtime error in the "
            "accuracy check subprocess: TritonUnrecoverableRuntimeError: "
            f"{failure.message}\n  Config: @helion.kernel(...)"
        )
        metrics = provider._autotune_metrics
        self.assertEqual(metrics.num_compile_failures, 1)
        self.assertEqual(metrics.num_worker_failures, 0)

        with self.assertRaises(exc.TritonUnrecoverableRuntimeError):
            check(unrecoverable())

    def test_isolated_timings_stop_at_the_budget_only_where_asked(self) -> None:
        """A verification's re-timings are not cut by the autotune budget:
        ``benchmark_isolated`` does not ask the budget hook.  Inside
        ``isolated_timings_within_budget`` (the pass that moves a whole
        initial population to another timer) it asks before each function
        and times none after the budget ran out; those come back as
        ``None``, a timing that was not taken.  A hook that never says stop
        (no ``autotune_budget_seconds``) leaves the pass as it is."""
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(autotune_benchmark_subprocess=True)
        provider.log = Mock()
        provider._autotune_metrics = AutotuneMetrics()
        fns = [cast("CompiledConfig", object()) for _ in range(3)]
        jobs: list[object] = []

        def job(fn: object, **kwargs: object) -> float:
            jobs.append(fn)
            return 1.0 + len(jobs)

        def timings() -> list[object] | None:
            jobs.clear()
            return provider.benchmark_isolated(list(fns), warmup=1, rep=100)

        with (
            patch.object(provider, "_subprocess_benchmark_enabled", return_value=True),
            patch.object(provider, "_run_subprocess_benchmark_job", side_effect=job),
        ):
            # no budget: the default hook, inside the block and outside it
            self.assertEqual(timings(), [2.0, 3.0, 4.0])
            with provider.isolated_timings_within_budget():
                self.assertEqual(timings(), [2.0, 3.0, 4.0])

            # a budget that is used up after the first job
            asked: list[int] = []

            def used_up() -> bool:
                asked.append(len(jobs))
                return len(jobs) >= 1

            provider.set_budget_exceeded_fn(used_up)
            self.assertEqual(timings(), [2.0, 3.0, 4.0])
            self.assertEqual(asked, [])
            with provider.isolated_timings_within_budget():
                self.assertEqual(timings(), [2.0, None, None])
                self.assertEqual(jobs, fns[:1])
                # asked before each function, also the ones it skipped
                self.assertEqual(asked, [0, 1, 1])
            # the block is over: timings are whole again, also after an error
            self.assertEqual(timings(), [2.0, 3.0, 4.0])
            with (
                self.assertRaisesRegex(RuntimeError, "stop"),
                provider.isolated_timings_within_budget(),
            ):
                raise RuntimeError("stop")
            self.assertFalse(provider._isolated_timings_budgeted)

    def test_effective_source_quarantine_removes_cached_results_and_repairs(
        self,
    ) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        shared_fn = SimpleNamespace(source_hash="shared")
        other_fn = SimpleNamespace(source_hash="other")
        provider.config_spec = SimpleNamespace(
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: fn.source_hash,
            )
        )
        provider._invalid_effective_source_hashes = set()
        provider._effective_source_results = {
            "shared": BenchmarkResult(Config(), shared_fn, 1.0, "ok", None)
        }
        provider._pending_effective_source_failures = {"shared": [object()]}
        shared_config = Config(num_warps=4)
        other_config = Config(num_warps=8)
        provider._effective_source_repairs = {
            shared_config: BenchmarkResult(
                shared_config, shared_fn, 1.0, "deduplicated", None
            ),
            other_config: BenchmarkResult(
                other_config, other_fn, 2.0, "deduplicated", None
            ),
        }

        provider.invalidate_effective_source_hash("shared")

        self.assertEqual(provider._invalid_effective_source_hashes, {"shared"})
        self.assertNotIn("shared", provider._effective_source_results)
        self.assertNotIn("shared", provider._pending_effective_source_failures)
        self.assertNotIn(shared_config, provider._effective_source_repairs)
        self.assertIn(other_config, provider._effective_source_repairs)

    def test_subprocess_benchmark_defaults_suspicious_rebenchmark_ratio(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HELION_AUTOTUNE_SUSPICIOUS_REBENCHMARK_RATIO", None)
            self.assertEqual(
                Settings(
                    autotune_benchmark_subprocess=True
                ).get_suspicious_rebenchmark_ratio(),
                0.9,
            )
            self.assertIsNone(
                Settings(
                    autotune_benchmark_subprocess=False
                ).get_suspicious_rebenchmark_ratio()
            )
        self.assertEqual(
            Settings(
                autotune_benchmark_subprocess=True,
                autotune_suspicious_rebenchmark_ratio=0.75,
            ).get_suspicious_rebenchmark_ratio(),
            0.75,
        )

    def test_confirm_suspicious_rebenchmark_timings(self) -> None:
        class FakeProvider:
            def __init__(self) -> None:
                self.confirm_fns: list[object] | None = None
                self.confirm_warmup: int | None = None
                self.confirm_rep: int | None = None

            def benchmark_isolated(
                self,
                fns: list[object],
                *,
                warmup: int,
                rep: int,
                desc: str,
                fresh_process: bool = False,
            ) -> list[float | None]:
                self.confirm_fns = fns
                self.confirm_warmup = warmup
                self.confirm_rep = rep
                return [0.92]

        def fn_a() -> None:
            pass

        def fn_b() -> None:
            pass

        provider = FakeProvider()
        search = SimpleNamespace(
            settings=Settings(autotune_benchmark_subprocess=True),
            benchmark_provider=provider,
        )
        members = [
            PopulationMember(fn=fn_a, perfs=[1.00], flat_values=[], config=Config()),
            PopulationMember(fn=fn_b, perfs=[1.00], flat_values=[], config=Config()),
        ]

        timings = PopulationBasedSearch._confirm_suspicious_rebenchmark_timings(
            cast("Any", search),
            members,
            [0.70, 0.95],
            desc="verify",
        )

        self.assertEqual(provider.confirm_fns, [fn_a])
        self.assertEqual(provider.confirm_warmup, 25)
        self.assertEqual(provider.confirm_rep, 100)
        self.assertEqual(timings, [0.92, 0.95])

    def test_confirm_suspicious_rebenchmark_keeps_unconfirmed_timings(self) -> None:
        class FakeProvider:
            def benchmark_isolated(
                self,
                fns: list[object],
                *,
                warmup: int,
                rep: int,
                desc: str,
                fresh_process: bool = False,
            ) -> list[float | None]:
                return [0.92, None]

        def fn_a() -> None:
            pass

        def fn_b() -> None:
            pass

        search = SimpleNamespace(
            settings=Settings(autotune_benchmark_subprocess=True),
            benchmark_provider=FakeProvider(),
        )
        members = [
            PopulationMember(fn=fn_a, perfs=[1.00], flat_values=[], config=Config()),
            PopulationMember(fn=fn_b, perfs=[1.00], flat_values=[], config=Config()),
        ]

        timings = PopulationBasedSearch._confirm_suspicious_rebenchmark_timings(
            cast("Any", search),
            members,
            [0.70, 0.80],
            desc="verify",
        )

        self.assertEqual(timings, [0.92, 0.80])

    def test_cute_flash_suspicious_confirmation_timeout_invalidates(self) -> None:
        class FakeProvider:
            def __init__(self) -> None:
                self.mutated_arg_indices: list[int] = []
                self.invalidated_sources: list[str] = []
                self.assert_one_fn = 0

            def benchmark_isolated(self, fns, **kwargs):
                self.assert_one_fn = len(fns)
                return [IsolatedBenchmarkFailure("timeout")]

            def invalidate_effective_source_hash(self, source_hash: str) -> None:
                self.invalidated_sources.append(source_hash)

        def custom_benchmark_fn(fns, *, repeat, desc=None):
            return [0.5, 0.95]

        def fn_a() -> None:
            pass

        def fn_b() -> None:
            pass

        fn_a.source_hash = "timed-out"  # type: ignore[attr-defined]
        fn_b.source_hash = "healthy"  # type: ignore[attr-defined]
        provider = FakeProvider()
        search = object.__new__(PatternSearch)
        search.log = Mock(trace_enabled=False)
        search.settings = Settings(
            autotune_benchmark_fn=custom_benchmark_fn,
            autotune_benchmark_subprocess=True,
            autotune_suspicious_rebenchmark_ratio=0.9,
        )
        search.benchmark_provider = provider  # type: ignore[assignment]
        search.best_perf_so_far = 1.0
        search.args = ()
        search.kernel = SimpleNamespace(  # type: ignore[assignment]
            env=SimpleNamespace(process_group_name=None)
        )
        search.config_spec = SimpleNamespace(
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: fn.source_hash,
            ),
            backend_name="cute",
            cute_flash_search_enabled=True,
        )
        search._compiler_seed_members = []
        timed_out = PopulationMember(
            fn=fn_a,
            perfs=[1.0],
            flat_values=[],
            config=Config(num_warps=4),
            status="ok",
        )
        healthy = PopulationMember(
            fn=fn_b,
            perfs=[1.0],
            flat_values=[],
            config=Config(num_warps=8),
            status="ok",
        )
        search.population = [timed_out, healthy]
        search._benchmarked_members = {
            member.config: member for member in search.population
        }
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}

        search.rebenchmark([timed_out, healthy], use_isolated=False)

        self.assertEqual(provider.assert_one_fn, 1)
        self.assertEqual(provider.invalidated_sources, ["timed-out"])
        self.assertEqual(timed_out.perfs, [math.inf])
        self.assertEqual(timed_out.status, "timeout")
        self.assertEqual(healthy.perfs, [1.0, 0.95])

    def test_rebenchmark_uses_isolated_provider(self) -> None:
        class FakeProvider:
            def __init__(self) -> None:
                self.mutated_arg_indices: list[int] = []
                self.fns: list[object] | None = None
                self.warmup: int | None = None
                self.rep: int | None = None
                self.desc: str | None = None

            def benchmark_isolated(
                self,
                fns: list[object],
                *,
                warmup: int,
                rep: int,
                desc: str,
                fresh_process: bool = False,
            ) -> list[float | None]:
                self.fns = fns
                self.warmup = warmup
                self.rep = rep
                self.desc = desc
                return [0.50, None]

        def fn_a() -> None:
            pass

        def fn_b() -> None:
            pass

        provider = FakeProvider()
        search = object.__new__(PatternSearch)
        search.log = Mock(trace_enabled=False)
        search.settings = Settings(autotune_benchmark_subprocess=True)
        search.benchmark_provider = provider  # type: ignore[assignment]
        search.best_perf_so_far = 1.0
        search.kernel = SimpleNamespace(  # type: ignore[assignment]
            env=SimpleNamespace(process_group_name=None)
        )
        members = [
            PopulationMember(fn=fn_a, perfs=[1.00], flat_values=[], config=Config()),
            PopulationMember(fn=fn_b, perfs=[0.80], flat_values=[], config=Config()),
        ]

        search.rebenchmark(members, desc="verify")

        self.assertEqual(provider.fns, [fn_a, fn_b])
        self.assertEqual(provider.warmup, 1)
        self.assertEqual(provider.rep, 200)
        self.assertEqual(provider.desc, "verify")
        self.assertEqual(members[0].perfs, [1.00, 0.50])
        # An unavailable reading preserves the old observation without
        # manufacturing a second sample from it.
        self.assertEqual(members[1].perfs, [0.80])
        self.assertEqual(search.best_perf_so_far, 0.50)

    def test_cute_flash_isolated_timeout_invalidates_source_aliases(self) -> None:
        class FakeProvider:
            def __init__(self) -> None:
                self.mutated_arg_indices: list[int] = []
                self.invalidated_sources: list[str] = []

            def benchmark_isolated(self, fns, **kwargs):
                return [IsolatedBenchmarkFailure("timeout"), 2.5]

            def invalidate_effective_source_hash(self, source_hash: str) -> None:
                self.invalidated_sources.append(source_hash)

        backend = SimpleNamespace(
            generated_source_hash=lambda fn: fn.source_hash,
        )
        search = object.__new__(LFBOPatternSearch)
        search.log = Mock(trace_enabled=False)
        search.settings = Settings(autotune_benchmark_subprocess=True)
        search.benchmark_provider = FakeProvider()  # type: ignore[assignment]
        search.best_perf_so_far = 1.0
        search.kernel = SimpleNamespace(  # type: ignore[assignment]
            env=SimpleNamespace(process_group_name=None)
        )
        search.config_spec = SimpleNamespace(
            backend=backend,
            backend_name="cute",
            cute_flash_search_enabled=True,
        )
        search._compiler_seed_members = []

        timed_out = PopulationMember(
            fn=SimpleNamespace(source_hash="shared"),
            perfs=[1.0],
            flat_values=[],
            config=Config(num_warps=4),
            status="ok",
        )
        alias = PopulationMember(
            fn=SimpleNamespace(source_hash="shared"),
            perfs=[1.0],
            flat_values=[],
            config=Config(num_warps=8),
            status="deduplicated",
        )
        healthy = PopulationMember(
            fn=SimpleNamespace(source_hash="healthy"),
            perfs=[2.0],
            flat_values=[],
            config=Config(num_warps=16),
            status="ok",
        )
        compiler_seed = PopulationMember(
            fn=SimpleNamespace(source_hash="compiler-healthy"),
            perfs=[1.75],
            flat_values=[],
            config=Config(num_warps=32),
            status="ok",
        )
        search.population = [timed_out, alias, healthy]
        search._compiler_seed_members = [compiler_seed]
        search._benchmarked_members = {
            member.config: member for member in search.population
        }
        search._pinned_finalist_configs = {timed_out.config}
        search._pinned_finalist_members = {timed_out.config: timed_out}
        pruned_alias_config = Config(num_warps=2)
        search.train_configs = [
            timed_out.config,
            alias.config,
            pruned_alias_config,
            healthy.config,
        ]
        search.train_source_hashes = ["shared", "shared", "shared", "healthy"]
        search.train_y = [1.0, 1.1, 1.2, 2.0]

        search.rebenchmark([timed_out, healthy], desc="verify")

        self.assertEqual(
            search.benchmark_provider.invalidated_sources,  # type: ignore[attr-defined]
            ["shared"],
        )
        for member in (timed_out, alias):
            self.assertEqual(member.perfs, [math.inf])
            self.assertEqual(member.status, "timeout")
            self.assertNotIn(member.config, search._benchmarked_members)
        self.assertNotIn(timed_out.config, search._pinned_finalist_members)
        self.assertEqual(healthy.perfs, [2.0, 2.5])
        self.assertEqual(search.train_y, [math.inf, math.inf, math.inf, 2.0])
        self.assertEqual(search.best_perf_so_far, 1.75)

    def test_cute_flash_transient_duplicate_failure_keeps_prior_snapshot(
        self,
    ) -> None:
        search = object.__new__(PopulationBasedSearch)
        search.log = Mock(trace_enabled=False)
        search.config_spec = SimpleNamespace(
            backend_name="cute",
            cute_flash_search_enabled=True,
        )
        search.best_perf_so_far = 1.0
        search._benchmarked_members = {}
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}

        config = Config(num_warps=4)
        original = PopulationMember(
            fn=lambda: None,
            perfs=[1.0],
            flat_values=[],
            config=config,
            status="ok",
        )
        failed_duplicate = PopulationMember(
            fn=lambda: None,
            perfs=[],
            flat_values=[],
            config=Config(num_warps=4),
            status="error",
        )
        search.pin_finalist_config(config)
        search._record_benchmarked_member(original)

        search._apply_rebenchmark_timings([failed_duplicate], [math.inf])

        self.assertEqual(failed_duplicate.perfs, [math.inf])
        self.assertEqual(
            search._pinned_finalist_members[config].perfs,
            original.perfs,
        )
        self.assertEqual(
            search._benchmarked_members[config].perfs,
            original.perfs,
        )

    def test_non_cute_isolated_timeout_keeps_prior_timing(self) -> None:
        class FakeProvider:
            def __init__(self) -> None:
                self.mutated_arg_indices: list[int] = []

            def benchmark_isolated(self, fns, **kwargs):
                return [IsolatedBenchmarkFailure("timeout"), 0.75]

            def invalidate_effective_source_hash(self, source_hash: str) -> None:
                raise AssertionError("non-CuTe source must not be invalidated")

        search = object.__new__(PatternSearch)
        search.log = Mock(trace_enabled=False)
        search.settings = Settings(autotune_benchmark_subprocess=True)
        search.benchmark_provider = FakeProvider()  # type: ignore[assignment]
        search.best_perf_so_far = 1.0
        search.kernel = SimpleNamespace(  # type: ignore[assignment]
            env=SimpleNamespace(process_group_name=None)
        )
        search.config_spec = SimpleNamespace(
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: fn.source_hash,
            ),
            backend_name="triton",
            cute_flash_search_enabled=False,
        )
        retained = PopulationMember(
            fn=SimpleNamespace(source_hash="first"),
            perfs=[1.0],
            flat_values=[],
            config=Config(num_warps=4),
            status="ok",
        )
        measured = PopulationMember(
            fn=SimpleNamespace(source_hash="second"),
            perfs=[0.8],
            flat_values=[],
            config=Config(num_warps=8),
            status="ok",
        )

        search.rebenchmark([retained, measured], desc="verify")

        self.assertEqual(retained.perfs, [1.0])
        self.assertEqual(retained.perf, 1.0)
        self.assertEqual(retained.status, "ok")
        self.assertEqual(measured.perfs, [0.8, 0.75])

    def test_retimed_error_cannot_reach_in_process_final_verification(self) -> None:
        class FakeProvider:
            def __init__(self) -> None:
                self.mutated_arg_indices: list[int] = []

            def benchmark_isolated(self, fns, **kwargs):
                return [IsolatedBenchmarkFailure("error"), 0.75]

            invalidate_effective_source_hash = Mock()

        search = object.__new__(PatternSearch)
        search.log = Mock(trace_enabled=False)
        search.settings = Settings(autotune_benchmark_subprocess=True)
        search.benchmark_provider = FakeProvider()  # type: ignore[assignment]
        search.best_perf_so_far = 1.0
        search.kernel = SimpleNamespace(  # type: ignore[assignment]
            env=SimpleNamespace(process_group_name=None)
        )
        search.config_spec = SimpleNamespace(
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: "unsafe" if fn is failed.fn else None,
                collapses_generated_source_aliases=lambda config_spec: False,
            ),
            backend_name="triton",
            cute_flash_search_enabled=False,
        )
        failed = PopulationMember(
            fn=lambda: None,
            perfs=[0.5, 1.0],
            flat_values=[],
            config=Config(num_warps=4),
            status="ok",
        )
        measured = PopulationMember(
            fn=lambda: None,
            perfs=[0.8],
            flat_values=[],
            config=Config(num_warps=8),
            status="ok",
        )

        search.best_perf_so_far = 0.5
        search.population = [failed, measured]
        search._benchmarked_members = {}
        search._pinned_finalist_members = {}
        search._pinned_finalist_configs = {failed.config}
        search.final_selection = None
        search._autotune_budget_start = None
        search._record_benchmarked_member(failed)
        search._record_benchmarked_member(measured)
        snapshot = search._pinned_finalist_members[failed.config]
        self.assertIsNot(snapshot, failed)

        search.rebenchmark([failed, measured], desc="verify")

        for member in (snapshot, failed):
            self.assertEqual(member.perfs, [math.inf])
            self.assertEqual(member.status, "error")
            self.assertEqual(search._finalist_history_perf(member), math.inf)
        self.assertEqual(search.best_perf_so_far, 0.75)
        FakeProvider.invalidate_effective_source_hash.assert_called_once_with("unsafe")
        with patch.object(search, "rebenchmark") as verify:
            self.assertEqual(
                search.final_rebenchmark_best(measured).config, measured.config
            )
            verify.assert_not_called()
        self.assertEqual(measured.perfs, [0.8, 0.75])


def _inplace_add_kernel(*block_sizes: int) -> helion.Kernel:
    """A small kernel timed and checked in the benchmark worker, searched over
    one config per block size (a fresh kernel, so each test autotunes)."""

    def inplace_add(a: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for tile in hl.tile(out.size()):
            out[tile] += a[tile]
        return out

    return helion.kernel(
        inplace_add,
        configs=[
            helion.Config(block_sizes=[size], num_warps=4) for size in block_sizes
        ],
        autotune_log_level=0,
        autotune_benchmark_subprocess=True,
    )


@onlyBackends(["triton", "cute"])
class TestSubprocessBenchmarkIntegration(RefEagerTestDisabled, unittest.TestCase):
    """Real searches through the benchmark worker. The slow tier holds every
    test but test_autotune_runs_mutated_arg_kernels_in_the_worker, the smoke
    test of a small kernel timed and checked in the worker."""

    @pytest.mark.slow
    @onlyOn(["cuda", "rocm", "xpu"])
    def test_autotune_continues_when_subprocess_reports_inf(self) -> None:
        # Patches _benchmark_function_subprocess to return inf for a
        # fraction of configs, simulating BenchmarkTimeout / worker death;
        # autotune must still pick a best config from the rest. The other two
        # thirds of the configs run the real worker path, so this is also the
        # happy-path search through the worker.
        original = LocalBenchmarkProvider._benchmark_function_subprocess
        call_count = [0, 0]  # [total, simulated_failures]

        def maybe_fail(
            self: LocalBenchmarkProvider,
            config: Config,
            fn: CompiledConfig,
        ) -> float | None:
            call_count[0] += 1
            if call_count[0] % 3 == 0:
                call_count[1] += 1
                self._last_benchmark_failure_status = "timeout"
                self._autotune_metrics.num_worker_failures += 1
                return math.inf
            return original(self, config, fn)

        examples_dir = Path(__file__).parent.parent / "examples"
        matmul = import_path(examples_dir / "matmul.py").matmul

        args = (
            torch.randn([512, 512], device=DEVICE),
            torch.randn([512, 512], device=DEVICE),
        )
        bound_kernel = matmul.bind(args)
        settings = bound_kernel.settings

        random.seed(123)
        # The settings belong to the matmul example's kernel, which other tests
        # share: restore them afterwards.  The autotuner reseeds `random` from
        # autotune_random_seed, so pinning it (not random.seed) is what makes
        # the config sequence reproducible.
        with (
            patch.object(settings, "autotune_benchmark_subprocess", True),
            patch.object(settings, "autotune_benchmark_timeout", 60),
            patch.object(settings, "autotune_precompile", None),
            patch.object(settings, "autotune_random_seed", 123),
            patch.object(
                LocalBenchmarkProvider,
                "_benchmark_function_subprocess",
                maybe_fail,
            ),
        ):
            search = RandomSearch(bound_kernel, args, 10)
            search.autotune()

        self.assertGreaterEqual(call_count[0], 6)
        self.assertGreaterEqual(call_count[1], 2)
        self.assertEqual(search._autotune_metrics.num_worker_failures, call_count[1])

    @pytest.mark.slow
    def test_autotune_continues_when_accuracy_check_crashes(self) -> None:
        # A config can pass the timed run and then crash in the accuracy
        # check. Patches the accuracy job to raise a sticky CUDA error for one
        # config; the worker dies and respawns, and autotune must still pick a
        # best config from the rest instead of aborting. The crash hook does
        # not depend on the kernel: a small in-place add with three configs
        # (one checked before the crash, the crash, one after) replaces the
        # matmul search this test used to run.
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")

        original = LocalBenchmarkProvider._run_subprocess_accuracy_check_job
        call_count = [0, 0]  # [total, simulated_crashes]

        def maybe_crash(
            self: LocalBenchmarkProvider,
            fn: CompiledConfig,
            *,
            config: Config | None = None,
        ) -> AccuracyCheckResult | None:
            call_count[0] += 1
            # Crash exactly once, early: every induced crash costs a ~5s worker
            # kill/respawn cycle, and one cycle already proves autotune survives
            # an accuracy-check crash and keeps searching.
            if call_count[0] == 2:
                call_count[1] += 1
                if self._benchmark_worker is None:
                    self._benchmark_worker = BenchmarkWorker(device=None)
                # Run a job that raises a sticky error inside the worker, so the
                # worker is killed and a sticky error propagates from the
                # accuracy step, as a real accuracy-check crash would.
                self._benchmark_worker.run(
                    _RaiseRuntimeError("an illegal memory access was encountered"),
                    timeout=float(self.settings.autotune_benchmark_timeout),
                )
            return original(self, fn, config=config)

        inplace_add = _inplace_add_kernel(32, 64, 128)

        a = torch.full([256], 2.0, device=DEVICE)
        out = torch.zeros([256], device=DEVICE)
        with patch.object(
            LocalBenchmarkProvider,
            "_run_subprocess_accuracy_check_job",
            maybe_crash,
        ):
            result = inplace_add(a, out)

        # The second accuracy check crashes; the third proves the search
        # continued past it and the crashed worker's replacement served it.
        self.assertGreaterEqual(call_count[0], 3)
        self.assertEqual(call_count[1], 1)
        torch.cuda.synchronize()
        torch.testing.assert_close(result, torch.full([256], 2.0, device=DEVICE))

    @pytest.mark.slow
    def test_autotune_runs_mutated_arg_kernels_in_the_worker(self) -> None:
        # A kernel that writes into an input (``out[tile] += ...``) is timed
        # and checked in the killable worker on fresh copies of that input:
        # every candidate reads the same ``out`` and the accuracy check
        # compares the mutated copy against the baseline run's arguments.
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")

        inplace_add = _inplace_add_kernel(32, 64)

        a = torch.full([256], 2.0, device=DEVICE)
        out = torch.zeros([256], device=DEVICE)
        bench_jobs: list[tuple[int, ...]] = []
        check_jobs: list[tuple[tuple[int, ...], str | None]] = []
        original_bench = LocalBenchmarkProvider._run_subprocess_benchmark_job
        original_check = LocalBenchmarkProvider._run_subprocess_accuracy_check_job

        def spy_bench(
            self: LocalBenchmarkProvider, fn: CompiledConfig, **kwargs: object
        ) -> float | None:
            bench_jobs.append(tuple(self.mutated_arg_indices))
            result = original_bench(self, fn, **kwargs)  # pyrefly: ignore[bad-argument-type]
            assert result is not None, "the candidate fell back in-process"
            return result

        def spy_check(
            self: LocalBenchmarkProvider,
            fn: CompiledConfig,
            *,
            config: Config | None = None,
        ) -> AccuracyCheckResult | None:
            check_jobs.append(
                (
                    tuple(self.mutated_arg_indices),
                    self._precompile_baseline_post_args_path,
                )
            )
            result = original_check(self, fn, config=config)
            assert result is not None, "the accuracy check fell back in-process"
            return result

        with (
            patch.object(
                LocalBenchmarkProvider, "_run_subprocess_benchmark_job", spy_bench
            ),
            patch.object(
                LocalBenchmarkProvider, "_run_subprocess_accuracy_check_job", spy_check
            ),
        ):
            result = inplace_add(a, out)

        # Both configs were timed and checked in the worker (``out`` is the
        # flat argument 1); the final selection may time them again.
        self.assertGreaterEqual(len(bench_jobs), 2)
        self.assertEqual(set(bench_jobs), {(1,)})
        self.assertGreaterEqual(len(check_jobs), 2)
        self.assertEqual({indices for indices, _ in check_jobs}, {(1,)})
        self.assertTrue(all(path is not None for _, path in check_jobs))
        # The autotuning runs mutated copies: the real ``out`` saw one call.
        torch.testing.assert_close(result, torch.full([256], 2.0, device=DEVICE))

    @pytest.mark.slow
    def test_autotune_survives_a_device_fault_in_a_mutated_arg_candidate(
        self,
    ) -> None:
        # The kda forward's cold autotune died when a candidate executed an
        # illegal instruction: its kernel writes into an input, which kept it
        # on the in-process path, where the sticky error poisoned the
        # process's CUDA context. In the worker the fault kills only the
        # worker: the candidate is dropped, the search continues and the
        # parent's context is intact.
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")

        inplace_add = _inplace_add_kernel(32, 64, 128)

        a = torch.full([256], 2.0, device=DEVICE)
        out = torch.zeros([256], device=DEVICE)
        original = LocalBenchmarkProvider._run_subprocess_benchmark_job
        calls = [0]

        def fault_once(
            self: LocalBenchmarkProvider, fn: CompiledConfig, **kwargs: object
        ) -> float | None:
            calls[0] += 1
            if calls[0] == 2:
                if self._benchmark_worker is None:
                    self._benchmark_worker = BenchmarkWorker(device=None)
                # A sticky error raised inside the worker: the worker is
                # killed and the error propagates as a device fault would.
                self._benchmark_worker.run(
                    _RaiseRuntimeError("an illegal instruction was encountered"),
                    timeout=float(self.settings.autotune_benchmark_timeout),
                )
            return original(self, fn, **kwargs)  # pyrefly: ignore[bad-argument-type]

        with patch.object(
            LocalBenchmarkProvider, "_run_subprocess_benchmark_job", fault_once
        ):
            result = inplace_add(a, out)

        self.assertGreaterEqual(calls[0], 3)
        torch.cuda.synchronize()
        torch.testing.assert_close(result, torch.full([256], 2.0, device=DEVICE))


if __name__ == "__main__":
    unittest.main()
