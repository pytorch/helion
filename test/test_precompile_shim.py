from __future__ import annotations

import ast
from collections import OrderedDict
import contextlib
import dataclasses
import functools
import gc
import importlib
import logging
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import cast
import unittest
from unittest.mock import ANY
from unittest.mock import Mock
from unittest.mock import call
from unittest.mock import patch
import weakref

from packaging.version import Version
import pytest
import torch
from torch._inductor.runtime.triton_compat import PTXASError

from helion._argument_device import _find_argument_device
from helion._testing import onlyBackends
from helion._testing.released_process import assert_released
from helion._testing.search_harness import mock_kernel
from helion._testing.search_harness import mock_search
from helion._utils import triton_is_available
from helion.autotuner import benchmark_provider as benchmark_provider_module
from helion.autotuner import precompile_future as precompile_future_module
from helion.autotuner import process_utils
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_provider import UnmeasuredConfigValue
from helion.autotuner.logger import SUPPRESSED_TRITON_CODE_MSG
from helion.autotuner.logger import AutotuningLogger
from helion.autotuner.logger import classify_triton_exception
from helion.autotuner.precompile_future import PrecompileContext
from helion.autotuner.precompile_future import PrecompileFuture
from helion.autotuner.precompile_future import SerializedCompiledFunction
from helion.autotuner.precompile_future import _ExtractedLaunchArgs
from helion.autotuner.precompile_future import _run_kernel_in_subprocess_fork
from helion.autotuner.precompile_future import _run_kernel_in_subprocess_spawn
from helion.exc import NoConfigFound
from helion.exc import TritonError
from helion.runtime.config import Config
from helion.runtime.precompile_shim import _device_probe_values
from helion.runtime.precompile_shim import _get_helion_compilation_success
from helion.runtime.precompile_shim import _set_helion_compilation_success
from helion.runtime.precompile_shim import make_precompiler
from helion.runtime.settings import Settings

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from helion.autotuner.benchmark_provider import BenchmarkResult

pytestmark = pytest.mark.cpu_only

_HAS_FORK = "fork" in mp.get_all_start_methods()


def _fork_futures(
    tmpdir: str, precompiler: Callable[[], object], count: int, *, jobs: int
) -> tuple[list[PrecompileFuture], list[mp.process.BaseProcess]]:
    """``count`` fork-mode precompile futures, not started, whose children
    run ``precompiler``, in a queue of ``jobs``; and their process objects."""
    settings = Settings(autotune_precompile="fork", autotune_log_level=logging.CRITICAL)
    context = PrecompileContext(settings, AutotuningLogger(settings), Mock(), (), jobs)
    futures = []
    processes = []
    for index in range(count):
        result_path = os.path.join(tmpdir, f"result_{index}.pkl")
        process = mp.get_context("fork").Process(
            target=_run_kernel_in_subprocess_fork,
            args=(precompiler, Config(), None, result_path, ""),
        )
        process.daemon = True
        processes.append(process)
        futures.append(
            PrecompileFuture(
                ctx=context,
                config=Config(),
                process=process,
                timeout=600,
                result_path=result_path,
            )
        )
    return futures, processes


def _join_exited(process: mp.process.BaseProcess) -> None:
    """Wait for a child that exits by itself, with a deadline: a child that
    does not is killed, and the test fails instead of hanging its shard."""
    process.join(60)
    if process.is_alive():
        process.kill()
        process.join(60)
        raise AssertionError("the precompile child did not exit")


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
def test_children_that_exit_at_once_are_closed_before_the_next_starts() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        futures, processes = _fork_futures(tmpdir, gc.collect, 4, jobs=1)
        open_at_start: list[int] = []
        start = PrecompileFuture.start

        def start_and_exit(future: PrecompileFuture) -> None:
            """A child that has exited by the time the queue looks at it."""
            open_at_start.append(
                sum(f.process is not None and f.started for f in futures)
            )
            # Closed by now, not only dropped by its future (where closing
            # is safe; ``assert_released``).
            for earlier in processes[: futures.index(future)]:
                assert_released(earlier)
            start(future)
            assert future.process is not None
            _join_exited(future.process)

        with patch.object(PrecompileFuture, "start", start_and_exit):
            results = PrecompileFuture.wait_for_all(futures)
    assert results == [True] * 4
    # One job at a time: no exited child's process object (two pipe
    # descriptors each) is still open when the next child starts.
    assert open_at_start == [0] * 4
    assert [future.exitcode for future in futures] == [0] * 4
    for process in processes:
        assert_released(process)


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
def test_exited_child_is_dropped_unclosed_where_close_is_not_thread_safe() -> None:
    # Before Python 3.12 another thread's ``Process.start`` reads ``_popen``
    # of the children it listed, which ``close`` sets to None: the process
    # object is dropped there, and its descriptors go with the last reference.
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        patch.object(process_utils, "_CLOSE_IS_THREAD_SAFE", False),
    ):
        futures, processes = _fork_futures(tmpdir, gc.collect, 1, jobs=1)
        assert PrecompileFuture.wait_for_all(futures) == [True]
    (future,) = futures
    assert future.process is None and future.exitcode == 0
    process = processes.pop()
    assert process.is_alive() is False  # not closed
    # The finalizer that closes the object's two pipe descriptors
    # (multiprocessing.popen_fork) runs when the last reference goes.
    finalizer = process._popen.finalizer  # type: ignore[attr-defined]
    assert finalizer.still_active()
    del process
    assert not finalizer.still_active()


def _raise_value_error() -> None:
    raise ValueError("does not compile")


def _die_from_a_signal() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


def _release_a_child_with_sigchld_ignored() -> None:
    """Fork target: a process that ignores SIGCHLD, where the system reaps
    a child itself and no exit status is to be had, releases an exited
    child; exits 0 when that neither raises nor leaves the child on
    ``multiprocessing``'s list."""
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    child = mp.get_context("fork").Process(target=os._exit, args=(0,))
    child.start()
    child.join(30)
    process_utils.release_exited_process(child)
    kept = child in mp.process._children  # pyrefly: ignore[missing-attribute]
    if kept or child.exitcode is not None:
        os._exit(1)
    if not hasattr(os, "waitid"):
        # Missing on macOS before Python 3.13: an exited child is not seen
        # there, and its precompile runs to its deadline.
        os._exit(0)
    # A precompile there is seen to exit all the same (the system is asked
    # whether the child is still one), well before its deadline, and settled
    # by its result: one that compiled succeeds, one that raised fails, and
    # one that left none died, as a child seen to die from a signal.
    outcomes = []
    for precompiler in (gc.collect, _raise_value_error, _die_from_a_signal):
        with tempfile.TemporaryDirectory() as tmpdir:
            (future,), _ = _fork_futures(tmpdir, precompiler, 1, jobs=1)
            future.timeout = 60
            started = time.monotonic()
            PrecompileFuture.wait_for_all([future])
        outcomes.append(
            (
                future.failure_reason,
                future.exitcode,
                future.ran_child,
                future.process,
                time.monotonic() - started < 30,
                future.died_without_result,
                type(future.failure_error()).__name__,
            )
        )
    completed = outcomes == [
        ("ok", None, True, None, True, False, "NoneType"),
        ("error", None, True, None, True, False, "ValueError"),
        ("error", None, True, None, True, True, "ChildProcessError"),
    ]
    if not completed:
        os._exit(2)
    # A failed child's group is killed also when reporting its error raises:
    # the future is failed by then, and ``_cancel_all`` would pass it over.
    killed: list[tuple[int, int]] = []
    consume = PrecompileFuture._consume_result

    def consume_and_raise(future: PrecompileFuture, **kwargs: bool) -> None:
        consume(future, **kwargs)
        raise RuntimeError("the report failed")

    with tempfile.TemporaryDirectory() as tmpdir:
        (future,), _ = _fork_futures(tmpdir, _raise_value_error, 1, jobs=1)
        future.timeout = 60
        raised = None
        with (
            patch.object(PrecompileFuture, "_consume_result", consume_and_raise),
            patch.object(
                precompile_future_module,
                "signal_process_group",
                lambda pid, sig: killed.append((pid, sig)),
            ),
        ):
            try:
                future()
            except RuntimeError as e:
                raised = str(e)
    # The report's error reaches the caller, after the kill.
    settled = raised == "the report failed" and killed == [
        (future._released_pid, signal.SIGKILL)
    ]
    os._exit(0 if settled else 3)


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
def test_child_without_an_exit_status_is_dropped_unclosed() -> None:
    # ``Process.close`` refuses a child it does not know to have exited.
    process = mp.get_context("fork").Process(
        target=_release_a_child_with_sigchld_ignored
    )
    process.start()
    _join_exited(process)
    assert process.exitcode == 0


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
def test_child_that_exited_between_steps_is_closed_before_its_replacement() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        futures, processes = _fork_futures(tmpdir, gc.collect, 2, jobs=1)
        first, second = futures
        first.start()
        _join_exited(processes[0])
        start = PrecompileFuture.start
        first_open_at_start: list[bool] = []

        def record_start(future: PrecompileFuture) -> None:
            first_open_at_start.append(first.process is not None)
            assert_released(processes[0])
            start(future)

        with patch.object(PrecompileFuture, "start", record_start):
            results = PrecompileFuture.wait_for_all(futures)
    assert results == [True, True]
    assert first_open_at_start == [False]
    for process in processes:
        assert_released(process)


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
def test_launch_failure_is_not_masked_when_the_future_is_completed() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        futures, _ = _fork_futures(tmpdir, gc.collect, 1, jobs=1)
        (future,) = futures
        error = OSError("Resource temporarily unavailable")
        with (
            patch.object(
                precompile_future_module, "start_without_collection", side_effect=error
            ),
            pytest.raises(OSError) as caught,
        ):
            future()
    # On origin/main, completing the future signalled the process that never
    # started, and the AttributeError of that replaced the OSError.
    assert caught.value is error
    assert future.ok is False and future.phase == "done"
    # No child: released without an exit code or a process group to kill.
    assert future.exitcode is None and future._released_pid is None
    assert not future.ran_child


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
def test_child_seen_exited_by_the_queue_keeps_its_compile_time() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        futures, _ = _fork_futures(tmpdir, gc.collect, 1, jobs=1)
        (future,) = futures
        assert future.phase == "queued"
        future.start()
        assert future.process is not None
        _join_exited(future.process)
        # Until the queue has seen that the child exited.
        assert future.phase == "running"
        future._reap_exited()
        assert future.phase == "released"
        ended = future.end_time
        assert ended is not None
        # Completed and reported later, in the queue's turn for it: the
        # compile time is still the child's.
        time.sleep(0.05)
        assert future._mark_complete() is True
    assert future.phase == "done"
    assert future.end_time == ended


def _leave_a_grandchild(endpoint: int, group_path: str) -> None:
    """Leave a process that echoes on a socket and exits if the test closes it."""
    child = subprocess.Popen(["cat"], stdin=endpoint, stdout=endpoint)
    Path(group_path).write_text(f"{child.pid} {os.getpgid(child.pid)}")


def _release_then_interrupt(process: mp.process.BaseProcess) -> None:
    process_utils.release_exited_process(process)
    raise KeyboardInterrupt


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
@pytest.mark.parametrize(
    "interrupted,session_denied", [(False, False), (True, False), (False, True)]
)
def test_cancel_kills_what_a_child_the_queue_released_left_behind(
    interrupted: bool, session_denied: bool
) -> None:
    """The group remains cancellable after the queue releases the worker.

    On Python 3.12+, the interrupted release can leave a closed process
    object whose PID is no longer readable.
    """
    parent, endpoint = socket.socketpair()
    with tempfile.TemporaryDirectory() as tmpdir, parent, endpoint:
        parent.settimeout(30)
        group_path = os.path.join(tmpdir, "group")
        futures, processes = _fork_futures(
            tmpdir,
            functools.partial(_leave_a_grandchild, endpoint.fileno(), group_path),
            1,
            jobs=1,
        )
        (future,) = futures
        with (
            patch.object(os, "setsid", side_effect=PermissionError)
            if session_denied
            else contextlib.nullcontext()
        ):
            future.start()
        endpoint.close()
        _join_exited(processes[0])
        worker_pid = processes[0].pid
        grandchild, group = map(int, Path(group_path).read_text().split())
        assert group == worker_pid, (worker_pid, grandchild, group)
        if interrupted:
            with (
                patch.object(
                    precompile_future_module,
                    "release_exited_process",
                    _release_then_interrupt,
                ),
                pytest.raises(KeyboardInterrupt),
            ):
                future._reap_exited()
        else:
            future._reap_exited()
        assert future.exitcode == 0 and future.phase == "released"
        # The worker has exited. Its grandchild is the sole peer of this
        # socket, and a reply proves it is still running before cancellation.
        parent.sendall(b"r")
        assert parent.recv(1) == b"r"
        PrecompileFuture._cancel_all(futures)
        try:
            assert parent.recv(1) == b""
        except TimeoutError:
            pytest.fail(
                f"grandchild {grandchild} in group {group} survived cancellation "
                f"of worker {worker_pid} (phase={future.phase}, ok={future.ok})"
            )
    assert future.ok is False
    assert_released(processes[0])


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
def test_cancelled_children_are_closed() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        futures, processes = _fork_futures(
            tmpdir, functools.partial(time.sleep, 600), 3, jobs=2
        )
        running, queued = futures[:2], futures[2]
        try:
            for future in running:
                future.start()
        finally:
            PrecompileFuture._cancel_all(futures)
    assert [future.ok for future in futures] == [False] * 3
    assert [future.phase for future in futures] == ["done"] * 3
    # The killed children's process objects are closed, their exit codes
    # kept; a child that never started has none.
    for future, process in zip(running, processes[:2], strict=True):
        assert future.process is None
        assert future.exitcode == -signal.SIGKILL
        assert_released(process)
    assert queued.exitcode is None


def test_precompile_warning_formats_message_and_preserves_exception(capsys) -> None:
    decorator = "@helion.kernel(config=Config(block_sizes=[32]))"
    settings = Settings(autotune_precompile="fork")
    kernel = Mock()
    kernel.format_kernel_decorator.return_value = decorator
    context = PrecompileContext(settings, AutotuningLogger(settings), kernel, (), 1)
    with (
        patch("helion.autotuner.precompile_future.maybe_dump_triton_failure"),
        patch("helion.autotuner.precompile_future.log_generated_triton_code_debug"),
        pytest.raises(RuntimeError, match="precompile failed"),
    ):
        PrecompileFuture.create(
            context,
            Config(),
            Mock(side_effect=RuntimeError("precompile failed")),
            (),
            "unused-result",
            None,
        )
    output = capsys.readouterr().err
    assert (
        f"Helion autotuner precompile error for {decorator}. "
        f"{SUPPRESSED_TRITON_CODE_MSG}\n"
    ) in output
    assert "%s" not in output
    assert "Traceback (most recent call last):" in output
    assert "RuntimeError: precompile failed" in output


@pytest.mark.parametrize(
    "error,ignore,level,visible",
    [
        (
            torch.cuda.OutOfMemoryError("allocation failed"),
            False,
            logging.WARNING,
            False,
        ),
        (torch.cuda.OutOfMemoryError("allocation failed"), False, logging.DEBUG, True),
        (RuntimeError("PassManager::run failed"), False, logging.WARNING, True),
        (RuntimeError("unexpected compiler bug"), True, logging.DEBUG, False),
        (torch.cuda.OutOfMemoryError("allocation failed"), True, logging.DEBUG, False),
    ],
)
def test_precompile_diagnostics_follow_error_policy(
    capsys, error, ignore, level, visible
) -> None:
    settings = Settings(
        autotune_precompile="fork",
        autotune_ignore_errors=ignore,
        autotune_log_level=level,
    )
    kernel = Mock()
    kernel.format_kernel_decorator.return_value = "@helion.kernel()"
    context = PrecompileContext(settings, AutotuningLogger(settings), kernel, (), 1)
    with (
        patch("helion.autotuner.precompile_future.maybe_dump_triton_failure"),
        patch("helion.autotuner.precompile_future.log_generated_triton_code_debug"),
    ):
        future = PrecompileFuture.create(
            context, Config(), Mock(side_effect=error), (), "unused-result", None
        )
    assert future.ok is False and future.process is None
    output = capsys.readouterr().err
    assert ("Helion autotuner precompile error" in output) is visible
    assert ("Traceback (most recent call last):" in output) is visible
    if visible:
        assert str(error) in output


def _jit_function(compile_kernel: object = None) -> Mock:
    """A Triton ``JITFunction`` stand-in launched on device 0, whose binder and
    ``_pack_args`` return distinct options, and whose ``compile`` is
    ``compile_kernel``: an exception to raise, a callable, or None to return
    ``compile.return_value``."""
    fn = Mock()
    fn.debug = False
    binder = Mock(
        return_value=(
            OrderedDict(x=object()),
            [("*fp32", "D")],
            SimpleNamespace(binder=True),
        )
    )
    fn.device_caches = {0: ({}, object(), object(), Mock(), binder)}
    fn._pack_args.return_value = (
        SimpleNamespace(packed=True),
        {"x": "*fp32"},
        {},
        {(0,): "tt.divisibility"},
    )
    fn.compile.side_effect = compile_kernel
    return fn


@contextlib.contextmanager
def _precompiler_launch() -> Iterator[Mock]:
    """Let ``make_precompiler`` bind a ``_jit_function`` (Triton 3.7 path);
    yields the patched ``compute_cache_key``, which returns ``"cache-key"``."""
    with (
        patch.object(
            importlib.import_module("helion.runtime.kernel"),
            "_find_device",
            return_value=0,
        ),
        patch(
            "helion.runtime.precompile_shim.get_triton_version",
            return_value=Version("3.7.0"),
        ),
        patch(
            "triton.runtime.jit.compute_cache_key", return_value="cache-key"
        ) as compute_cache_key,
    ):
        yield compute_cache_key


class _UnpicklableArgsError(Exception):
    """A compile error whose args pickle cannot serialize, as an error holding
    a compiler's native object can be."""

    def __init__(self, message: str) -> None:
        super().__init__(message, threading.Lock())

    def __str__(self) -> str:
        return str(self.args[0])


class _FailingCompileBatch:
    """A one-config benchmark batch, precompiled in a fork child held to
    ``compile_timeout`` seconds, of a stand-in kernel whose Triton compile
    raises ``error`` after ``compile_seconds``. Each compile appends the pid of
    the process that ran it to ``attempts``; ``futures`` collects the batch's
    precompile futures and ``processes`` the process object each was created
    with; the kernel's ``maybe_log_repro`` is a Mock. The
    config's ``indexing`` value puts its compile failure in the provider's
    unmeasured-config-values report."""

    def __init__(
        self,
        error: Exception,
        tmpdir: str,
        *,
        compile_seconds: float = 0.0,
        compile_timeout: int = 30,
    ) -> None:
        self.error = error
        self.compile_seconds = compile_seconds
        self.attempts = Path(tmpdir) / "compile_attempts"
        self.attempts.touch()
        self.futures: list[PrecompileFuture] = []
        self.processes: list[mp.process.BaseProcess | None] = []
        self.jit_fn = _jit_function(self.compile_kernel)
        self.search = mock_search(
            Settings(
                autotune_precompile="fork",
                autotune_accuracy_check=False,
                autotune_compile_timeout=compile_timeout,
                autotune_log_level=logging.CRITICAL,
            ),
            device=torch.device("cpu"),
            compile_config=lambda config, allow_print=False: self.compiled_config,
            maybe_log_repro=Mock(),
        )

    def compile_kernel(self, *args: object, **kwargs: object) -> object:
        with self.attempts.open("a") as f:
            f.write(f"{os.getpid()}\n")
        time.sleep(self.compile_seconds)
        raise self.error

    def compiled_config(
        self, *args: object, _launcher: Callable[..., object] | None = None
    ) -> object:
        if _launcher is None:
            # Launching compiles a kernel that is not compiled yet.
            return self.compile_kernel()
        return _launcher(self.jit_fn, (1,), *args)

    def run(self) -> BenchmarkResult:
        provider = self.search.benchmark_provider
        create_future = provider._create_precompile_future

        def record_future(config: Config, fn: object) -> PrecompileFuture:
            self.futures.append(create_future(config, fn))
            self.processes.append(self.futures[-1].process)
            return self.futures[-1]

        with (
            _precompiler_launch(),
            patch.object(
                provider, "_create_precompile_future", side_effect=record_future
            ),
        ):
            (result,) = provider.benchmark(
                [Config(block_sizes=[1], indexing="pointer")]
            )
        return result

    def compiled_by(self) -> list[int]:
        return [int(pid) for pid in self.attempts.read_text().split()]

    def unmeasured_config_values(self) -> list[UnmeasuredConfigValue]:
        return self.search.benchmark_provider.unmeasured_config_values()


def _benchmark_past_a_budget_cut(
    block_sizes: list[int],
    *,
    failed: int,
    peer: Callable[[dict[int, bool]], dict[int, bool]] | None = None,
    peer_codegen_failures: Sequence[int] = (),
) -> tuple[Any, list[BenchmarkResult], list[Config]]:
    """Benchmark one config per block size, with precompile futures that are
    finished at once (the one of block size ``failed``, whose ``indexing`` is
    "block_ptr", with a PTXAS error) and a budget that runs out with the
    first timing.  Returns the search, the results and the configs timed.
    With ``peer`` or ``peer_codegen_failures``, this is one of two ranks: the
    gather past the cut returns this rank's flags (each keyed by its config's
    index in the batch) and ``peer`` of them, the gather of the configs whose
    code generation failed returns the peer's ``peer_codegen_failures`` (batch
    indices), and every other gather agrees."""
    search = mock_search(
        Settings(
            autotune_precompile="fork",
            autotune_accuracy_check=False,
            autotune_log_level=logging.CRITICAL,
        ),
        device=torch.device("cpu"),
        compile_config=lambda config, allow_print=False: Mock(),
    )
    provider = search.benchmark_provider
    error = PTXASError("not compiled")
    timed: list[Config] = []

    def create(config: Config, fn: object) -> PrecompileFuture:
        failed_here = config.config["block_sizes"] == [failed]
        return PrecompileFuture.skip(
            provider._precompile_context(),
            config,
            not failed_here,
            prepare_error=error if failed_here else None,
        )

    def benchmark_function(config: Config, fn: object, **kwargs: object) -> float:
        timed.append(config)
        return 1.0

    def all_gather_object(obj: object, process_group_name: object) -> list[object]:
        if isinstance(obj, list):
            return [obj, list(peer_codegen_failures)]
        if isinstance(obj, dict) and peer is not None:
            return [obj, peer(obj)]
        return [obj, obj]

    provider.set_budget_exceeded_fn(lambda: bool(timed))
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(provider, "_create_precompile_future", side_effect=create)
        )
        stack.enter_context(
            patch.object(
                provider, "_benchmark_function", side_effect=benchmark_function
            )
        )
        if peer is not None or peer_codegen_failures:
            stack.enter_context(
                patch.object(
                    benchmark_provider_module,
                    "all_gather_object",
                    side_effect=all_gather_object,
                )
            )
        results = provider.benchmark(
            [
                Config(
                    block_sizes=[size],
                    indexing="block_ptr" if size == failed else "pointer",
                )
                for size in block_sizes
            ]
        )
    return search, results, timed


@onlyBackends(["triton"])
@unittest.skipUnless(triton_is_available(), "requires Triton")
class TestPrecompileShim(unittest.TestCase):
    def test_matches_triton_runtime_cache_key_and_argument_packing(self) -> None:
        fn = _jit_function()
        kernel_cache, kernel_key_cache, target, backend, binder = fn.device_caches[0]
        bound_args, specialization, binder_options = binder.return_value
        packed_options, signature, constexprs, attrs = fn._pack_args.return_value

        with _precompiler_launch() as compute_cache_key:
            precompile = make_precompiler(fn, Config(), Mock())(object())
            self.assertTrue(precompile(in_child_process=False))

        compute_cache_key.assert_called_once_with(
            kernel_key_cache, specialization, binder_options
        )
        fn._pack_args.assert_called_once_with(
            backend, ANY, bound_args, specialization, binder_options
        )
        fn.ASTSource.assert_called_once_with(fn, signature, constexprs, attrs)
        fn.compile.assert_called_once_with(
            fn.ASTSource.return_value, target=target, options=vars(packed_options)
        )
        compiled_kernel = fn.compile.return_value
        self.assertIs(kernel_cache["cache-key"], compiled_kernel)
        compiled_kernel._init_handles.assert_called_once_with()

    def test_compile_keeps_a_kernel_cached_meanwhile(self) -> None:
        """A kernel another thread cached between the precompile's cache
        lookup and its compile stays cached (a patched launch may be about to
        launch it), and so does its status: a failed one raises as a cached
        failure does, and stays failed."""
        for status in (True, False):
            with self.subTest(status=status):
                fn = _jit_function()
                kernel_cache = fn.device_caches[0][0]
                cached = Mock()
                _set_helion_compilation_success(cached, status)
                with _precompiler_launch():
                    precompile = make_precompiler(fn, Config(), Mock())(object())
                    kernel_cache["cache-key"] = cached
                    if status:
                        self.assertIs(precompile(in_child_process=False), True)
                    else:
                        with self.assertRaisesRegex(
                            RuntimeError, "an earlier compile of this kernel"
                        ):
                            precompile(in_child_process=False)
                fn.compile.assert_called_once()
                self.assertIs(kernel_cache["cache-key"], cached)
                self.assertIs(_get_helion_compilation_success(cached), status)
                cached._init_handles.assert_not_called()

    def test_compile_loads_before_publishing(self) -> None:
        """The in-process compile loads the kernel's handles before it caches
        the kernel, so a patched launch that finds it reads its function; a
        kernel that fails to load is cached as failed."""
        for loads in (True, False):
            with self.subTest(loads=loads):
                fn = _jit_function()
                kernel_cache = fn.device_caches[0][0]
                compiled_kernel = fn.compile.return_value

                def init_handles(cache: dict = kernel_cache, ok: bool = loads) -> None:
                    self.assertNotIn("cache-key", cache)
                    if not ok:
                        raise RuntimeError("out of resources")

                compiled_kernel._init_handles.side_effect = init_handles
                with _precompiler_launch():
                    precompile = make_precompiler(fn, Config(), Mock())(object())
                    if loads:
                        self.assertIs(precompile(in_child_process=False), True)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "out of resources"):
                            precompile(in_child_process=False)
                self.assertIs(kernel_cache["cache-key"], compiled_kernel)
                self.assertIs(_get_helion_compilation_success(compiled_kernel), loads)

    def test_device_discovery_unwraps_tensor_descriptors(self) -> None:
        # A launch whose tensors all travel as tensor descriptors (every
        # indexing choice ``tensor_descriptor``, no bare tensor argument) used
        # to abort the whole autotune with NoTensorArgs in the fork precompile.
        from triton.tools.tensor_descriptor import TensorDescriptor

        base = torch.zeros(32, 64)
        descriptor = TensorDescriptor.from_tensor(base, [16, 16])
        probed = _device_probe_values([descriptor, 148])
        self.assertIs(probed[0], base)
        self.assertEqual(probed[1], 148)
        self.assertEqual(_find_argument_device(probed), base.device)


@onlyBackends(["triton"])
@unittest.skipUnless(triton_is_available(), "requires Triton")
class TestPrecompileFailures(unittest.TestCase):
    def test_child_compile_error_propagates(self) -> None:
        # In the precompile child the error reaches the handler that reports
        # it to the parent; sys.exit(1) used to slip past that handler.
        error = PTXASError("forced failure")
        with _precompiler_launch():
            precompile = make_precompiler(_jit_function(error), Config(), Mock())(
                object()
            )
        with self.assertRaises(PTXASError) as caught:
            precompile()
        self.assertIs(caught.exception, error)
        # A compile in the parent raises it too, for its caller
        # (_triton_compile) to return.
        with self.assertRaises(PTXASError) as caught:
            precompile(in_child_process=False)
        self.assertIs(caught.exception, error)

    @unittest.skipUnless(_HAS_FORK, "requires the fork start method")
    def test_fork_compile_failure_skips_config_without_compiling_again(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            batch = _FailingCompileBatch(PTXASError("forced failure"), tmpdir)
            result = batch.run()
            compiled_by = batch.compiled_by()

        self.assertEqual((result.status, result.perf), ("error", math.inf))
        (future,) = batch.futures
        assert future.remote_error is not None
        # The exited child's process object is closed; its exit code is kept.
        self.assertIsNone(future.process)
        (process,) = batch.processes
        assert process is not None
        assert_released(process)
        self.assertEqual(future.exitcode, 1)
        self.assertIsNotNone(result.compile_time)
        self.assertEqual(future.failure_reason, "error")
        self.assertEqual(
            (future.remote_error.exc_type, future.remote_error.classification),
            ("PTXASError", "warn"),
        )
        # Compiled once, in the child: the parent did not compile it again,
        # and still counts the failure, with the child's error.
        self.assertEqual(len(compiled_by), 1)
        self.assertNotEqual(compiled_by[0], os.getpid())
        self.assertEqual(batch.search._autotune_metrics.num_compile_failures, 1)
        self.assertEqual(
            batch.unmeasured_config_values(),
            [
                UnmeasuredConfigValue(
                    "indexing", "pointer", 1, "PTXASError: PTXAS error: forced failure"
                )
            ],
        )
        # Its repro (HELION_PRINT_REPRO=1) is a warning, although the error is
        # logged at debug level, as the in-process benchmark logs them.
        batch.search.kernel.maybe_log_repro.assert_called_once_with(
            batch.search.benchmark_provider.log.warning, (), future.config
        )

    @unittest.skipUnless(_HAS_FORK, "requires the fork start method")
    def test_fork_compile_error_with_unpicklable_args_reaches_the_parent(
        self,
    ) -> None:
        # The child sends the error's str(), not its args: args that pickle
        # cannot serialize used to fail the child's result write, so the
        # parent saw only "No result received from subprocess." at debug
        # level, without the error or its classification.
        error = _UnpicklableArgsError("PassManager::run failed")
        with tempfile.TemporaryDirectory() as tmpdir:
            batch = _FailingCompileBatch(error, tmpdir)
            result = batch.run()

        self.assertEqual((result.status, result.perf), ("error", math.inf))
        (future,) = batch.futures
        assert future.remote_error is not None
        self.assertEqual(
            (
                future.remote_error.exc_type,
                future.remote_error.message,
                future.remote_error.classification,
            ),
            ("_UnpicklableArgsError", "PassManager::run failed", "warn"),
        )
        self.assertEqual(
            batch.unmeasured_config_values(),
            [
                UnmeasuredConfigValue(
                    "indexing",
                    "pointer",
                    1,
                    "_UnpicklableArgsError: PassManager::run failed",
                )
            ],
        )

    @unittest.skipUnless(_HAS_FORK, "requires the fork start method")
    def test_fork_preparation_error_counts_with_its_error(self) -> None:
        # An expected error from the host code the parent runs to find the
        # launch to precompile rejects the config before a child starts; the
        # compile failure is counted with that error, as a child's error is.
        error = torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        self.assertEqual(classify_triton_exception(error), "debug")
        with tempfile.TemporaryDirectory() as tmpdir:
            batch = _FailingCompileBatch(PTXASError("not compiled"), tmpdir)
            with patch.object(batch, "compiled_config", side_effect=error):
                result = batch.run()
            compiled_by = batch.compiled_by()

        self.assertEqual((result.status, result.perf), ("error", math.inf))
        (future,) = batch.futures
        self.assertIsNone(future.process)
        self.assertIsNone(future.exitcode)
        # No child ran, so there is no compile time to report.
        self.assertIsNone(result.compile_time)
        self.assertIs(future.failure_error(), error)
        self.assertEqual(compiled_by, [])
        self.assertEqual(batch.search._autotune_metrics.num_compile_failures, 1)
        self.assertEqual(
            batch.unmeasured_config_values(),
            [
                UnmeasuredConfigValue(
                    "indexing",
                    "pointer",
                    1,
                    "OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
                )
            ],
        )

    @unittest.skipUnless(_HAS_FORK, "requires the fork start method")
    def test_fork_frontend_compilation_error_skips_config_with_a_warning(
        self,
    ) -> None:
        # Triton's frontend CompilationError is an error the classifier does
        # not expect ("raise": its message names no known failure), yet it
        # fails only this config. Like the fork child's other compile errors
        # it skips the config and counts as a compile failure; it is logged as
        # a warning, with Triton's message rather than its arguments' tuple.
        from triton.compiler.errors import CompilationError

        source = "def kernel(x):\n    y = x + 1\n    return y\n"
        node = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.BinOp))
        error = CompilationError(source, node, "ValueError('unsupported')")
        self.assertEqual(classify_triton_exception(error), "raise")
        with tempfile.TemporaryDirectory() as tmpdir:
            batch = _FailingCompileBatch(error, tmpdir)
            with patch.object(batch.search.log, "warning") as warning:
                result = batch.run()
            compiled_by = batch.compiled_by()

        self.assertEqual((result.status, result.perf), ("error", math.inf))
        (future,) = batch.futures
        assert future.remote_error is not None
        # The exited child's process object is closed; its exit code is kept.
        self.assertIsNone(future.process)
        (process,) = batch.processes
        assert process is not None
        assert_released(process)
        self.assertEqual(future.exitcode, 1)
        self.assertIsNotNone(result.compile_time)
        self.assertEqual(future.remote_error.classification, "raise")
        self.assertEqual(len(compiled_by), 1)
        self.assertNotEqual(compiled_by[0], os.getpid())
        self.assertEqual(batch.search._autotune_metrics.num_compile_failures, 1)
        (message,) = [
            str(call.args[0])
            for call in warning.call_args_list
            if "CompilationError" in str(call.args[0])
        ]
        self.assertIn(f"Error: CompilationError: {error}\n", message)
        self.assertEqual(
            batch.unmeasured_config_values(),
            [
                UnmeasuredConfigValue(
                    "indexing", "pointer", 1, "CompilationError: at 2:8:"
                )
            ],
        )

    @unittest.skipUnless(_HAS_FORK, "requires the fork start method")
    def test_fork_compile_timeout_counts_as_compile_failure(self) -> None:
        # A compile the deadline kills is a compile failure, as a compile past
        # the benchmark worker's deadline is (_record_compile_timeout).
        with tempfile.TemporaryDirectory() as tmpdir:
            batch = _FailingCompileBatch(
                PTXASError("not raised: killed at the deadline"),
                tmpdir,
                compile_seconds=30,
                compile_timeout=1,
            )
            result = batch.run()
            compiled_by = batch.compiled_by()

        self.assertEqual((result.status, result.perf), ("timeout", math.inf))
        (future,) = batch.futures
        self.assertEqual(future.failure_reason, "timeout")
        # A killed child's process object is closed too.
        self.assertIsNone(future.process)
        (process,) = batch.processes
        assert process is not None
        assert_released(process)
        self.assertIsNotNone(future.exitcode)
        self.assertIsNotNone(result.compile_time)
        # Compiled at most once, in the child (on a loaded host the deadline
        # can kill the child before it records its compile), never here.
        self.assertLessEqual(len(compiled_by), 1)
        self.assertNotIn(os.getpid(), compiled_by)
        self.assertEqual(batch.search._autotune_metrics.num_compile_failures, 1)
        self.assertEqual(
            batch.unmeasured_config_values(),
            [
                UnmeasuredConfigValue(
                    "indexing",
                    "pointer",
                    1,
                    "TimeoutError: compile exceeded autotune_compile_timeout=1s "
                    "(HELION_AUTOTUNE_COMPILE_TIMEOUT) in the precompile subprocess",
                )
            ],
        )

    @unittest.skipUnless(_HAS_FORK, "requires the fork start method")
    def test_fork_cached_failed_compile_skips_config_without_a_child(self) -> None:
        # A kernel an earlier in-process compile (_triton_compile) cached but
        # could not load is a known failure: the config is skipped and counted
        # without a fork child, which used to report it compiled.
        with tempfile.TemporaryDirectory() as tmpdir:
            batch = _FailingCompileBatch(PTXASError("compiled again"), tmpdir)
            failed_kernel = Mock()
            _set_helion_compilation_success(failed_kernel, False)
            kernel_cache = batch.jit_fn.device_caches[0][0]
            kernel_cache["cache-key"] = failed_kernel
            result = batch.run()
            compiled_by = batch.compiled_by()

        self.assertEqual((result.status, result.perf), ("error", math.inf))
        (future,) = batch.futures
        self.assertIsNone(future.process)
        self.assertIsNone(future.exitcode)
        # No child ran, so there is no compile time to report.
        self.assertIsNone(result.compile_time)
        self.assertEqual(compiled_by, [])
        self.assertEqual(batch.search._autotune_metrics.num_compile_failures, 1)
        # Counted with the error the in-process compile reports for it.
        self.assertEqual(
            batch.unmeasured_config_values(),
            [
                UnmeasuredConfigValue(
                    "indexing",
                    "pointer",
                    1,
                    "RuntimeError: an earlier compile of this kernel in this "
                    "process could not load it",
                )
            ],
        )

    def test_distributed_inprocess_compile_failure_counts(self) -> None:
        # A distributed kernel compiles in-process before it runs
        # (_triton_compile): a compile that fails on this rank -- in Triton,
        # or in preparing the compile, which used to raise past the ranks'
        # collective -- counts as a compile failure with its error, logged
        # with its traceback and dumped, as a config the precompile pool
        # rejects does; one that fails only on a peer is the peer's to report.
        for case, gathered, error in (
            ("compile", [False, True], "PTXASError: PTXAS error: not compiled"),
            ("preparation", [False, True], "TypeError: bad launch argument"),
            ("on-a-peer", [True, False], None),
        ):
            with (
                self.subTest(case),
                tempfile.TemporaryDirectory() as tmpdir,
                _precompiler_launch(),
                patch.object(
                    benchmark_provider_module.dist, "is_initialized", return_value=True
                ),
                patch.object(
                    benchmark_provider_module,
                    "all_gather_object",
                    return_value=gathered,
                ) as all_gather_object,
                patch.object(
                    benchmark_provider_module, "maybe_dump_triton_failure"
                ) as dump,
            ):
                batch = _FailingCompileBatch(PTXASError("not compiled"), tmpdir)
                binder = batch.jit_fn.device_caches[0][4]
                if case == "preparation":
                    binder.side_effect = TypeError("bad launch argument")
                elif case == "on-a-peer":
                    batch.jit_fn.compile.side_effect = None
                provider = batch.search.benchmark_provider
                with patch.object(provider.log, "debug") as debug:
                    perf = provider._benchmark_function(
                        Config(block_sizes=[1], indexing="pointer"),
                        batch.compiled_config,
                    )
                self.assertEqual(perf, math.inf)
                (call,) = all_gather_object.call_args_list
                self.assertIs(call.args[0], error is None)
                self.assertEqual(
                    batch.search._autotune_metrics.num_compile_failures,
                    int(error is not None),
                )
                self.assertEqual(
                    batch.unmeasured_config_values(),
                    []
                    if error is None
                    else [UnmeasuredConfigValue("indexing", "pointer", 1, error)],
                )
                logged = [
                    call.kwargs["exc_info"]
                    for call in debug.call_args_list
                    if call.kwargs.get("exc_info") is not None
                ]
                dumped = [call.args[2] for call in dump.call_args_list]
                if error is None:
                    self.assertEqual((logged, dumped), ([], []))
                    # The autotune log writes on rank 0 only: a rank whose
                    # compile succeeded says a peer's failed.
                    self.assertIn(
                        "failed on a peer rank",
                        "".join(call.args[0]() for call in debug.call_args_list),
                    )
                else:
                    (logged_error,) = logged
                    self.assertEqual(
                        f"{type(logged_error).__name__}: {logged_error}", error
                    )
                    self.assertEqual(dumped, [logged_error])

    def test_only_what_compiles_through_triton_is_compiled_ahead(self) -> None:
        # The step gets nothing else compiled.
        for precompiles, launcher, group in (
            (True, True, None),
            (True, True, "group"),
            (True, False, None),  # a callable given to ``autotune``
            (False, True, None),  # a CuTe kernel
        ):
            through_triton = precompiles and launcher
            x = torch.zeros(4)
            search = mock_search(
                Settings(autotune_log_level=logging.CRITICAL),
                (x,),
                takes_launcher=launcher,
            )
            search.config_spec.backend.supports_precompile = lambda p=precompiles: p
            search.kernel.env.process_group_name = group
            search.benchmark_provider.mutated_arg_indices = [0]
            launch = Mock()
            with (
                self.subTest(precompiles=precompiles, launcher=launcher, group=group),
                patch("torch.accelerator.synchronize"),
                patch.object(
                    benchmark_provider_module.dist, "is_initialized", return_value=True
                ),
                patch.object(
                    benchmark_provider_module,
                    "all_gather_object",
                    side_effect=lambda entry, process_group_name: [entry],
                ),
                patch.object(
                    benchmark_provider_module, "_triton_compile", return_value=None
                ) as ahead,
                patch.object(
                    search.benchmark_provider,
                    "_validate_against_baseline",
                    return_value=False,
                ),
            ):
                search.benchmark_provider._benchmark_function(
                    Config(block_sizes=[1]), launch
                )
            launch.assert_called_once()
            self.assertEqual(ahead.call_count, int(through_triton))
            if through_triton:
                # Its host code may write an argument, as that of the launch does.
                compiled_on, launched_on = ahead.call_args[0][1], launch.call_args[0]
                self.assertIsNot(compiled_on[0], launched_on[0])
                self.assertIsNot(compiled_on[0], x)

    def test_a_launch_that_a_rank_must_not_make_alone_is_refused(self) -> None:
        # Where a config compiles in its launch only: ahead of the accuracy baseline,
        # which launches the kernel, and again if the search is asked again.  (A provider
        # of the caller's own may let the ranks agree.)
        for group, reaches in (("group", False), (None, True)):
            kernel = mock_kernel(
                Settings(autotune_log_level=logging.CRITICAL),
                reaches_past_its_arguments=reaches,
            )
            kernel.env.process_group_name = group
            vars(kernel.config_spec.backend).update(
                name="cute",
                supports_precompile=lambda: False,
                supports_parallel_render=lambda: False,
            )
            with (
                self.subTest(group=group, reaches=reaches),
                patch.object(
                    benchmark_provider_module.dist, "is_initialized", return_value=True
                ),
                patch.object(LocalBenchmarkProvider, "_compute_baseline") as baseline,
            ):
                search = BaseSearch(cast("Any", kernel), ())
                for _ in range(2):
                    with self.assertRaisesRegex(NoConfigFound, "'cute' backend cannot"):
                        search._prepare()
                baseline.assert_not_called()
                own = Mock()
                BaseSearch(cast("Any", kernel), (), own)._prepare()
                own.assert_called_once()

    def test_a_rank_that_cannot_copy_its_arguments_tells_the_others(self) -> None:
        # Else they launch, and wait for it.  All ranks copy symmetric memory together,
        # so none makes the launch's copy if one has failed before.
        no_memory = torch.OutOfMemoryError("CUDA out of memory")
        fault = RuntimeError("CUDA error: an illegal memory access was encountered")
        copy: tuple[object, ...] = ()
        for copies, peers, group, told in (
            ([no_memory], [True], "group", [False]),  # the step's
            ([copy, no_memory], [True, True], "group", [True, False]),  # the launch's
            ([copy], [False], "group", [True]),  # a peer's step failed
            ([copy, copy], [True, False], "group", [True, True]),  # a peer's copy
            ([fault], [], "group", []),
            ([copy, fault], [True], "group", [True]),
            ([no_memory], [], None, []),  # no other rank, so as without the step
        ):
            search = mock_search(Settings(autotune_log_level=logging.CRITICAL))
            search.kernel.env.process_group_name = group
            launch = Mock()
            with (
                self.subTest(copies=copies, peers=peers, group=group),
                patch.object(
                    benchmark_provider_module.dist, "is_initialized", return_value=True
                ),
                patch.object(
                    benchmark_provider_module,
                    "all_gather_object",
                    side_effect=lambda entry, process_group_name, peers=peers: [
                        entry,
                        peers[len(exchange.mock_calls) - 1],
                    ],
                ) as exchange,
                patch.object(
                    benchmark_provider_module, "_triton_compile", return_value=None
                ),
                patch.object(
                    search.benchmark_provider,
                    "fresh_benchmark_args",
                    side_effect=copies,
                ) as made,
                self.assertRaises(type(copies[-1]))
                if copies[-1] is fault or group is None
                else contextlib.nullcontext(),
            ):
                result = search.benchmark_provider._benchmark_function(
                    Config(block_sizes=[1]), launch
                )
                self.assertEqual(result, math.inf)
            self.assertEqual(
                exchange.mock_calls,
                [call(entry, process_group_name=group) for entry in told],
            )
            self.assertEqual(made.call_count, len(copies))
            launch.assert_not_called()

    def test_a_failed_copy_keeps_no_memory(self) -> None:
        # Its frames held what it had copied, in a cycle with the search's, until the
        # next collection, and the next config failed to copy as well. So did those of
        # an error that was being handled.
        kept = []

        def fail() -> None:
            part = torch.zeros(4)
            kept.append(weakref.ref(part))
            try:
                raise RuntimeError("no block of this size")
            except RuntimeError:
                raise torch.OutOfMemoryError("CUDA out of memory") from None

        search = mock_search(Settings(autotune_log_level=logging.CRITICAL))
        search.kernel.env.process_group_name = "group"
        gc.disable()
        self.addCleanup(gc.enable)
        with (
            patch.object(
                benchmark_provider_module.dist, "is_initialized", return_value=True
            ),
            patch.object(
                benchmark_provider_module,
                "all_gather_object",
                side_effect=lambda entry, process_group_name: [entry],
            ),
            patch.object(search.benchmark_provider, "fresh_benchmark_args", fail),
        ):
            search.benchmark_provider._benchmark_function(
                Config(block_sizes=[1]), Mock()
            )
        self.assertIsNone(kept[0]())

    def test_a_compile_error_that_cannot_change_is_a_failed_config(self) -> None:
        # Its attributes are read-only. The other ranks have agreed to go on by then.
        @dataclasses.dataclass(frozen=True)
        class Refusal(RuntimeError):
            reason: str

        search = mock_search(Settings(autotune_log_level=logging.CRITICAL))
        with (
            patch.object(
                benchmark_provider_module.dist, "is_initialized", return_value=True
            ),
            patch.object(
                benchmark_provider_module, "_triton_compile", return_value=Refusal("no")
            ),
        ):
            result = search.benchmark_provider._benchmark_function(
                Config(block_sizes=[1]), Mock()
            )
        self.assertEqual(result, math.inf)
        self.assertEqual(search._autotune_metrics.num_compile_failures, 1)

    def test_a_callable_that_raises_beside_torch_distributed_is_skipped(self) -> None:
        # As in the benchmark worker, which does not run there.  Such an error of a
        # kernel's own code ends the search, also on a backend that compiles nothing
        # ahead.
        for launcher in (False, True):
            search = mock_search(
                Settings(autotune_log_level=logging.CRITICAL),
                takes_launcher=launcher,
            )
            search.config_spec.backend.supports_precompile = lambda: False
            with (
                self.subTest(takes_launcher=launcher),
                patch("torch.accelerator.synchronize"),
                patch.object(
                    benchmark_provider_module.dist, "is_initialized", return_value=True
                ),
                self.assertRaisesRegex(TritonError, "no such tile")
                if launcher
                else contextlib.nullcontext(),
            ):
                result = search.benchmark_provider._benchmark_function(
                    Config(block_sizes=[1]), Mock(side_effect=NameError("no such tile"))
                )
                self.assertEqual(result, math.inf)
                self.assertEqual(search._autotune_metrics.num_compile_failures, 1)

    def test_a_failed_precompile_past_the_budget_cut_stays_a_compile_failure(
        self,
    ) -> None:
        # The budget is asked before each timing, once the whole batch has
        # precompiled: a config whose precompile failed is a compile failure
        # whether or not the timing reaches it -- counted, in the
        # unmeasured-config-values report, and not a never-attempted
        # "skipped" config, which a search would try again.
        search, results, timed = _benchmark_past_a_budget_cut([1, 2, 4], failed=2)
        self.assertEqual(len(timed), 1)
        self.assertEqual([r.status for r in results], ["ok", "error", "skipped"])
        self.assertEqual(search._autotune_metrics.num_compile_failures, 1)
        self.assertEqual(
            search.benchmark_provider.unmeasured_config_values(),
            [
                UnmeasuredConfigValue(
                    "indexing", "block_ptr", 1, "PTXASError: PTXAS error: not compiled"
                )
            ],
        )

    def test_a_precompile_failed_on_one_rank_past_the_budget_cut_fails_everywhere(
        self,
    ) -> None:
        # Past a budget cut the ranks still agree on which precompiles failed:
        # a config that failed on this rank is a counted compile failure here,
        # one that failed only on a peer is "peer_compilation_fail", and only a
        # config that compiled on every rank stays never attempted
        # ("skipped").  A search drops skipped configs and keeps failed ones,
        # so a rank-local verdict would make the ranks' populations diverge.
        # The peer compiled [2] and failed [4].
        search, results, timed = _benchmark_past_a_budget_cut(
            [1, 2, 4, 8], failed=2, peer=lambda pending: {**pending, 1: True, 2: False}
        )
        self.assertEqual(len(timed), 1)
        self.assertEqual(
            [r.status for r in results],
            ["ok", "error", "peer_compilation_fail", "skipped"],
        )
        self.assertEqual(search._autotune_metrics.num_compile_failures, 1)

    def test_a_config_whose_code_generation_failed_on_a_peer_is_dropped_here(
        self,
    ) -> None:
        # Code generation failed for [4] on the peer only: this rank drops it
        # before timing ("peer_compilation_fail"), so both ranks time the same
        # configs and pair them at each collective, where the ranks' units
        # used to differ by [4] and paired different configs.
        search, results, timed = _benchmark_past_a_budget_cut(
            [1, 2, 4, 8], failed=2, peer_codegen_failures=[2]
        )
        self.assertEqual(len(timed), 1)
        self.assertEqual(
            [r.status for r in results],
            ["ok", "error", "peer_compilation_fail", "skipped"],
        )
        self.assertEqual(search._autotune_metrics.num_compile_failures, 1)

    def test_a_preparation_error_keeps_no_launch_arguments_alive(self) -> None:
        # A bind error raised while handling the launch extraction chains the
        # _ExtractedLaunchArgs, whose arguments are the kernel's tensors, and
        # tracebacks whose frames hold them; the future keeps the error for
        # the whole batch.
        alive: list[weakref.ref[torch.Tensor]] = []

        def prepare(*args: object, **kwargs: object) -> object:
            output = torch.empty(4)
            alive.append(weakref.ref(output))
            try:
                raise _ExtractedLaunchArgs(None, (1,), (output,), {})
            except _ExtractedLaunchArgs:
                raise PTXASError("bad launch argument")  # noqa: B904

        search = mock_search(
            Settings(autotune_precompile="fork", autotune_log_level=logging.CRITICAL),
            device=torch.device("cpu"),
        )
        provider = search.benchmark_provider
        with patch.object(
            precompile_future_module, "_prepare_precompiler_for_fork", prepare
        ):
            future = PrecompileFuture.create(
                provider._precompile_context(), Config(), Mock(), (), "", None
            )
        gc.collect()
        self.assertIsNone(alive[0]())
        self.assertIn("bad launch argument", str(future.failure_error()))

    @unittest.skipUnless(_HAS_FORK, "requires the fork start method")
    def test_children_exit_nonzero_without_an_ok_result(self) -> None:
        # The parent takes exit status 0 for a compiled config, so an exception
        # the children's handler lets through must not exit 0.
        with tempfile.TemporaryDirectory() as tmpdir:
            result_path = Path(tmpdir) / "result.pkl"
            args_path = Path(tmpdir) / "args.pt"
            torch.save((), args_path)
            fn_spec = SerializedCompiledFunction(
                function_name="call",
                source_code="import sys\ndef call():\n    sys.exit(0)\n",
                filename="<test_children_exit_nonzero_without_an_ok_result>",
                module_name=None,
            )
            children = {
                "fork": (
                    _run_kernel_in_subprocess_fork,
                    (
                        functools.partial(sys.exit, 0),
                        Config(),
                        Mock(),
                        str(result_path),
                        "@test",
                    ),
                ),
                "spawn": (
                    _run_kernel_in_subprocess_spawn,
                    (fn_spec, str(args_path), str(result_path), "@test"),
                ),
            }
            for name, (target, args) in children.items():
                with (
                    self.subTest(child=name),
                    patch("helion.autotuner.precompile_future.synchronize_device"),
                ):
                    # Either child runs in a fork here; neither cares how it
                    # was started.
                    process = mp.get_context("fork").Process(target=target, args=args)
                    process.start()
                    process.join(30)
                    if process.is_alive():
                        process.kill()
                        process.join()
                    self.assertEqual(process.exitcode, 1)
                    self.assertFalse(result_path.exists())


if __name__ == "__main__":
    unittest.main()
