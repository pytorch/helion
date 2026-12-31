from __future__ import annotations

import ast
from collections import OrderedDict
import contextlib
import dataclasses
import errno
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
import textwrap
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
import zipfile

from packaging.version import Version
import pytest
import torch
from torch._inductor.runtime.triton_compat import PTXASError

from helion import _dist_utils
from helion import exc
from helion._argument_device import _find_argument_device
from helion._testing import onlyBackends
from helion._testing.released_process import assert_released
from helion._testing.released_process import assert_worker_released
from helion._testing.search_harness import mock_kernel
from helion._testing.search_harness import mock_search
from helion._utils import triton_is_available
from helion.autotuner import benchmark_provider as benchmark_provider_module
from helion.autotuner import kernel_args
from helion.autotuner import precompile_future as precompile_future_module
from helion.autotuner import process_utils
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_provider import UnmeasuredConfigValue
from helion.autotuner.benchmark_provider import _BaselineAttemptError
from helion.autotuner.benchmark_provider import _BaselineAttemptFailure
from helion.autotuner.logger import SUPPRESSED_TRITON_CODE_MSG
from helion.autotuner.logger import AutotuningLogger
from helion.autotuner.logger import classify_triton_exception
from helion.autotuner.precompile_future import PrecompileContext
from helion.autotuner.precompile_future import PrecompileFuture
from helion.autotuner.precompile_future import SerializedCompiledFunction
from helion.autotuner.precompile_future import _ExtractedLaunchArgs
from helion.autotuner.precompile_future import _PrecompileWorkerUnkillable
from helion.autotuner.precompile_future import _run_kernel_in_subprocess_fork
from helion.autotuner.precompile_future import _run_kernel_in_subprocess_spawn
from helion.autotuner.process_utils import PidfdWorker
from helion.autotuner.process_utils import SupervisedWorker
from helion.exc import NoConfigFound
from helion.exc import TritonError
from helion.runtime.config import Config
from helion.runtime.precompile_shim import _device_probe_values
from helion.runtime.precompile_shim import _get_helion_compilation_success
from helion.runtime.precompile_shim import _set_helion_compilation_success
from helion.runtime.precompile_shim import make_precompiler
from helion.runtime.settings import Settings

if sys.platform != "win32":
    import resource

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence
    from types import FrameType

    from helion.autotuner.benchmark_provider import BenchmarkResult

pytestmark = pytest.mark.cpu_only

_HAS_FORK = "fork" in mp.get_all_start_methods()


def _fork_futures(
    tmpdir: str, precompiler: Callable[[], object], count: int, *, jobs: int
) -> tuple[list[PrecompileFuture], list[SupervisedWorker]]:
    """``count`` fork-mode precompile futures, not started, whose children
    run ``precompiler``, in a queue of ``jobs``; and their process objects."""
    settings = Settings(autotune_precompile="fork", autotune_log_level=logging.CRITICAL)
    context = PrecompileContext(settings, AutotuningLogger(settings), Mock(), (), jobs)
    futures = []
    processes = []
    for index in range(count):
        result_path = os.path.join(tmpdir, f"result_{index}.pkl")
        process = process_utils.fork_precompile_worker(
            target=_run_kernel_in_subprocess_fork,
            args=(precompiler, Config(), None, result_path, ""),
        )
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

        def start_and_exit(future: PrecompileFuture, **kwargs: bool) -> None:
            """A child that has exited by the time the queue looks at it."""
            open_at_start.append(
                sum(f.process is not None and f.started for f in futures)
            )
            # A closed worker has no control socket. The supervisor's
            # process object can be retired a little later.
            for earlier in processes[: futures.index(future)]:
                assert_worker_released(earlier)
            start(future, **kwargs)
            assert future.process is not None
            assert future.process.wait(60)

        with patch.object(PrecompileFuture, "start", start_and_exit):
            results = PrecompileFuture.wait_for_all(futures)
    assert results == [True] * 4
    # One job at a time, even when the worker returned immediately.
    assert open_at_start == [0] * 4
    assert [future.exitcode for future in futures] == [0] * 4
    for process in processes:
        assert_worker_released(process)
        assert process._retired is not None and process._retired.released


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
        (future,) = futures
        future.start()
        process = processes[0]._process
        assert process is not None
        assert PrecompileFuture.wait_for_all(futures) == [True]
    assert future.process is None and future.exitcode == 0
    assert_worker_released(processes[0])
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
    # The system also reaps the supervisor. Only the supervisor can reap
    # the worker, and it still reports the real exit status to the owner.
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
        ("ok", 0, True, None, True, False, "NoneType"),
        ("error", 1, True, None, True, False, "ValueError"),
        ("error", -signal.SIGKILL, True, None, True, True, "ChildProcessError"),
    ]
    if not completed:
        os._exit(2)
    os._exit(0)


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
def test_worker_exit_status_survives_ignored_sigchld() -> None:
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
        assert processes[0].wait(60)
        start = PrecompileFuture.start
        first_open_at_start: list[bool] = []

        def record_start(future: PrecompileFuture, **kwargs: bool) -> None:
            first_open_at_start.append(first.process is not None)
            assert_worker_released(processes[0])
            start(future, **kwargs)

        with patch.object(PrecompileFuture, "start", record_start):
            results = PrecompileFuture.wait_for_all(futures)
    assert results == [True, True]
    assert first_open_at_start == [False]
    for process in processes:
        assert_worker_released(process)


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
def test_launch_failure_is_not_masked_when_the_future_is_completed() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        futures, _ = _fork_futures(tmpdir, gc.collect, 1, jobs=1)
        (future,) = futures
        error = OSError("Resource temporarily unavailable")
        with (
            patch.object(process_utils, "start_without_collection", side_effect=error),
            pytest.raises(OSError) as caught,
        ):
            future()
    # On origin/main, completing the future signalled the process that never
    # started, and the AttributeError of that replaced the OSError.
    assert caught.value is error
    assert future.ok is False and future.phase == "done"
    # No child: released without an exit code or a process group to kill.
    assert future.exitcode is None and future.process is None
    assert not future.ran_child


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
def test_child_seen_exited_by_the_queue_keeps_its_compile_time() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        futures, _ = _fork_futures(tmpdir, gc.collect, 1, jobs=1)
        (future,) = futures
        assert future.phase == "queued"
        future.start()
        assert future.process is not None
        assert future.process.wait(60)
        # Until the queue has seen that the child exited.
        assert future.phase == "running"
        future._release_process()
        assert future.phase == "released"
        ended = future.end_time
        assert ended is not None
        # Completed and reported later, in the queue's turn for it: the
        # compile time is still the child's.
        time.sleep(0.05)
        assert future() is True
    assert future.phase == "done"
    assert future.end_time == ended


def _leave_a_grandchild(endpoint: int, group_path: str) -> None:
    """Leave a process that echoes on a socket and exits if the test closes it."""
    child = subprocess.Popen(["cat"], stdin=endpoint, stdout=endpoint)
    Path(group_path).write_text(f"{child.pid} {os.getpgid(child.pid)}")


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
@pytest.mark.parametrize(
    "interrupted,session_denied", [(False, False), (True, False), (False, True)]
)
def test_worker_group_is_cleaned_before_release(
    interrupted: bool, session_denied: bool
) -> None:
    """Even a successful worker's grandchild is killed before release.
    Cancelling afterwards must not signal the now reusable group id.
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
        assert processes[0].wait(60)
        worker_pid = processes[0].pid
        grandchild, group = map(int, Path(group_path).read_text().split())
        assert group == worker_pid, (worker_pid, grandchild, group)
        assert group != os.getpgrp()
        assert parent.recv(1) == b"", (worker_pid, grandchild, group)
        worker = processes[0]
        with patch.object(os, "killpg") as killpg, patch.object(os, "kill") as kill:
            if interrupted:
                # Interrupt after close returned but before finish handed
                # the outcome back. Cancellation retries the close.
                close = worker.close

                def close_then_interrupt() -> None:
                    close()
                    raise KeyboardInterrupt

                with (
                    patch.object(worker, "close", close_then_interrupt),
                    pytest.raises(KeyboardInterrupt),
                ):
                    future._release_process()
            else:
                future._release_process()
                assert future.exitcode == 0 and future.phase == "released"
            PrecompileFuture._cancel_all(futures)
            killpg.assert_not_called()
            kill.assert_not_called()
    assert future.exitcode == 0
    assert future.ok is False
    assert_worker_released(processes[0])


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
def test_cancel_ends_a_live_worker_and_its_compiler(tmp_path: Path) -> None:
    parent, endpoint = socket.socketpair()

    def compile_forever() -> None:
        _leave_a_grandchild(endpoint.fileno(), str(tmp_path / "group"))
        time.sleep(60)

    with parent, endpoint:
        parent.settimeout(30)
        (future,), (worker,) = _fork_futures(str(tmp_path), compile_forever, 1, jobs=1)
        future.start()
        try:
            endpoint.close()
            parent.sendall(b"r")
            assert parent.recv(1) == b"r"  # the compiler is running
        finally:
            future.cancel()
        assert parent.recv(1) == b""
        assert future.exitcode == -signal.SIGKILL
        assert_worker_released(worker)


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
@pytest.mark.parametrize("pidfd", [False, True])
def test_cancelled_children_are_closed(tmp_path: Path, pidfd: bool) -> None:
    if pidfd and not process_utils._supports_group_pidfds():
        pytest.skip("kernel lacks pidfd process group signalling")
    ready, child = socket.socketpair()

    def compile_until_cancelled() -> None:
        child.sendall(b"R")
        time.sleep(600)

    with (
        ready,
        child,
        patch.object(process_utils, "_supports_group_pidfds", return_value=pidfd),
    ):
        ready.settimeout(30)
        futures, processes = _fork_futures(
            str(tmp_path), compile_until_cancelled, 3, jobs=2
        )
        running, queued = futures[:2], futures[2]
        try:
            for future in running:
                future.start()
            # start() can return before a supervisor forks its worker.
            # Cancel only once both compilers are running concurrently.
            child.close()
            for _ in running:
                assert ready.recv(1) == b"R"
        finally:
            PrecompileFuture._cancel_all(futures)
        assert ready.recv(1) == b""
    assert [future.ok for future in futures] == [False] * 3
    assert [future.phase for future in futures] == ["done"] * 3
    # The killed children's process objects are closed, their exit codes
    # kept; a child that never started has none.
    for future, process in zip(running, processes[:2], strict=True):
        assert future.process is None
        assert future.ran_child
        assert future.exitcode == -signal.SIGKILL
        assert_worker_released(process)
        assert process._retired is not None and process._retired.released
    assert not queued.started and queued.process is None and queued.exitcode is None


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
def test_compiler_outlives_the_thread_that_started_it(tmp_path: Path) -> None:
    parent, child = socket.socketpair()

    def compile_later() -> None:
        child.settimeout(30)
        assert child.recv(1) == b"G"

    with parent, child:
        (future,), _ = _fork_futures(str(tmp_path), compile_later, 1, jobs=1)
        thread = threading.Thread(target=future.start)
        thread.start()
        thread.join(30)
        try:
            assert not thread.is_alive() and future.started
            parent.sendall(b"G")
            assert future()
        finally:
            future.cancel()


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
def test_precompile_queue_fills_both_slots() -> None:
    # Neither worker can complete before both are running.
    barrier = mp.get_context("fork").Barrier(2, timeout=20)
    with tempfile.TemporaryDirectory() as tmpdir:
        futures, _ = _fork_futures(tmpdir, barrier.wait, 2, jobs=2)
        assert PrecompileFuture.wait_for_all(futures) == [True, True]


def _precompile_under_file_limit(tmp_path: Path) -> None:
    # Keep every worker alive until the queue has filled its first batch.
    # Four concurrent supervisors would need 19 free descriptors at launch.
    gc.disable()  # Do not count files of unrelated garbage as released workers.
    parent, child = socket.socketpair()
    batches = []

    def wait(handles: list[int], timeout: float) -> list[int]:
        if not batches:
            parent.sendall(b"G" * len(futures))
        batches.append(len(handles))
        return mp.connection.wait(handles, timeout)

    with (
        parent,
        child,
        patch.object(process_utils, "_supports_group_pidfds", return_value=False),
        patch.object(
            precompile_future_module, "connection", SimpleNamespace(wait=wait)
        ),
    ):
        child.settimeout(30)
        futures, workers = _fork_futures(
            str(tmp_path), functools.partial(child.recv, 1), 4, jobs=4
        )
        _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        before = len(os.listdir("/proc/self/fd"))
        resource.setrlimit(resource.RLIMIT_NOFILE, (before + 16, hard))
        assert PrecompileFuture.wait_for_all(futures) == [True] * 4
        assert batches[0] == max(batches) == 2
        assert [future.exitcode for future in futures] == [0] * 4
        for worker in workers:
            assert_worker_released(worker)
            assert worker._retired is not None and worker._retired.released
        assert len(os.listdir("/proc/self/fd")) == before


@pytest.mark.skipif(sys.platform != "linux", reason="counts /proc/self/fd")
def test_supervised_precompiles_fit_the_file_limit(tmp_path: Path) -> None:
    # Lower only the test child's soft limit, leaving pytest's untouched.
    process = mp.get_context("fork").Process(
        target=_precompile_under_file_limit, args=(tmp_path,)
    )
    process.start()
    _join_exited(process)
    assert process.exitcode == 0


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
def test_report_error_after_an_outside_reap_signals_nothing() -> None:
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        patch.object(process_utils, "_supports_group_pidfds", return_value=False),
    ):
        (future,), (worker,) = _fork_futures(tmpdir, _raise_value_error, 1, jobs=1)
        future.start()
        try:
            supervisor = worker._process
            assert supervisor is not None and supervisor.pid is not None
            assert worker.wait(60)
            # Another caller consumed the only exit status available to
            # this process. The worker's status is still in its report.
            os.waitpid(supervisor.pid, 0)
            with (
                patch.object(os, "killpg") as killpg,
                patch.object(os, "kill") as kill,
                patch.object(
                    precompile_future_module,
                    "maybe_dump_triton_failure",
                    side_effect=RuntimeError("the report failed"),
                ),
                pytest.raises(RuntimeError, match="the report failed"),
            ):
                future()
            killpg.assert_not_called()
            kill.assert_not_called()
            assert future.exitcode == 1 and future.ok is False
            assert_worker_released(worker)
        finally:
            future.cancel()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process group handles")
@pytest.mark.parametrize("action", ["timeout", "cancel", "close", "interrupt"])
# Cover each way to retire a stalled launch (deadline, cancellation,
# direct close or interrupted start) on the direct pidfd path and on
# both supervisor paths. Spawn also refuses an unconfirmed exit.
@pytest.mark.parametrize(
    "mode", ["direct", "fork", pytest.param("spawn", marks=pytest.mark.slow)]
)
def test_stalled_child_before_pidfd_handshake_is_killed(
    tmp_path: Path, action: str, mode: str
) -> None:
    if mode == "direct" and not process_utils._supports_group_pidfds():
        pytest.skip("kernel lacks pidfd process group signalling")
    parent, child = socket.socketpair()

    def stall() -> None:
        # Still in the parent's group. Only a signal to this child is safe.
        parent.close()
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        child.sendall(b"R")
        child.recv(1)

    start = process_utils.start_without_collection
    spawn = process_utils.mp_util.spawnv_passfds
    started = []

    def stall_spawn(path: bytes, args: Sequence[str], passfds: Sequence[int]) -> int:
        # An exec'd supervisor does not inherit the patch to
        # start_isolated_process_group. Stall its interpreter at entry.
        if "precompile" in args:
            fd = child.fileno()
            args = list(args)
            script = args.index("-c") + 1
            args[script] = (
                "import os, signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                f"os.write({fd}, b'R'); os.read({fd}, 1); " + args[script]
            )
            passfds = [*passfds, fd]
        return spawn(path, args, passfds)

    def start_and_check(process: mp.process.BaseProcess) -> None:
        start(process)
        child.close()
        assert parent.recv(1) == b"R"
        assert worker.pid is None
        assert process.pid is not None
        assert os.getpgid(process.pid) == os.getpgrp()
        started.append((process.pid, process))
        if action == "interrupt":
            raise KeyboardInterrupt("after fork")

    marker = tmp_path / "compiled"
    with patch.object(
        process_utils, "_supports_group_pidfds", return_value=mode == "direct"
    ):
        (future,), (worker,) = _fork_futures(str(tmp_path), marker.touch, 1, jobs=1)
    assert isinstance(worker, PidfdWorker) == (mode == "direct")
    if mode == "spawn":
        future.ctx.settings.autotune_precompile = "spawn"
        worker = process_utils.SupervisedPrecompile("spawn", marker.touch, ())
        future.process = worker
    with (
        parent,
        child,
        patch.object(process_utils, "start_isolated_process_group", stall),
        patch.object(process_utils, "start_without_collection", start_and_check),
        patch.object(process_utils.mp_util, "spawnv_passfds", stall_spawn),
        patch.object(process_utils, "TERM_GRACE_SECONDS", 0.05),
        patch.object(process_utils, "KILL_WAIT_SECONDS", 2),
    ):
        parent.settimeout(30)
        try:
            with patch.object(os, "kill") as kill, patch.object(os, "killpg") as killpg:
                if action == "interrupt":
                    with pytest.raises(KeyboardInterrupt, match="after fork"):
                        future()
                else:
                    future.start(wait_for_launch=False)
                    if action == "close":
                        assert worker.close(timeout=2)
                    elif action == "cancel":
                        future.cancel()
                    else:
                        future.timeout = 0
                        assert not future()
                        assert future.failure_reason == "timeout"
                if action in ("timeout", "cancel"):
                    assert worker.outcome is not None and worker.outcome.killed
                    assert not worker.outcome.outlived_kill
                    if mode != "direct":
                        # Cancellation won the launch gate. Only the supervisor
                        # existed, so there is no compiler exit status to report.
                        assert worker.outcome.state == "not_started"
                        assert not future.ran_child and future.exitcode is None
                kill.assert_not_called()
                killpg.assert_not_called()
            assert_worker_released(worker)
            ((pid, process),) = started
            assert_released(process)
            if action == "interrupt":
                # The failed start handed the child to the retirement list.
                assert worker._retired is None
                assert worker.close()
            else:
                assert worker._retired is not None and worker._retired.released
            assert parent.recv(1) == b""
            with pytest.raises(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)
            assert not marker.exists()
        finally:
            parent.close()
            process_utils.release_retired_supervisors()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux child handles")
def test_supervised_precompile_without_shared_memory(tmp_path: Path) -> None:
    with (
        patch.object(process_utils, "_supports_group_pidfds", return_value=False),
        patch.object(
            mp.get_context("fork"), "Semaphore", side_effect=OSError("no shared memory")
        ) as denied,
    ):
        marker = tmp_path / "compiled"
        (future,), (worker,) = _fork_futures(str(tmp_path), marker.touch, 1, jobs=1)
        assert future()
        denied.assert_called_once()
        assert marker.exists()
        assert_worker_released(worker)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux child handles")
def test_a_supervisor_can_own_a_worker_before_it_reports_the_pid() -> None:
    parent, child = socket.socketpair()
    worker = process_utils.SupervisedPrecompile("fork", gc.collect, ())
    worker._process = Mock(pid=123)
    worker._connection = Mock(closed=False)
    worker._sender = parent
    worker._bootstrap_socket = child.fileno(), os.fstat(child.fileno())
    gate = worker._launch_gate = mp.get_context("fork").Semaphore(1)
    # The child has permission to fork but has not reported _STARTED.
    assert gate.acquire(False)
    with (
        parent,
        child,
        patch.object(os, "pidfd_open", create=True) as open_handle,
        patch.object(signal, "pidfd_send_signal", create=True) as send,
    ):
        worker.kill()
        open_handle.assert_not_called()
        send.assert_not_called()
        assert not worker._prevented_start
        child.settimeout(2)
        assert child.recv(5).endswith(process_utils._KILL)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process group handles")
@pytest.mark.parametrize(
    "owner", ["unrelated", "another_child", "inherited", "missing_fd", "original"]
)
def test_pre_handshake_signal_checks_child_identity(owner: str) -> None:
    # Use our own fd table for the process now owning the pid. A new
    # child can be waitable even though a descendant of the original
    # child still holds the other end of the socket.
    parent, child = socket.socketpair()
    worker = PidfdWorker("fork", gc.collect, ())
    pid = os.getpid()
    worker._process = Mock(pid=pid)
    worker._connection = Mock(closed=False)
    worker._sender = parent
    worker._bootstrap_socket = child.fileno(), os.fstat(child.fileno())
    fd = os.open(os.devnull, os.O_RDONLY)
    calls = Mock()
    calls.open.return_value = fd
    if owner == "unrelated":
        calls.waitid.side_effect = ChildProcessError
    else:
        calls.waitid.return_value = None
        child.sendall(b"S")  # The handshake was sent but never adopted.
    with (
        parent,
        child,
        child.dup()
        if owner in ("inherited", "missing_fd")
        else contextlib.nullcontext(),
        patch.object(os, "pidfd_open", calls.open, create=True),
        patch.object(os, "waitid", calls.waitid),
        patch.object(signal, "pidfd_send_signal", calls.send, create=True),
        patch.object(os, "kill", calls.kill),
        patch.object(os, "killpg", calls.killpg),
    ):
        if owner in ("another_child", "missing_fd"):
            child.close()
        elif owner == "inherited":
            # A different file at the expected descriptor, and no POLLHUP.
            os.dup2(fd, child.fileno())
        worker.kill()
    expected = [
        call.open(pid),
        call.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT),
    ]
    if owner == "original":
        expected.append(call.send(fd, signal.SIGKILL))
    assert calls.mock_calls == expected
    with pytest.raises(OSError) as caught:
        os.fstat(fd)
    assert caught.value.errno == errno.EBADF


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process group handles")
def test_child_exit_before_pidfd_handshake_fails_only_its_config(
    tmp_path: Path,
) -> None:
    if not process_utils._supports_group_pidfds():
        pytest.skip("kernel lacks pidfd process group signalling")
    futures, workers = _fork_futures(str(tmp_path), gc.collect, 2, jobs=1)
    first, second = futures
    worker = workers[0]
    assert isinstance(worker, PidfdWorker)
    # The fork succeeded, but the child died before writing to the socket.
    with patch.object(process_utils, "_await_pidfd", lambda *args: os._exit(9)):
        first.start(wait_for_launch=False)
    child = worker._process
    assert child is not None
    assert PrecompileFuture.wait_for_all(futures) == [False, True]
    assert first.ran_child and first.died_without_result and not first.start_refused
    assert first.exitcode is None
    assert isinstance(first.failure_error(), ChildProcessError)
    assert second.exitcode == 0
    assert_worker_released(worker)
    assert_released(child)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process group handles")
def test_pidfd_handshake_data_without_handle_is_not_an_early_exit() -> None:
    channel = Mock()
    channel.recvmsg.return_value = (b"S", [], 0, None)
    with pytest.raises(OSError, match="did not send its pidfd"):
        process_utils._receive_pidfd(channel)
    refused = process_utils._FD.pack(-errno.EMFILE)
    ancillary = [(socket.SOL_SOCKET, process_utils._SCM_PIDFD, refused)]
    channel.recvmsg.return_value = (b"S", ancillary, 0, None)
    with pytest.raises(OSError) as caught:
        process_utils._receive_pidfd(channel)
    assert caught.value.errno == errno.EMFILE


@contextlib.contextmanager
def _launching_pidfd_worker(channel: Mock) -> Iterator[PidfdWorker]:
    # Exercise the real handoff even on kernels without SO_PASSPIDFD.
    worker = PidfdWorker("fork", gc.collect, ())
    worker._process = Mock(pid=123)
    worker._connection = Mock()
    worker._sender = channel
    try:
        with patch.object(mp.connection, "wait", return_value=[channel]):
            yield worker
    finally:
        worker._close_connection()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process group handles")
@pytest.mark.parametrize("other_thread", [False, True])
def test_interrupt_receiving_pidfd_waits_for_an_owner(other_thread: bool) -> None:
    # A process SIGINT may reach any unmasked thread. Target it explicitly
    # while the descriptor is still part of the syscall result. Python
    # runs the handler on the main thread in both cases.
    channel = Mock()
    fd = os.open(os.devnull, os.O_RDONLY)
    before = signal.pthread_sigmask(signal.SIG_BLOCK, ())
    main = threading.get_ident()

    def interrupt() -> None:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})
        signal.pthread_kill(threading.get_ident(), signal.SIGINT)

    def receive(*args):
        if other_thread:
            thread = threading.Thread(target=interrupt)
            thread.start()
            thread.join()
        else:
            signal.pthread_kill(main, signal.SIGINT)
        ancillary = [
            (socket.SOL_SOCKET, process_utils._SCM_PIDFD, process_utils._FD.pack(fd))
        ]
        return b"S", ancillary, 0, None

    channel.recvmsg.side_effect = receive
    handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with _launching_pidfd_worker(channel) as worker:
            with pytest.raises(KeyboardInterrupt):
                worker.launch(0)
            channel.send.assert_not_called()
            assert worker.start_error == "KeyboardInterrupt"
            handle = worker._connection
            assert handle is not None and handle.fileno() == fd
            assert handle in process_utils._worker_connections
        assert handle.closed and handle not in process_utils._worker_connections
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        assert signal.pthread_sigmask(signal.SIG_BLOCK, ()) == before
        with pytest.raises(OSError) as caught:
            os.fstat(fd)
        assert caught.value.errno == errno.EBADF
    finally:
        signal.signal(signal.SIGINT, handler)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process group handles")
def test_receiving_pidfd_keeps_the_callers_sigint_handler() -> None:
    channel = Mock()
    fd = os.open(os.devnull, os.O_RDONLY)
    calls = []

    def handler(signum: int, frame: FrameType | None) -> None:
        assert signal.getsignal(signal.SIGINT) is handler
        assert frame is not None
        calls.append((signum, threading.get_ident()))

    def receive(*args):
        assert signal.getsignal(signal.SIGINT) is handler
        signal.raise_signal(signal.SIGINT)
        ancillary = [
            (socket.SOL_SOCKET, process_utils._SCM_PIDFD, process_utils._FD.pack(fd))
        ]
        return b"S", ancillary, 0, None

    channel.recvmsg.side_effect = receive
    previous = signal.signal(signal.SIGINT, handler)
    try:
        # Reinstalling even the same handler clears SA_RESTART.
        signal.siginterrupt(signal.SIGINT, False)
        with (
            patch.object(signal, "signal", wraps=signal.signal) as install,
            patch.object(signal, "siginterrupt", wraps=signal.siginterrupt) as change,
            _launching_pidfd_worker(channel) as worker,
        ):
            assert worker.launch(0)
            channel.send.assert_called_once_with(b"G", socket.MSG_NOSIGNAL)
            assert worker.fileno() == fd
            os.fstat(fd)
            install.assert_not_called()
            change.assert_not_called()
            assert calls == [(signal.SIGINT, threading.get_ident())]
    finally:
        signal.signal(signal.SIGINT, previous)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process group handles")
def test_interrupt_starting_pidfd_receiver_prevents_a_late_read() -> None:
    handshake = Mock()
    started = []

    def interrupted(thread: threading.Thread) -> None:
        started.append(thread)
        raise KeyboardInterrupt("starting receiver")

    with (
        patch.object(threading.Thread, "start", interrupted),
        pytest.raises(KeyboardInterrupt, match="starting receiver"),
    ):
        process_utils._pidfd_handshake(handshake)
    # start() may have launched a thread whose target has yet to run.
    (receiver,) = started
    receiver.run()
    handshake.assert_not_called()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process group handles")
def test_refused_pidfd_receiver_does_not_start_the_compiler() -> None:
    channel = Mock()
    with (
        patch.object(threading.Thread, "start", side_effect=RuntimeError("no threads")),
        _launching_pidfd_worker(channel) as worker,
    ):
        assert worker.launch(0)
        assert worker.start_refused and worker.state == "not_started"
        assert worker.start_error == str(OSError(errno.EAGAIN, "no threads"))
        channel.recvmsg.assert_not_called()
        channel.send.assert_not_called()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process group handles")
def test_pidfd_probe_protects_the_receive_against_forks() -> None:
    if not process_utils._supports_group_pidfds():
        pytest.skip("kernel lacks pidfd process group signalling")
    handler = signal.getsignal(signal.SIGINT)
    recvmsg = socket.socket.recvmsg
    observations = []

    def check_fork_lock() -> None:
        lock = process_utils._worker_connections_lock
        acquired = lock.acquire(blocking=False)
        if acquired:
            lock.release()
        observations.append((acquired, signal.getsignal(signal.SIGINT)))

    def receive(sock: socket.socket, *args):
        # A finalizer on the receiving thread can close a worker. The
        # lock must be reentrant here while excluding a concurrent fork.
        lock = process_utils._worker_connections_lock
        assert lock.acquire(blocking=False)
        lock.release()
        thread = threading.Thread(target=check_fork_lock)
        thread.start()
        thread.join(5)
        assert not thread.is_alive()
        return recvmsg(sock, *args)

    with patch.object(socket.socket, "recvmsg", receive):
        assert process_utils._supports_group_pidfds.__wrapped__()
    assert observations == [(False, handler)]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process group handles")
@pytest.mark.parametrize("installed", [False, True])
def test_interrupt_adopting_pidfd_closes_it_once(
    tmp_path: Path, installed: bool
) -> None:
    if not process_utils._supports_group_pidfds():
        pytest.skip("kernel lacks pidfd process group signalling")
    marker = tmp_path / "compiled"
    (future,), (worker,) = _fork_futures(str(tmp_path), marker.touch, 1, jobs=1)
    assert isinstance(worker, PidfdWorker)
    future.start(wait_for_launch=False)
    init = mp.connection.Connection.__init__
    received = []

    def interrupt(handle: mp.connection.Connection, fd: int, *, writable: bool) -> None:
        received.append((handle, fd))
        if installed:
            init(handle, fd, writable=writable)
        raise KeyboardInterrupt("taking ownership")

    with (
        patch.object(mp.connection.Connection, "__init__", interrupt),
        patch.object(process_utils, "KILL_WAIT_SECONDS", 0.05),
        pytest.raises(KeyboardInterrupt, match="taking ownership"),
    ):
        future()
    # Keep the Connection alive. Its destructor must not close a reused fd.
    ((handle, fd),) = received
    assert handle.closed
    with pytest.raises(OSError) as caught:
        os.fstat(fd)
    assert caught.value.errno == errno.EBADF
    assert not marker.exists()
    assert_worker_released(worker)
    assert worker.outcome is not None and worker.outcome.state == "not_started"
    assert worker._retired is not None and worker._retired.released


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process group handles")
@pytest.mark.parametrize("retired", [False, True])
def test_interrupt_closing_timed_out_pidfd_preserves_interrupt(
    tmp_path: Path, retired: bool
) -> None:
    if not process_utils._supports_group_pidfds():
        pytest.skip("kernel lacks pidfd process group signalling")
    (future,), (worker,) = _fork_futures(
        str(tmp_path), functools.partial(time.sleep, 60), 1, jobs=1
    )
    assert isinstance(worker, PidfdWorker)
    future.start()
    handle = worker._connection
    assert handle is not None and worker.pid is not None
    owner = worker if retired else handle
    close = owner.close
    interrupted = False

    def close_then_interrupt() -> None:
        nonlocal interrupted
        close()
        if not interrupted:
            interrupted = True
            raise KeyboardInterrupt("closing pidfd")

    # Simulate a worker still running after SIGKILL. Cancellation retries
    # close, both after closing the descriptor and after forgetting it.
    future.timeout = 0
    with (
        patch.object(worker, "wait", return_value=False),
        patch.object(owner, "close", close_then_interrupt),
        patch.object(process_utils, "TERM_GRACE_SECONDS", 0),
        patch.object(process_utils, "KILL_WAIT_SECONDS", 0),
        pytest.raises(KeyboardInterrupt, match="closing pidfd"),
    ):
        future()
    assert handle.closed
    assert worker.outcome is not None and worker.outcome.outlived_kill
    assert_worker_released(worker)
    assert worker._retired is not None and worker._retired.released
    with patch.object(signal, "pidfd_send_signal") as send:
        worker.kill()
        assert worker.wait() and worker.state == "lost"
        send.assert_not_called()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process group handles")
def test_pidfd_acquisition_failure_does_not_run_the_compiler(tmp_path: Path) -> None:
    if not process_utils._supports_group_pidfds():
        pytest.skip("kernel lacks pidfd process group signalling")
    marker = tmp_path / "compiled"
    (future,), (worker,) = _fork_futures(str(tmp_path), marker.touch, 1, jobs=1)
    assert isinstance(worker, PidfdWorker)
    with (
        patch.object(
            process_utils,
            "_receive_pidfd",
            side_effect=OSError(errno.EMFILE, "too many files"),
        ),
        pytest.raises(OSError, match="too many files"),
    ):
        future()
    assert not marker.exists()
    assert future.start_refused and future.ok is False
    assert_worker_released(worker)
    assert worker._retired is not None and worker._retired.released


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process group handles")
def test_late_pidfd_refusal_during_replacement_keeps_the_timeout(
    tmp_path: Path,
) -> None:
    if not process_utils._supports_group_pidfds():
        pytest.skip("kernel lacks pidfd process group signalling")
    futures, workers = _fork_futures(str(tmp_path), gc.collect, 2, jobs=2)
    first = futures[0]
    worker = workers[0]
    assert isinstance(worker, PidfdWorker)
    first.timeout = 0
    first.start(wait_for_launch=False)
    receive = process_utils._receive_pidfd

    def refuse_first(sender: socket.socket) -> mp.connection.Connection | None:
        if sender is worker._sender:
            raise OSError(errno.EMFILE, "too many files")
        return receive(sender)

    try:
        # The first handshake becomes readable only when the queue starts
        # another job during the TERM grace period.
        assert mp.connection.wait([worker.fileno()], 30)
        with (
            patch.object(worker, "wait", return_value=False),
            patch.object(worker, "terminate"),
            patch.object(process_utils, "_receive_pidfd", refuse_first),
        ):
            assert not first._ready_to_finish(time.monotonic())
            assert PrecompileFuture.wait_for_all(futures) == [False, True]
        assert worker.start_refused and first.failure_reason == "timeout"
        assert not first.start_refused and not first.ran_child
        assert_worker_released(worker)
    finally:
        PrecompileFuture._cancel_all(futures)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process group handles")
def test_reaped_worker_keeps_its_group_handle_until_release(tmp_path: Path) -> None:
    if not process_utils._supports_group_pidfds():
        pytest.skip("kernel lacks pidfd process group signalling")
    parent, endpoint = socket.socketpair()
    with parent, endpoint:
        parent.settimeout(30)
        group_path = tmp_path / "group"

        def leave_a_compiler() -> None:
            _leave_a_grandchild(endpoint.fileno(), str(group_path))
            _raise_value_error()

        (future,), (worker,) = _fork_futures(str(tmp_path), leave_a_compiler, 1, jobs=1)
        assert isinstance(worker, PidfdWorker)
        future.start()
        try:
            endpoint.close()
            assert worker.pid is not None
            assert mp.connection.wait([worker.fileno()], 30)
            # An outside reaper took the status before Helion observed
            # the exit. The group still has a live compiler.
            assert os.waitpid(worker.pid, os.WNOHANG)[0] == worker.pid
            parent.sendall(b"r")
            assert parent.recv(1) == b"r"
            with (
                patch.object(os, "killpg") as killpg,
                patch.object(os, "kill") as kill,
                patch.object(os, "waitpid", side_effect=AssertionError("reused pid")),
                patch.object(
                    precompile_future_module,
                    "maybe_dump_triton_failure",
                    side_effect=RuntimeError("report failed"),
                ),
                pytest.raises(RuntimeError, match="report failed"),
            ):
                future()
            assert parent.recv(1) == b""
            killpg.assert_not_called()
            kill.assert_not_called()
            assert future.exitcode is None and future.ok is False
            assert_worker_released(worker)
        finally:
            future.cancel()


@pytest.mark.skipif(
    not _HAS_FORK or not hasattr(os, "waitid"),
    reason="requires fork and a non-reaping wait",
)
@pytest.mark.parametrize("pidfd", [False, True])
def test_timeout_signals_only_the_unreaped_worker_group(
    tmp_path: Path, pidfd: bool
) -> None:
    # As in a slow driver shutdown, all the worker's descriptors close
    # well before exit. A timed Process.join could then block in waitpid.
    signals = tmp_path / "signals"
    ready, child = socket.socketpair()
    killpg = os.killpg

    def record(group: int, sig: int) -> None:
        # Never signal a group after its leader is reaped, or a group
        # owned by the caller. Record the violation even in a subprocess.
        try:
            os.waitid(os.P_PID, group, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        except ChildProcessError:
            signals.write_text("not a child")
            return
        with signals.open("a") as output:
            output.write(f"{group} {int(sig)}\n")
        killpg(group, sig)

    def close_and_sleep() -> None:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.closerange(3, child.fileno())
        os.closerange(child.fileno() + 1, 256)
        child.sendall(b"r")
        child.close()
        time.sleep(30)

    if pidfd and not process_utils._supports_group_pidfds():
        pytest.skip("kernel lacks pidfd process group signalling")
    with (
        ready,
        child,
        patch.object(os, "killpg", record),
        patch.object(process_utils, "_supports_group_pidfds", return_value=pidfd),
    ):
        (future,), (worker,) = _fork_futures(str(tmp_path), close_and_sleep, 1, jobs=1)
        future.start()
        try:
            ready.settimeout(30)
            assert ready.recv(1) == b"r"
            future.timeout = future.elapsed + 0.1
            before = time.monotonic()
            assert future() is False
            assert time.monotonic() - before < 10
        finally:
            future.cancel()
    assert worker.pid is not None and worker.pid != os.getpgrp()
    assert future.failure_reason == "timeout"
    assert future.exitcode == -signal.SIGTERM
    if pidfd:
        assert isinstance(worker, PidfdWorker)
        assert not signals.exists()
    else:
        assert signals.read_text().splitlines() == [
            f"{worker.pid} {int(sig)}" for sig in (signal.SIGTERM, signal.SIGKILL)
        ]
    assert_worker_released(worker)


@pytest.mark.skipif(not _HAS_FORK, reason="requires POSIX wait semantics")
@pytest.mark.parametrize("zombie", [False, True])
def test_supervisor_without_waitid_checks_exit_before_group_cleanup(
    zombie: bool,
) -> None:
    # Simulate the kqueue interface available on older macOS. Registration
    # of the exit watch can itself find the zombie.
    events = Mock()
    queues = [SimpleNamespace(control=events.control, close=Mock()) for _ in range(2)]
    events.kqueue.side_effect = queues
    events.control.side_effect = [
        [],
        ProcessLookupError() if zombie else [SimpleNamespace(flags=0)],
    ]
    events.KQ_EV_ERROR = 1
    calls = Mock()
    calls.waitpid.return_value = (123, 0)
    system = SimpleNamespace(
        waitpid=calls.waitpid,
        WNOHANG=os.WNOHANG,
        waitstatus_to_exitcode=os.waitstatus_to_exitcode,
    )
    with (
        patch.object(process_utils, "os", system),
        patch.object(process_utils, "sys", SimpleNamespace(platform="darwin")),
        patch.object(process_utils, "select", events),
        patch.object(process_utils, "_signal_unreaped_group", calls.signal_group),
    ):
        assert process_utils._finish_exited_child(123) is None
        queues[0].close.assert_called_once_with()
        assert not calls.mock_calls
        assert process_utils._finish_exited_child(123) == 0
        queues[1].close.assert_called_once_with()
    assert [(name, args) for name, args, _ in calls.mock_calls] == [
        ("signal_group", (123, signal.SIGKILL)),
        ("waitpid", (123, os.WNOHANG)),
    ]


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
def test_precompile_timeouts_share_waits_and_keep_staggered_deadlines(
    tmp_path: Path,
) -> None:
    # Two compilers ignore both signals. The third, started a little
    # later, finishes successfully during the first two's TERM grace, but
    # after its own deadline. No wall-clock tolerance or scheduler races.
    futures, workers = _fork_futures(
        str(tmp_path), functools.partial(time.sleep, 60), 2, jobs=3
    )
    parent, child = socket.socketpair()
    directory = tmp_path / "later"
    directory.mkdir()
    (later,), (last,) = _fork_futures(
        str(directory), functools.partial(child.recv, 1), 1, jobs=3
    )
    futures.append(later)
    now = 100.0
    signals = []

    def advance(handles: list[int], timeout: float) -> list[int]:
        nonlocal now
        assert timeout > 0
        now += timeout
        if now == 102:
            parent.sendall(b"G")
            assert last.wait(30)
        return []

    def terminate(worker: SupervisedWorker) -> None:
        signals.append((worker, "TERM", now))

    def kill(worker: SupervisedWorker) -> None:
        signals.append((worker, "KILL", now))

    with parent, child:
        try:
            for future in futures:
                future.start()
                future.start_time = 91.0 if future is later else 90.0
                future.timeout = 10.0
            with (
                patch.object(
                    precompile_future_module,
                    "time",
                    SimpleNamespace(monotonic=lambda: now),
                ),
                patch.object(
                    precompile_future_module,
                    "connection",
                    SimpleNamespace(wait=advance),
                ),
                patch.object(SupervisedWorker, "terminate", terminate),
                patch.object(SupervisedWorker, "kill", kill),
                patch.object(process_utils, "TERM_GRACE_SECONDS", 2),
                patch.object(process_utils, "KILL_WAIT_SECONDS", 3),
            ):
                assert PrecompileFuture.wait_for_all(futures) == [False] * 3
        finally:
            PrecompileFuture._cancel_all(futures)

    assert signals == [
        (workers[0], "TERM", 100.0),
        (workers[1], "TERM", 100.0),
        (last, "TERM", 101.0),
        (workers[0], "KILL", 102.0),
        (workers[1], "KILL", 102.0),
    ]
    assert now == 105.0
    assert all(f.failure_reason == "timeout" and f.elapsed == 10 for f in futures)
    assert later.exitcode == 0
    for worker in workers:
        assert worker.outcome is not None and worker.outcome.outlived_kill
        assert_worker_released(worker)
    assert_worker_released(last)


@pytest.mark.skipif(not _HAS_FORK, reason="requires the fork start method")
@pytest.mark.parametrize("cancel", [True, False])
def test_precompile_gives_up_after_bounded_kill_wait(cancel: bool) -> None:
    # Ignore the explicit signals, as if the worker were uninterruptible.
    # Closing the worker still kills it by pidfd or through its supervisor.
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        patch.object(SupervisedWorker, "kill"),
        patch.object(SupervisedWorker, "terminate"),
        patch.object(process_utils, "TERM_GRACE_SECONDS", 0.05),
        patch.object(process_utils, "KILL_WAIT_SECONDS", 0.1),
    ):
        (future,), (worker,) = _fork_futures(
            tmpdir, functools.partial(time.sleep, 30), 1, jobs=1
        )
        future.timeout = 0
        future.start()
        with patch.object(future.ctx.log, "warning") as warning:
            before = time.monotonic()
            if cancel:
                future.cancel()
            else:
                assert future() is False
            assert time.monotonic() - before < 10
            assert any(
                "after it was to be killed" in str(call) or "of SIGKILL" in str(call)
                for call in warning.call_args_list
            )
        assert worker.outcome is not None and worker.outcome.outlived_kill
        assert worker._retired is not None and worker._retired.released
        assert_worker_released(worker)
        assert future.ok is False and future.process is None
        assert future.failure_reason == ("error" if cancel else "timeout")


@pytest.mark.slow
@pytest.mark.skipif(not _HAS_FORK, reason="requires a POSIX supervisor")
@pytest.mark.parametrize(
    "action", ["timeout", "lost", "cancel", "cancel_error", "wait_error"]
)
def test_spawn_does_not_replace_an_unaccounted_worker(action: str) -> None:
    lost = action == "lost"
    cancel = action in ("cancel", "cancel_error", "wait_error")
    settings = Settings(autotune_precompile="spawn")
    jobs = 1 if lost or cancel else 2
    ctx = PrecompileContext(settings, AutotuningLogger(settings), Mock(), (), jobs)
    workers = [SupervisedWorker("spawn", time.sleep, (60,)) for _ in range(jobs + 1)]
    futures = [
        PrecompileFuture(ctx, Config(), worker, timeout=60 if lost else 0)
        for worker in workers
    ]
    with (
        # A supervisor that exits without a report, or a worker that
        # outlives the grace period and the subsequent SIGKILL wait.
        patch.object(process_utils, "_watch_worker", return_value=None)
        if lost
        else contextlib.nullcontext(),
        patch.object(SupervisedWorker, "terminate"),
        # WorkerGroup.close re-raises a step failure after discarding
        # every worker. The unconfirmed exit must still take precedence.
        patch.object(
            SupervisedWorker,
            "kill",
            side_effect=[OSError("kill failed"), None]
            if action == "cancel_error"
            else None,
        ),
        patch.object(workers[0], "wait", side_effect=TimeoutError)
        if action == "wait_error"
        else contextlib.nullcontext(),
        patch.object(workers[1], "wait", wraps=workers[1].wait) as sibling_wait,
        patch.object(process_utils, "TERM_GRACE_SECONDS", 0.05),
        patch.object(process_utils, "KILL_WAIT_SECONDS", 0.1),
        pytest.raises(
            _PrecompileWorkerUnkillable, match="may still hold device memory"
        ),
    ):
        if cancel:
            futures[0].start()
            PrecompileFuture._cancel_all(futures)
        else:
            PrecompileFuture.wait_for_all(futures)
    assert not futures[-1].started
    assert all(future.ok is False for future in futures)
    for worker in workers[:jobs]:
        assert_worker_released(worker)
    if action == "wait_error":
        outcome = workers[0].outcome
        assert outcome is not None and outcome.state == "running"
        assert not outcome.outlived_kill
    if jobs == 2:
        # Both SIGKILL waits expired together. The first failure cancels
        # the second worker without granting it another wait.
        assert workers[1].outcome is not None and workers[1].outcome.outlived_kill
        assert all(not c.args or c.args[0] <= 0 for c in sibling_wait.call_args_list)


@pytest.mark.skipif(not _HAS_FORK, reason="requires a POSIX supervisor")
@pytest.mark.parametrize("stage", ["stalled", "before_permit", "after_permit"])
def test_spawn_supervisor_without_a_reported_pid(stage: str) -> None:
    # Simulate an unreachable supervisor with real control and permit
    # pipes. No pid was reported, but a taken permit can mean a live worker.
    settings = Settings(autotune_precompile="spawn")
    ctx = PrecompileContext(settings, AutotuningLogger(settings), Mock(), (), 1)
    worker = process_utils.SupervisedPrecompile("spawn", gc.collect, ())
    worker._process = Mock(exitcode=1)
    worker._process.is_alive.return_value = False
    worker._connection, supervisor = mp.Pipe()
    gate, writer = mp.Pipe(duplex=False)
    worker._launch_gate = gate
    with writer:
        os.write(writer.fileno(), process_utils._START)
    future = PrecompileFuture(
        ctx, Config(), worker, timeout=0, start_time=time.monotonic()
    )
    with (
        supervisor,
        gate,
        patch.object(process_utils, "TERM_GRACE_SECONDS", 0),
        patch.object(process_utils, "KILL_WAIT_SECONDS", 0),
    ):
        if stage == "stalled":
            assert not future()
            assert future.failure_reason == "timeout"
        else:
            supervisor.close()
            if stage == "after_permit":
                assert process_utils._take_spawn_permit(gate.fileno())
                with pytest.raises(_PrecompileWorkerUnkillable):
                    future()
            else:
                with pytest.raises(
                    RuntimeError, match="Could not start precompile worker"
                ):
                    future()
    assert worker.outcome is not None
    assert worker.outcome.state == (
        "lost" if stage == "after_permit" else "not_started"
    )
    assert not future.ran_child
    assert_worker_released(worker)


@pytest.mark.slow
@pytest.mark.skipif(not _HAS_FORK, reason="requires a POSIX supervisor")
@pytest.mark.parametrize("install", ["source", "zip"])
def test_spawn_precompile_deadline_covers_parent_fork_hooks(
    tmp_path: Path, install: str
) -> None:
    # Register before even logging. A launcher thread blocked in this
    # hook can hold the logging lock when the owner reports a timeout.
    script = textwrap.dedent(
        """
        import os
        from pathlib import Path
        import signal
        import sys
        import time

        ready = Path(__file__).with_suffix(".ready")
        if __name__ == "__mp_main__":
            # Stall between the two spawn unpickles. A synchronous
            # write of the large second pickle would block the queue.
            assert os.getpid() == os.getpgrp()
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            ready.touch()
            time.sleep(60)
            raise AssertionError("import outlived the compiler deadline")

        owner = os.getpid()
        hooks = []
        active = False
        def stall():
            if active and os.getpid() == owner:
                hooks.append(True)
                time.sleep(10)

        os.register_at_fork(before=stall)
        if sys.argv[1] == "zip":
            from zipimport import zipimporter
            archive = zipimporter(str(Path(__file__).with_suffix(".zip")))

            class FromArchive:
                def find_spec(self, fullname, path, target=None):
                    if fullname == "helion.autotuner.process_utils":
                        return archive.find_spec(fullname)

            sys.meta_path.insert(0, FromArchive())

        from unittest.mock import Mock
        from helion.autotuner import process_utils
        from helion.autotuner.logger import AutotuningLogger
        from helion.autotuner.precompile_future import PrecompileContext, PrecompileFuture
        from helion.runtime.config import Config
        from helion.runtime.settings import Settings

        if sys.argv[1] == "zip":
            assert process_utils.__file__.startswith(archive.archive)

        settings = Settings(autotune_precompile="spawn", autotune_ignore_errors=False)
        ctx = PrecompileContext(settings, AutotuningLogger(settings), Mock(), (), 1)
        process_utils.TERM_GRACE_SECONDS = 0.1
        active = True
        for cancel in (False, True):
            worker = process_utils.SupervisedPrecompile("spawn", len, (bytes(1 << 20),))
            future = PrecompileFuture(ctx, Config(), worker, timeout=30)
            try:
                future.start()
                assert not hooks
                while not ready.exists():
                    assert future.seconds_left() > 0
                    time.sleep(0.01)
                ready.unlink()
                if cancel:
                    # The supervisor owns a worker, but the queue has
                    # not read its pid. Only the supervisor can kill it.
                    assert worker.pid is None
                    future.cancel()
                else:
                    future.timeout = 0
                    assert not future()
                    assert future.failure_reason == "timeout"
            finally:
                future.cancel()
            assert future.ran_child and not future.start_refused
            assert future.exitcode == -signal.SIGKILL
            assert worker.outcome.killed and not worker.outcome.outlived_kill
            assert worker._retired is not None and worker._retired.released
            assert worker._launch_gate is None
        assert not hooks
        assert not process_utils._worker_connections
        assert not process_utils._supervisor_connections
        """
    )
    path = tmp_path / "stall_import.py"
    path.write_text(script)
    if install == "zip":
        with zipfile.ZipFile(path.with_suffix(".zip"), "w") as package:
            package.write(process_utils.__file__, "process_utils.py")
    subprocess.run(
        [sys.executable, str(path), install],
        check=True,
        timeout=90,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )


@pytest.mark.skipif(not _HAS_FORK, reason="requires a POSIX supervisor")
@pytest.mark.parametrize("stage", ["open", "write"])
def test_spawn_payload_error_does_not_waive_the_compile_deadline(stage: str) -> None:
    settings = Settings(autotune_precompile="spawn")
    ctx = PrecompileContext(settings, AutotuningLogger(settings), Mock(), (), 1)
    worker = process_utils.SupervisedPrecompile("spawn", gc.collect, ())
    future = PrecompileFuture(ctx, Config(), worker, timeout=60)
    error = OSError(errno.ENOSPC, "full disk")
    with (
        patch.object(tempfile, "TemporaryFile", side_effect=error)
        if stage == "open"
        else patch.object(
            process_utils._SpawnSupervisorPopen,
            "_write_payload",
            autospec=True,
            side_effect=error,
        ) as payload,
        pytest.raises(RuntimeError, match="full disk"),
    ):
        future()
    if stage == "write":
        # The exception traceback still holds the failed Popen. Nothing
        # will call Process.close() on a process that never started.
        popen = payload.call_args.args[0]
        assert not popen.finalizer.still_active()
    assert not future.start_refused and not future.ran_child
    assert worker._launch_gate is None
    assert_worker_released(worker)


@pytest.mark.slow
@pytest.mark.skipif(not _HAS_FORK, reason="requires a POSIX supervisor")
@onlyBackends(["triton"])
@unittest.skipUnless(triton_is_available(), "requires Triton")
@pytest.mark.parametrize("install", ["source", "zip", "frozen"])
def test_supervised_spawn_precompile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, install: str
) -> None:
    if install == "zip":
        monkeypatch.setattr(
            process_utils, "__file__", "app.zip/helion/autotuner/process_utils.py"
        )
    elif install == "frozen":
        # Simulate a frozen executable whose only multiprocessing entry
        # point is freeze_support(), for both supervisor and worker.
        process_utils.resource_tracker.ensure_running()
        get_command_line = process_utils.mp_spawn.get_command_line

        def frozen_command(**kwargs: int) -> list[str]:
            argv = get_command_line(**kwargs)
            assert argv[1] == "--multiprocessing-fork"
            return [
                sys.executable,
                "-c",
                (
                    "import sys; sys.frozen = True; "
                    "from multiprocessing.spawn import freeze_support; freeze_support()"
                ),
                *argv[1:],
            ]

        monkeypatch.setattr(sys, "frozen", True, raising=False)
        monkeypatch.setattr(process_utils.mp_spawn, "get_command_line", frozen_command)
        # Some frozen loaders cannot retrieve the module code again.
        monkeypatch.setattr(process_utils, "__spec__", None)
    args_path = tmp_path / "args.pt"
    torch.save((), args_path)
    settings = Settings(autotune_precompile="spawn", autotune_compile_timeout=120)
    kernel = Mock()
    kernel.format_kernel_decorator.return_value = "@test"
    ctx = PrecompileContext(settings, AutotuningLogger(settings), kernel, (), 1)
    ready = tmp_path / "ready"
    tracker = process_utils.resource_tracker.getfd()
    assert tracker is not None
    stat = os.fstat(tracker)
    tracker_id = stat.st_dev, stat.st_ino
    fn_spec = SerializedCompiledFunction(
        function_name="call",
        source_code=(
            "def call():\n"
            "    import multiprocessing as mp, os, sys, time\n"
            f"    assert bool(getattr(sys, 'frozen', False)) == {install == 'frozen'}\n"
            # A raw fork in a spawned supervisor can close the inherited
            # tracker in its worker (CPython gh-146313).
            f"    tracker = os.fstat({tracker})\n"
            f"    assert (tracker.st_dev, tracker.st_ino) == {tracker_id}\n"
            "    deadline = time.monotonic() + 30\n"
            f"    while not os.path.exists({str(ready)!r}):\n"
            "        assert time.monotonic() < deadline\n"
            "        time.sleep(0.01)\n"
            "    assert mp.get_start_method() == 'spawn'\n"
            "    assert mp.current_process().daemon\n"
            "    assert mp.parent_process().is_alive()\n"
            "    assert os.getpid() == os.getpgrp()\n"
        ),
        filename="<spawned precompile>",
        module_name=None,
    )
    with patch.object(
        precompile_future_module, "_serialize_compiled_fn", return_value=fn_spec
    ):
        future = PrecompileFuture.create(
            ctx, Config(), Mock(), (), str(tmp_path / "result"), str(args_path)
        )
    worker = future.process
    assert worker is not None
    # No supervisor should keep unrelated pipe writers alive.
    reader, writer = mp.Pipe(duplex=False)
    try:
        with reader, writer:
            with patch.object(os, "fork", side_effect=AssertionError("owner fork")):
                future.start()
            writer.close()
            assert reader.poll(10)
        ready.touch()
        assert future() is True
    finally:
        future.cancel()
    assert future.exitcode == 0 and future.ran_child
    assert_worker_released(worker)
    assert worker._retired is not None and worker._retired.released


@onlyBackends(["triton"])
@pytest.mark.parametrize(
    "mode,local,peer",
    [
        ("spawn", "unconfirmed", None),
        ("spawn", None, "unconfirmed"),
        ("spawn", "launch", "unconfirmed"),
        ("spawn", "compile", None),
        ("spawn", None, "compile"),
        ("fork", "launch", None),
        ("fork", None, "launch"),
    ],
)
def test_precompile_exception_stops_all_ranks_before_timing(
    mode: str, local: str | None, peer: str | None
) -> None:
    search = mock_search(
        Settings(
            autotune_precompile=mode,
            autotune_accuracy_check=False,
            autotune_ignore_errors="compile" not in (local, peer),
        ),
        env=SimpleNamespace(device=torch.device("cpu"), process_group_name="ranks"),
        compile_config=lambda config, allow_print=False: Mock(),
    )
    provider = search.benchmark_provider
    errors = {
        "unconfirmed": _PrecompileWorkerUnkillable("unconfirmed"),
        "launch": OSError(errno.EAGAIN, "no process slots"),
        "compile": exc.TritonError(error="compile error", decorator="@test", code=""),
    }
    error = errors[local] if local else None
    unconfirmed = "unconfirmed" in (local, peer)
    with (
        patch.object(provider, "_create_precompile_future"),
        patch.object(
            PrecompileFuture,
            "wait_for_all",
            side_effect=error,
            return_value=[True],
        ),
        patch.object(
            benchmark_provider_module,
            "all_ranks_agree",
            side_effect=[False, not unconfirmed],
        ) as agree,
        patch.object(provider, "_benchmark_function") as benchmark,
        pytest.raises((exc.AutotuneError, OSError, exc.TritonError)) as caught,
    ):
        provider.benchmark([Config(block_sizes=[1])])
    assert agree.call_args_list == [
        call(local is None, "ranks"),
        call(local != "unconfirmed", "ranks"),
    ]
    if peer == "unconfirmed":
        assert isinstance(caught.value, _PrecompileWorkerUnkillable)
        assert caught.value.__cause__ is error
    elif error is not None:
        assert caught.value is error
    else:
        assert type(caught.value) is exc.AutotuneError
        assert "peer rank" in str(caught.value)
    benchmark.assert_not_called()


@onlyBackends(["triton"])
@pytest.mark.parametrize(
    "symmetric,local", [(False, False), (True, False), (True, True)]
)
def test_ranks_check_preparation_before_another_collective_copy(
    symmetric: bool,
    local: bool,
) -> None:
    search = mock_search(
        Settings(autotune_precompile="fork", autotune_accuracy_check=False),
        args=(torch.zeros(1),),
        env=SimpleNamespace(device=torch.device("cpu"), process_group_name="ranks"),
    )
    provider = search.benchmark_provider
    # This rank wrote one argument. A peer that did not write it will
    # only copy it when it lives in symmetric memory.
    with (
        patch.object(
            benchmark_provider_module.dist, "is_initialized", return_value=True
        ),
        patch.object(
            benchmark_provider_module, "is_symm_mem_tensor", return_value=symmetric
        ),
        patch.object(
            benchmark_provider_module, "all_gather_object", lambda own, name: [own, []]
        ),
    ):
        provider.mutated_arg_indices = provider._with_symmetric_memory_of_other_ranks(
            [0]
        )
    configs = [Config(block_sizes=[1]), Config(block_sizes=[2])]
    error = OSError("preparation failed") if local else None
    with (
        patch.object(
            provider, "_create_precompile_future", side_effect=error
        ) as create,
        patch.object(PrecompileFuture, "wait_for_all") as wait,
        patch.object(
            benchmark_provider_module, "all_ranks_agree", side_effect=[False, True]
        ) as agree,
        pytest.raises((exc.AutotuneError, OSError)) as caught,
    ):
        provider._precompile_candidates(configs, [Mock(), Mock()], None)
    if local:
        assert caught.value is error
    else:
        assert "Precompilation failed on a peer rank" in str(caught.value)
    assert agree.call_args_list == [call(not local, "ranks"), call(True, "ranks")]
    if symmetric:
        create.assert_called_once_with(configs[0], ANY, before_rendezvous=ANY)
        wait.assert_not_called()
    else:
        assert create.call_count == 2
        wait.assert_called_once()


@onlyBackends(["triton"])
@pytest.mark.parametrize("local", [False, True])
def test_ranks_agree_before_symmetric_memory_rendezvous(local: bool) -> None:
    search = mock_search(
        Settings(autotune_precompile="fork", autotune_accuracy_check=False),
        args=(torch.zeros(1),),
        env=SimpleNamespace(device=torch.device("cpu"), process_group_name="ranks"),
    )
    provider = search.benchmark_provider
    provider.mutated_arg_indices = [0]
    provider._copies_symmetric_memory = True
    with (
        patch.object(kernel_args, "is_symm_mem_tensor", return_value=True),
        patch.object(
            _dist_utils.symm_mem,
            "empty",
            side_effect=MemoryError("allocation failed") if local else torch.empty,
        ),
        patch.object(_dist_utils.symm_mem, "rendezvous") as rendezvous,
        patch.object(
            benchmark_provider_module, "all_ranks_agree", side_effect=[False, True]
        ) as agree,
        pytest.raises((exc.AutotuneError, MemoryError)) as caught,
    ):
        provider._precompile_candidates([Config(block_sizes=[1])], [Mock()], None)
    assert isinstance(caught.value, MemoryError if local else exc.AutotuneError)
    rendezvous.assert_not_called()
    assert agree.call_args_list == [call(not local, "ranks"), call(True, "ranks")]


@pytest.mark.parametrize("mode", ["fork", "spawn"])
@pytest.mark.parametrize("fault", ["empty", "copy", "peer"])
def test_baseline_precompile_shares_copy_failure_before_rendezvous(
    mode: str, fault: str
) -> None:
    # Baselines copy every argument before we know which ones the kernel
    # writes. The second tensor is captured by a callback.
    second = torch.ones(1)
    search = mock_search(
        Settings(autotune_precompile=mode, autotune_accuracy_check=False),
        args=(torch.zeros(1), lambda: second),
        env=SimpleNamespace(device=torch.device("cpu"), process_group_name="ranks"),
        compile_config=Mock(return_value=Mock()),
    )
    provider = search.benchmark_provider
    error = torch.OutOfMemoryError("CUDA out of memory")
    failure = _BaselineAttemptFailure.of(error, back_off=True)
    events: list[object] = []
    copy_ = torch.Tensor.copy_

    def allocate(*args: int, **kwargs: Any) -> torch.Tensor:
        events.append("empty")
        if fault == "empty":
            raise error
        return torch.empty(*args, **kwargs)

    def copy(tensor: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        events.append("copy")
        if fault == "copy" and source is second:
            raise error
        return copy_(tensor, source)

    def gather(obj: object, process_group_name: str) -> list[object]:
        assert process_group_name == "ranks"
        events.append(obj)
        return [obj, failure if fault == "peer" and events.count("copy") == 2 else None]

    try:
        with (
            patch.object(kernel_args, "is_symm_mem_tensor", return_value=True),
            patch.object(kernel_args, "get_signal_pad_ptrs_dev", return_value=0),
            patch.object(_dist_utils.symm_mem, "empty", allocate),
            patch.object(torch.Tensor, "copy_", copy),
            patch.object(
                _dist_utils.symm_mem,
                "rendezvous",
                side_effect=lambda *args: events.append("rendezvous"),
            ),
            patch.object(benchmark_provider_module, "all_gather_object", gather),
            patch.object(PrecompileFuture, "create") as create,
        ):
            result = provider._compile_baseline_config(Config(block_sizes=[1]))
        # Code generation, then one agreement per copy. The last one
        # already shared the failure, so neither rank gathers again.
        if fault == "empty":
            assert events == [None, "empty", failure]
        else:
            assert events == [
                None,
                "empty",
                "copy",
                None,
                "rendezvous",
                "empty",
                "copy",
                None if fault == "peer" else failure,
            ]
        create.assert_not_called()
        if fault == "peer":
            assert isinstance(result, _BaselineAttemptError)
            assert str(result) == f"on a peer rank, {failure.reason}"
            assert result.back_off
        else:
            assert result is error
        if mode == "spawn":
            assert provider._baseline_precompile_args is False
    finally:
        provider.cleanup()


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
        self.processes: list[SupervisedWorker | None] = []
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
        assert_worker_released(process)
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
        assert_worker_released(process)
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
        assert_worker_released(process)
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
