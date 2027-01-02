from __future__ import annotations

import atexit
import errno
import multiprocessing as mp
from multiprocessing import connection as mp_connection
from multiprocessing import resource_tracker
from multiprocessing import util as mp_util
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch

import pytest

from helion._testing import TestCase
from helion._testing.released_process import assert_worker_released
from helion.autotuner import process_utils
from helion.autotuner.process_utils import SupervisedWorker
from helion.autotuner.process_utils import WorkerGroup

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/<pid>/stat"),
]


# Set by a test in the process that owns the workers.
_SET_IN_OWNER = False


def _report_owner_state(path: str) -> None:
    method = mp.get_start_method(allow_none=True)
    pathlib.Path(path).write_text(f"{_SET_IN_OWNER} {method}")


def _exit_with(code: int) -> None:
    os._exit(code)


def _return() -> None:
    pass


def _raise() -> None:
    raise RuntimeError("the worker's error")


def _die_from(sig: int) -> None:
    os.kill(os.getpid(), sig)
    time.sleep(600)


def _return_with_a_thread_that_cannot_be_shut_down(marker: str) -> None:
    atexit.register(pathlib.Path(marker).write_text, "ran")
    threading._register_atexit(_raise)  # pyrefly: ignore[missing-attribute]


def _return_leaving_work(queue: mp.Queue[bytes], size: int, marker: str) -> None:
    """A worker whose target returns before its thread has written to
    ``queue``, with an exit callback that writes ``marker``."""

    def put() -> None:
        time.sleep(0.2)
        queue.put(bytes(size))

    atexit.register(pathlib.Path(marker).write_text, "ran")
    threading.Thread(target=put).start()


def _sleep(ready: str) -> None:
    """A worker that does not finish, and says so once it runs."""
    pathlib.Path(ready).write_text(str(os.getpid()))
    time.sleep(600)


def _start_a_deaf_sleeper(ready: str) -> None:
    # The shell says it is ready once it ignores SIGTERM, which stays
    # ignored in the ``sleep`` it becomes.
    subprocess.Popen(
        [
            "sh",
            "-c",
            'trap \'\' TERM; echo $$ > "$0.part" && mv "$0.part" "$0"; exec sleep 600',
            ready,
        ]
    )


def _sleep_beside_a_deaf_sleeper(ready: str) -> None:
    """A worker that does not finish and started a process that ignores
    SIGTERM, whose pid is at ``ready``."""
    _start_a_deaf_sleeper(ready)
    time.sleep(600)


def _exit_leaving_a_deaf_sleeper(ready: str, code: int) -> None:
    """A worker that exits with ``code`` once the process it started, which
    outlives it, has left its pid at ``ready``."""
    _start_a_deaf_sleeper(ready)
    _read_pid(ready)
    os._exit(code)


def _report_dispositions(path: str) -> None:
    pathlib.Path(path).write_text(
        f"{signal.getsignal(signal.SIGCHLD)!r} {signal.getsignal(signal.SIGTERM)!r} "
        f"{signal.getsignal(signal.SIGINT)!r} "
        f"{os.getpgrp() == os.getpid()} {signal.pthread_sigmask(signal.SIG_BLOCK, [])!r}"
    )


def _note_child(signum: int, frame: object) -> None:
    pass


def _report_signal_state(path: str) -> None:
    mask = sorted(int(sig) for sig in signal.pthread_sigmask(signal.SIG_BLOCK, []))
    pathlib.Path(path).write_text(f"{mask} {signal.getsignal(signal.SIGCHLD)!r}")


def _run_as_a_spawned_worker(path: str, handles_sigchld: bool) -> None:
    """Fork target: what a spawned worker's interpreter runs
    (``process_utils._run_spawned_worker``), in the signal state of one
    that the supervisor started with SIGTERM held and whose import of the
    main module blocked SIGUSR1 and, with ``handles_sigchld``, installed a
    SIGCHLD handler."""
    signal.signal(signal.SIGCHLD, _note_child if handles_sigchld else signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGUSR1})
    process_utils._run_spawned_worker(
        os.getppid(), [signal.SIGTERM], True, _report_signal_state, (path,)
    )


# What an interpreter runs that exits with a worker it did not close: it
# says, from an exit callback that runs after ``process_utils``'s (it was
# registered before), whether the worker was gone before the interpreter's
# finalization, in which the system has not yet closed the connection.
_EXIT_WITH_AN_OPEN_WORKER = """
import atexit, os, sys, time

def report(out):
    pid = worker.pid
    deadline = time.monotonic() + 30
    while os.path.exists(f"/proc/{pid}") and time.monotonic() < deadline:
        time.sleep(0.01)
    with open(out, "w") as f:
        f.write("alive" if os.path.exists(f"/proc/{pid}") else "gone")

atexit.register(report, sys.argv[1])
from helion.autotuner.process_utils import SupervisedWorker

worker = SupervisedWorker("fork", time.sleep, (600,))
worker.start()
while worker.pid is None:
    worker.wait(1)
"""


def _report_resource_tracker(path: str) -> None:
    tracker = resource_tracker._resource_tracker
    pathlib.Path(path).write_text(str(tracker._fd is not None))  # pyrefly: ignore[missing-attribute]


def _spawn_that_never_returns(ready: str) -> object:
    """A stand-in for ``process_utils._spawn_worker``, in the supervisor: a
    start that has an interpreter (a sleeper, whose pid is left at
    ``ready``) and blocks for good in its write to it."""

    def spawn(*args: object) -> None:
        pid = mp_util.spawnv_passfds(b"/bin/sleep", ["sleep", "600"], [])  # pyrefly: ignore[bad-argument-type]
        pathlib.Path(ready + ".tmp").write_text(str(pid))
        os.rename(ready + ".tmp", ready)
        time.sleep(600)

    return spawn


def _spawn_once_there_is(path: str) -> object:
    """``process_utils._spawn_worker`` once the file ``path`` exists, in
    the supervisor."""
    spawn_worker = process_utils._spawn_worker

    def spawn(*args: object) -> object:
        deadline = time.monotonic() + 60
        while not os.path.exists(path) and time.monotonic() < deadline:
            time.sleep(0.01)
        return spawn_worker(*args)  # pyrefly: ignore[bad-argument-type]

    return spawn


def _own_a_worker(conn: object, ready: str) -> None:
    """Fork target: a process that starts a worker, says which, and waits
    to be killed."""
    worker = _started("fork", _sleep, (ready,))
    conn.send(_worker_pid(worker))  # pyrefly: ignore[missing-attribute]
    time.sleep(600)


def _worker_pid(worker: SupervisedWorker) -> int:
    """The worker's pid, which its supervisor tells first."""
    deadline = time.monotonic() + 60
    while worker.pid is None and time.monotonic() < deadline:
        worker.wait(0.01)
    assert worker.pid is not None
    return worker.pid


def _read_pid(path: str, timeout: float = 60) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            text = pathlib.Path(path).read_text()
        except FileNotFoundError:
            text = ""
        if text.strip():
            return int(text)
        time.sleep(0.01)
    raise AssertionError(f"no pid at {path}")


def _gone(pid: int) -> bool:
    """Whether process ``pid`` has exited (a zombie counts, and one that is
    being reaped: ``X``, which a read beside the reap finds)."""
    try:
        state = pathlib.Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return True
    return state.rpartition(")")[2].split()[0] in ("Z", "X")


def _wait_gone(pid: int, timeout: float = 30) -> bool:
    deadline = time.monotonic() + timeout
    while not _gone(pid) and time.monotonic() < deadline:
        time.sleep(0.01)
    return _gone(pid)


def _wait_reapable(pid: int, timeout: float = 30) -> bool:
    """Whether a wait for the child ``pid`` would return its exit status,
    waiting up to ``timeout`` seconds; nothing is reaped.

    ``_gone`` is not that. On CI's ROCm runner a supervisor that ``/proc``
    showed as exited was still running to an ``is_alive`` or a ``close``
    that followed at once, and reapable to one that gave it time. Why is
    not known."""
    deadline = time.monotonic() + timeout
    while True:
        found = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if found is not None:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)


def _kill(pid: int) -> None:
    if not _gone(pid):
        os.kill(pid, signal.SIGKILL)


class _ReducesToAnErrorWithoutText:
    def __reduce__(self) -> tuple[object, ...]:
        raise ValueError("\udcff")


class _ReducesToAnOsError:
    def __reduce__(self) -> tuple[object, ...]:
        raise FileNotFoundError(errno.ENOENT, "gone")


def _started(*args: object) -> SupervisedWorker:
    worker = SupervisedWorker(*args)  # pyrefly: ignore[bad-argument-type]
    worker.start()
    return worker


class TestSupervisedWorker(TestCase):
    def setUp(self) -> None:
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ready = os.path.join(tmp.name, "ready")
        # A worker starts with this process's SIGTERM, which these tests
        # take to end it: a runner may start pytest with the signal ignored
        # or blocked (CI's containers ignore it).
        previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
        if previous is not None:
            self.addCleanup(signal.signal, signal.SIGTERM, previous)
        mask = signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
        self.addCleanup(signal.pthread_sigmask, signal.SIG_SETMASK, mask)

    def _start(self, *args: object, **kwargs: object) -> SupervisedWorker:
        worker = SupervisedWorker("fork", *args, **kwargs)  # pyrefly: ignore[bad-argument-type]
        self.addCleanup(worker.close)
        worker.start()
        return worker

    def test_exit_codes_reach_the_owner(self) -> None:
        # As ``multiprocessing`` gives them for a child's target.
        for target, args, code in (
            (_return, (), 0),
            (_exit_with, (3,), 3),
            (_raise, (), 1),
            (sys.exit, (), 0),
            (sys.exit, (5,), 5),
            (_die_from, (signal.SIGKILL,), -signal.SIGKILL),
            (_die_from, (signal.SIGTERM,), -signal.SIGTERM),
        ):
            with self.subTest(target=target.__name__, args=args):
                worker = self._start(target, args)
                self.assertTrue(worker.wait(60))
                self.assertEqual((worker.state, worker.exitcode), ("exited", code))
                self.assertIsNotNone(worker.pid)
                self.assertTrue(worker.close(30))
                assert_worker_released(worker)

    def test_wait_keeps_its_deadline(self) -> None:
        worker = self._start(_sleep, (self.ready,))
        started = time.monotonic()
        self.assertFalse(worker.wait(0.3))
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertEqual(worker.state, "running")
        self.assertFalse(worker.wait())

    def test_worker_leads_a_group_and_keeps_the_owners_signals(self) -> None:
        # The supervisor takes SIGCHLD, SIGTERM and SIGINT for itself; the
        # worker gets the owner's dispositions back, here SIGCHLD ignored.
        previous = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
        try:
            worker = self._start(_report_dispositions, (self.ready,))
            self.assertTrue(worker.wait(60))
        finally:
            signal.signal(signal.SIGCHLD, previous)
        # Its exit code is known all the same: the supervisor is the one
        # that reaps it.
        self.assertEqual(worker.exitcode, 0)
        self.assertEqual(
            pathlib.Path(self.ready).read_text(),
            f"{signal.SIG_IGN!r} {signal.getsignal(signal.SIGTERM)!r} "
            f"{signal.getsignal(signal.SIGINT)!r} True set()",
        )
        self.assertTrue(worker.close(30))

    def test_stop_ends_the_group_of_a_worker_that_went_at_sigterm(self) -> None:
        worker = self._start(_sleep_beside_a_deaf_sleeper, (self.ready,))
        sleeper = _read_pid(self.ready)
        self.addCleanup(_kill, sleeper)
        self.assertTrue(worker.stop(30))
        self.assertEqual(worker.exitcode, -signal.SIGTERM)
        # Sent SIGKILL before the supervisor told of the worker's exit.
        self.assertTrue(_wait_gone(sleeper))

    def test_stop_kills_a_worker_that_outlives_the_grace(self) -> None:
        with patch.object(SupervisedWorker, "terminate"):
            worker = self._start(_sleep_beside_a_deaf_sleeper, (self.ready,))
            sleeper = _read_pid(self.ready)
            self.addCleanup(_kill, sleeper)
            self.assertFalse(worker.stop(0.2))
        self.assertTrue(worker.wait(30))
        self.assertEqual(worker.exitcode, -signal.SIGKILL)
        self.assertTrue(_wait_gone(sleeper))

    def test_what_a_worker_left_is_killed_when_it_exits(self) -> None:
        for code in (0, 1):
            with self.subTest(code=code):
                ready = f"{self.ready}.{code}"
                worker = self._start(_exit_leaving_a_deaf_sleeper, (ready, code))
                sleeper = _read_pid(ready)
                self.addCleanup(_kill, sleeper)
                self.assertTrue(worker.wait(60))
                self.assertEqual(worker.exitcode, code)
                # Sent SIGKILL before the owner was told of the exit.
                self.assertTrue(_wait_gone(sleeper))

    def test_supervisor_is_released_where_close_is_not_thread_safe(self) -> None:
        # Before Python 3.12 another thread's ``Process.start`` reads
        # ``_popen`` of the children it listed, which ``close`` sets to
        # None: the process object is dropped there, and its descriptors go
        # with the last reference.
        with patch.object(process_utils, "_CLOSE_IS_THREAD_SAFE", False):
            worker = self._start(_return, ())
            self.assertTrue(worker.wait(60))
            process = worker._process
            assert process is not None
            self.assertTrue(worker.close(30))
        self.assertIs(process.is_alive(), False)  # not closed
        # The finalizer that closes the object's two pipe descriptors
        # (multiprocessing.popen_fork) runs when the last reference goes.
        finalizer = process._popen.finalizer  # pyrefly: ignore[missing-attribute]
        self.assertTrue(finalizer.still_active())
        del process
        self.assertFalse(finalizer.still_active())

    def test_close_kills_a_running_worker_and_its_group(self) -> None:
        worker = self._start(_sleep_beside_a_deaf_sleeper, (self.ready,))
        sleeper = _read_pid(self.ready)
        self.addCleanup(_kill, sleeper)
        pid = _worker_pid(worker)
        started = time.monotonic()
        self.assertTrue(worker.close(30))
        # (the supervisor exits once the worker it killed has died)
        self.assertLess(time.monotonic() - started, 5.0)
        self.assertTrue(_wait_gone(pid))
        self.assertTrue(_wait_gone(sleeper))
        self.assertEqual(worker.state, "running")
        # Nothing more is to be learned of it.
        self.assertTrue(worker.wait())
        self.assertEqual((worker.state, worker.exitcode), ("lost", None))

    def test_close_leaves_no_zombie_of_a_running_worker(self) -> None:
        # The supervisor reaps the worker that it killed. Left unreaped,
        # the worker would be the nearest subreaper's: this process here,
        # as a searching process that is its container's first process
        # adopts its own workers.
        prctl = process_utils._prctl
        assert prctl is not None
        set_child_subreaper = 36
        self.assertEqual(prctl(set_child_subreaper, 1, 0, 0, 0), 0)
        self.addCleanup(prctl, set_child_subreaper, 0, 0, 0, 0)
        worker = self._start(_sleep, (self.ready,))
        pid = _read_pid(self.ready)
        self.addCleanup(_kill, pid)
        self.assertTrue(worker.close(30))
        with self.assertRaises(ChildProcessError):
            os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        self.assertFalse(os.path.exists(f"/proc/{pid}"))

    def test_exit_callback_closes_the_connections_of_open_workers(self) -> None:
        # What the interpreter's exit runs: the worker ends then, not when
        # the system closes the descriptors of a process that has gone.
        worker = self._start(_sleep, (self.ready,))
        pid = _read_pid(self.ready)
        self.addCleanup(_kill, pid)
        process_utils._close_worker_connections_at_exit()
        self.assertTrue(_wait_gone(pid))
        assert worker._connection is not None
        self.assertTrue(worker._connection.closed)
        self.assertTrue(worker.close(30))

    @pytest.mark.slow
    def test_interpreter_that_exits_with_an_open_worker_ends_it_first(self) -> None:
        out = f"{self.ready}.out"
        subprocess.run(
            [sys.executable, "-c", _EXIT_WITH_AN_OPEN_WORKER, out],
            check=True,
            timeout=300,
        )
        self.assertEqual(pathlib.Path(out).read_text(), "gone")

    def test_exit_of_the_owner_kills_the_worker(self) -> None:
        # However the owner exits: here it is killed.
        ctx = mp.get_context("fork")
        ours, theirs = ctx.Pipe()
        owner = ctx.Process(target=_own_a_worker, args=(theirs, self.ready))
        owner.start()
        theirs.close()
        try:
            self.assertTrue(ours.poll(60))
            pid = ours.recv()
            self.addCleanup(_kill, pid)
            self.assertFalse(_gone(pid))
        finally:
            owner.kill()
            owner.join()
        self.assertTrue(_wait_gone(pid))

    def test_reaping_the_supervisor_takes_nothing_from_the_owner(self) -> None:
        # Other code may wait for any child, or for this one through its
        # process object.
        for reap in ("is_alive", "waitpid"):
            with self.subTest(reap=reap):
                worker = self._start(_exit_with, (7,))
                process = worker._process
                assert process is not None
                # The supervisor has exited: its end of the connection is
                # closed behind its report.
                assert worker._connection is not None
                self.assertTrue(_wait_reapable(process.pid, 60))  # pyrefly: ignore[bad-argument-type]
                if reap == "is_alive":
                    self.assertFalse(process.is_alive())
                else:
                    os.waitpid(process.pid, 0)  # pyrefly: ignore[bad-argument-type]
                self.assertTrue(worker.wait(60))
                self.assertEqual(worker.exitcode, 7)
                self.assertTrue(worker.close(30))
                assert_worker_released(worker)

    def test_signals_follow_a_reaped_supervisor_nowhere(self) -> None:
        # The owner signals nothing: a request to a worker whose supervisor
        # has exited and was reaped goes down a closed connection.
        worker = self._start(_exit_with, (0,))
        process = worker._process
        assert process is not None
        self.assertTrue(_wait_gone(process.pid))  # pyrefly: ignore[bad-argument-type]
        os.waitpid(process.pid, 0)  # pyrefly: ignore[bad-argument-type]
        with (
            patch.object(os, "kill") as kill,
            patch.object(os, "killpg") as killpg,
        ):
            worker.terminate()
            worker.kill()
            self.assertTrue(worker.stop(10))
            self.assertTrue(worker.close(30))
        kill.assert_not_called()
        killpg.assert_not_called()
        self.assertEqual(worker.exitcode, 0)

    def test_forks_of_the_owner_hold_no_connection(self) -> None:
        # A copy of either end in another process would keep the supervisor
        # from learning that the owner let go, and the owner from learning
        # that the supervisor exited.
        first = self._start(_sleep, (f"{self.ready}.first",))
        # Forked while ``first`` lives: a supervisor, its worker, and a
        # process that knows nothing of workers.
        second = self._start(_sleep, (f"{self.ready}.second",))
        bystander = mp.get_context("fork").Process(target=time.sleep, args=(600,))
        bystander.start()
        try:
            pid = _read_pid(f"{self.ready}.first")
            self.assertTrue(first.close(30))
            self.assertTrue(_wait_gone(pid))
            self.assertFalse(second.wait())
        finally:
            bystander.kill()
            bystander.join()

    def test_supervisor_is_not_multiprocessings_to_end(self) -> None:
        # ``multiprocessing`` sends SIGTERM to the children on its list
        # when the interpreter exits, by pids that are free for other
        # processes once a supervisor was reaped behind its back.
        worker = self._start(_sleep, (self.ready,))
        process = worker._process
        assert process is not None
        self.assertNotIn(process, mp.active_children())
        self.assertTrue(worker.close(30))
        self.assertNotIn(process, mp.active_children())

    def test_sigterm_after_the_reap_signals_no_group(self) -> None:
        # SIGTERM to the supervisor (the interpreter exits) as soon as it
        # has reaped the worker: the group's number is free by then.
        signalled = f"{self.ready}.signalled"
        waitpid = os.waitpid
        signal_group = process_utils._signal_unreaped_group

        owner = os.getpid()

        def reap_then_terminate(pid: int, options: int) -> tuple[int, int]:
            result = waitpid(pid, options)
            # (in the supervisor, which inherits the patch, and only once
            # it has reaped)
            if os.getpid() != owner and result[0] != 0:
                os.kill(os.getpid(), signal.SIGTERM)
            return result

        def record(pid: int, sig: signal.Signals) -> None:
            with open(signalled, "a") as f:
                f.write(f"{int(sig)}\n")
            signal_group(pid, sig)

        with (
            patch.object(os, "waitpid", reap_then_terminate),
            patch.object(process_utils, "_signal_unreaped_group", record),
        ):
            worker = self._start(_exit_with, (3,))
        process = worker._process
        assert process is not None
        self.assertTrue(worker.wait(60))
        self.assertEqual(worker.exitcode, 3)
        self.assertTrue(_wait_gone(process.pid))  # pyrefly: ignore[bad-argument-type]
        # The one before the reap, for what the worker left.
        self.assertEqual(
            pathlib.Path(signalled).read_text().split(), [str(int(signal.SIGKILL))]
        )

    def test_interrupted_read_ends_the_worker(self) -> None:
        # Ctrl-C inside the read of a message may have taken part of it:
        # the connection is not read again.
        worker = self._start(_sleep, (self.ready,))
        # (its pid from the worker: the supervisor's message stays unread)
        pid = _read_pid(self.ready)
        connection = worker._connection
        assert connection is not None
        with (
            patch.object(type(connection), "recv_bytes", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            worker.wait(60)
        self.assertEqual(worker.state, "lost")
        self.assertIsNone(worker._connection)
        self.assertTrue(worker.wait(60))
        self.assertTrue(_wait_gone(pid))
        self.assertTrue(worker.close(30))

    def test_fork_beside_a_release_inherits_no_held_lock(self) -> None:
        # Another thread is inside a release, or lists a connection, when
        # this one forks.
        with process_utils._retired_supervisors_lock:
            pid = os.fork()
            if pid == 0:
                free = all(
                    lock.acquire(timeout=5)
                    for lock in (
                        process_utils._retired_supervisors_lock,
                        process_utils._worker_connections_lock,
                    )
                )
                os._exit(0 if free else 1)
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), 0)

    def test_worker_keeps_the_launching_threads_signal_mask(self) -> None:
        # As a fork by the launching thread would: SIGTERM, which the
        # supervisor holds back across the start, stays blocked in the
        # worker of a thread that had it blocked.
        blocked = {signal.SIGTERM, signal.SIGUSR1}
        previous = signal.pthread_sigmask(signal.SIG_BLOCK, blocked)
        try:
            worker = self._start(_report_dispositions, (self.ready,))
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous)
        self.assertTrue(worker.wait(60))
        self.assertTrue(
            pathlib.Path(self.ready).read_text().endswith(f" {previous | blocked!r}")
        )

    def test_returning_worker_exits_as_a_multiprocessing_child(self) -> None:
        # Its threads are waited for, then its exit callbacks run, which
        # join the feeder thread of a queue: more than a pipe holds
        # arrives whole, from a thread that outlived the target.
        queue: mp.Queue[bytes] = mp.get_context("fork").Queue()
        worker = self._start(_return_leaving_work, (queue, 1 << 20, self.ready))
        self.assertEqual(len(queue.get(timeout=60)), 1 << 20)
        self.assertTrue(worker.wait(60))
        self.assertEqual(worker.exitcode, 0)
        self.assertEqual(pathlib.Path(self.ready).read_text(), "ran")
        # A shutdown of its threads that raises fails the worker, whose
        # exit callbacks run all the same.
        marker = f"{self.ready}.failed"
        worker = self._start(_return_with_a_thread_that_cannot_be_shut_down, (marker,))
        self.assertTrue(worker.wait(60))
        self.assertEqual(worker.exitcode, 1)
        self.assertEqual(pathlib.Path(marker).read_text(), "ran")

    def test_request_to_a_supervisor_that_has_gone_raises_no_sigpipe(self) -> None:
        # In a program that restored SIGPIPE's default, which would end it.
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                signal.signal(signal.SIGPIPE, signal.SIG_DFL)
                worker = _started("fork", _exit_with, (0,))
                process = worker._process
                assert process is not None
                # (its report stays unread: the worker counts as running)
                if _wait_gone(process.pid):  # pyrefly: ignore[bad-argument-type]
                    worker.terminate()
                    worker.kill()
                    code = 0
            finally:
                os._exit(code)
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), 0)

    def test_signal_on_the_supervisors_way_out_still_kills_the_worker(self) -> None:
        owner = os.getpid()
        is_unreaped_child = process_utils._is_unreaped_child
        for sig in (signal.SIGTERM, signal.SIGINT):

            def signal_then_ask(pid: int, sig: signal.Signals = sig) -> bool:
                # (in the supervisor, which inherits the patch)
                if os.getpid() != owner:
                    os.kill(os.getpid(), sig)
                return is_unreaped_child(pid)

            ready = f"{self.ready}.{sig.name}"
            with patch.object(process_utils, "_is_unreaped_child", signal_then_ask):
                worker = self._start(_sleep_beside_a_deaf_sleeper, (ready,))
            # (in the worker's group, which only the supervisor kills: the
            # system's parent-death signal is for the worker alone)
            sleeper = _read_pid(ready)
            self.addCleanup(_kill, sleeper)
            worker.close()
            self.assertTrue(_wait_gone(sleeper), sig.name)

    def test_close_says_when_a_supervisor_was_not_released(self) -> None:
        # One that does not exit in its time is dropped, not released.
        worker = self._start(_sleep, (self.ready,))
        pid = _read_pid(self.ready)
        self.addCleanup(_kill, pid)
        process = worker._process
        assert process is not None
        # (reaped as well: the dropped object is this test's)
        self.addCleanup(process.join)
        self.addCleanup(process.kill)
        os.kill(process.pid, signal.SIGSTOP)  # pyrefly: ignore[bad-argument-type]
        with patch.object(process_utils, "_SUPERVISOR_EXIT_SECONDS", 0.2):
            self.assertFalse(worker.close(5))
        self.assertNotIn(worker._retired, process_utils._retired_supervisors)
        self.assertFalse(worker.close())

    def test_interrupted_question_leaves_the_supervisor_listed(self) -> None:
        worker = self._start(_return, ())
        self.assertTrue(worker.wait(60))
        process = worker._process
        assert process is not None
        self.assertTrue(_wait_gone(process.pid))  # pyrefly: ignore[bad-argument-type]
        process_exited = process_utils.process_exited

        def interrupted(asked: mp.process.BaseProcess) -> bool:
            # Ctrl-C while this supervisor is asked whether it has exited.
            if asked is process:
                raise KeyboardInterrupt
            return process_exited(asked)

        with (
            patch.object(process_utils, "process_exited", interrupted),
            self.assertRaises(KeyboardInterrupt),
        ):
            worker.close()
        self.assertIn(worker._retired, process_utils._retired_supervisors)
        self.assertTrue(worker.close(30))
        self.assertNotIn(worker._retired, process_utils._retired_supervisors)

    def test_interrupted_release_leaves_the_rest_for_the_next(self) -> None:
        workers = [self._start(_return, ()) for _ in range(3)]
        for worker in workers:
            self.assertTrue(worker.wait(60))
            process = worker._process
            assert process is not None
            self.assertTrue(_wait_reapable(process.pid))  # pyrefly: ignore[bad-argument-type]
        release = process_utils.release_exited_process
        interrupts = [KeyboardInterrupt()]

        def release_then_interrupt(process: mp.process.BaseProcess) -> None:
            release(process)
            if interrupts:
                raise interrupts.pop()

        with patch.object(
            process_utils, "release_exited_process", release_then_interrupt
        ):
            # Ctrl-C inside the release of a supervisor's process object.
            with self.assertRaises(KeyboardInterrupt):
                workers[0].close()
            assert_worker_released(workers[0])
            for worker in workers[1:]:
                self.assertTrue(worker.close())
        for worker in workers:
            self.assertNotIn(worker._retired, process_utils._retired_supervisors)

    def _summary(self, outcome: process_utils.WorkerOutcome) -> tuple[object, ...]:
        return (
            outcome.state,
            outcome.exitcode,
            outcome.timed_out,
            outcome.killed,
            outcome.outlived_kill,
        )

    def test_finish_takes_a_worker_that_exits_in_time(self) -> None:
        worker = self._start(_exit_with, (7,))
        self.assertIsNone(worker.outcome)
        outcome = worker.finish(60)
        self.assertEqual(self._summary(outcome), ("exited", 7, False, False, False))
        self.assertEqual(outcome.pid, worker.pid)
        self.assertIs(worker.outcome, outcome)
        assert_worker_released(worker)
        # Asked again, either way: the outcome that was taken.
        self.assertIs(worker.finish(0), outcome)
        self.assertIs(worker.discard(), outcome)

    def test_finish_ends_a_worker_past_its_deadline(self) -> None:
        # One that goes at the SIGTERM.
        worker = self._start(_sleep, (self.ready,))
        _read_pid(self.ready)
        outcome = worker.finish(0, grace=30)
        self.assertEqual(
            self._summary(outcome),
            ("exited", -signal.SIGTERM, True, False, False),
        )
        assert_worker_released(worker)
        # One that outlives the grace of its SIGTERM.
        with patch.object(SupervisedWorker, "terminate"):
            worker = self._start(_sleep, (f"{self.ready}.kill",))
            _read_pid(f"{self.ready}.kill")
            outcome = worker.finish(0, grace=0.2)
        self.assertEqual(
            self._summary(outcome),
            ("exited", -signal.SIGKILL, True, True, False),
        )
        assert_worker_released(worker)

    def test_finish_goes_on_without_a_worker_that_outlives_its_kill(self) -> None:
        # Stuck where no signal reaches it. The waits are the module's,
        # read at the call.
        with (
            patch.object(SupervisedWorker, "terminate"),
            patch.object(SupervisedWorker, "kill"),
            patch.object(process_utils, "TERM_GRACE_SECONDS", 0.1),
            patch.object(process_utils, "KILL_WAIT_SECONDS", 0.2),
        ):
            worker = self._start(_sleep, (self.ready,))
            pid = _read_pid(self.ready)
            self.addCleanup(_kill, pid)
            outcome = worker.finish(0)
        self.assertEqual(self._summary(outcome), ("running", None, True, True, True))
        self.assertEqual(outcome.pid, pid)
        assert_worker_released(worker)
        # Its supervisor kills it once the worker is let go of.
        self.assertTrue(_wait_gone(pid))

    def test_finish_tells_of_a_worker_that_was_not_started_or_was_lost(self) -> None:
        error = OSError(errno.EAGAIN, "Resource temporarily unavailable")
        with patch.object(process_utils, "_fork_worker", side_effect=error):
            worker = self._start(_return, ())
        outcome = worker.finish(60)
        self.assertEqual(
            self._summary(outcome), ("not_started", None, False, False, False)
        )
        self.assertIn("Resource temporarily unavailable", outcome.start_error or "")
        self.assertTrue(outcome.start_refused)
        # One that was made and never started.
        never_started = SupervisedWorker("fork", _return, ())
        self.assertEqual(never_started.finish(0).state, "not_started")
        self.assertEqual(SupervisedWorker("fork", _return, ()).discard().killed, False)
        # One whose supervisor was killed from outside.
        worker = self._start(_sleep, (self.ready,))
        pid = _read_pid(self.ready)
        self.addCleanup(_kill, pid)
        process = worker._process
        assert process is not None
        process.kill()
        outcome = worker.finish(60)
        self.assertEqual(self._summary(outcome), ("lost", None, False, False, False))
        assert_worker_released(worker)

    def test_interrupted_finish_keeps_what_it_did(self) -> None:
        # Ctrl-C in the wait that follows the SIGKILL of a worker past its
        # deadline: the call that follows, of either kind, waits for the
        # killed worker and tells of the timeout.
        wait = SupervisedWorker.wait
        for again in ("finish", "discard"):
            with self.subTest(again=again):
                ready = f"{self.ready}.{again}"
                waits: list[float] = []

                def interrupted(
                    worker: SupervisedWorker,
                    timeout: float = 0.0,
                    waits: list[float] = waits,
                ) -> bool:
                    waits.append(timeout)
                    # (the deadline's, the grace's, the kill's)
                    if len(waits) == 3:
                        raise KeyboardInterrupt
                    return wait(worker, timeout)

                worker = self._start(_sleep, (ready,))
                _read_pid(ready)
                with (
                    patch.object(SupervisedWorker, "terminate"),
                    patch.object(SupervisedWorker, "wait", interrupted),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    worker.finish(0, grace=0.1)
                self.assertIsNone(worker.outcome)
                self.assertIsNotNone(worker._connection)
                outcome = worker.finish(60) if again == "finish" else worker.discard()
                self.assertEqual(
                    self._summary(outcome),
                    ("exited", -signal.SIGKILL, True, True, False),
                )
                assert_worker_released(worker)

    def test_discard_kills_a_batch_under_one_deadline(self) -> None:
        worker = self._start(_sleep, (self.ready,))
        _read_pid(self.ready)
        outcome = worker.discard()
        self.assertEqual(
            self._summary(outcome),
            ("exited", -signal.SIGKILL, False, True, False),
        )
        assert_worker_released(worker)
        # Workers that SIGKILL does not end: a wait for the batch, not one
        # for each.
        with patch.object(SupervisedWorker, "kill"):
            workers = [self._start(_sleep, (f"{self.ready}.{i}",)) for i in range(3)]
            pids = [_read_pid(f"{self.ready}.{i}") for i in range(3)]
            for pid in pids:
                self.addCleanup(_kill, pid)
            before = time.monotonic()
            deadline = before + 1.0
            outcomes = [worker.discard(deadline) for worker in workers]
            self.assertLess(time.monotonic() - before, 2.5)
        for outcome in outcomes:
            self.assertEqual(
                self._summary(outcome), ("running", None, False, True, True)
            )
        for pid in pids:
            self.assertTrue(_wait_gone(pid))
        self.assertTrue(process_utils.release_retired_supervisors())

    def test_interrupted_discard_lets_go_of_the_worker(self) -> None:
        # No other call may follow: Ctrl-C in the wait for the killed
        # worker leaves nothing open, and reports no worker that outlived
        # its kill.
        worker = self._start(_sleep, (self.ready,))
        pid = _read_pid(self.ready)
        with (
            patch.object(SupervisedWorker, "wait", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            worker.discard()
        assert_worker_released(worker)
        outcome = worker.outcome
        assert outcome is not None
        self.assertEqual(self._summary(outcome), ("running", None, False, True, False))
        self.assertIs(worker.discard(), outcome)
        self.assertTrue(_wait_gone(pid))
        self.assertTrue(process_utils.release_retired_supervisors(30))

    def test_worker_that_cannot_be_forked(self) -> None:
        error = OSError(errno.EAGAIN, "Resource temporarily unavailable")
        with patch.object(process_utils, "_fork_worker", side_effect=error):
            worker = self._start(_return, ())
        self.assertTrue(worker.wait(60))
        self.assertEqual((worker.state, worker.exitcode), ("not_started", None))
        self.assertIn("Resource temporarily unavailable", worker.start_error or "")
        # (the system's refusal, as opposed to another error of the start)
        self.assertTrue(worker.start_refused)
        self.assertTrue(worker.close(30))

    def test_supervisor_that_cannot_be_started(self) -> None:
        connections = len(process_utils._worker_connections)
        with (
            patch.object(
                process_utils, "start_without_collection", side_effect=OSError("no")
            ),
            self.assertRaises(OSError),
        ):
            _started("fork", _return, ())
        self.assertEqual(len(process_utils._worker_connections), connections)
        self.assertEqual(process_utils._supervisor_connections, {})

    def test_start_interrupted_before_the_supervisor_lists_nothing(self) -> None:
        # Ctrl-C, or the system's refusal, at any point of a start at
        # which a connection may be open: every end that was listed is
        # closed and unlisted.
        listed = set(process_utils._worker_connections)
        for where, name, error in (
            # (between the listing of this process's end and of the
            # supervisor's, which asks for the launching thread)
            (threading, "get_ident", KeyboardInterrupt()),
            (process_utils, "_sending_socket", KeyboardInterrupt()),
            (process_utils, "_sending_socket", OSError(errno.EMFILE, "none")),
        ):
            with (
                self.subTest(name=name, error=error),
                patch.object(where, name, side_effect=error),
                self.assertRaises(type(error)),
            ):
                _started("fork", _return, ())
            self.assertEqual(process_utils._worker_connections, listed)
            self.assertEqual(process_utils._supervisor_connections, {})
        self.assertTrue(process_utils.release_retired_supervisors(30))

    def test_worker_is_started_after_it_was_made(self) -> None:
        # The caller has stored its worker before the start: Ctrl-C can
        # be raised as soon as a call returns, before the caller has what
        # was returned.
        listed = set(process_utils._worker_connections)
        worker = SupervisedWorker("fork", _exit_with, (7,))
        self.addCleanup(worker.close)
        self.assertEqual(process_utils._worker_connections, listed)
        self.assertEqual(worker.state, "not_started")
        # Nothing to signal, to wait for or to release.
        worker.kill()
        self.assertTrue(worker.stop(60))
        never_started = SupervisedWorker("fork", _exit_with, (7,))
        self.assertTrue(never_started.close())
        worker.start()
        self.assertEqual(worker.state, "running")
        self.assertTrue(worker.wait(60))
        self.assertEqual((worker.state, worker.exitcode), ("exited", 7))
        self.assertTrue(worker.close(30))

    def test_worker_whose_start_was_interrupted_holds_nothing(self) -> None:
        # At the end of a start, with the supervisor running: the caller
        # has the worker, which is closed as one that was never started.
        listed = set(process_utils._worker_connections)
        started: list[mp.process.BaseProcess] = []
        worker = SupervisedWorker("fork", _sleep, (self.ready,))
        start_without_collection = process_utils.start_without_collection

        def start_then_interrupt(process: mp.process.BaseProcess) -> None:
            start_without_collection(process)
            started.append(process)
            raise KeyboardInterrupt

        with (
            patch.object(
                process_utils, "start_without_collection", start_then_interrupt
            ),
            self.assertRaises(KeyboardInterrupt),
        ):
            worker.start()
        self.assertEqual(worker.state, "not_started")
        self.assertEqual(worker.start_error, "KeyboardInterrupt")
        self.assertTrue(worker.wait())
        assert_worker_released(worker)
        self.assertEqual(process_utils._worker_connections, listed)
        # The caller has nothing to close even if the supervisor has
        # not exited yet. The retirement list still has to reap it.
        with patch.object(process_utils, "process_exited", return_value=False):
            self.assertTrue(worker.close())
        self.assertIsNone(worker._retired)
        (supervisor,) = started
        (retired,) = (
            entry
            for entry in process_utils._retired_supervisors
            if entry.process is supervisor
        )
        self.assertTrue(process_utils.release_retired_supervisors(30))
        self.assertTrue(retired.released)

    def test_arguments_are_read_before_a_connection_is_open(self) -> None:
        # The caller's iterator may fork: in the launching thread, a child
        # would keep the supervisor's end of a connection that is listed.
        seen: list[tuple[int, int]] = []
        ready = self.ready

        class Arguments:
            def __iter__(self) -> object:
                seen.append(
                    (
                        len(process_utils._supervisor_connections),
                        len(process_utils._worker_connections),
                    )
                )
                return iter((ready,))

        listed = len(process_utils._worker_connections)
        worker = self._start(_sleep, Arguments())
        _read_pid(self.ready)
        self.assertEqual(seen, [(0, listed)])
        self.assertTrue(worker.close(30))

    def test_spawned_worker_keeps_what_its_main_module_set(self) -> None:
        # The supervisor's changes are undone in a spawned worker (SIGTERM,
        # which it held across the start, and a SIGCHLD that the searching
        # process ignored), not what the import of the main module did
        # after them: the signals it blocked, and its SIGCHLD handler.
        blocked = sorted(
            {int(sig) for sig in signal.pthread_sigmask(signal.SIG_BLOCK, [])}
            | {int(signal.SIGUSR1)}
        )
        for handles_sigchld, disposition in (
            (True, repr(_note_child)),
            (False, repr(signal.SIG_IGN)),
        ):
            with self.subTest(handles_sigchld=handles_sigchld):
                path = f"{self.ready}.{handles_sigchld}"
                process = mp.get_context("fork").Process(
                    target=_run_as_a_spawned_worker, args=(path, handles_sigchld)
                )
                process.start()
                process.join(60)
                self.assertEqual(process.exitcode, 0)
                self.assertEqual(
                    pathlib.Path(path).read_text(), f"{blocked} {disposition}"
                )

    def test_supervisor_killed_from_outside_loses_the_worker(self) -> None:
        worker = self._start(_sleep, (self.ready,))
        pid = _read_pid(self.ready)
        self.addCleanup(_kill, pid)
        process = worker._process
        assert process is not None
        process.kill()
        self.assertTrue(worker.wait(60))
        self.assertEqual((worker.state, worker.exitcode), ("lost", None))
        # (Linux: the system kills the worker with its supervisor)
        self.assertTrue(_wait_gone(pid))
        self.assertTrue(worker.close(30))

    def test_terminated_supervisor_kills_its_worker(self) -> None:
        # ``multiprocessing`` terminates daemons when the interpreter exits.
        worker = self._start(_sleep, (self.ready,))
        pid = _read_pid(self.ready)
        self.addCleanup(_kill, pid)
        process = worker._process
        assert process is not None
        process.terminate()
        self.assertTrue(_wait_gone(pid))
        self.assertTrue(worker.wait(60))
        self.assertEqual(worker.state, "lost")

    def test_interrupted_supervisor_kills_what_its_worker_started(self) -> None:
        # SIGINT raises no ``KeyboardInterrupt`` that could end the
        # supervisor's way out before the kill of the worker's group.
        worker = self._start(_sleep_beside_a_deaf_sleeper, (self.ready,))
        sleeper = _read_pid(self.ready)
        self.addCleanup(_kill, sleeper)
        process = worker._process
        assert process is not None
        os.kill(process.pid, signal.SIGINT)  # pyrefly: ignore[bad-argument-type]
        self.assertTrue(_wait_gone(sleeper))
        self.assertTrue(worker.wait(60))
        self.assertEqual(worker.state, "lost")

    def test_forked_worker_keeps_the_owners_resource_tracker(self) -> None:
        # Python closes the tracker's descriptor in the child of a fork that
        # ``multiprocessing`` did not make (gh-146313): a worker would start
        # a tracker of its own, in the group that its supervisor kills.
        # (a pipe stands for the tracker's: starting one takes an
        # interpreter, and nothing here registers a resource)
        read, write = os.pipe()
        self.addCleanup(os.close, read)
        self.addCleanup(os.close, write)
        with patch.object(resource_tracker._resource_tracker, "_fd", write):  # pyrefly: ignore[missing-attribute]
            worker = self._start(_report_resource_tracker, (self.ready,))
            self.assertTrue(worker.wait(60))
        self.assertEqual(pathlib.Path(self.ready).read_text(), "True")

    def test_kill_reaches_a_child_before_the_group_it_may_yet_form(self) -> None:
        # A spawned worker forms its group when its target is about to run:
        # killed first, it forms none after a signal that found no group.
        sent: list[str] = []
        with (
            patch.object(os, "kill", lambda pid, sig: sent.append("child")),
            patch.object(os, "killpg", lambda pid, sig: sent.append("group")),
        ):
            process_utils._signal_unreaped_group(1 << 30, signal.SIGKILL)
        self.assertEqual(sent, ["child", "group"])

    @pytest.mark.slow
    def test_spawned_worker_is_a_fresh_interpreter(self) -> None:
        # As ``multiprocessing``'s spawn start method gives one: it holds
        # nothing of this process (a device that this process, or the main
        # module's import, initialized), where a forked worker has all of it.
        global _SET_IN_OWNER
        _SET_IN_OWNER = True
        self.addCleanup(globals().__setitem__, "_SET_IN_OWNER", False)
        # Its default start method is the one it was started with, as for
        # a child that this process spawns, not the forked supervisor's.
        for mode, inherited in (("fork", "True fork"), ("spawn", "False spawn")):
            path = f"{self.ready}.{mode}"
            worker = _started(mode, _report_owner_state, (path,))  # pyrefly: ignore[bad-argument-type]
            self.addCleanup(worker.close)
            self.assertTrue(worker.wait(120))
            self.assertEqual(worker.exitcode, 0)
            self.assertEqual(pathlib.Path(path).read_text(), inherited)
            self.assertTrue(worker.close(30))

    @pytest.mark.slow
    def test_spawned_worker_is_handed_the_owners_start_method(self) -> None:
        # ``multiprocessing`` hands a spawned child its parent's default
        # start method, which the child has while it imports the main
        # module: the searching process's, not the ``fork`` of the forked
        # supervisor between them.
        self.addCleanup(
            mp.set_start_method, mp.get_start_method(allow_none=True), force=True
        )
        mp.set_start_method("forkserver", force=True)
        seen = f"{self.ready}.method"
        start = mp.context.SpawnProcess.start

        def record_then_start(process: mp.context.SpawnProcess) -> None:
            pathlib.Path(seen).write_text(str(mp.get_start_method(allow_none=True)))
            start(process)

        with patch.object(mp.context.SpawnProcess, "start", record_then_start):
            worker = _started("spawn", _exit_with, (0,))
        self.addCleanup(worker.close)
        self.assertTrue(worker.wait(120))
        self.assertEqual(worker.exitcode, 0)
        self.assertEqual(pathlib.Path(seen).read_text(), "forkserver")
        self.assertTrue(worker.close(30))

    @pytest.mark.slow
    def test_spawned_worker_that_cannot_be_started(self) -> None:
        # (a local function does not pickle)
        worker = _started("spawn", lambda: None, ())
        self.addCleanup(worker.close)
        self.assertTrue(worker.wait(120))
        self.assertEqual(worker.state, "not_started")
        self.assertIn("local object", worker.start_error or "")
        # (not the system's refusal of a process)
        self.assertFalse(worker.start_refused)
        self.assertTrue(worker.close(30))
        # Nor is an ``OSError`` that is not about room for a process, as
        # one from pickling the arguments.
        worker = _started("spawn", _exit_with, (_ReducesToAnOsError(),))
        self.addCleanup(worker.close)
        self.assertTrue(worker.wait(120))
        self.assertEqual(worker.state, "not_started")
        self.assertIn("FileNotFoundError", worker.start_error or "")
        self.assertFalse(worker.start_refused)
        self.assertTrue(worker.close(30))
        # An error whose text cannot be encoded is told all the same.
        worker = _started("spawn", _exit_with, (_ReducesToAnErrorWithoutText(),))
        self.addCleanup(worker.close)
        self.assertTrue(worker.wait(120))
        self.assertEqual(worker.state, "not_started")
        self.assertIn("ValueError", worker.start_error or "")
        self.assertTrue(worker.close(30))

    def test_spawned_worker_of_a_main_module_without_its_guard(self) -> None:
        # A worker's interpreter that imports a main module without the
        # ``__main__`` guard reaches the start of a worker again:
        # ``multiprocessing``'s error for that, from this process and
        # before a supervisor is forked that would no longer know.
        current = mp.current_process()
        connections = len(process_utils._worker_connections)
        with (
            patch.object(current, "_inheriting", True, create=True),
            patch.object(process_utils, "start_without_collection") as start,
            self.assertRaisesRegex(RuntimeError, "bootstrapping phase"),
        ):
            _started("spawn", _exit_with, (0,))
        start.assert_not_called()
        self.assertEqual(len(process_utils._worker_connections), connections)

    def test_interrupted_close_of_the_connection_can_be_made_again(self) -> None:
        worker = self._start(_sleep, (self.ready,))
        pid = _read_pid(self.ready)
        connection = worker._connection
        assert connection is not None
        # Ctrl-C before the connection is closed.
        with (
            patch.object(type(connection), "close", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            worker.close()
        self.assertIs(worker._connection, connection)
        self.assertFalse(connection.closed)
        # (still listed: a fork before the close is made again closes
        # the open end in its child)
        self.assertIn(connection, process_utils._worker_connections)
        worker.close()
        self.assertTrue(connection.closed)
        self.assertNotIn(connection, process_utils._worker_connections)
        self.assertTrue(_wait_gone(pid))
        self.assertTrue(worker.close(30))

    def test_interrupt_at_the_end_of_a_start_leaves_no_worker(self) -> None:
        # Ctrl-C once the supervisor runs, before the caller has its
        # worker: nothing could close what the start left open.
        owner = os.getpid()
        close = mp_connection.Connection.close
        interrupted: list[object] = []

        def interrupt_once(connection: mp_connection.Connection) -> None:
            # (the supervisor inherits the patch)
            if os.getpid() == owner and not interrupted:
                interrupted.append(connection)
                # Once the worker runs.
                _read_pid(self.ready)
                raise KeyboardInterrupt
            close(connection)

        listed = set(process_utils._worker_connections)
        with (
            patch.object(mp_connection.Connection, "close", interrupt_once),
            self.assertRaises(KeyboardInterrupt),
        ):
            _started("fork", _sleep, (self.ready,))
        self.assertEqual(process_utils._worker_connections, listed)
        self.assertEqual(process_utils._supervisor_connections, {})
        self.assertTrue(interrupted[0].closed)  # pyrefly: ignore[missing-attribute]
        pid = _read_pid(self.ready)
        self.addCleanup(_kill, pid)
        self.assertTrue(_wait_gone(pid))
        # Its supervisor, which ends once it has killed the worker, is
        # released as one that was let go.
        self.assertTrue(process_utils.release_retired_supervisors(30))
        self.assertEqual(process_utils._worker_connections, listed)

    def test_supervisors_let_go_are_released_within_a_wait(self) -> None:
        workers = [self._start(_sleep, (f"{self.ready}.{i}",)) for i in range(3)]
        for i, worker in enumerate(workers):
            _read_pid(f"{self.ready}.{i}")
            worker.close()
        self.assertTrue(process_utils.release_retired_supervisors(30))
        self.assertEqual(process_utils._retired_supervisors, [])
        for worker in workers:
            self.assertTrue(worker.close())

    def test_wait_for_supervisors_says_when_one_was_not_released(self) -> None:
        worker = self._start(_sleep, (self.ready,))
        pid = _read_pid(self.ready)
        self.addCleanup(_kill, pid)
        process = worker._process
        assert process is not None
        # (reaped as well: the dropped object is this test's)
        self.addCleanup(process.join)
        self.addCleanup(process.kill)
        os.kill(process.pid, signal.SIGSTOP)  # pyrefly: ignore[bad-argument-type]
        # Listed still when the wait ends, and dropped during a wait.
        self.assertFalse(worker.close())
        self.assertFalse(process_utils.release_retired_supervisors(0.2))
        self.assertIn(worker._retired, process_utils._retired_supervisors)
        assert worker._retired is not None
        worker._retired.deadline = time.monotonic()
        self.assertFalse(process_utils.release_retired_supervisors(5))
        self.assertTrue(worker._retired.dropped)

    def test_close_ends_a_spawn_whose_start_never_returns(self) -> None:
        # The start blocks for good in its write to an interpreter that
        # died, where Python keeps its own read end of the pipe open: the
        # supervisor reads the connection meanwhile, and at the close it
        # kills the interpreter and exits.
        with (
            patch.object(
                process_utils, "_spawn_worker", _spawn_that_never_returns(self.ready)
            ),
            # (no interpreter for a tracker that nothing here reports to)
            patch.object(resource_tracker, "ensure_running"),
        ):
            worker = _started("spawn", _return, ())
        self.addCleanup(worker.close)
        interpreter = _read_pid(self.ready)
        self.addCleanup(_kill, interpreter)
        self.assertFalse(worker.wait(0.2))
        self.assertEqual((worker.state, worker.pid), ("running", None))
        worker.close()
        self.assertTrue(_wait_gone(interpreter))
        self.assertTrue(worker.close(30))

    def test_spawn_without_room_for_its_thread_is_refused(self) -> None:
        # The supervisor starts a spawn in a thread: no room for one is the
        # system's refusal, as no room for the interpreter is.
        owner = os.getpid()
        start = threading.Thread.start

        def no_thread(thread: threading.Thread) -> None:
            # (in the supervisor, which inherits the patch)
            if os.getpid() != owner:
                raise RuntimeError("can't start new thread")
            start(thread)

        with (
            patch.object(threading.Thread, "start", no_thread),
            patch.object(resource_tracker, "ensure_running"),
        ):
            worker = _started("spawn", _return, ())
        self.addCleanup(worker.close)
        self.assertTrue(worker.wait(60))
        self.assertEqual(worker.state, "not_started")
        self.assertTrue(worker.start_refused)
        self.assertIn("can't start new thread", worker.start_error or "")
        self.assertTrue(worker.close(30))

    def test_group_finishes_workers_and_closes_the_rest(self) -> None:
        group = WorkerGroup()
        first = group.start("fork", _exit_with, (3,))
        outcome = group.finish(first, 60)
        self.assertEqual((outcome.state, outcome.exitcode), ("exited", 3))
        assert_worker_released(first)
        self.assertEqual(group._workers, [])
        # Workers that SIGKILL does not end: one wait for what is left.
        with (
            patch.object(SupervisedWorker, "kill"),
            patch.object(process_utils, "KILL_WAIT_SECONDS", 1.0),
        ):
            workers = [
                group.start("fork", _sleep, (f"{self.ready}.{i}",)) for i in range(3)
            ]
            pids = [_read_pid(f"{self.ready}.{i}") for i in range(3)]
            for pid in pids:
                self.addCleanup(_kill, pid)
            group.wait_any(0.05)
            self.assertEqual(group.running(), 3)
            release_retired = process_utils.release_retired_supervisors

            def release_after_discard() -> bool:
                self.assertEqual(group._workers, [])
                return release_retired()

            with patch.object(
                process_utils,
                "release_retired_supervisors",
                side_effect=release_after_discard,
            ) as release:
                before = time.monotonic()
                group.close()
                self.assertLess(time.monotonic() - before, 2.5)
                release.assert_called_once_with()
        self.assertEqual(group._workers, [])
        for worker in workers:
            assert worker.outcome is not None
            self.assertTrue(worker.outcome.outlived_kill)
            assert_worker_released(worker)
        for pid in pids:
            self.assertTrue(_wait_gone(pid))
        # close() bounds the final wait. A supervisor can still be
        # reaping its worker when that worker is already gone.
        self.assertTrue(process_utils.release_retired_supervisors(30))
        self.assertEqual(process_utils._retired_supervisors, [])
        for worker in workers:
            self.assertTrue(worker.close())

    def test_group_waits_for_news_of_any_worker(self) -> None:
        group = WorkerGroup()
        self.addCleanup(group.close)
        group.start("fork", _sleep, (self.ready,))
        quick = group.start("fork", _exit_with, (0,))
        before = time.monotonic()
        while not quick.wait():
            group.wait_any(60)
        self.assertLess(time.monotonic() - before, 30)

    def test_group_returns_a_failed_start_as_a_worker_not_started(self) -> None:
        group = WorkerGroup()
        error = OSError(errno.EAGAIN, "Resource temporarily unavailable")
        with patch.object(process_utils, "start_without_collection", side_effect=error):
            worker = group.start("fork", _return, ())
        self.assertEqual(worker.state, "not_started")
        assert worker.start_error is not None
        self.assertIn("temporarily unavailable", worker.start_error)
        # (the system's refusal, as when the supervisor is refused its fork)
        self.assertTrue(worker.start_refused)
        self.assertEqual(group.running(), 0)
        self.assertEqual(group._workers, [])
        assert_worker_released(worker)
        # A signal handler's exception raised as the start returns: the
        # worker that runs is let go of.
        start = SupervisedWorker.start

        def start_then_raise(worker: SupervisedWorker) -> None:
            start(worker)
            raise TimeoutError("the caller's time limit")

        with patch.object(SupervisedWorker, "start", start_then_raise):
            worker = group.start("fork", _sleep, (self.ready,))
        self.assertEqual(worker.state, "not_started")
        self.assertEqual(worker.start_error, "TimeoutError: the caller's time limit")
        self.assertFalse(worker.start_refused)
        self.assertEqual(group._workers, [])
        assert_worker_released(worker)
        # (ended with its supervisor, maybe before it had run)
        assert worker._retired is not None
        self.assertTrue(process_utils.release_retired_supervisors(30))
        self.assertTrue(worker._retired.released)

    def test_group_closed_under_interrupts_lets_go_of_every_worker(self) -> None:
        # Ctrl-C as a start returns: the caller has no worker, the group
        # has. Then Ctrl-C in the release of the first worker, inside the
        # only close: the others are let go of, and the first in a second
        # pass, before the interrupt is raised.
        group = WorkerGroup()
        start = SupervisedWorker.start
        close = SupervisedWorker.close
        made: list[SupervisedWorker] = []
        interrupts = [KeyboardInterrupt()]

        def start_then_interrupt(worker: SupervisedWorker) -> None:
            made.append(worker)
            start(worker)
            raise KeyboardInterrupt

        def interrupted_close(worker: SupervisedWorker, timeout: float = 0.0) -> bool:
            if interrupts and worker is made[0]:
                raise interrupts.pop()
            return close(worker, timeout)

        with (
            patch.object(SupervisedWorker, "start", start_then_interrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            group.start("fork", _sleep, (self.ready,))
        made.append(group.start("fork", _sleep, (self.ready + ".2",)))
        pids = [_read_pid(self.ready), _read_pid(self.ready + ".2")]
        for pid in pids:
            self.addCleanup(_kill, pid)
        with (
            patch.object(SupervisedWorker, "close", interrupted_close),
            self.assertRaises(KeyboardInterrupt),
        ):
            group.close()
        self.assertEqual(group._workers, [])
        for worker in made:
            assert worker.outcome is not None
            self.assertEqual(worker.outcome.exitcode, -signal.SIGKILL)
            assert_worker_released(worker)
        for pid in pids:
            self.assertTrue(_wait_gone(pid))
        self.assertTrue(process_utils.release_retired_supervisors(30))

    @pytest.mark.slow
    def test_request_during_a_spawns_start_is_answered_after_it(self) -> None:
        go = self.ready + ".go"
        with patch.object(process_utils, "_spawn_worker", _spawn_once_there_is(go)):
            worker = _started("spawn", _sleep, (self.ready,))
        self.addCleanup(worker.close)
        worker.terminate()
        # (read by the supervisor, which waits for nothing else, before
        # the start goes on)
        time.sleep(0.5)
        self.assertFalse(worker.wait(0))
        pathlib.Path(go).write_text("")
        self.assertTrue(worker.wait(120))
        self.assertEqual((worker.state, worker.exitcode), ("exited", -signal.SIGTERM))
        self.assertTrue(worker.close(30))

    @pytest.mark.slow
    def test_spawned_worker(self) -> None:
        worker = _started("spawn", _exit_with, (4,))
        self.addCleanup(worker.close)
        self.assertTrue(worker.wait(120))
        self.assertEqual(worker.exitcode, 4)
        self.assertTrue(worker.close(30))
        worker = _started("spawn", _sleep_beside_a_deaf_sleeper, (self.ready,))
        self.addCleanup(worker.close)
        sleeper = _read_pid(self.ready, 120)
        self.addCleanup(_kill, sleeper)
        self.assertTrue(worker.stop(30))
        self.assertEqual(worker.exitcode, -signal.SIGTERM)
        self.assertTrue(_wait_gone(sleeper))
