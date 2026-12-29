from __future__ import annotations

import atexit
import contextlib
import ctypes
import dataclasses
import errno
import functools
import gc
import marshal
import multiprocessing as mp
from multiprocessing import connection as mp_connection
from multiprocessing import reduction
from multiprocessing import resource_tracker
from multiprocessing import spawn as mp_spawn
from multiprocessing import util as mp_util
import os
import select
import signal
import socket
import struct
import sys
import tempfile
import threading
import time
import traceback
from typing import TYPE_CHECKING
from typing import Literal
import warnings

if os.name == "posix":
    from multiprocessing import popen_spawn_posix

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence
    from multiprocessing.connection import Connection
    from multiprocessing.synchronize import Semaphore
    from typing import BinaryIO


def start_isolated_process_group() -> None:
    """Keep compiler grandchildren killable when their worker times out."""
    try:
        os.setsid()
    except OSError:
        # Try a separate group in the existing session when setsid fails.
        # The parent uses the worker's group to cancel its descendants.
        if os.getpgrp() != os.getpid():
            with contextlib.suppress(OSError):
                os.setpgid(0, 0)


# Serializes start_without_collection: the collection setting is
# process-wide, and a start overlapping another's could save it off and fork
# after the other turned it back on.
_start_without_collection_lock = threading.Lock()
_start_condition = threading.Condition(_start_without_collection_lock)
# While a start is in progress: the starting thread and the collection
# setting it saved.
_start_in_progress: tuple[int, bool] | None = None


def start_without_collection(process: mp.process.BaseProcess) -> None:
    """``process.start()``, with automatic garbage collection off for a
    fork-context process.

    A forked worker inherits the setting, so it cannot collect before its
    target calls :func:`isolate_forked_worker`. A spawned process starts a
    fresh interpreter, so it starts as usual.
    """
    if sys.platform == "win32" or not isinstance(process, mp.context.ForkProcess):
        process.start()
        return
    with pause_collection_for_fork():
        process.start()


@contextlib.contextmanager
def pause_collection_for_fork(*, deadline: float | None = None) -> Iterator[bool]:
    """Keep GC off across the fork, including earlier child hooks.

    A benchmark start runs on another thread. Its caller owns the pause
    and can end it on timeout even if a before-fork hook is still blocked.
    A supervisor that forks after abandonment also disables GC in its
    own child hook.
    """
    global _start_in_progress
    # Enter the native lock directly. An interrupt in the Python
    # wrapper Condition.__enter__ can strand its underlying lock.
    lock = _start_without_collection_lock
    condition = _start_condition
    current = None
    try:
        with lock:
            timeout = (
                None if deadline is None else max(0.0, deadline - time.monotonic())
            )
            if condition.wait_for(lambda: _start_in_progress is None, timeout):
                # The job supervisor identifies itself in the child hook.
                starter = threading.get_ident() if deadline is None else -1
                current = (starter, gc.isenabled())
                _start_in_progress = current
                gc.disable()
        yield current is not None
    finally:
        if current is not None:
            with lock:
                if _start_in_progress is current:
                    if current[1]:
                        gc.enable()
                    _start_in_progress = None
                    condition.notify_all()


# The connections of the supervised workers (``SupervisedWorker``) that a
# fork of this process must not carry along: this process's ends for as
# long as their workers live, and the supervisors' ends while their
# launches are in flight, by the launching thread. A copy of either in
# another process keeps the end open after its owner closed it or died,
# and the other side then never reads the end of the stream, which is how
# each side learns that the other has gone.
_worker_connections: set[Connection | socket.socket] = set()
_supervisor_connections: dict[Connection, int] = {}
# Held while a connection is made and listed, and while one is taken off
# the lists and closed; and by a thread that forks, across its fork, so no
# child is forked while a connection is open and not on the lists. (An
# ``RLock``: released only by the thread that holds it.)
_worker_connections_lock = threading.RLock()
# The job supervisor closes even unlisted descriptors in
# _close_application_files. Its launcher must not hold the lock across
# other libraries' fork hooks: after a start timeout that would block
# shutdown of every other worker. Other threads still need the lock.
_supervisor_fork = threading.local()


@contextlib.contextmanager
def worker_pipe() -> Iterator[tuple[Connection, Connection]]:
    """Make a direct job pipe across a supervised spawn.

    A fork must not keep either end open. Only the supervisor launching
    this worker inherits the child end, for transfer to the new interpreter.
    On success the caller owns the parent end until close_worker_pipe.
    """
    parent = child = None
    try:
        try:
            with _worker_connections_lock:
                parent, child = mp.get_context("spawn").Pipe(duplex=True)
                if os.name == "posix":
                    _worker_connections.add(parent)
                    # Only the thread that actually starts the supervisor
                    # may pass this descriptor through its fork.
                    _supervisor_connections[child] = -1
            yield parent, child
        finally:
            if child is not None:
                with _worker_connections_lock:
                    _supervisor_connections.pop(child, None)
                    child.close()
    except BaseException:
        if parent is not None:
            close_worker_pipe(parent)
        raise


def close_worker_pipe(connection: Connection) -> None:
    with _worker_connections_lock:
        connection.close()
        _worker_connections.discard(connection)


class _RetiredSupervisor:
    """A supervisor that was let go (``SupervisedWorker.close``), with the
    time by which it should have exited: listed until its process object
    is ``released``, or is ``dropped`` at that time."""

    def __init__(
        self,
        process: mp.process.BaseProcess,
        deadline: float,
    ) -> None:
        # (until it is released or dropped: the last reference may be the
        # one that frees its descriptors)
        self.process: mp.process.BaseProcess | None = process
        self.deadline = deadline
        self.released = False
        self.dropped = False


# Released by ``_release_retired_supervisors``, which holds the lock for
# its whole pass: what is not listed has been released or dropped.
_retired_supervisors: list[_RetiredSupervisor] = []
_retired_supervisors_lock = threading.RLock()


def _close_inherited_worker_connections() -> None:
    """After any fork, in the child: close its copies of the workers'
    connections. The supervisor that this thread is launching keeps its own
    end."""
    global _worker_connections_lock, _retired_supervisors_lock
    # (held by the forking thread, and maybe by another thread's release)
    _worker_connections_lock = threading.RLock()
    _retired_supervisors_lock = threading.RLock()
    thread = threading.get_ident()
    for connection in list(_worker_connections):
        with contextlib.suppress(OSError):
            connection.close()
    for connection, launcher in list(_supervisor_connections.items()):
        if launcher != thread:
            with contextlib.suppress(OSError):
                connection.close()
    _worker_connections.clear()
    _supervisor_connections.clear()
    # (they are the parent's children)
    _retired_supervisors.clear()


def _close_worker_connections_at_exit() -> None:
    """When the interpreter exits with workers that were not closed: close
    this process's ends of their connections, at which their supervisors
    kill them and exit. The system closes the ends only when the process
    is gone, which is after the interpreter's finalization, and that may
    wait for these very processes: the supervisors and the workers hold
    the write end of the resource tracker's pipe, and the tracker's
    destructor waits for the tracker to read its end (for up to a second
    as of gh-146313, for good before it)."""
    with _worker_connections_lock:
        for connection in list(_worker_connections):
            with contextlib.suppress(OSError):
                connection.close()


def _reset_start_state_in_child() -> None:
    """After any fork: a child inherits the start lock and the collection
    setting as the fork found them. A fork by another thread during a start
    (a data loader's, a user's pool) would otherwise leave the child's lock
    held and its collection off for good. A worker forked by the start keeps
    collection off until :func:`isolate_forked_worker`."""
    global _start_without_collection_lock, _start_condition, _start_in_progress
    # A supervisor that forks after its start deadline can inherit
    # collection back on. Suppress it here until exec or _exit.
    job_supervisor = getattr(_supervisor_fork, "closes_files", False)
    if job_supervisor:
        gc.disable()
        _supervisor_fork.closes_files = False
    _close_inherited_worker_connections()
    _start_without_collection_lock = threading.Lock()
    _start_condition = threading.Condition(_start_without_collection_lock)
    if _start_in_progress is not None:
        starter, enabled = _start_in_progress
        _start_in_progress = None
        if not job_supervisor and enabled and starter != threading.get_ident():
            gc.enable()


def _lock_worker_connections_for_fork() -> None:
    if not getattr(_supervisor_fork, "closes_files", False):
        _worker_connections_lock.acquire()


def _unlock_worker_connections_after_fork() -> None:
    if getattr(_supervisor_fork, "closes_files", False):
        return
    # An interrupt (Ctrl-C) in the hook above does not stop the fork: this
    # thread may not hold the lock, which then refuses the release. (A
    # child forked that way may carry a connection that was open and not
    # yet listed.)
    with contextlib.suppress(RuntimeError):
        _worker_connections_lock.release()


if sys.platform != "win32":
    os.register_at_fork(
        before=_lock_worker_connections_for_fork,
        after_in_parent=_unlock_worker_connections_after_fork,
        after_in_child=_reset_start_state_in_child,
    )
    atexit.register(_close_worker_connections_at_exit)


def isolate_forked_worker() -> None:
    """First thing in a forked worker: detach it from the parent state it
    shares through the fork. Start the worker with
    :func:`start_without_collection` so that nothing collects before this.

    The parent's objects are frozen out of the worker's garbage collection,
    which is then turned on for the objects the worker creates. A collection
    could otherwise free a CUDA object the parent left in a garbage cycle (a
    ``torch.cuda.Event`` from benchmarking), whose destructor switches devices,
    fails with "CUDA error: initialization error" in a forked process and
    aborts the worker.

    tqdm gets a lock of the worker's own. tqdm's default write lock includes a
    ``multiprocessing`` lock, a semaphore the worker shares with the parent,
    and ``torch.fx`` takes it for every graph it interprets during code
    generation. A worker that dies holding it (an abort, or the SIGKILL of a
    timeout) never releases it, and the parent's next code generation blocks
    on it forever. The default lock's thread lock may also have been held by
    another parent thread at the fork, which leaves the worker's copy locked
    for good.
    """
    gc.freeze()
    gc.enable()
    tqdm_std = sys.modules.get("tqdm.std")
    if tqdm_std is not None:
        lock = threading.RLock()
        # The default lock class keeps its locks on the class: a default lock
        # built in the worker gets the worker's lock and no multiprocessing one.
        tqdm_std.TqdmDefaultWriteLock.th_lock = lock
        tqdm_std.TqdmDefaultWriteLock.mp_lock = None
        pending = [tqdm_std.tqdm]
        while pending:
            cls = pending.pop()
            pending.extend(cls.__subclasses__())
            # Including a subclass that set a lock of its own.
            cls.set_lock(lock)


# ``multiprocessing.process._cleanup`` (run by every ``Process.start`` and
# ``active_children``) reads ``_popen`` of the children it listed without a
# check before Python 3.12, and ``close`` sets it to None: a thread starting
# a process of its own while a child listed for it is closed here would fail
# with an AttributeError (CPython gh-104536, fixed in 3.12.0 beta 1).
_CLOSE_IS_THREAD_SAFE = sys.version_info >= (3, 12)


def release_exited_process(process: mp.process.BaseProcess) -> None:
    """Free what the process object of a joined child holds (two pipe
    descriptors), for the caller to drop its reference.

    Closed where that is safe beside other threads' process starts
    (``_CLOSE_IS_THREAD_SAFE``). On older Pythons the object is left to the
    reference count, which frees the descriptors once the caller and
    ``multiprocessing`` (whose list a joined child has left) let go of it.

    A child without an exit status is dropped as well: where the system
    reaps the child itself (SIGCHLD ignored) or other code in the process
    does (a ``waitpid`` for any child), ``multiprocessing`` never learns
    that it exited, and ``close`` refuses such an object. It is
    taken off ``multiprocessing``'s list of children (a set, private to
    CPython), which would otherwise keep it, and its descriptors, for good.
    """
    if process.exitcode is None:
        mp.process._children.discard(process)  # pyrefly: ignore[missing-attribute]
    elif _CLOSE_IS_THREAD_SAFE:
        process.close()


def process_exited(process: mp.process.BaseProcess) -> bool:
    """Whether the started child ``process`` has exited (``is_alive`` reaps
    with ``WNOHANG``).

    Where the system reaps the child itself (SIGCHLD ignored, by Python or
    by other code), or other code in the process reaps it (a ``waitpid``
    for any child), no exit status is to be had and ``is_alive`` stays true
    for good. The system is asked then: a child that is no child of this
    process to wait for has gone. The call reaps nothing, so
    ``multiprocessing`` still gets the exit status where there is one.
    (``os.waitid`` is missing on macOS before Python 3.13: there such a
    child counts as running until its deadline.)
    """
    if not process.is_alive():
        return True
    pid = process.pid
    assert pid is not None
    if not hasattr(os, "waitid"):
        return False
    try:
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return True
    return False


def signal_process_group(pid: int, sig: signal.Signals) -> bool:
    """Signal the process group that the child ``pid`` leads; whether there
    was one to signal."""
    try:
        os.killpg(pid, sig)
    except (PermissionError, ProcessLookupError):
        return False
    return True


# What a supervisor tells this process about its worker, and what it is
# told (``SupervisedWorker``): one message each, the kind in the first byte.
_STARTED = b"S"  # then the worker's pid
_EXITED = b"E"  # then its exit code
_EXITING = b"D"  # the spawned worker has closed its sentinel
# then whether the system refused the process, and why it did not start
_FAILED = b"F"
_REFUSED = b"O"
_OTHER_ERROR = b"X"
# Of a process that the system has no room for.
_REFUSAL_ERRNOS = frozenset([errno.EAGAIN, errno.ENOMEM, errno.EMFILE, errno.ENFILE])
_TERMINATE = b"T"
_KILL = b"K"
_START = b"G"  # The owner has recorded the spawned supervisor.

# Of the reason in a ``_FAILED`` message.
_START_ERROR_BYTES = 4096

_PID = struct.Struct("<q")
_EXIT_CODE = struct.Struct("<i")

# How long a supervisor that was let go is given to exit, before its
# process object is dropped unreleased.
_SUPERVISOR_EXIT_SECONDS = 10.0

# How long a supervisor waits for a worker that it killed on its way out,
# to reap it: less than the supervisor's own time, above.
_KILLED_WORKER_REAP_SECONDS = 5.0

WorkerState = Literal["running", "exited", "not_started", "lost"]

# How long a worker that passed its deadline is given to exit after SIGTERM,
# before the SIGKILL of its group (``SupervisedWorker.finish``).
TERM_GRACE_SECONDS = 10.0

# How long a worker is waited for after SIGKILL before its caller goes on
# without it (``SupervisedWorker.finish``, ``discard``).
KILL_WAIT_SECONDS = 10.0

# How long a batch of workers waits, when it ends, for the supervisors of
# the workers it let go to exit and be reaped
# (``release_retired_supervisors``).
RETIRED_SUPERVISOR_SECONDS = 1.0


@dataclasses.dataclass(frozen=True)
class WorkerOutcome:
    """What a worker was when its caller let go of it
    (``SupervisedWorker.finish``, ``discard``)."""

    state: WorkerState
    pid: int | None
    exitcode: int | None
    start_error: str | None
    start_refused: bool
    # ``finish`` found the worker running at its deadline, and ended it.
    timed_out: bool
    # SIGKILL was asked for: by ``discard``, or by ``finish`` for a worker
    # that outlived the grace of its SIGTERM.
    killed: bool
    # The worker was still ``running`` when the wait that follows a
    # SIGKILL had run its time (stuck where no signal reaches it), and was
    # let go as it was. Not set by a wait that was interrupted.
    outlived_kill: bool


def outlived_kill_warning(outcome: WorkerOutcome, name: str) -> str | None:
    """What a search says of a worker (``name``: "render worker") that was
    given up because it had not gone when the wait after its SIGKILL
    ended; None for any other worker.

    Such a worker is stuck where a signal does not reach it (the
    ``fsync`` of its result, the device driver's teardown), and no wait
    ends that: the search goes on without it. Its supervisor waits a few
    seconds more to reap it, and then exits without it. A spawn-mode
    worker whose supervisor was still starting it has no pid and was sent
    no signal yet: a request takes effect once ``multiprocessing`` has
    written the new interpreter its arguments (``_supervise``). Letting go
    of it ended the start: the supervisor kills the interpreter and
    exits."""
    if not outcome.outlived_kill:
        return None
    if outcome.pid is None:
        return (
            f"A {name} was still being started {KILL_WAIT_SECONDS:g}s after "
            "it was to be killed; the search goes on without it, and its "
            "supervisor kills it now that the worker is released"
        )
    return (
        f"{name.capitalize()} {outcome.pid} did not exit within "
        f"{KILL_WAIT_SECONDS:g}s of SIGKILL; the search goes on without it"
    )


# In a supervisor: SIGTERM was received (``multiprocessing`` terminating
# the daemons of an interpreter that exits, or anyone else), or SIGINT.
_supervisor_terminated = False


def _note_terminated(signum: int, frame: object) -> None:
    # Noted, not raised: the supervisor's way out kills the worker's group,
    # and an exception out of a handler could end that halfway. The wakeup
    # descriptor ends the supervisor's wait.
    global _supervisor_terminated
    _supervisor_terminated = True


def _ignore_signal(signum: int, frame: object) -> None:
    pass


_PR_SET_PDEATHSIG = 1
# Resolved here, not in a worker: a forked process should not load a
# library. None where there is no ``prctl`` (not Linux).
_prctl: Callable[..., int] | None = None
if sys.platform == "linux":
    with contextlib.suppress(OSError, AttributeError):
        _prctl = ctypes.CDLL(None, use_errno=True).prctl


def _die_with_supervisor(supervisor: int) -> None:
    """In a worker: have the system kill it (SIGKILL) when its supervisor,
    the process ``supervisor``, dies, however that dies. Linux only;
    elsewhere a worker outlives a supervisor that was killed from outside.
    What the worker started is not covered: no one is left then who may
    signal its group."""
    if _prctl is None:
        return
    _prctl(_PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)
    if os.getppid() != supervisor:
        # It died before the request.
        os._exit(1)


def _finish_exited_child(pid: int) -> int | None:
    """If the worker has exited, kill its group before reaping it. Only
    its supervisor waits here, so it owns the id through the last signal.
    """
    if hasattr(os, "waitid"):
        info = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if info is None:
            return None
        _signal_unreaped_group(pid, signal.SIGKILL)
        _reap_killed_child(pid, _KILLED_WORKER_REAP_SECONDS)
        return info.si_status if info.si_code == os.CLD_EXITED else -info.si_status
    if sys.platform == "darwin":
        # macOS before Python 3.13 lacks os.waitid. NOTE_EXIT observes
        # the exit without consuming it. The kernel can also reject a
        # watch on an already exited child with ESRCH.
        event = select.kevent(
            pid,
            filter=select.KQ_FILTER_PROC,
            flags=select.KQ_EV_ADD,
            fflags=select.KQ_NOTE_EXIT,
        )
        with (
            contextlib.closing(select.kqueue()) as queue,
            contextlib.suppress(ProcessLookupError),
        ):
            events = queue.control([event], 1, 0)
            if not events:
                return None
            if events[0].flags & select.KQ_EV_ERROR:
                error = events[0].data
                raise OSError(error, os.strerror(error))
        _signal_unreaped_group(pid, signal.SIGKILL)
    reaped, status = os.waitpid(pid, os.WNOHANG)
    return os.waitstatus_to_exitcode(status) if reaped else None


def _is_unreaped_child(pid: int) -> bool:
    """Whether ``pid`` is still a child of the caller: running, or exited
    and not reaped. (Without ``os.waitid`` there is no asking that does
    not reap: True, on the caller's word that it has not reaped it.)"""
    if not hasattr(os, "waitid"):
        return True
    try:
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return False
    return True


def _signal_unreaped_group(pid: int, sig: signal.Signals) -> None:
    """Signal the process group that the caller's child ``pid`` leads, or
    the child alone before it leads one. For a child that the caller, its
    only parent, has not reaped: until then both numbers are the child's."""
    if sig == signal.SIGKILL:
        # The child first. A spawned worker forms its group when its target
        # is about to run: between a signal that found no group and one to
        # the child alone it could form one and start a child, which no
        # signal would reach. A killed child forms no group and starts
        # nothing, and while it is unreaped its group, if it has one, is
        # there to signal.
        with contextlib.suppress(OSError):
            os.kill(pid, sig)
        signal_process_group(pid, sig)
    elif not signal_process_group(pid, sig):
        with contextlib.suppress(OSError):
            os.kill(pid, sig)


def _reap_killed_child(pid: int, timeout: float) -> bool:
    """Reap the caller's child ``pid``, which was sent SIGKILL, waiting up
    to ``timeout`` seconds for it to die (a process may take its time over
    that: a device driver that releases what the process held)."""
    deadline = time.monotonic() + timeout
    pause = 0.00005
    while True:
        try:
            reaped, _ = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            return True
        if reaped or time.monotonic() >= deadline:
            return bool(reaped)
        time.sleep(pause)
        pause = min(2 * pause, 0.01)


def _fork_worker() -> int:
    """``os.fork`` in a supervisor."""
    # The worker keeps the searching process's resource tracker, as a child
    # that ``multiprocessing`` forks does: Pythons with gh-146313 close the
    # tracker's descriptor in the child of any other fork, and a worker
    # that registered a resource would start a tracker of its own, in the
    # group that its supervisor kills.
    intent = getattr(resource_tracker, "_fork_intent", None)
    if intent is not None:
        intent.preserve_fd = True
    try:
        # No warning turned error after the fork: Python warns of a fork in
        # a process that it takes to have other threads.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return os.fork()
    finally:
        # (in both processes, as ``multiprocessing`` does)
        if intent is not None:
            intent.preserve_fd = False


def _run_spawned_worker(
    supervisor: int,
    held: Sequence[int],
    sigchld_ignored: bool,
    target: Callable[..., object],
    args: Sequence[object],
    monitor: Connection | None = None,
) -> None:
    """In a spawned worker, a fresh interpreter: lead a process group, take
    the signal state that a spawn by the searching process would have
    handed it, and run ``target``. That is the state the interpreter was
    started with, less what the supervisor changed for itself: the signals
    ``held`` that it blocked across the start and the launching thread had
    not, and a SIGCHLD that was ignored. What the import of the main
    module set otherwise stays: the other signals it blocked, and its
    SIGCHLD handler. (Not told apart from the supervisor's changes, and
    undone with them: an import that itself blocked one of the ``held``
    signals, or set SIGCHLD back to its default where the searching
    process ignores it.)"""
    if monitor is not None:
        # Linux ties the parent-death signal to the launching thread.
        # Wait until exec has replaced that thread and the rest of the
        # supervisor before arming it against the surviving parent.
        with monitor:
            try:
                monitor.recv_bytes()
            except EOFError:
                os._exit(1)
    _die_with_supervisor(supervisor)
    with contextlib.suppress(OSError):
        os.setpgid(0, 0)
    if sigchld_ignored and signal.getsignal(signal.SIGCHLD) == signal.SIG_DFL:
        signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, held)
    target(*args)


def _spawn_worker(
    target: Callable[..., object],
    args: Sequence[object],
    start_method: str | None,
    held: Sequence[int],
    sigchld_ignored: bool,
    monitor: Connection | None = None,
) -> mp.process.BaseProcess:
    """Start a worker in a fresh interpreter from a supervisor, as
    ``multiprocessing``'s spawn start method does from the searching
    process: the worker imports the main module and unpickles ``target``
    and ``args`` as it would there. ``start_method`` is the searching
    process's default start method, which the worker has while it imports
    the main module (``spawn`` once its target runs, either way)."""
    # (a daemon may not have ``multiprocessing`` children; nothing joins or
    # terminates the supervisor by that flag)
    mp.current_process().daemon = False
    # What ``multiprocessing`` hands the new interpreter as its default
    # start method, for the import of the main module: the searching
    # process's, not the ``fork`` that it gave this forked supervisor.
    mp.set_start_method(start_method, force=True)
    # Another thread of the searching process may have held the resource
    # tracker's lock at the supervisor's fork (Python resets it in a child
    # only in recent releases, gh-146313); no thread holds it here.
    resource_tracker._resource_tracker._lock = threading.RLock()  # pyrefly: ignore[missing-attribute]
    process = mp.get_context("spawn").Process(  # pyrefly: ignore[missing-attribute]
        target=_run_spawned_worker,
        args=(os.getpid(), held, sigchld_ignored, target, tuple(args), monitor),
        # Keep the benchmark worker's restriction on multiprocessing children.
        daemon=monitor is not None,
    )
    process.start()
    return process


def _start_spawned_worker(
    connection: Connection,
    started: list[int],
    target: Callable[..., object],
    args: Sequence[object],
    start_method: str | None,
    held: Sequence[int],
    sigchld_ignored: bool,
    *,
    monitor: Connection | None,
) -> tuple[mp.process.BaseProcess | None, list[bytes]]:
    """``_spawn_worker`` in a supervisor that goes on reading
    ``connection`` while the start lasts: the worker's process object and
    the requests that arrived meanwhile, or None when the searching
    process let go of the worker (``close``), is gone or sent ``kill`` for a
    monitored start. The pid of every
    process the start makes is added to ``started`` as soon as there is
    one: the interpreter's is the last (before it ``multiprocessing`` may
    start a resource tracker, when the inherited one has died).

    The start runs in a thread of its own, which never ends: a start can
    block for good in its write to an interpreter that died, and the
    system's parent-death signal for the worker goes by the thread that
    started it.

    When the searching process lets go, the last of ``started`` is the
    interpreter, or a resource tracker that the start made and no one
    else uses. A process that the start is making at that moment is not
    in it, and neither is one that the start makes after that, while the
    supervisor ends the tracker: the supervisor exits without killing
    either."""
    spawnv_passfds = mp_util.spawnv_passfds

    def spawn_and_note(*spawn_args: object, **spawn_kwargs: object) -> int:
        pid = spawnv_passfds(*spawn_args, **spawn_kwargs)  # pyrefly: ignore[bad-argument-type]
        started.append(pid)
        return pid

    # (this process is the supervisor alone: ``multiprocessing`` knows the
    # pid only once the write is done)
    mp_util.spawnv_passfds = spawn_and_note  # pyrefly: ignore[bad-assignment]
    outcome: list[mp.process.BaseProcess | BaseException] = []
    done_read, done_write = os.pipe()

    def start() -> None:
        try:
            outcome.append(
                _spawn_worker(
                    target, args, start_method, held, sigchld_ignored, monitor
                )
            )
        except BaseException as error:
            outcome.append(error)
        os.close(done_write)
        threading.Event().wait()

    try:
        threading.Thread(target=start, daemon=True).start()
    except RuntimeError as error:
        # No room for a thread is no room for a process: the system counts
        # both against one limit, and Python has no errno for this one.
        raise OSError(errno.EAGAIN, str(error)) from error
    requests: list[bytes] = []
    while True:
        ready = mp_connection.wait([connection, done_read])
        if done_read in ready:
            break
        try:
            requests.append(connection.recv_bytes())
            if monitor is not None and requests[-1] == _KILL:
                # An interpreter that died during the spawn write can
                # leave that write blocked indefinitely. The owner needs
                # to recover from a failed start without waiting for it.
                return None, requests
        except (EOFError, OSError):
            return None, requests
    os.close(done_read)
    (result,) = outcome
    if isinstance(result, BaseException):
        raise result
    return result, requests


def _run_worker(
    connection: Connection,
    target: Callable[..., object],
    args: Sequence[object],
    supervisor: int,
    signals: Mapping[signal.Signals, object],
    mask: Sequence[int],
) -> None:
    """In the forked worker: run ``target`` and exit as a
    ``multiprocessing`` child does, with the signal state that a fork by
    the searching process would have handed it (the handlers ``signals``
    that the supervisor replaced, and the launching thread's ``mask``)."""
    code = 1
    try:
        _die_with_supervisor(supervisor)
        # (the searching process's exit callbacks are not the worker's)
        atexit._clear()
        atexit.register(mp_util._exit_function)  # pyrefly: ignore[missing-attribute]
        with contextlib.suppress(OSError):
            os.setpgid(0, 0)
        for sig, handler in signals.items():
            # (None: a handler that was not installed from Python, which
            # the supervisor's replacement lost)
            signal.signal(sig, signal.SIG_DFL if handler is None else handler)  # pyrefly: ignore[bad-argument-type]
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        connection.close()
        target(*args)
        code = 0
    except SystemExit as e:
        if e.code is None:
            code = 0
        elif isinstance(e.code, int):
            code = e.code
        else:
            sys.stderr.write(f"{e.code}\n")
    except BaseException:
        traceback.print_exc()
    finally:
        # What a forked ``multiprocessing`` child does before it exits, as
        # of Python 3.13 (``BaseProcess._bootstrap``, ``popen_fork``): wait
        # for its threads, which fails the process if it raises, then run
        # the exit callbacks either way, which are the ones the target
        # registered and ``multiprocessing``'s own (its finalizers join
        # the feeder threads of the queues the process wrote to).
        try:
            try:
                threading._shutdown()  # pyrefly: ignore[missing-attribute]
            except BaseException:
                # (first: the print may fail)
                code = 1
                traceback.print_exc()
            finally:
                atexit._run_exitfuncs()
            with contextlib.suppress(Exception):
                sys.stdout.flush()
                sys.stderr.flush()
        finally:
            os._exit(code)


def _supervise(
    connection: Connection,
    mode: Literal["fork", "spawn"],
    start_method: str | None,
    target: Callable[..., object],
    args: Sequence[object],
    job_pipe: Connection | None = None,
    launch_gate: Semaphore | None = None,
) -> None:
    """The supervisor process of a ``SupervisedWorker``: start the worker,
    signal its process group when told to, kill what the worker leaves in
    the group, and tell the other end of ``connection`` how it ended.
    Never returns.

    What follows is the worker's life as the searching process ("this
    process") has it; ``close``, ``terminate``, ``kill`` and ``exitcode``
    are ``SupervisedWorker``'s.

    A spawned worker has the launching thread's signal mask and this
    process's handlers once its target runs, not before: while its
    interpreter starts and imports the main module,
    SIGCHLD, SIGTERM and SIGINT are blocked, as they are in what that
    import starts. And where a plain spawn keeps all that the import
    set, here an import that itself blocked one of those three signals,
    or set SIGCHLD back to its default where this process ignores it, is
    undone before the target runs (``_run_spawned_worker``).

    A spawned worker's start lasts until ``multiprocessing`` has started
    the interpreter and written it the pickled target and arguments, which
    for more than fits in a pipe is until the worker has imported the main
    module. Normally ``terminate`` and ``kill`` take effect after that. With
    a job pipe, ``kill`` also cancels a pending start. ``close`` or this
    process's exit always ends a start that has not returned: the supervisor
    kills the interpreter and exits, also when the write would never
    return (an interpreter that died, on CPythons that keep their own read
    end of the pipe open across the write). But an interpreter that is
    being made at that moment, inside the call that forks it and returns
    once it has called ``exec``, or that the start goes on to make while
    the supervisor ends a resource tracker that the start made: the
    supervisor has no pid for it and exits without killing it, and it is
    left to whoever adopts it. It
    ends by itself at its first read when the start had not written to
    it; otherwise, on Linux, once its imports for the start (the main
    module, and what unpickling the target imports) have returned, where
    it exits if its supervisor has gone and otherwise dies with it (the
    parent-death signal). An import that blocks for good keeps it alive,
    and without the parent-death signal it runs its target.

    The supervisor is the worker's only parent, in a process where nothing
    else waits for children, so nothing but the supervisor takes the
    worker's exit status,
    and until it does the worker's pid and the id of its group are the
    worker's. Every signal to the group is the supervisor's, sent before it
    reaps the worker: none can reach a group that the system made of a
    freed number. Once a supervisor can start a worker, the searching
    process asks over a connection
    (``terminate``, ``kill``) and is told how the worker ended
    (``exitcode``), so whoever reaps the supervisor here
    (``multiprocessing`` at any process start, other code that waits for
    any child, the system where SIGCHLD is ignored) takes nothing that
    this needs.

    The group ends with the worker: when the worker has exited, however
    it did, the supervisor kills what it started and left in the group
    (SIGKILL), and only then tells of the exit. So nothing is left to
    signal once this process knows that a worker has gone, and nothing
    needs the group's id after the reap. (A process that left the group,
    as a daemon does with a session of its own, is not the group's.)

    The supervisor ends with the worker. It kills the worker and its group
    as well when this process closes the connection (``close``) or exits,
    however it exits, and when it is terminated itself (SIGTERM, SIGINT;
    during a spawned worker's start once the start has returned: the
    signals are held until then, for an interpreter that starts with this
    process's handlers). It reaps the worker that it killed, waiting up
    to ``_KILLED_WORKER_REAP_SECONDS`` for it to die, so that no zombie is
    left to whoever adopts the worker; what the worker started is the
    adopter's to reap, as it is after any worker. An interpreter that
    exits with workers that were not closed closes their connections
    first. A supervisor that
    is killed from outside (SIGKILL) cannot: the worker is ``lost`` to
    this process then, with no exit code. On Linux, where ``prctl`` is
    to be had, the system kills the worker with its supervisor (the
    parent-death signal, which a spawned worker asks for once its target
    is about to run) and leaves what the worker started; elsewhere the
    worker runs on.
    """
    pid: int | None = None
    supervisor = os.getpid()
    try:
        # A session of its own: no signal of the searching process's
        # terminal reaches the supervisor or the worker.
        start_isolated_process_group()
        # The worker's exit status is the supervisor's to take, whatever
        # the searching process does with its children's (SIGCHLD ignored,
        # a handler that reaps). And no write to a searching process that
        # has gone ends the supervisor before it has killed the worker
        # (SIGPIPE at its default there). The worker gets the dispositions
        # back, and the launching thread's mask.
        inherited = {
            signal.SIGCHLD: signal.getsignal(signal.SIGCHLD),
            signal.SIGPIPE: signal.getsignal(signal.SIGPIPE),
        }
        held = {signal.SIGCHLD, signal.SIGTERM, signal.SIGINT}
        mask = sorted(signal.pthread_sigmask(signal.SIG_BLOCK, held))
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        signal.signal(signal.SIGPIPE, signal.SIG_IGN)
        # (kept: the process object of a spawned worker owns descriptors)
        spawned: mp.process.BaseProcess | None = None
        # What the searching process asked for while a spawn's start lasted,
        # and the processes that the start made.
        requests: list[bytes] = []
        started: list[int] = []
        # A precompile timeout and the supervisor compete for a single
        # permit. Taking it commits the supervisor to owning the worker.
        # Until then the parent can safely cancel a stalled bootstrap.
        if launch_gate is not None and not launch_gate.acquire(False):
            return
        try:
            if mode == "fork":
                pid = _fork_worker()
            else:
                monitor = ready = None
                if job_pipe is not None:
                    # A benchmark supervisor can last an entire search.
                    # Drop unrelated application files (in particular pipe
                    # writers) before starting the interpreter. Preserve
                    # the resource tracker we inherited for the spawn.
                    signal.set_wakeup_fd(-1)
                    tracker = resource_tracker._resource_tracker._fd  # pyrefly: ignore[missing-attribute]
                    keep = {connection.fileno(), job_pipe.fileno()}
                    if tracker is not None:
                        keep.add(tracker)
                    _close_application_files(keep)
                    monitor, ready = mp.Pipe(duplex=False)
                spawned, requests = _start_spawned_worker(
                    connection,
                    started,
                    target,
                    args,
                    start_method,
                    # (the held signals that the launching thread had
                    # not blocked)
                    sorted(held.difference(mask)),
                    inherited[signal.SIGCHLD] == signal.SIG_IGN,
                    monitor=monitor,
                )
                if spawned is None:
                    # The searching process let go, or is gone, before the
                    # start returned, which it may never do: the way out
                    # kills the interpreter, if there is one.
                    pid = started[-1] if started else None
                    if job_pipe is not None and requests and requests[-1] == _KILL:
                        if pid is not None and _is_unreaped_child(pid):
                            _signal_unreaped_group(pid, signal.SIGKILL)
                            if not _reap_killed_child(pid, _KILLED_WORKER_REAP_SECONDS):
                                # The worker has no go-ahead. Leave the
                                # final bounded wait to _end_supervisor.
                                return
                            pid = None
                        # The exception handler must never recover a
                        # reaped pid if the owner closed its connection.
                        started.clear()
                        with contextlib.suppress(OSError):
                            connection.send_bytes(
                                _FAILED + _OTHER_ERROR + b"start cancelled"
                            )
                    return
                pid = spawned.pid
                if job_pipe is not None:
                    # Only the interpreter may hold the child's end.
                    # Otherwise its death cannot wake the owner's recv.
                    job_pipe.close()
                    # The search may free or dirty gigabytes of the pages
                    # this fork inherited. Replace it with a stdlib-only
                    # monitor while keeping the parent-child relationship.
                    assert ready is not None and pid is not None
                    _exec_monitor(connection, spawned, ready, requests)
        except Exception as error:
            # (the system's refusal: a fork or a spawn without process
            # slots, memory or descriptors. A spawn can fail otherwise too,
            # also with an ``OSError``: whenever ``Process.start`` raises,
            # as on arguments that do not pickle or a write of them that
            # fails. An interpreter that cannot be executed, or dies
            # early, is a worker that exited wherever the start returned
            # all the same. On CPythons that keep their own read end of
            # the pipe open across the write (3.11 does), such a write
            # never fails, and one of more than the pipe holds to an
            # interpreter that died blocks for good, as it would block the
            # searching process: the start has a thread of its own, and
            # ends when the searching process lets go of the worker.)
            refused = (
                _REFUSED
                if isinstance(error, OSError) and error.errno in _REFUSAL_ERRNOS
                else _OTHER_ERROR
            )
            # (an interpreter that a failed start left: the way out kills
            # it)
            pid = started[-1] if started else None
            # Whatever the error's text is: one that cannot be had or
            # encoded would leave the failure unsaid, and the worker lost.
            try:
                text = f"{type(error).__name__}: {error}"
            except Exception:
                text = type(error).__name__
            reason = text.encode(errors="replace")
            # (short: one write, which the other end reads whole)
            connection.send_bytes(_FAILED + refused + reason[:_START_ERROR_BYTES])
            return
        if pid == 0:
            _run_worker(connection, target, args, supervisor, inherited, mask)
        assert pid is not None
        # (a forked worker does the same: whichever is first, the group is
        # there before either goes on. A spawned worker has called ``exec``
        # by now, so this fails for it, and it forms the group itself when
        # its target is about to run.)
        with contextlib.suppress(OSError):
            os.setpgid(pid, pid)
        _watch_worker(connection, pid, requests)
    except (ConnectionError, EOFError):
        # (the searching process has let go, with or without unread data)
        pass
    except Exception:
        traceback.print_exc()
    finally:
        _end_supervisor(pid)


def _close_application_files(keep: set[int]) -> None:
    """Drop unrelated descriptors without scanning a huge RLIMIT_NOFILE."""
    # Redirected streams can use higher descriptors. A warning before
    # exec must not write into a pipe that has reused their numbers.
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            with contextlib.suppress(AttributeError, OSError, ValueError):
                keep.add(stream.fileno())
    for directory in ("/proc/self/fd", "/dev/fd"):
        try:
            files = os.listdir(directory)
        except OSError:
            continue
        for name in files:
            if name.isdecimal() and (fd := int(name)) >= 3 and fd not in keep:
                # The directory descriptor itself has already closed.
                with contextlib.suppress(OSError):
                    os.close(fd)
        return
    first = 3
    for fd in sorted(keep):
        if fd >= first:
            os.closerange(first, fd)
            first = fd + 1
    os.closerange(first, os.sysconf("SC_OPEN_MAX"))


def _supervisor_source() -> str | None:
    # A frozen application can spawn via freeze_support but cannot
    # execute a Python command. A ZIP loader has no standalone script.
    source = globals().get("__file__")
    if getattr(sys, "frozen", False) or not source or not os.path.isfile(source):
        return None
    return source


def _exec_monitor(
    connection: Connection,
    spawned: mp.process.BaseProcess,
    ready: Connection,
    requests: list[bytes],
) -> None:
    source = _supervisor_source()
    if source is None:
        _watch_worker(connection, spawned.pid, requests, spawned.sentinel, ready)
        return
    # Preserve both directions of multiprocessing's sentinel pipes. The
    # worker can check parent_process().is_alive() after this exec too.
    sentinels = spawned._popen.finalizer._args  # pyrefly: ignore[missing-attribute]
    for fd in (connection.fileno(), ready.fileno(), *sentinels):
        os.set_inheritable(fd, True)
    # Follow multiprocessing's executable override and environment.
    # Skip site initialization in this stdlib-only program. SIGCHLD,
    # SIGINT and SIGTERM remain blocked until handlers are installed.
    executable = os.fsdecode(mp_spawn.get_executable())
    os.execv(
        executable,
        [
            executable,
            *mp_util._args_from_interpreter_flags(),  # pyrefly: ignore[missing-attribute]
            "-S",
            "-c",
            "import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name='__main__')",
            source,
            str(connection.fileno()),
            str(spawned.pid),
            str(spawned.sentinel),
            str(ready.fileno()),
            b"".join(requests).hex(),
        ],
    )


def _watch_worker(
    connection: Connection,
    pid: int | None,
    requests: list[bytes],
    sentinel: int | None = None,
    ready_pipe: Connection | None = None,
) -> None:
    """Own the group until its last signal. Benchmark workers also report
    a closed sentinel before a potentially long CUDA teardown."""
    assert pid is not None
    held = {signal.SIGCHLD, signal.SIGTERM, signal.SIGINT}
    try:
        wake_read, wake_write = os.pipe()
        os.set_blocking(wake_write, False)
        signal.signal(signal.SIGCHLD, _ignore_signal)
        signal.signal(signal.SIGTERM, _note_terminated)
        # (SIGINT as well, or its ``KeyboardInterrupt`` could end the way
        # out before the kill. Held until here, like SIGTERM: the worker
        # starts with the searching process's handler for it.)
        signal.signal(signal.SIGINT, _note_terminated)
        signal.set_wakeup_fd(wake_write, warn_on_full_buffer=False)
        signal.pthread_sigmask(signal.SIG_UNBLOCK, held)
        # Until this message the benchmark target cannot have run.
        connection.send_bytes(_STARTED + _PID.pack(pid))
        if ready_pipe is not None:
            # If the interpreter already died, still report its exit.
            with ready_pipe, contextlib.suppress(BrokenPipeError):
                ready_pipe.send_bytes(b"")
        for command in requests:
            _signal_unreaped_group(
                pid, signal.SIGTERM if command == _TERMINATE else signal.SIGKILL
            )
        while not _supervisor_terminated:
            code = _finish_exited_child(pid)
            if code is not None:
                pid = None
                connection.send_bytes(_EXITED + _EXIT_CODE.pack(code))
                return
            # (a signal before the wait has written to ``wake_read``)
            ready = mp_connection.wait(
                [connection, wake_read]
                if sentinel is None
                else [connection, wake_read, sentinel]
            )
            if sentinel is not None and sentinel in ready:
                sentinel = None
                connection.send_bytes(_EXITING)
            if wake_read in ready:
                os.read(wake_read, 4096)
            if connection in ready:
                try:
                    command = connection.recv_bytes()
                except (EOFError, OSError):
                    # The searching process closed its end, or is gone.
                    return
                _signal_unreaped_group(
                    pid, signal.SIGTERM if command == _TERMINATE else signal.SIGKILL
                )
    except ConnectionError:
        # (the searching process has let go, with or without unread data)
        pass
    except Exception:
        traceback.print_exc()
    finally:
        _end_supervisor(pid)


def _end_supervisor(pid: int | None) -> None:
    # Kill and reap any child we still own. Its adopter may be a search
    # running as PID 1 in a container that would keep every zombie.
    if pid and _is_unreaped_child(pid):
        _signal_unreaped_group(pid, signal.SIGKILL)
        _reap_killed_child(pid, _KILLED_WORKER_REAP_SECONDS)
    os._exit(0)


def _sending_socket(connection: Connection) -> socket.socket:
    """A socket on the owner's end of a worker's connection, for
    ``_send_to_supervisor``: a second descriptor of that end, which is
    closed with it."""
    # Made in two steps: the descriptor is closed once, by the one that
    # owns it, whenever an interrupt (Ctrl-C) ends the second.
    sender = socket.socket.__new__(socket.socket)
    fd = os.dup(connection.fileno())
    try:
        socket.socket.__init__(sender, fileno=fd)
        # (not the process's default timeout, which would also make the
        # connection's end non-blocking: they share one open file)
        sender.settimeout(None)
    except BaseException:
        if sender.fileno() != -1:
            sender.detach()
        os.close(fd)
        raise
    return sender


def _send_to_supervisor(sender: socket.socket, command: bytes) -> None:
    """Write ``command`` for a supervisor that may have gone, without the
    SIGPIPE that a write to a closed peer raises (deadly in a program that
    restored the signal's default, a call of its handler in one that
    handles it), where the system has ``MSG_NOSIGNAL`` (Linux), and
    without waiting: framed as ``Connection.send_bytes``
    frames a short message. A command that the socket has no room for is
    dropped (``close`` ends the worker all the same)."""
    flags = getattr(socket, "MSG_NOSIGNAL", 0) | getattr(socket, "MSG_DONTWAIT", 0)
    with contextlib.suppress(OSError):
        sender.send(struct.pack("!i", len(command)) + command, flags)


def _release_retired_supervisors() -> None:
    """Release the process objects of the supervisors that were let go
    before they had exited and have by now. One that outlives its time is
    dropped."""
    with _retired_supervisors_lock:
        # An interrupt (Ctrl-C) leaves listed what was not looked at, and
        # the one that was being asked about.
        for retired in list(_retired_supervisors):
            process = retired.process
            assert process is not None
            if process_exited(process):
                # (said first: a release that was interrupted is not made
                # again, on an object that may be closed)
                _retired_supervisors.remove(retired)
                retired.released = True
                retired.process = None
                release_exited_process(process)
            elif time.monotonic() >= retired.deadline:
                _retired_supervisors.remove(retired)
                retired.dropped = True
                retired.process = None


def release_retired_supervisors(timeout: float | None = None) -> bool:
    """Release the supervisors that ``SupervisedWorker.close`` let go
    before they had exited, waiting up to ``timeout`` seconds (by default
    ``RETIRED_SUPERVISOR_SECONDS``) for them to exit; whether every one
    that was listed at the call was released (not
    one that was dropped in its time, or is listed still). For a caller
    that has closed its last worker for a while: ``close`` releases only
    what has exited by the time of a call, and what exits after the last
    one stays unreaped until this process exits."""
    if timeout is None:
        timeout = RETIRED_SUPERVISOR_SECONDS
    with _retired_supervisors_lock:
        listed = list(_retired_supervisors)
    deadline = time.monotonic() + max(0.0, timeout)
    pause = 0.00005
    while True:
        _release_retired_supervisors()
        # (under the lock: after another thread's pass has released what
        # it marked)
        with _retired_supervisors_lock:
            if all(retired.released or retired.dropped for retired in listed):
                return all(retired.released for retired in listed)
        if time.monotonic() >= deadline:
            return False
        time.sleep(pause)
        pause = min(2 * pause, 0.01)


class SupervisedWorker:
    """A worker process of the autotuner, with a supervisor process between
    it and this one.

    This process forks the supervisor (a ``multiprocessing`` child), which
    starts the worker by ``mode``: a ``fork`` of itself, or a fresh
    interpreter as ``multiprocessing``'s ``spawn`` start method gives one.
    So the worker runs ``target(*args)`` in a copy of this process or in a
    new interpreter, as it would without a supervisor: with the launching
    thread's signal mask and this process's handlers, and exiting as a
    ``multiprocessing`` child does. The worker leads a
    process group, for what it starts (a spawned one once its target is
    about to run: until then a signal goes to the worker alone, and what
    the import of the main module starts is not in the group).

    For a caller:

    - A pool starts its workers through a ``WorkerGroup``, which holds
      them while they are in flight and lets go of what is left when it
      is closed. (Without one: make the worker, store it, and ``start``
      it, in that order; ``start`` says why.) A worker is let go of once:
      ``finish`` waits for it and ends one that passes its deadline,
      ``discard`` kills it, and both say what it was (``WorkerOutcome``)
      and can be called again after an interrupt (Ctrl-C). ``close``
      alone lets go of it without a wait.
    - Once a supervisor can start a worker, this process asks the supervisor
      (``terminate``, ``kill``, ``stop``) and is told how the worker
      ended (``wait``, ``exitcode``), so a pid that was reaped and given
      to another process is never signalled.
    - What the worker started and left in its process group is killed
      before this process learns that the worker has gone, however it
      went, and when the worker is let go of or this process exits.
    - A worker whose supervisor was killed from outside is ``lost``: it
      has no exit code, and may still run where the system has no
      parent-death signal.
    - A supervisor that was let go exits a few milliseconds after its
      worker and is reaped by a later ``close`` of any worker; the last
      ones by ``WorkerGroup.close`` (``release_retired_supervisors``).
    - A worker in flight holds four descriptors in this process (plus
      its optional direct job pipe): two of its connection, two of its
      supervisor's process object. A
      process that ``multiprocessing`` starts itself holds two, so a
      pool reaches a limit on open files (often 1024) with half as many
      workers at a time: about 220 where about 450 fitted.
    - The fork of the supervisor is ``multiprocessing``'s, which leaves
      its four pipe descriptors open when the fork does not come back
      with a pid that it stores: when the system refuses the fork, and
      when an interrupt is raised inside it, which also leaves the
      supervisor unreaped until this process exits (it ends by
      itself). Not handled, by decision: the first is a process that
      the system has no room for, the second a Ctrl-C inside one
      ``os.fork`` call (KNOWN_GAPS.md,
      interrupt-inside-process-start-leaves-the-child-untracked).

    How the supervisor does this, what a spawned worker's start is like
    and what is left of a worker in each case: ``_supervise``.

    One thread at a time calls a worker's methods.

    (Where ``os.waitid`` is missing outside macOS, the
    supervisor learns of the exit by reaping the worker, and what the
    worker left in its group is not killed.)
    """

    def __init__(
        self,
        mode: Literal["fork", "spawn"],
        target: Callable[..., object],
        args: Sequence[object],
        *,
        job_pipe: Connection | None = None,
    ) -> None:
        # worker_pipe hands the spawned interpreter its first argument.
        # The supervisor drops its copy after the descriptor transfer.
        assert job_pipe is None or mode == "spawn"
        self._job_pipe = job_pipe
        self._launch_gate: Semaphore | Connection | None = None
        self._prevented_start = False
        self.exiting = False
        self.pid: int | None = None
        self.exitcode: int | None = None
        # Why the worker was not started (``not_started``): the
        # supervisor's reason, or the error that ``start`` raised; and
        # whether that was the system refusing the process (no process
        # slots, memory or descriptors) and not another error of the
        # start.
        self.start_error: str | None = None
        self.start_refused = False
        self._lost = False
        self._mode = mode
        self._target = target
        # The caller's code (an iterator of ``args``) runs here, before a
        # connection is open: a process that it forked in the launching
        # thread would carry the supervisor's end, which that thread's
        # forks keep.
        self._args = tuple(args)
        self._started = False
        self._connection: Connection | None = None
        # What ``terminate`` and ``kill`` are sent on.
        self._sender: socket.socket | None = None
        self._process: mp.process.BaseProcess | None = None
        # The supervisor once it was let go (``close``).
        self._retired: _RetiredSupervisor | None = None
        # What ``finish`` and ``discard`` have done so far, kept for a call
        # that follows one that was interrupted (Ctrl-C), and what the
        # worker was when one of them let go of it.
        self._timed_out = False
        self._killed = False
        self._outlived_kill = False
        self.cleanup_deadline: float | None = None
        self._outcome: WorkerOutcome | None = None

    def _make_process(
        self, channel: Connection, sender: socket.socket
    ) -> mp.process.BaseProcess:
        args = self._args
        if self._job_pipe is not None:
            args = (self._job_pipe, *args)
        return mp.get_context("fork").Process(  # pyrefly: ignore[missing-attribute]
            target=_supervise,
            args=(
                channel,
                self._mode,
                mp.get_start_method(allow_none=True),
                self._target,
                args,
                self._job_pipe,
                self._launch_gate,
            ),
            daemon=True,
        )

    def start(self, *, collection_paused: bool = False) -> None:
        """Start the supervisor, which starts the worker: once.

        The constructor starts nothing, so that a caller that an
        interrupt (Ctrl-C) must not part from its worker can store it
        first: an exception may be raised in the caller as soon as a call
        returns, before the caller has stored what was returned, and a
        running worker that was lost that way could not be closed by
        anyone. Whenever ``start`` raises, the worker is ``not_started``
        with nothing left to ``close``. Any process with a known pid is
        retired for ``release_retired_supervisors``. Once ``start``
        has returned the worker is the caller's to close. A caller
        that takes any exception out of this call for a start that
        failed closes the worker all the same: a signal handler's
        exception may be raised as the call returns, with the worker
        running."""
        assert not self._started
        self._started = True
        context = mp.get_context("fork")
        if self._mode == "spawn":
            # A main module without its ``if __name__ == "__main__"`` guard
            # that starts workers while a spawned interpreter imports it:
            # ``multiprocessing`` raises its error for that where the new
            # interpreter is started, which is a forked supervisor here,
            # where it no longer knows of the import. Raised here instead,
            # or every worker would start workers of its own.
            mp_spawn._check_not_importing_main()  # pyrefly: ignore[missing-attribute]
            # The spawned workers report to this process's resource
            # tracker, which their supervisors inherit: started here, not
            # one by each supervisor.
            resource_tracker.ensure_running()
        ours: Connection | None = None
        theirs: Connection | None = None
        sender: socket.socket | None = None
        process: mp.process.BaseProcess | None = None
        try:
            try:
                with _worker_connections_lock:
                    ours, theirs = context.Pipe(duplex=True)
                    _worker_connections.add(ours)
                    _supervisor_connections[theirs] = threading.get_ident()
                    if self._job_pipe is not None:
                        _supervisor_connections[self._job_pipe] = threading.get_ident()
                    sender = _sending_socket(ours)
                    _worker_connections.add(sender)
                process = self._make_process(theirs, sender)
                if self._job_pipe is None:
                    start_without_collection(process)
                else:
                    _supervisor_fork.closes_files = True
                    try:
                        if collection_paused:
                            process.start()
                        else:
                            start_without_collection(process)
                    finally:
                        _supervisor_fork.closes_files = False
            finally:
                # First, with nothing to wait for in front of it. Not
                # ``multiprocessing``'s to end when this process exits: it
                # would signal the supervisor's pid, which is free for
                # another process once the supervisor has exited and was
                # reaped by the system (SIGCHLD ignored) or by other code.
                # A supervisor needs no signal: it ends when this process's
                # end of the connection closes, which the exit does
                # (``_close_worker_connections_at_exit``).
                mp.process._children.discard(process)  # pyrefly: ignore[missing-attribute]
                if theirs is not None:
                    with _worker_connections_lock:
                        # (not listed, when an interrupt came between its
                        # opening and its listing)
                        _supervisor_connections.pop(theirs, None)
                        theirs.close()
            self._connection = ours
            self._sender = sender
            self._process = process
        except BaseException as error:
            # No worker for the caller, whose start failed or was
            # interrupted (Ctrl-C) anywhere up to here: this process's ends
            # are closed, at which a supervisor that was started kills its
            # worker and exits, and it is released as one that was let go.
            # (But a supervisor whose pid ``multiprocessing`` had not
            # stored when the interrupt came, inside ``Process.start``: it
            # ends as the others do and is not reaped. KNOWN_GAPS.md,
            # interrupt-inside-process-start-leaves-the-child-untracked.)
            self.start_error = type(error).__name__
            if theirs is not None:
                with _worker_connections_lock:
                    _supervisor_connections.pop(theirs, None)
                    theirs.close()
            # An interrupt may have come between the stores above. Retire
            # as usual so a direct fork that already has a pid also gets
            # its signal if it never reaches the launch socket.
            self._connection = ours
            self._sender = sender
            self._process = (
                process if process is not None and process.pid is not None else None
            )
            self.retire()
            # Only the retirement list owns a failed start. A caller's
            # close must not depend on whether that process has exited.
            self._retired = None
            raise

    @property
    def state(self) -> WorkerState:
        if self.exitcode is not None:
            return "exited"
        if self.start_error is not None or (
            self._process is None and self._retired is None
        ):
            # (the supervisor's word, or no supervisor: not started yet,
            # or by a ``start`` that raised)
            return "not_started"
        return "lost" if self._lost else "running"

    def fileno(self) -> int:
        """For ``multiprocessing.connection.wait``: readable when the
        supervisor has something to tell (``wait``)."""
        assert self._connection is not None
        return self._connection.fileno()

    def _prevent_start(self) -> bool:
        # Missing _STARTED alone proves nothing. Only the holder of the
        # single permit can launch a worker, even if the socket closes.
        gate = self._launch_gate
        if self.pid is not None or gate is None:
            return False
        if not self._prevented_start:
            if isinstance(gate, mp_connection.Connection):
                self._prevented_start = not gate.closed and _take_spawn_permit(
                    gate.fileno()
                )
            else:
                self._prevented_start = gate.acquire(False)
        return self._prevented_start

    def wait(self, timeout: float = 0.0) -> bool:
        """Read what the supervisor tells, for up to ``timeout`` seconds;
        whether the worker is no longer ``running``, as far as this process
        can tell: a ``lost`` worker may still run."""
        deadline = time.monotonic() + max(0.0, timeout)
        while self.state == "running":
            connection = self._connection
            if connection is None:
                # Closed while it ran.
                self._lost = True
                break
            if not mp_connection.wait(
                [connection], max(0.0, deadline - time.monotonic())
            ):
                return False
            try:
                message = connection.recv_bytes()
            except (EOFError, OSError):
                if self._prevented_start or (
                    self._mode == "spawn" and self._prevent_start()
                ):
                    self.start_error = "precompile supervisor exited before launch"
                elif self._job_pipe is not None and self.pid is None:
                    self.start_error = "worker monitor exited during startup"
                else:
                    self._lost = True
                break
            except BaseException:
                # An interrupt (Ctrl-C) inside the read may have taken part
                # of a message: nothing that follows on the connection
                # can be read. Closed, at which the supervisor ends the
                # worker.
                self._lost = True
                self._close_connection()
                raise
            kind, body = message[:1], message[1:]
            if kind == _STARTED:
                (self.pid,) = _PID.unpack(body)
            elif kind == _EXITING:
                self.exiting = True
            elif kind == _EXITED:
                (self.exitcode,) = _EXIT_CODE.unpack(body)
            else:
                assert kind == _FAILED, message
                self.start_refused = body[:1] == _REFUSED
                self.start_error = body[1:].decode(errors="replace")
        return True

    def terminate(self) -> None:
        """SIGTERM to the worker's process group, from the supervisor."""
        self._tell(_TERMINATE)

    def kill(self) -> None:
        """SIGKILL to the worker's process group, from the supervisor. Not
        waited for: ``wait`` says when the worker has gone."""
        self._tell(_KILL)

    def stop(self, grace: float) -> bool:
        """End the worker and what it started: SIGTERM to its group, up to
        ``grace`` seconds for the worker to exit, then SIGKILL to the group
        (what a worker that went at the SIGTERM left is killed as for any
        exit). Whether the worker was no longer ``running`` within the
        grace (``wait``); if not, ``wait`` says when it is."""
        self.terminate()
        if self.wait(grace):
            return True
        self.kill()
        return False

    @property
    def outcome(self) -> WorkerOutcome | None:
        """What the worker was when ``finish`` or ``discard`` let go of
        it; None until then."""
        return self._outcome

    def advance_timeout(self, now: float) -> bool:
        """Advance a timed-out worker without blocking its queue.

        Called for a worker still running at its compile deadline and
        again at each ``cleanup_deadline``. The queue waits for all its
        workers together and calls ``finish`` on exit or when this returns
        True after the last wait.
        """
        if not self._timed_out:
            self._timed_out = True
            self.terminate()
            self.cleanup_deadline = now + TERM_GRACE_SECONDS
        elif not self._killed:
            self.kill()
            self._killed = True
            self.cleanup_deadline = now + KILL_WAIT_SECONDS
        else:
            self._outlived_kill = True
        return self._outlived_kill

    def finish(
        self,
        timeout: float,
        *,
        grace: float | None = None,
        kill_wait: float | None = None,
    ) -> WorkerOutcome:
        """Wait up to ``timeout`` seconds for the worker, end one that is
        still ``running`` then, and let go of it (``close``); what it was
        at that point.

        A worker past its deadline is stopped (``stop``, with ``grace``
        seconds, by default ``TERM_GRACE_SECONDS``), and one that needed
        the SIGKILL is waited for, up to ``kill_wait`` seconds (by default
        ``KILL_WAIT_SECONDS``): its caller goes on without one that has
        not gone by then (``outlived_kill``), and its supervisor waits a
        few seconds more to reap it and then exits without it.

        A call that was interrupted (Ctrl-C) can be made again, or be
        followed by ``discard``: what was done is kept, so that a worker
        that was found at its deadline stays ``timed_out``, and once the
        worker was let go every call returns the same outcome and repeats
        only the ``close``."""
        if self._outcome is None:
            if not self._timed_out and not self.wait(timeout):
                self._timed_out = True
            if self._timed_out and self.state == "running" and not self._outlived_kill:
                if not self._killed:
                    stopped = self.stop(TERM_GRACE_SECONDS if grace is None else grace)
                    self._killed = not stopped
                if self._killed:
                    self._outlived_kill = not self.wait(
                        KILL_WAIT_SECONDS if kill_wait is None else kill_wait
                    )
        return self._let_go()

    def discard(self, deadline: float | None = None) -> WorkerOutcome:
        """Kill the worker and what it started (``kill``), wait for it to
        go until ``deadline`` (``time.monotonic()``; by default
        ``KILL_WAIT_SECONDS`` from now) and let go of it (``close``); what
        it was at that point. A time and not a duration: a caller that
        has a batch of workers killed first gives the batch one wait, not
        one each.

        The worker is let go of also when the wait is interrupted
        (Ctrl-C): no other call may follow. A call after that, or after
        an interrupted ``finish``, returns the outcome that was taken and
        repeats only the ``close``."""
        try:
            if self._outcome is None and self.state == "running":
                if deadline is None:
                    deadline = time.monotonic() + KILL_WAIT_SECONDS
                if self._killed and self.cleanup_deadline is not None:
                    # A sibling's failure cancelled the queue. Do not
                    # restart a SIGKILL wait already in progress.
                    deadline = min(deadline, self.cleanup_deadline)
                self.kill()
                self._killed = True
                self._outlived_kill = not self.wait(deadline - time.monotonic())
        finally:
            outcome = self._let_go()
        return outcome

    def _let_go(self) -> WorkerOutcome:
        outcome = self._outcome
        if outcome is None:
            # Even if we could not signal a stalled supervisor, winning
            # the permit proves that no worker could outlive the wait.
            if self._prevented_start and self.start_error is None:
                self.start_error = "precompile cancelled before supervisor startup"
                self._outlived_kill = False
            # (taken first: a close that is interrupted is made again by
            # the next call, for the same outcome)
            outcome = self._outcome = WorkerOutcome(
                state=self.state,
                pid=self.pid,
                exitcode=self.exitcode,
                start_error=self.start_error,
                start_refused=self.start_refused,
                timed_out=self._timed_out,
                killed=self._killed,
                outlived_kill=self._outlived_kill,
            )
        self.close()
        return outcome

    def retire(self) -> _RetiredSupervisor | None:
        """Release the worker without polling this or other supervisors.

        A finalizer can run inside a release pass. It may append under the
        reentrant lock but must never start a nested release pass.
        """
        self._close_connection()
        retired = self._retired
        if retired is None:
            if self._process is None:
                # Never started, or by a ``start`` that raised.
                return None
            retired = _RetiredSupervisor(
                self._process, time.monotonic() + _SUPERVISOR_EXIT_SECONDS
            )
            self._retired = retired
            self._process = None
        # Listed before anything is released: an interrupt in a release
        # leaves this one to the next call.
        with _retired_supervisors_lock:
            if (
                not retired.released
                and not retired.dropped
                and retired not in _retired_supervisors
            ):
                _retired_supervisors.append(retired)
        return retired

    def close(self, timeout: float = 0.0) -> bool:
        """Let go of the worker: close the connection, at which the
        supervisor of a worker that still runs kills its group, reaps the
        worker once it has died and exits, and release the supervisor's
        process object. Whether the object was released within
        ``timeout`` seconds, which takes a supervisor that has exited.

        A supervisor that has not exited by then (it takes a few
        milliseconds to, after its worker has died) is released by a later
        call for any worker, unless it outlives
        ``_SUPERVISOR_EXIT_SECONDS``: its object is dropped then. One that
        is never released ends by itself, when this process exits at the
        latest, and is the system's to reap. A call that was interrupted
        (Ctrl-C) can be made again."""
        retired = self.retire()
        if retired is None:
            return True
        deadline = time.monotonic() + max(0.0, timeout)
        pause = 0.00005
        while True:
            _release_retired_supervisors()
            with _retired_supervisors_lock:
                listed = retired in _retired_supervisors
            if not listed or time.monotonic() >= deadline:
                return retired.released
            time.sleep(pause)
            pause = min(2 * pause, 0.01)

    def _close_connection(self) -> None:
        with _worker_connections_lock:
            connection, sender = self._connection, self._sender
            if connection is not None:
                # Closed, then unlisted, then forgotten: a close that was
                # interrupted (Ctrl-C) can be made again, and until it is
                # an open end stays listed for a fork to close in its
                # child.
                connection.close()
                if sender is not None:
                    sender.close()
                    _worker_connections.discard(sender)
                    self._sender = None
                _worker_connections.discard(connection)
                self._connection = None

    def _tell(self, command: bytes) -> None:
        sender = self._sender
        if sender is not None and self.state == "running":
            # (a supervisor that has gone needs no telling)
            _send_to_supervisor(sender, command)


# Linux UAPI, asm-generic/socket.h, linux/socket.h and linux/pidfd.h.
# Python exposes pidfd_send_signal but not these constants.
_SO_PASSPIDFD = 76
_SCM_PIDFD = 4
_PIDFD_SIGNAL_PROCESS_GROUP = 1 << 2
_FD = struct.Struct("i")


def _message_pidfd(ancillary: list[tuple[int, int, bytes]]) -> int | None:
    for level, kind, data in ancillary:
        if level == socket.SOL_SOCKET and kind == _SCM_PIDFD:
            return _FD.unpack(data)[0]
    return None


def _pidfd_handshake(handshake: Callable[[], bool]) -> bool:
    """Receive and either register or close a pidfd before another fork."""
    # Python handlers run only on the main thread, even for a SIGINT
    # delivered to another thread. Keep recvmsg and adoption together off
    # that thread: an exception as recvmsg returns can lose the raw fd.
    # Changing the process handler would also reset the caller's SA_RESTART.
    if threading.current_thread() is not threading.main_thread():
        with _worker_connections_lock:
            return handshake()

    cancelled = False
    result: bool | BaseException | None = None

    def receive() -> None:
        nonlocal result
        with _worker_connections_lock:
            if cancelled:
                return
            try:
                result = handshake()
            except BaseException as error:
                result = error

    thread = threading.Thread(target=receive)
    try:
        thread.start()
        thread.join()
    except BaseException as error:
        # Even start() can be interrupted with the thread already live.
        # Either prevent the read or wait for its owner before unwinding.
        with _worker_connections_lock:
            cancelled = True
        if isinstance(error, RuntimeError) and thread.ident is None:
            # The system counts threads and processes against the same limit.
            raise OSError(errno.EAGAIN, str(error)) from error
        raise
    if isinstance(result, BaseException):
        raise result
    assert result is not None
    return result


def _receive_pidfd(channel: socket.socket) -> Connection | None:
    """Inside _pidfd_handshake, take ownership of a group handle, or None on EOF."""
    # SO_PASSPIDFD supplies a handle for the actual sender. Opening one
    # from Process.pid instead could open a new owner of a recycled pid.
    handle = mp_connection.Connection.__new__(mp_connection.Connection)
    message, ancillary, _, _ = channel.recvmsg(
        1, socket.CMSG_SPACE(_FD.size), socket.MSG_CMSG_CLOEXEC
    )
    fd = _message_pidfd(ancillary)
    if fd is None:
        if not message:
            return None
        raise OSError("precompile worker did not send its pidfd")
    if fd < 0:
        raise OSError(-fd, os.strerror(-fd))
    try:
        mp_connection.Connection.__init__(handle, fd, writable=False)
        return handle
    except BaseException:
        # Construction can fail on either side of the handle store.
        # Only the owner may close the fd.
        if handle.closed:
            os.close(fd)
        else:
            handle.close()
        raise


@functools.cache
def _supports_group_pidfds() -> bool:
    """Probe both the socket option and group signalling (Linux 6.9).
    Older kernels and restricted processes use a dedicated supervisor.
    """
    if (
        sys.platform != "linux"
        or not hasattr(signal, "pidfd_send_signal")
        or not hasattr(os, "P_PIDFD")
    ):
        return False

    def probe() -> bool:
        reader, writer = socket.socketpair()
        with reader, writer:
            reader.setsockopt(socket.SOL_SOCKET, _SO_PASSPIDFD, 1)
            writer.send(b"S")
            handle = _receive_pidfd(reader)
            if handle is None:
                return False
            # Signal zero checks support. We may not lead a group.
            with handle, contextlib.suppress(ProcessLookupError):
                signal.pidfd_send_signal(
                    handle.fileno(), 0, None, _PIDFD_SIGNAL_PROCESS_GROUP
                )
        return True

    try:
        return _pidfd_handshake(probe)
    except OSError:
        return False


def _await_pidfd(
    channel: Connection,
    owner: int,
    target: Callable[..., object],
    args: Sequence[object],
) -> None:
    _die_with_supervisor(owner)
    start_isolated_process_group()
    with channel:
        # Until the owner has a handle there must be no compiler, even
        # if the launch was abandoned halfway through multiprocessing.
        try:
            os.write(channel.fileno(), b"S")
            if os.read(channel.fileno(), 1) != b"G":
                os._exit(1)
        except OSError:
            os._exit(1)
    target(*args)


if os.name == "posix":
    # Keep this module's code, without retaining its frame. A frozen
    # loader need not offer get_code(), and importing the whole package
    # in the supervisor would load PyTorch and its fork hooks there.
    _SUPERVISOR_CODE = sys._getframe().f_code

    class _SpawnSupervisorPopen(popen_spawn_posix.Popen):
        """Start a fresh supervisor with the worker's spawn data.

        A fork in the search process can block indefinitely in application
        hooks, even on a launcher thread (the hook may hold logging's
        lock). Use the same hook-free exec as multiprocessing's spawn.
        """

        # Populated by the spawn reducers via duplicate_for_child.
        _fds: list[int]

        def _launch(self, process_obj: mp.process.BaseProcess) -> None:
            assert isinstance(process_obj, _SpawnPrecompileProcess)
            tracker = resource_tracker.getfd()
            assert tracker is not None
            prep = mp_spawn.get_preparation_data(process_obj.name)
            # The worker can import the main module between the two
            # unpickles. A pipe write here could wait forever for that
            # import, and so prevent the queue enforcing its deadline.
            with self._supervisor_pipe() as supervisor, contextlib.ExitStack() as files:
                data = files.enter_context(tempfile.TemporaryFile())
                process_obj.parent_sentinel = self.sentinel
                self._write_payload(data, prep, process_obj)
                fds = [
                    process_obj.control_fd,
                    process_obj.gate_fd,
                    supervisor,
                    data.fileno(),
                ]
                executable = os.fsdecode(mp_spawn.get_executable())
                worker = mp_spawn.get_command_line(
                    tracker_fd=tracker, pipe_handle=data.fileno()
                )
                # Follow multiprocessing.set_executable even when a frozen
                # application put sys.executable in argv[0].
                worker[0] = executable
                args = ["precompile", *map(str, fds), *worker]
                source = _supervisor_source()
                if source is None:
                    bootstrap = files.enter_context(tempfile.TemporaryFile())
                    command = self._packaged_supervisor(bootstrap, tracker, args)
                else:
                    command = [
                        executable,
                        *mp_util._args_from_interpreter_flags(),  # pyrefly: ignore[missing-attribute]
                        "-S",
                        "-c",
                        "import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name='__main__')",
                        source,
                        *args,
                    ]
                self.pid = mp_util.spawnv_passfds(
                    os.fsencode(executable),
                    command,
                    [*fds, tracker, self.sentinel, *self._fds],
                )

        @contextlib.contextmanager
        def _supervisor_pipe(self) -> Iterator[int]:
            self.sentinel, writer = os.pipe()
            self.finalizer = mp_util.Finalize(self, os.close, (self.sentinel,))
            try:
                yield writer
            except BaseException:
                # The failed Popen never reaches Process.close(), and
                # the exception can retain it long after this attempt.
                self.finalizer()
                raise
            finally:
                os.close(writer)

        def _packaged_supervisor(
            self, bootstrap: BinaryIO, tracker: int, args: list[str]
        ) -> list[str]:
            # A frozen executable may only understand the spawn command
            # line. Send our own module code in a private spawn payload,
            # with just its argv as preparation data. Only the worker
            # imports the application main.
            supervisor = mp.context.SpawnProcess(
                target=exec,
                args=(
                    "import marshal; exec(marshal.loads(code))",
                    {"__name__": "__main__", "code": marshal.dumps(_SUPERVISOR_CODE)},
                ),
            )
            self._write_payload(bootstrap, {"sys_argv": [__name__, *args]}, supervisor)
            self._fds.append(bootstrap.fileno())
            command = mp_spawn.get_command_line(
                tracker_fd=tracker, pipe_handle=bootstrap.fileno()
            )
            if not getattr(sys, "frozen", False):
                # Skip site hooks as for a standalone supervisor.
                command.insert(1, "-S")
            return command

        def _write_payload(
            self,
            data: BinaryIO,
            prep: dict[str, object],
            process_obj: mp.process.BaseProcess,
        ) -> None:
            mp.context.set_spawning_popen(self)
            try:
                reduction.dump(prep, data)
                reduction.dump(process_obj, data)
            finally:
                mp.context.set_spawning_popen(None)
            data.seek(0)

    class _SpawnPrecompileProcess(mp.context.SpawnProcess):
        parent_sentinel: int
        control_fd: int
        gate_fd: int

        def _bootstrap(self, parent_sentinel: int | None = None) -> int:
            # spawn_main duplicated the payload as its sentinel. That
            # file is always readable. Watch the supervisor's actual
            # exit pipe just as the owner does.
            assert parent_sentinel is not None
            os.close(parent_sentinel)
            return super()._bootstrap(self.parent_sentinel)  # pyrefly: ignore[missing-attribute]

        @staticmethod
        def _Popen(process_obj: mp.process.BaseProcess) -> _SpawnSupervisorPopen:
            try:
                return _SpawnSupervisorPopen(process_obj)
            except OSError as error:
                # Serialization now runs in the owner. As in _supervise,
                # only a system refusal permits the baseline to compile
                # in-process without a deadline. A payload I/O error
                # must fail the attempt.
                if error.errno in _REFUSAL_ERRNOS:
                    raise
                raise RuntimeError(
                    f"Could not start precompile worker: {error}"
                ) from error


def _take_spawn_permit(fd: int) -> bool:
    # Only one reader can take the byte. A concurrent fork may keep a
    # copy of the short-lived writer open, so never block waiting for EOF.
    try:
        return bool(os.read(fd, 1))
    except BlockingIOError:
        return False


def _supervise_precompile(
    control: int,
    gate: int,
    sentinel: int,
    data: int,
    command: list[str],
) -> None:
    """Only the worker imports the application. Its supervisor owns its
    pid from fork through the last group signal, including during exec.
    """
    connection = mp_connection.Connection(control)
    pid = None
    try:
        # No compile if the owner was interrupted inside Process.start.
        if connection.recv_bytes() != _START:
            return
        start_isolated_process_group()
        supervisor = os.getpid()
        inherited = signal.getsignal(signal.SIGCHLD)
        mask = signal.pthread_sigmask(
            signal.SIG_BLOCK, {signal.SIGCHLD, signal.SIGTERM, signal.SIGINT}
        )
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        if not _take_spawn_permit(gate):
            return
        os.close(gate)
        # A supervisor started via spawn_main has the owner's tracker
        # installed. Preserve it across the fork and the worker's exec.
        pid = _fork_worker()
        if pid == 0:
            _die_with_supervisor(supervisor)
            with contextlib.suppress(OSError):
                os.setpgid(0, 0)
            connection.close()
            os.close(sentinel)
            signal.signal(signal.SIGCHLD, inherited)
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)
            os.execv(command[0], command)
        os.close(data)
        with contextlib.suppress(OSError):
            os.setpgid(pid, pid)
        _watch_worker(connection, pid, [])
    except (ConnectionError, EOFError):
        pass
    except OSError as error:
        if pid is None:
            # The sentinel or fork failed before a worker existed.
            kind = _REFUSED if error.errno in _REFUSAL_ERRNOS else _OTHER_ERROR
            connection.send_bytes(
                _FAILED + kind + str(error).encode()[:_START_ERROR_BYTES]
            )
    finally:
        if pid == 0:
            os._exit(1)
        _end_supervisor(pid)


class SupervisedPrecompile(SupervisedWorker):
    """Keep control of a precompile through supervisor startup.

    A fork precompile needs the search process's state. A spawn
    precompile normally execs a clean supervisor that can fork without
    application hooks. Its worker leads a group even during imports.
    Where the script cannot run, the supervisor and worker both use
    the multiprocessing spawn protocol.

    A supervisor can stall before it reads the control socket. On Linux,
    stop it by handle only after preventing launch. Both the fork
    semaphore and the spawn pipe are created only for active workers.
    """

    _bootstrap_socket: tuple[int, os.stat_result] | None = None

    def start(self, *, collection_paused: bool = False) -> None:
        super().start(collection_paused=collection_paused)
        if self._mode == "spawn":
            self._tell(_START)

    def _remember_bootstrap_socket(self, channel: Connection) -> None:
        fd = channel.fileno()
        self._bootstrap_socket = fd, os.fstat(fd)

    def _make_process(
        self, channel: Connection, sender: socket.socket
    ) -> mp.process.BaseProcess:
        if self._mode == "spawn":
            # A one-byte pipe is a single permit shared across exec,
            # including on systems without named semaphores.
            gate, writer = mp.Pipe(duplex=False)
            self._launch_gate = gate
            with writer:
                os.set_blocking(gate.fileno(), False)
                os.write(writer.fileno(), _START)
            self._remember_bootstrap_socket(channel)
            process = _SpawnPrecompileProcess(
                target=self._target, args=self._args, daemon=True
            )
            process.control_fd = channel.fileno()
            process.gate_fd = gate.fileno()
            return process
        if sys.platform == "linux" and hasattr(signal, "pidfd_send_signal"):
            # A container can lack writable shared memory. The control
            # socket still works once the supervisor has started.
            with contextlib.suppress(OSError, ImportError):
                self._launch_gate = mp.get_context("fork").Semaphore(1)
            if self._launch_gate is not None:
                self._remember_bootstrap_socket(channel)
        return super()._make_process(channel, sender)

    def _cancel_bootstrap(self) -> None:
        if not self._prevent_start():
            return
        if sys.platform == "linux" and hasattr(signal, "pidfd_send_signal"):
            self._signal_starting_child(signal.SIGKILL)

    def _tell(self, command: bytes) -> None:
        super()._tell(command)
        if command == _KILL:
            self._cancel_bootstrap()

    def retire(self) -> _RetiredSupervisor | None:
        self._cancel_bootstrap()
        retired = super().retire()
        if isinstance(self._launch_gate, mp_connection.Connection):
            self._launch_gate.close()
        self._launch_gate = None
        return retired

    def _signal_starting_child(self, sig: signal.Signals) -> None:
        """Reach a child stuck in a fork hook or multiprocessing bootstrap."""
        process, sender = self._process, self._sender
        if (
            process is None
            or sender is None
            or sender.fileno() < 0
            or self._bootstrap_socket is None
        ):
            return
        socket_fd, expected = self._bootstrap_socket
        pid = process.pid
        assert pid is not None

        def send() -> bool:
            # Some Python builds expose pidfd_send_signal but not pidfd_open.
            # Linux accepts a /proc/PID directory fd for signalling too.
            fd = (
                os.pidfd_open(pid)
                if hasattr(os, "pidfd_open")
                else os.open(f"/proc/{pid}", os.O_DIRECTORY)
            )
            try:
                # Check *after* opening the handle. An outside wait may
                # already have freed the number, even for another child
                # of ours. Check the original socket for a hangup, even
                # if there is an unread handshake (POLLIN) in the queue.
                poll = select.poll()
                poll.register(sender, select.POLLHUP)
                if not _is_unreaped_child(pid) or poll.poll(0):
                    return False
                # A descendant forked in a child hook can keep the peer
                # open after the original child dies. Require this pid
                # itself to still own the original socket at its fork fd.
                actual = os.stat(f"/proc/{pid}/fd/{socket_fd}")
                if not os.path.samestat(expected, actual):
                    return False
                # No go-ahead yet, so no compiler and possibly no group.
                signal.pidfd_send_signal(fd, sig)
                return True
            finally:
                os.close(fd)

        # Protect the raw fd from interrupts and concurrent forks as in
        # launch. On failure the pending request still prevents a compile.
        with contextlib.suppress(OSError):
            _pidfd_handshake(send)


class PidfdWorker(SupervisedPrecompile):
    """A fork precompile with a Linux handle in place of a second fork.

    The handle stays bound to the original process group even after an
    outside waitpid, including when only a grandchild remains. The owner
    polls that handle for exit. The launch socket is used only until the
    handle is installed, so closing descriptors early cannot fake an exit.
    Before the handshake, a temporary handle can stop the child alone.
    It cannot start a compiler until the owner accepts its group handle.
    """

    _requested: signal.Signals | None = None
    _exited = False
    _supervised = False

    def _make_process(
        self, channel: Connection, sender: socket.socket
    ) -> mp.process.BaseProcess:
        # Linux delivers the parent-death signal when the forking
        # thread exits. An asynchronous caller can hand the future to
        # another thread. Decide here, on the thread doing the fork.
        if threading.current_thread() is not threading.main_thread():
            self._supervised = True
            return super()._make_process(channel, sender)
        self._remember_bootstrap_socket(channel)
        sender.setsockopt(socket.SOL_SOCKET, _SO_PASSPIDFD, 1)
        return mp.get_context("fork").Process(  # pyrefly: ignore[missing-attribute]
            target=_await_pidfd,
            args=(channel, os.getpid(), self._target, self._args),
            daemon=True,
        )

    @property
    def state(self) -> WorkerState:
        return "exited" if self._exited else super().state

    def launch(self, timeout: float) -> bool:
        """Allow the child to compile once we can signal it."""
        sender = self._sender
        if (
            self._supervised
            or sender is None
            or self.pid is not None
            or self.start_error is not None
        ):
            return True
        if not mp_connection.wait([sender], max(0.0, timeout)):
            return False

        def adopt() -> bool:
            old = self._connection
            assert old is not None
            handle = _receive_pidfd(sender)
            if handle is None:
                # The fork succeeded but the child died before the
                # handshake. It could not have started a compiler.
                self._exited = True
                return False
            try:
                _worker_connections.add(handle)
                self._connection = handle
            finally:
                unused = old if self._connection is handle else handle
                unused.close()
                _worker_connections.discard(unused)
            return True

        try:
            acquired = _pidfd_handshake(adopt)
            assert self._process is not None
            self.pid = self._process.pid
        except BaseException as error:
            # Cancellation must not wait for a second handshake.
            if not isinstance(error, OSError):
                self.start_error = type(error).__name__
                raise
            self.start_error = str(error)
            self.start_refused = error.errno in _REFUSAL_ERRNOS
            return True
        if not acquired:
            return True
        with _worker_connections_lock:
            if self._requested is None:
                with contextlib.suppress(OSError):
                    sender.send(b"G", socket.MSG_NOSIGNAL)
            else:
                self._signal(self._requested)
            sender.close()
            _worker_connections.discard(sender)
            self._sender = None
        return True

    def _signal(self, sig: signal.Signals) -> None:
        # Cancellation can retry a close interrupted after retirement.
        handle = self._connection
        if handle is None or handle.closed:
            return
        if self.pid is None:
            self._signal_starting_child(sig)
            return
        fd = handle.fileno()
        try:
            signal.pidfd_send_signal(fd, sig, None, _PIDFD_SIGNAL_PROCESS_GROUP)
        except ProcessLookupError:
            # Isolation can fail before a group exists. The handle still
            # identifies the worker itself, or no process at all.
            with contextlib.suppress(ProcessLookupError):
                signal.pidfd_send_signal(fd, sig)

    def _tell(self, command: bytes) -> None:
        if self._supervised:
            super()._tell(command)
        elif self.state == "running":
            self._requested = (
                signal.SIGTERM if command == _TERMINATE else signal.SIGKILL
            )
            self._signal(self._requested)

    def wait(self, timeout: float = 0.0) -> bool:
        if self._supervised:
            return super().wait(timeout)
        if self.state != "running":
            return True
        deadline = time.monotonic() + max(0.0, timeout)
        if not self.launch(timeout):
            return False
        if self._exited or self.start_error is not None:
            return True
        if self._connection is None or self._connection.closed:
            # As for a closed supervisor connection, a released handle
            # can no longer tell us whether its worker exited.
            self._lost = True
            return True
        if not mp_connection.wait(
            [self.fileno()], max(0.0, deadline - time.monotonic())
        ):
            return False
        assert self._process is not None
        self._signal(signal.SIGKILL)
        # Reap by handle too. A waitpid here could take the status of
        # another child if an outside wait reaped ours and its pid wrapped.
        try:
            info = os.waitid(os.P_PIDFD, self.fileno(), os.WEXITED | os.WNOHANG)
        except ChildProcessError:
            # No status for multiprocessing. Drop its object as in
            # release_exited_process without polling a numeric pid again.
            self._process = None
        else:
            if info is None:
                return False
            self.exitcode = (
                info.si_status if info.si_code == os.CLD_EXITED else -info.si_status
            )
            # Keep multiprocessing's poll and close from waiting again.
            self._process._popen.returncode = self.exitcode  # pyrefly: ignore[missing-attribute]
        self._exited = True
        return True

    def retire(self) -> _RetiredSupervisor | None:
        if not self._supervised and not self._exited:
            self._signal(signal.SIGKILL)
        return super().retire()


def fork_precompile_worker(
    target: Callable[..., object], args: Sequence[object]
) -> SupervisedWorker:
    """Prefer a direct fork when the kernel can identify its group.
    A supervisor preserves the exact status under SIGCHLD=SIG_IGN or a
    custom handler that might reap the compiler before we see its exit.
    """
    if _supports_group_pidfds() and signal.getsignal(signal.SIGCHLD) == signal.SIG_DFL:
        return PidfdWorker("fork", target, args)
    return SupervisedPrecompile("fork", target, args)


class WorkerGroup:
    """The workers that a pool has in flight: started here, and let go of
    here, one by one (``finish``) or all that are left (``close``).

    The group has a worker from before its start until it was let go of,
    whatever interrupts its caller (Ctrl-C) in between: a caller that
    closes its group leaves no worker running and no supervisor unreaped,
    and keeps no worker for that itself. One thread at a time calls a
    group's methods.
    """

    def __init__(self, workers: Iterable[SupervisedWorker] = ()) -> None:
        # A precompile queue already holds its workers in futures and
        # hands them over as a group when it cancels the batch.
        self._workers = list(workers)

    def start(
        self,
        mode: Literal["fork", "spawn"],
        target: Callable[..., object],
        args: Sequence[object],
    ) -> SupervisedWorker:
        """Start a worker (``SupervisedWorker``) and return it.

        Not raised for: a start that failed. The worker is ``not_started``
        then, with ``start_error`` and ``start_refused`` as for one whose
        supervisor could not start it, which is found ``not_started``
        later (``finish``): a caller has one failure to read, whichever
        process could not be started. It holds nothing and is not in the
        group. That includes a signal handler's exception that was raised
        as the start returned: its worker is let go of."""
        worker = SupervisedWorker(mode, target, args)
        self._workers.append(worker)
        try:
            worker.start()
        except Exception as error:
            worker.start_error = f"{type(error).__name__}: {error}"
            worker.start_refused = (
                isinstance(error, OSError) and error.errno in _REFUSAL_ERRNOS
            )
            worker.close()
            self._workers.remove(worker)
        return worker

    def finish(self, worker: SupervisedWorker, timeout: float) -> WorkerOutcome:
        """``SupervisedWorker.finish`` for a worker of the group, which has
        it no longer then. A call that was interrupted (Ctrl-C) leaves the
        worker in the group, for another call or for ``close``."""
        outcome = worker.finish(timeout)
        if worker in self._workers:
            self._workers.remove(worker)
        return outcome

    def running(self) -> int:
        """How many workers of the group are still ``running``
        (``SupervisedWorker.wait``, without a wait)."""
        return sum(not worker.wait() for worker in self._workers)

    def wait_any(self, timeout: float) -> None:
        """Wait up to ``timeout`` seconds for a worker of the group to have
        something to tell (``SupervisedWorker.wait``)."""
        handles = [worker for worker in self._workers if worker._connection is not None]
        # (a worker whose connection was closed has its news already)
        if handles and len(handles) == len(self._workers) and timeout > 0:
            # (a worker has the ``fileno`` of its connection)
            mp_connection.wait(handles, timeout)  # pyrefly: ignore[bad-argument-type]

    def close(self) -> None:
        """Kill the workers that are in flight and let go of every one
        (``SupervisedWorker.discard``); each has its ``outcome`` then.

        Every worker is killed before any is waited for, and they share
        one deadline: a batch of stuck workers holds the caller for
        ``KILL_WAIT_SECONDS``, not for that long each. No other call may
        follow this one, so a step that raises (an interrupt, a signal
        handler's exception) does not keep the other workers from theirs,
        and a worker that such a step left is let go of in a second pass.
        The first error is raised afterwards. Ends with the wait for the
        supervisors that were let go last
        (``release_retired_supervisors``)."""
        error: BaseException | None = None
        for worker in list(self._workers):
            try:
                worker.kill()
            except BaseException as e:
                error = error or e
        deadline = time.monotonic() + KILL_WAIT_SECONDS
        for _ in range(2):
            for worker in list(self._workers):
                try:
                    worker.discard(deadline)
                    self._workers.remove(worker)
                except BaseException as e:
                    error = error or e
        try:
            release_retired_supervisors()
        except BaseException as e:
            error = error or e
        if error is not None:
            raise error


if __name__ == "__main__" and sys.argv[1] == "precompile":
    control, gate, sentinel, data = map(int, sys.argv[2:6])
    _supervise_precompile(control, gate, sentinel, data, sys.argv[6:])
elif __name__ == "__main__":
    _, control_fd, worker_pid, sentinel_fd, ready_fd, commands = sys.argv
    _watch_worker(
        mp_connection.Connection(int(control_fd)),
        int(worker_pid),
        [bytes([command]) for command in bytes.fromhex(commands)],
        int(sentinel_fd),
        mp_connection.Connection(int(ready_fd), readable=False),
    )
