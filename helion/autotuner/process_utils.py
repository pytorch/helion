from __future__ import annotations

import contextlib
import gc
import multiprocessing as mp
import os
import signal
import sys
import threading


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
    global _start_in_progress
    if sys.platform == "win32" or not isinstance(process, mp.context.ForkProcess):
        process.start()
        return
    with _start_without_collection_lock:
        enabled = gc.isenabled()
        try:
            _start_in_progress = (threading.get_ident(), enabled)
            gc.disable()
            process.start()
        finally:
            if enabled:
                gc.enable()
            _start_in_progress = None


def _reset_start_state_in_child() -> None:
    """After any fork: a child inherits the start lock and the collection
    setting as the fork found them. A fork by another thread during a start
    (a data loader's, a user's pool) would otherwise leave the child's lock
    held and its collection off for good. A worker forked by the start keeps
    collection off until :func:`isolate_forked_worker`."""
    global _start_without_collection_lock, _start_in_progress
    _start_without_collection_lock = threading.Lock()
    if _start_in_progress is not None:
        starter, enabled = _start_in_progress
        _start_in_progress = None
        if enabled and starter != threading.get_ident():
            gc.enable()


if sys.platform != "win32":
    os.register_at_fork(after_in_child=_reset_start_state_in_child)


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


def signal_process_tree(process: mp.process.BaseProcess, sig: signal.Signals) -> None:
    pid = process.pid
    if pid is None:
        # Never started (its launch failed, say): nothing to signal, and
        # ``terminate``/``kill`` raise an AttributeError for such a process.
        return
    if signal_process_group(pid, sig):
        return
    with contextlib.suppress(OSError):
        if sig == signal.SIGTERM:
            process.terminate()
        else:
            process.kill()
