"""``capture_output``: what it captures, and what it leaves behind."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import errno
import gc
import io
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING
from typing import Callable
from unittest.mock import Mock

import pytest

from helion.autotuner import logger as logger_module
from helion.autotuner.logger import _read_capture
from helion.autotuner.logger import capture_output
from helion.autotuner.process_utils import isolate_forked_worker
from helion.autotuner.process_utils import start_without_collection

if sys.platform != "win32":
    import resource

if TYPE_CHECKING:
    from multiprocessing.connection import Connection

pytestmark = pytest.mark.cpu_only

_needs_fork = pytest.mark.skipif(
    "fork" not in mp.get_all_start_methods(), reason="requires the fork start method"
)


def _join(process: mp.process.BaseProcess, timeout: float) -> None:
    """Join a forked test worker, killing it if it outlives ``timeout``."""
    process.join(timeout)
    if process.is_alive():
        process.kill()
        process.join()


def _use_streams_of_its_own() -> None:
    """Give a fork target stdout and stderr of its own: two devices, which
    the capture file is not, each another one (so that a swap shows), and
    nothing of pytest's capture."""
    sys.stdout = open(os.devnull, "w")
    sys.stderr = open("/dev/zero", "w")


def _stream_devices() -> list[int]:
    return [os.fstat(f.fileno()).st_rdev for f in (sys.stdout, sys.stderr)]


def _fail_the_flushes_with_text_buffered(shared: bool) -> tuple[bool, list[str]]:
    """What reaches the files of stdout and stderr (one file and one
    descriptor for both if ``shared``) after a capture whose flushes at the
    exit failed with text of the block still in their buffers; and whether
    the exit raised the flush's error."""
    with tempfile.TemporaryDirectory() as tmp:
        paths = [Path(tmp, name) for name in ("stdout", "stderr")]
        # Regular files: block-buffered, so the text waits for the flush.
        sys.stdout = open(paths[0], "w")
        sys.stderr = (
            open(sys.stdout.fileno(), "w", closefd=False)
            if shared
            else open(paths[1], "w")
        )
        limit = resource.getrlimit(resource.RLIMIT_FSIZE)
        raised = False
        try:
            with capture_output():
                sys.stdout.write("out inside the block")
                sys.stderr.write("err inside the block")
                # Every write to a regular file fails from here on (EFBIG),
                # as on a full filesystem under the capture.
                signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
                resource.setrlimit(resource.RLIMIT_FSIZE, (0, limit[1]))
        except OSError as e:
            raised = e.errno == errno.EFBIG
        resource.setrlimit(resource.RLIMIT_FSIZE, limit)
        for stream in (sys.stdout, sys.stderr):
            stream.write("after it\n")
            stream.flush()
        texts = [path.read_text() if path.exists() else "" for path in paths]
        return raised, texts


def _write_past_a_failing_flush(conn: Connection) -> None:
    """Fork target: ``_fail_the_flushes_with_text_buffered``, with a file
    for each stream and with one descriptor for both."""
    outcomes = [
        _fail_the_flushes_with_text_buffered(shared) for shared in (False, True)
    ]
    conn.send(outcomes)
    os._exit(0)


def _interrupt_a_flush(conn: Connection) -> None:
    """Fork target: whether the interrupt reached the caller, both streams
    have their descriptors back and no descriptor is left open, after a
    capture whose flush of stdout at the exit was interrupted, and after
    one whose flush of stdout failed and that of stderr was interrupted;
    and the captured text, which stderr held in its buffer."""
    # The descriptors are counted: a collection between two counts would
    # close those that garbage holds (the streams of the case before, which
    # the interrupt's traceback keeps), and read as a leak.
    gc.disable()
    outcomes = []
    full = OSError(errno.ENOSPC, "full")
    # (only stderr's first flush is interrupted: the one that would drop
    # its text returns, so the interrupt raised is the one collected after
    # stdout's error)
    for of_stdout, of_stderr in (
        (KeyboardInterrupt, None),
        (full, [KeyboardInterrupt, None]),
    ):
        _use_streams_of_its_own()
        before = _stream_devices()
        open_before = len(os.listdir("/proc/self/fd"))
        raised = False
        try:
            with capture_output() as captured:
                sys.stderr.write("err inside the block")
                sys.stdout.flush = Mock(side_effect=of_stdout)  # type: ignore[method-assign]
                if of_stderr:
                    sys.stderr.flush = Mock(side_effect=of_stderr)  # type: ignore[method-assign]
        except KeyboardInterrupt:
            raised = True
        restored = before == _stream_devices()
        leaked = open_before != len(os.listdir("/proc/self/fd"))
        outcomes.append((raised, restored, not leaked, captured[0]))
    conn.send(outcomes)
    os._exit(0)


def _stall_capturing_output(tmp: str) -> None:
    """Fork target: a worker inside ``capture_output`` (its capture file made
    under ``tmp``) until it is killed."""
    isolate_forked_worker()
    tempfile.tempdir = tmp
    _use_streams_of_its_own()
    with capture_output():
        with open(os.path.join(tmp, "ready"), "w"):
            pass
        time.sleep(3600)


def _capture_carriage_returns(conn: Connection) -> None:
    r"""Fork target: what ``capture_output`` makes of "\r\n" and "\r" written
    to the descriptor."""
    _use_streams_of_its_own()
    with capture_output() as captured:
        os.write(sys.stdout.fileno(), b"a\r\nb\rc\n")
    conn.send(captured[0])
    os._exit(0)


def _capture_with_a_failing_flush(conn: Connection) -> None:
    """Fork target: whether ``capture_output`` gives stdout and stderr back
    their descriptors when the flush at its exit fails."""
    _use_streams_of_its_own()
    files = (sys.stdout, sys.stderr)
    before = _stream_devices()
    # (not inheritable: Python opened them)
    inheritable = [os.get_inheritable(f.fileno()) for f in files]
    raised = False
    try:
        with capture_output():
            # As when the capture's filesystem is full.
            sys.stdout.flush = Mock(side_effect=OSError(errno.ENOSPC, "full"))  # type: ignore[method-assign]
    except OSError:
        raised = True
    after = _stream_devices()
    kept = inheritable == [os.get_inheritable(f.fileno()) for f in files]
    distinct = before[0] != before[1]
    conn.send((raised, distinct and before == after, kept and not any(inheritable)))
    os._exit(0)


def _interrupt_the_block_over_a_failing_flush(conn: Connection) -> None:
    """Fork target: which error reaches the caller of a capture whose block
    is interrupted and whose flush of stdout at the exit then fails, and
    whether both streams have their descriptors back."""
    _use_streams_of_its_own()
    before = _stream_devices()
    raised = "nothing"
    try:
        with capture_output():
            sys.stdout.flush = Mock(side_effect=OSError(errno.ENOSPC, "full"))  # type: ignore[method-assign]
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        raised = "the interrupt"
    except OSError:
        raised = "the flush's error"
    conn.send((raised, before == _stream_devices()))
    os._exit(0)


def _run_isolated(target: Callable[[Connection], None], conn: Connection) -> None:
    """Fork target: ``target``, collecting nothing of the parent's (a CUDA
    object an earlier test of the pytest worker left in a garbage cycle
    aborts a forked child that frees it)."""
    isolate_forked_worker()
    target(conn)


def _result_of(target: Callable[[Connection], None]) -> object:
    """What the fork target ``target`` sends."""
    ctx = mp.get_context("fork")
    parent_conn, child_conn = ctx.Pipe()
    process = ctx.Process(target=_run_isolated, args=(target, child_conn))
    start_without_collection(process)
    # (a child that dies before it sends then reads as end-of-file)
    child_conn.close()
    try:
        assert parent_conn.poll(30)
        return parent_conn.recv()
    finally:
        _join(process, 30)


@pytest.mark.skipif(sys.platform == "win32", reason="reads with os.pread")
def test_reading_the_capture_leaves_its_offset_alone() -> None:
    # A child forked inside the capture shares the file's offset: its
    # next write has to land after what is there, not at a rewound place.
    with tempfile.TemporaryFile() as tmp:
        tmp.write(b"a\r\nb\rc\n")
        tmp.flush()
        # Neither the start nor the end, where a seek and a full read
        # would leave it too.
        os.lseek(tmp.fileno(), 3, os.SEEK_SET)
        assert _read_capture(tmp) == "a\nb\nc\n"
        assert os.lseek(tmp.fileno(), 0, os.SEEK_CUR) == 3


@_needs_fork
def test_captured_output_reads_as_text() -> None:
    # Universal newlines, as the capture file always read.
    assert _result_of(_capture_carriage_returns) == "a\nb\nc\n"


@_needs_fork
def test_failed_flush_still_restores_the_descriptors() -> None:
    # The flush's error reaches the caller, and stdout and stderr are the
    # devices they were, not the capture file, and no more inheritable
    # than they were.
    assert _result_of(_capture_with_a_failing_flush) == (True, True, True)


@_needs_fork
def test_text_stuck_in_a_failed_flush_does_not_reach_the_stream() -> None:
    # A flush that fails keeps its bytes in the stream's buffer, and the
    # next one would write them to the stream the capture gave back.
    assert _result_of(_write_past_a_failing_flush) == [
        (True, ["after it\n", "after it\n"]),
        # One descriptor for both streams, and one file.
        (True, ["after it\n" * 2, ""]),
    ]


@_needs_fork
@pytest.mark.skipif(sys.platform != "linux", reason="counts /proc/self/fd")
def test_interrupted_flush_still_gives_both_descriptors_back() -> None:
    assert _result_of(_interrupt_a_flush) == [
        # stderr is flushed into the capture all the same: its text would
        # otherwise reach the stream once the descriptor is given back.
        (True, True, True, "err inside the block"),
        # The interrupt of the second flush is raised, not the first one's
        # error, which a caller may take for a failed compile.
        (True, True, True, ""),
    ]


@_needs_fork
def test_failing_flush_does_not_replace_an_interrupt_of_the_block() -> None:
    # A caller would take the flush's error for a failed compile and go on.
    assert _result_of(_interrupt_the_block_over_a_failing_flush) == (
        "the interrupt",
        True,
    )


@_needs_fork
def test_killed_worker_leaves_no_capture_file() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        process = mp.get_context("fork").Process(
            target=_stall_capturing_output, args=(tmp,)
        )
        start_without_collection(process)
        try:
            ready = os.path.join(tmp, "ready")
            deadline = time.monotonic() + 60
            while not os.path.exists(ready) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert os.path.exists(ready)
        finally:
            process.kill()
            process.join()
        assert os.listdir(tmp) == ["ready"]


def test_streams_without_a_descriptor_are_captured_and_put_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout, stderr = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    with pytest.raises(RuntimeError), capture_output() as captured:
        sys.stdout.write("out\n")
        sys.stderr.write("err\n")
        raise RuntimeError
    assert sys.stdout is stdout and sys.stderr is stderr
    assert captured[0] == "out\nerr\n"
    assert stdout.getvalue() == stderr.getvalue() == ""


class _SysInterruptedAtStderr:
    """``sys``, with a Ctrl-C at the first assignment of ``stderr``."""

    def __init__(self) -> None:
        object.__setattr__(self, "interrupts", [KeyboardInterrupt()])

    def __getattr__(self, name: str) -> object:
        return getattr(sys, name)

    def __setattr__(self, name: str, value: object) -> None:
        interrupts = object.__getattribute__(self, "interrupts")
        if name == "stderr" and interrupts:
            raise interrupts.pop()
        setattr(sys, name, value)


def test_interrupt_between_the_streams_puts_both_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout, stderr = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    # stdout is on the capture and stderr not yet when the interrupt comes.
    monkeypatch.setattr(logger_module, "sys", _SysInterruptedAtStderr())
    with pytest.raises(KeyboardInterrupt), capture_output():
        pytest.fail("the block is not reached")
    assert sys.stdout is stdout and sys.stderr is stderr


@pytest.mark.parametrize("descriptors", [True, False])
@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, TimeoutError])
def test_interrupt_waiting_to_restore(monkeypatch, tmp_path, descriptors, interrupt):
    lock = logger_module._capture_lock

    class InterruptOnce:
        # Descriptor captures acquire the lock for flushing first.
        remaining = 1 if descriptors else 0

        def __enter__(self):
            self.remaining -= 1
            if self.remaining == -1:
                raise interrupt
            return lock.__enter__()

        def __exit__(self, *exc):
            return lock.__exit__(*exc)

    with open(tmp_path / "out", "w") if descriptors else io.StringIO() as stream:
        monkeypatch.setattr(sys, "stdout", stream)
        monkeypatch.setattr(sys, "stderr", stream)
        with pytest.raises(interrupt), capture_output():
            monkeypatch.setattr(logger_module, "_capture_lock", InterruptOnce())
        assert sys.stdout is stream and sys.stderr is stream
        assert not logger_module._python_captures
        assert not logger_module._DescriptorRedirect.active
        stream.write("restored")
        stream.flush()
        if descriptors:
            assert (tmp_path / "out").read_text() == "restored"
        else:
            assert stream.getvalue() == "restored"


def _out_of_order() -> tuple[str, str, str]:
    # Each capture must let the others enter and leave. The middle
    # one and then the first one leave while the last is still active.
    ready = [threading.Event() for _ in range(3)]
    exit_now = [threading.Event() for _ in range(3)]

    def capture(i: int) -> str:
        with capture_output() as result:
            sys.stdout.write(f"{i} in\n")
            ready[i].set()
            assert exit_now[i].wait(10)
            if i == 2:
                sys.stderr.write("last out\n")
        return result[0]

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = []
        for i in range(3):
            futures.append(pool.submit(capture, i))
            assert ready[i].wait(10)
        for i in (1, 0, 2):
            exit_now[i].set()
            futures[i].result(timeout=10)
    return futures[0].result(), futures[1].result(), futures[2].result()


def test_overlapping_python_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    stdout, stderr = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    assert _out_of_order() == ("0 in\n", "1 in\n", "2 in\nlast out\n")
    assert sys.stdout is stdout and sys.stderr is stderr


def _overlap_descriptors(conn: Connection) -> None:
    _use_streams_of_its_own()
    before = _stream_devices()
    result = _out_of_order()
    conn.send((result, before == _stream_devices()))
    os._exit(0)


@_needs_fork
def test_overlapping_descriptors() -> None:
    assert _result_of(_overlap_descriptors) == (
        ("0 in\n", "1 in\n", "2 in\nlast out\n"),
        True,
    )
