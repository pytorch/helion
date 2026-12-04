"""Render autotune candidates in forked worker processes.

CuTe code generation is pure Python that takes seconds per config (15-22 s
for a 128K-row flash kernel), has no Triton-style precompile entry point and
needs only the bound kernel and the config; the CuTe DSL JIT happens later,
at the first call in the parent. A batch of candidates therefore renders in
children forked one per config, up to ``jobs`` ahead of the autotuner, which
loads, JIT-compiles and times the earlier configs meanwhile.

A child forked after the parent initialised CUDA must not touch the driver
(torch refuses with "Cannot re-initialize CUDA in forked subprocess"). Code
generation reads a few device facts through ``torch.cuda``: the current
device index, device properties, capability and name (the MMA-support probe,
shared-memory budgets, SM counts). The parent captures them for the kernel's
device before forking (:meth:`CudaDeviceFacts.capture`) and the child serves
them from that snapshot (:meth:`CudaDeviceFacts.install`). Any other CUDA
call in a child still fails loudly; the parent then renders that config
itself, so a new CUDA dependency in code generation degrades to the serial
path rather than to wrong code. Code generation is a function of the config
and of the bound kernel's state, so a worker's source is the source the
parent would generate at the moment of the fork; the facts it records on
the kernel stay in the child, but for what the backend sends with the
source (``Backend.render_record``; see
``BoundKernel.prime_rendered_code``), and it publishes no guard facts or
specializations on its copy of the kernel (:func:`in_render_worker`).

Where every input extent of the bound kernel is concrete (static shapes
over real tensors) code generation has no input size to specialize, and
the parent's own renders leave no specialized size to the workers forked
afterwards. Where one is symbolic
(``static_shapes=False``; also the fake tensors of an outer trace, whose
symbolic sizes stay symbolic under static shapes) the state changes: a
config the parent generates itself leaves the sizes its code generation
specialized in the bound kernel's shape environment, and the workers
forked afterwards generate with those integers. The parent generates a
config whose worker failed or timed out, which includes every config that
code generation refuses, a config taken while workers left behind fill
the pool (``RenderAhead``), and a batch of fewer than two. On a backend
whose renders register specializations on the kernel (CuTe), a selected config
whose timed source came from a worker is rendered again in the parent,
after the search and outside its budget
(``BoundKernel.prime_rendered_code``), and that render can differ from
the source the search timed. A selected config the parent rendered itself
keeps the code it was timed with; a fresh process can still generate
other code for it. See ``KNOWN_GAPS.md``,
to-code-specializes-sizes-for-later-configs; a render that compares a size
with 1 leaves its answer there in the same way
(render-history-changes-source).

On the others (Triton) the backend's hooks register nothing, and the kernel
loaded from a worker's source is the one that runs wherever it stays cached,
like one rendered in the parent (``Backend.render_registers_specializations``);
the parent publishes the guard facts when it loads the source. For them the
pool hands out a worker's source only when it is the one the parent would
render now (:func:`shape_env_state`, as :class:`RenderAhead`'s
``shape_state``): the worker's render left that state as it was at the fork,
and the parent's is still that one. Otherwise the future turns ``stale`` and
the parent renders the config itself, which records what the render learns
for the workers forked after it; a batch then gets the sources, and the
parent that state, of a batch rendered in turn without workers. Triton's
ephemeral compile cache still evicts the winner of a
``BoundKernel.autotune`` search, which is then rendered again. A backend
that renders the selected config again is not given the check: every stale
config would move the parent's state under the sources already timed.

Triton, which has a precompile pool, renders a batch in these workers too,
ahead of the precompiles: a megakernel's code generation takes a second or
more per config. The workers serve kernels on NVIDIA GPUs only; kernels on
other devices (ROCm, XPU, MTIA, CPU) render in the parent.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import multiprocessing as mp
import os
import pickle
import signal
import sys
import threading
import time
import traceback
from typing import TYPE_CHECKING
from typing import Callable
from typing import Literal

import torch
from torch._dynamo.convert_frame import compile_lock

from .logger import capture_output
from .precompile_future import _write_result_file
from .process_utils import isolate_forked_worker
from .process_utils import process_exited
from .process_utils import release_exited_process
from .process_utils import signal_process_tree
from .process_utils import start_isolated_process_group
from .process_utils import start_without_collection

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..runtime.config import Config
    from ..runtime.kernel import BoundKernel
    from .logger import AutotuningLogger

_log = logging.getLogger(__name__)

# Without HELION_AUTOTUNE_PRECOMPILE_JOBS the pool uses this many workers at
# most: each forked child copies the parent pages it touches while rendering
# (about 1 GB on a flash kernel), and a batch rarely benefits from more.
DEFAULT_MAX_JOBS = 32

# True in a render worker, for the rest of its life (it exits after rendering).
_in_render_worker = False


def in_render_worker() -> bool:
    """Whether this process is a forked render worker.

    Its kernel is a copy that dies with it, so code generation publishes
    nothing on it there: the locks that guard publication may have been held
    by another parent thread at the fork, and the worker's copies then never
    open. The parent publishes for the config that runs, when it renders the
    config again or loads the worker's source
    (``BoundKernel.prime_rendered_code``).
    """
    return _in_render_worker


_DeviceLike = int | str | torch.device | None
RenderStatus = Literal[
    "pending", "ok", "error", "timeout", "unavailable", "cancelled", "cached", "stale"
]


def shape_env_state(kernel: BoundKernel) -> object:
    """What code generation records on ``kernel``'s environment.

    The shape environment's replacements (a size that a comparison resolved,
    which later renders read), its number of guards, the size equalities a
    render keys the kernel on (``keyed_size_equalities``, which the parent
    publishes as guard facts), and the blocks: a render can allocate a
    reduction block (the tensor-descriptor check does, for a slice of size
    1), which later renders find in ``env.block_sizes``, or clear the
    ``literal_size`` mark of one it reuses; and the names the host function
    imports (``global_imports``: a render adds the source module for a named
    Triton helper, or ``struct.unpack`` for a float literal that is not
    finite). Equal before and after a render, the render left nothing that a
    later render reads or that this process publishes. So is the number of
    runtime asserts the shape environment deferred: one adds axioms that
    later renders prove with, without a guard. These are the facts known to
    carry over between renders; the shape environment's value ranges are
    not counted.
    """
    env = kernel.env
    # The blocks first: printing a symbolic size looks its replacements up,
    # which can shorten a chain of them in place.
    blocks = tuple(
        (block.reduction, str(block.size), block.literal_size)
        for block in env.block_sizes
    )
    replacements = sorted(f"{k}={v}" for k, v in env.shape_env.replacements.items())
    equalities = sorted(f"{k}={v}" for k, v in env.keyed_size_equalities)
    return (
        tuple(replacements),
        len(env.shape_env.guards),
        tuple(equalities),
        blocks,
        tuple(sorted(kernel.host_function.global_imports)),
        env.shape_env.num_deferred_runtime_asserts,
    )


@dataclasses.dataclass(frozen=True)
class CudaDeviceFacts:
    """The ``torch.cuda`` facts code generation reads, captured before a fork."""

    current: int
    properties: dict[int, object]
    capability: dict[int, tuple[int, int]]
    name: dict[int, str]

    @staticmethod
    def capture(device: torch.device) -> CudaDeviceFacts | None:
        """Snapshot the facts of ``device`` and the current device (None off CUDA)."""
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        current = torch.cuda.current_device()
        indices = sorted({current, current if device.index is None else device.index})
        return CudaDeviceFacts(
            current=current,
            properties={i: torch.cuda.get_device_properties(i) for i in indices},
            capability={i: torch.cuda.get_device_capability(i) for i in indices},
            name={i: torch.cuda.get_device_name(i) for i in indices},
        )

    def index(self, device: _DeviceLike) -> int:
        """The captured index ``device`` refers to (``None`` is the current one)."""
        if device is None:
            index = self.current
        elif isinstance(device, int):
            index = device
        else:
            if isinstance(device, str):
                device = torch.device(device)
            index = self.current if device.index is None else device.index
        if index not in self.properties:
            raise RuntimeError(
                f"CUDA device {index} was not captured before forking the render worker"
            )
        return index

    def install(self) -> None:
        """Serve the snapshot from ``torch.cuda`` in a forked render worker.

        Process-wide and never undone: the worker exits after rendering.
        """
        facts = self
        torch.cuda.current_device = lambda: facts.current  # pyrefly: ignore[bad-assignment]
        torch.cuda.get_device_properties = (  # pyrefly: ignore[bad-assignment]
            lambda device=None: facts.properties[facts.index(device)]
        )
        torch.cuda.get_device_capability = (  # pyrefly: ignore[bad-assignment]
            lambda device=None: facts.capability[facts.index(device)]
        )
        torch.cuda.get_device_name = (  # pyrefly: ignore[bad-assignment]
            lambda device=None: facts.name[facts.index(device)]
        )


def _render_in_child(
    kernel: BoundKernel,
    config: Config,
    facts: CudaDeviceFacts | None,
    result_path: str,
    shape_state: Callable[[BoundKernel], object] | None = None,
) -> None:
    """Fork target: render ``config`` and leave the source at ``result_path``,
    with the kernel's ``shape_state`` after the render."""
    global _in_render_worker
    _in_render_worker = True
    start_isolated_process_group()
    isolate_forked_worker()
    # Code generation takes Dynamo's compile lock. Another parent thread may
    # have held it at the fork (a torch.compile, another kernel's render),
    # which leaves this copy locked for good. It is made new, in place for
    # every module that imported it; the worker owes no release of a hold
    # the forking thread had either, since it ends in os._exit.
    compile_lock._at_fork_reinit()  # pyrefly: ignore[missing-attribute]
    status = 0
    captured: list[str] = [""]
    try:
        if facts is not None:
            facts.install()
        started = time.perf_counter()
        with capture_output() as captured:
            code = kernel.to_triton_code(
                config, emit_repro_caller=kernel.settings.print_output_code
            )
        elapsed = time.perf_counter() - started
        _write_result_file(
            result_path,
            {
                "status": "ok",
                "code": code,
                "record": kernel.env.backend.render_record(kernel, config),
                "elapsed": elapsed,
                "shape_state": None if shape_state is None else shape_state(kernel),
            },
        )
    except Exception as error:
        status = 1
        with contextlib.suppress(Exception):
            _write_result_file(
                result_path,
                {
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                    "captured_output": captured[0] or None,
                },
            )
    finally:
        os._exit(status)


# How long a worker is waited for after SIGKILL before it is left behind
# (``RenderFuture._reap_killed``).
_REAP_TIMEOUT_SECONDS = 10.0


def _wait_for_exit(process: mp.process.BaseProcess, timeout: float) -> bool:
    """Wait up to ``timeout`` seconds for ``process`` to exit and reap it;
    whether it has.

    ``process.join(timeout)`` is no such wait: once the child has closed its
    end of the sentinel it calls ``waitpid`` without ``WNOHANG``, which a
    child still in teardown holds for as long as that takes. Nor is a wait
    on the sentinel: a process the worker left behind may hold it open
    after the worker has exited. This polls (``process_exited``), as
    ``benchmark_worker._poll_until_reaped`` does.
    """
    deadline = time.monotonic() + max(0.0, timeout)
    while not process_exited(process):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    return True


# Workers that outlived their SIGKILL (``RenderFuture._reap_killed``).
_left_behind: list[mp.process.BaseProcess] = []
_left_behind_lock = threading.Lock()


def _reset_left_behind_in_child() -> None:
    """A forked child starts with no workers left behind and a lock of its
    own: the workers are its parent's children, and another parent thread
    may have held the lock at the fork (a data loader's or a user's fork
    while a search runs), which would leave the child's copy locked."""
    global _left_behind_lock
    _left_behind_lock = threading.Lock()
    _left_behind.clear()


if sys.platform != "win32":
    os.register_at_fork(after_in_child=_reset_left_behind_in_child)


def _leave_behind(process: mp.process.BaseProcess) -> None:
    """Keep a worker that outlived its SIGKILL for ``_reap_left_behind``,
    and take it off ``multiprocessing``'s list of children.

    ``multiprocessing`` joins every child on that list without a timeout
    when the process exits (``util._exit_function``, at interpreter exit
    and at the end of a ``multiprocessing`` child), so one worker stuck in
    uninterruptible I/O would hold the exit of a script whose search had
    long gone on without it. The list is private to ``multiprocessing``
    (``multiprocessing.process._children``, a set, in CPython 3.10 to
    3.14).
    """
    mp.process._children.discard(process)  # pyrefly: ignore[missing-attribute]
    with _left_behind_lock:
        _left_behind.append(process)


def _reap_left_behind() -> None:
    """Reap and release the workers left behind that have exited since
    (``multiprocessing`` no longer does: ``_leave_behind``). Run whenever
    the pool reaps a worker or closes, so a worker that came out of its
    stall while a search still uses the pool does not keep its process
    object, with two pipe descriptors, or stay a zombie; one that comes
    out of it after the last close does, until the process exits. Every
    exited worker is released whatever one release raises (an interrupt):
    the first error is raised afterwards."""
    with _left_behind_lock:
        exited = [process for process in _left_behind if process_exited(process)]
        _left_behind[:] = [p for p in _left_behind if p not in exited]
    error: BaseException | None = None
    for process in exited:
        try:
            # (without an exit status ``close`` would refuse it: dropped)
            if process.exitcode is not None:
                release_exited_process(process)
        except BaseException as e:
            if error is None:
                error = e
    if error is not None:
        raise error


def _left_behind_alive() -> int:
    """The workers left behind that have not exited: they still hold the
    pages they copied, and count as render workers alive
    (``RenderAhead._start_ahead``)."""
    with _left_behind_lock:
        return sum(1 for process in _left_behind if not process_exited(process))


@dataclasses.dataclass
class RenderFuture:
    """One config's render in a forked worker."""

    config: Config
    result_path: str
    timeout: float
    process: mp.process.BaseProcess | None = None
    start_time: float | None = None
    status: RenderStatus = "pending"
    code: str | None = None
    # What the worker's code generation recorded for the searching process
    # (``Backend.render_record``).
    record: object = None
    # The kernel's shape state (``RenderAhead``'s ``shape_state``) in the
    # parent when the worker was forked, and in the worker after its render.
    forked_shape_state: object = None
    rendered_shape_state: object = None
    # The worker's wall time for the render (code generation only).
    elapsed: float | None = None
    error: str | None = None

    def seconds_left(self) -> float:
        if self.start_time is None:
            return self.timeout
        return self.timeout - (time.time() - self.start_time)

    def running(self) -> bool:
        return (
            self.process is not None
            and self.status == "pending"
            and not process_exited(self.process)
        )

    def wait(self) -> None:
        """Block until the render finished or timed out and record the outcome.

        The timeout is a deadline on this wait, counted from the worker's
        start: a worker that has exited by the time it is waited for is
        accepted however long it ran.
        """
        process = self.process
        if process is None or self.status != "pending":
            return
        if not _wait_for_exit(process, self.seconds_left()):
            signal_process_tree(process, signal.SIGTERM)
            _wait_for_exit(process, 10)
            # Also when the worker went at SIGTERM: for what it started
            # and left in its process group.
            signal_process_tree(process, signal.SIGKILL)
            try:
                self._reap_killed()
            finally:
                self.status = "timeout"
            self._remove_result()
            return
        self._release_process()
        _reap_left_behind()
        error: str | None = None
        try:
            with open(self.result_path, "rb") as f:
                message: dict[str, object] = pickle.load(f)
            if message["status"] == "ok":
                self.code = str(message["code"])
                self.record = message["record"]
                self.elapsed = float(message["elapsed"])  # pyrefly: ignore[bad-argument-type]
                self.rendered_shape_state = message.get("shape_state")
            else:
                error = str(message.get("traceback") or message.get("error"))
        except FileNotFoundError:
            error = "the render worker exited without writing a result"
        except Exception as load_error:
            # A result that cannot be read (no descriptor left, an I/O error,
            # a damaged or incomplete file), that this process cannot load
            # (the backend's record in it, ``Backend.render_record``) or that
            # is not what a render leaves (no status, no record or time) is
            # a failed render, like every worker problem: the parent renders
            # the config itself.
            error = (
                "the render worker's result does not load: "
                f"{type(load_error).__name__}: {load_error}\n"
                f"{traceback.format_exc()}"
            )
        finally:
            self._remove_result()
        if error is None:
            self.status = "ok"
        else:
            self.status = "error"
            self.code = None
            self.record = None
            self.error = error

    def kill(self) -> None:
        """SIGKILL a render still in flight, without waiting for it."""
        process = self.process
        # (not a worker the system reaped: its pid may be another's by now)
        if (
            process is not None
            and self.status == "pending"
            and not process_exited(process)
        ):
            signal_process_tree(process, signal.SIGKILL)

    def cancel(self, deadline: float | None = None) -> None:
        """Kill a render still in flight (its source is no longer wanted)
        and reap it, until ``deadline`` (``time.monotonic()``; by default
        ``_REAP_TIMEOUT_SECONDS`` from now)."""
        if self.process is not None and self.status == "pending":
            self.kill()
            try:
                self._reap_killed(deadline)
            finally:
                self.status = "cancelled"
        self._remove_result()

    def _reap_killed(self, deadline: float | None = None) -> None:
        """Reap the worker after its SIGKILL, until ``deadline`` (by default
        ``_REAP_TIMEOUT_SECONDS`` from now).

        A worker that has not gone by then (stuck in uninterruptible I/O:
        the ``fsync`` of its result file) is left behind with a warning, its
        process object unclosed: the search goes on, and the pool reaps
        the worker once it has exited (``_leave_behind``,
        ``_reap_left_behind``). It holds no device state.
        """
        process = self.process
        assert process is not None
        try:
            if deadline is None:
                deadline = time.monotonic() + _REAP_TIMEOUT_SECONDS
            _reap_left_behind()
            exited = _wait_for_exit(process, deadline - time.monotonic())
        except BaseException:
            # An interrupt (Ctrl-C) during the wait, or in the release of
            # a worker left behind earlier: the future gets its final
            # status, so no later cancel comes back for the worker.
            # It is handed to the pool's later reaps like one that outlived
            # the deadline, which also takes it off the list of children
            # that ``multiprocessing`` joins at exit.
            self.process = None
            _leave_behind(process)
            raise
        if exited:
            self._release_process()
            return
        self.process = None
        # Read before the worker is handed over: another thread's pool may
        # reap and close it from then on, and a closed object has no pid.
        pid = process.pid
        _leave_behind(process)
        _log.warning(
            "Render worker %s did not exit within %.0fs of SIGKILL; left behind",
            pid,
            _REAP_TIMEOUT_SECONDS,
        )

    def _release_process(self) -> None:
        """Close the joined worker's process object.

        It holds two pipe descriptors until it is closed or collected, and
        the futures of a batch live until the batch is benchmarked: unclosed,
        a few hundred configs reach the usual limit of 1024 open files.
        """
        process = self.process
        assert process is not None
        # Cleared first: a close that is interrupted (Ctrl-C) leaves an
        # object that ``cancel`` could neither ask nor join, and its error
        # would end the pool's cleanup of the other workers.
        self.process = None
        # (a worker without an exit status, which the system reaped itself
        # with SIGCHLD ignored, is dropped there: ``close`` would refuse it)
        release_exited_process(process)

    def _remove_result(self) -> None:
        # The result, and what a worker killed while writing it left.
        for path in (self.result_path, f"{self.result_path}.tmp"):
            with contextlib.suppress(OSError):
                os.remove(path)


class RenderAhead:
    """Render a batch's configs in forked workers, ``jobs`` ahead of a consumer.

    ``take(i)`` returns the i-th config's future, complete: it starts workers
    for the configs up to ``jobs`` positions ahead (never more than ``jobs``
    alive at once) and waits for the i-th. The consumer takes configs in
    order, as the provider's batch loop does, so a budget cut wastes at
    most ``jobs`` renders; ``close`` kills whatever is still running and
    starts no more. Configs the consumer wants no worker for
    (``needs_worker``: the kernel has them compiled, say) get none
    (``cached``). While workers that a pool of this process left behind
    fill the pool (``_leave_behind``), no worker starts and the future taken
    stays ``pending``, without a process. With ``shape_state`` (a function
    of the kernel, such as :func:`shape_env_state`), a worker's source is
    handed out only when the state after its render and the parent's state
    now both equal the parent's state at the fork; otherwise the future is
    ``stale`` and has no source.
    When a worker cannot be forked (an OS limit, a daemonic
    parent that may not have children, ...) the remaining futures turn
    ``unavailable``; whatever a future's status, the consumer still compiles
    the config in-process, loading the worker's source when there is one.
    ``take`` never raises for a worker problem.
    """

    def __init__(
        self,
        kernel: BoundKernel,
        configs: Sequence[Config],
        *,
        jobs: int,
        timeout: float,
        facts: CudaDeviceFacts | None,
        result_path: Callable[[], str],
        log: AutotuningLogger,
        needs_worker: Sequence[bool] | None = None,
        shape_state: Callable[[BoundKernel], object] | None = None,
    ) -> None:
        self.kernel = kernel
        self.shape_state = shape_state
        self.jobs = max(1, jobs)
        self.facts = facts
        self.log = log
        if needs_worker is None:
            needs_worker = [True] * len(configs)
        self.futures = [
            RenderFuture(
                config=config,
                result_path=result_path(),
                timeout=timeout,
                status="pending" if worker else "cached",
            )
            for config, worker in zip(configs, needs_worker, strict=True)
        ]
        self._next = 0
        # ``unavailable``: a fork failed, no more workers for this kernel;
        # ``closed``: the consumer is done with this batch.
        self.unavailable = False
        self.closed = False

    def take(self, index: int) -> RenderFuture:
        self._start_ahead(index)
        future = self.futures[index]
        future.wait()
        if future.status == "ok" and self.shape_state is not None:
            forked = future.forked_shape_state
            if not (
                future.rendered_shape_state == forked
                and self.shape_state(self.kernel) == forked
            ):
                # Not the source the parent would render now.
                future.status = "stale"
                future.code = None
        return future

    def close(self) -> None:
        self.closed = True
        # Every worker in flight is killed before any is waited for, and
        # they share one deadline: a batch of stuck workers holds the
        # caller for ``_REAP_TIMEOUT_SECONDS``, not for that long each.
        # A step that raises (an interrupt inside a release, of a worker
        # left behind earlier too) does not keep the other futures from
        # their cancel: the first error is raised afterwards.
        error: BaseException | None = None
        try:
            _reap_left_behind()
        except BaseException as e:
            error = e
        for future in self.futures:
            try:
                future.kill()
            except BaseException as e:
                if error is None:
                    error = e
        deadline = time.monotonic() + _REAP_TIMEOUT_SECONDS
        for future in self.futures:
            try:
                future.cancel(deadline)
            except BaseException as e:
                if error is None:
                    error = e
        if error is not None:
            raise error

    def _start_ahead(self, index: int) -> None:
        # (a config the consumer has passed without a worker, below, was
        # rendered in the parent: it gets none later)
        self._next = max(self._next, index)
        limit = min(len(self.futures), index + self.jobs)
        while self._next < limit and not (self.unavailable or self.closed):
            # ``jobs`` workers alive at once, with those any pool of this
            # process left behind that have not exited: while they fill the
            # pool no worker starts, and the consumer renders the config it
            # takes itself, as for one whose worker failed. The count is
            # read when a worker is to start: a hand-over by another
            # thread's pool after that counts at the next start.
            running = sum(1 for f in self.futures[: self._next] if f.running())
            if running + _left_behind_alive() >= self.jobs:
                return
            future = self.futures[self._next]
            if future.status == "pending":
                self._start(future)
            self._next += 1

    def _start(self, future: RenderFuture) -> None:
        if self.shape_state is not None:
            future.forked_shape_state = self.shape_state(self.kernel)
        try:
            process = mp.get_context("fork").Process(
                target=_render_in_child,
                args=(
                    self.kernel,
                    future.config,
                    self.facts,
                    future.result_path,
                    self.shape_state,
                ),
            )
            process.daemon = True
            start_without_collection(process)
        except Exception as error:
            self.unavailable = True
            for pending in self.futures[self._next :]:
                if pending.status == "pending":
                    pending.status = "unavailable"
            self.log.warning(
                f"Could not fork a render worker ({type(error).__name__}: "
                f"{error}); rendering autotune candidates in-process."
            )
            return
        future.process = process
        future.start_time = time.time()
