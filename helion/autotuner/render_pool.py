"""Render autotune candidates in forked worker processes.

CuTe code generation is pure Python that takes seconds per config (15-22 s
for a 128K-row flash kernel), has no Triton-style precompile entry point and
needs only the bound kernel and the config; the CuTe DSL JIT happens later,
at the first call in the parent. A batch of candidates therefore renders in
children forked one per config, up to ``jobs`` ahead of the autotuner, which
loads, JIT-compiles and times the earlier configs meanwhile. Each child is
forked by a supervisor process of its own, which owns its process group
(``process_utils.SupervisedWorker``).

A child forked after the parent initialised CUDA must not touch the driver
(torch refuses with "Cannot re-initialize CUDA in forked subprocess"). Code
generation reads a few device facts through ``torch.cuda``: the current
device index, device properties, capability and name (the MMA-support probe,
shared-memory budgets, SM counts). The parent captures them for the kernel's
device before forking (:meth:`CudaDeviceFacts.capture`) and the child serves
them from that snapshot (:meth:`CudaDeviceFacts.install`). Any other CUDA
call in a child still fails loudly; the parent then renders that config
itself, so a new CUDA dependency in code generation degrades to the serial
path rather than to wrong code. That holds only while code generation does
not take the failure for an answer: a query whose ``RuntimeError`` means the
device refuses (the cluster capacity of Gluon's dsmem transports) would turn
torch's refusal in the child into another config's source, so the backend
captures its answers before the fork as well and serves them in the child
(``Backend.render_worker_setup``). Code generation is a function of the config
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
code generation refuses, and a batch of fewer than two. On a backend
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

On the others (Triton, Gluon) the backend's hooks register nothing, and the kernel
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

Triton and Gluon, which have a precompile pool, render a batch in these
workers too, ahead of the precompiles: a megakernel's code generation takes
a second or more per config. The workers serve kernels on NVIDIA GPUs only; kernels on
other devices (ROCm, XPU, MTIA, CPU) render in the parent.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import pickle
import time
import traceback
from typing import TYPE_CHECKING
from typing import Callable
from typing import Literal

import torch
from torch._dynamo.convert_frame import compile_lock

from .logger import capture_output
from .precompile_future import _write_result_file
from .process_utils import SupervisedWorker
from .process_utils import isolate_forked_worker

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..runtime.config import Config
    from ..runtime.kernel import BoundKernel
    from .logger import AutotuningLogger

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
    later renders prove with, without a guard; and the number of configs
    the binding renders rolled (``BoundKernel.render_rolled_fallback``): a
    render that the backend refused with a reduction kept persistent
    records the rolled config that it rendered instead, under which the
    binding compiles the config from then on, and warns once. These are
    the facts known to carry over between renders; the shape environment's
    value ranges are not counted.
    """
    env = kernel.env
    assert kernel.host_function is not None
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
        len(kernel._rolled_fallbacks),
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
    setup: Callable[[], None] | None = None,
) -> None:
    """Fork target: render ``config`` and leave the source at ``result_path``,
    with the kernel's ``shape_state`` after the render. ``setup`` is the
    backend's own (``Backend.render_worker_setup``)."""
    global _in_render_worker
    _in_render_worker = True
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
        if setup is not None:
            setup()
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


# How long a worker that passed its deadline is given to exit after SIGTERM,
# before the SIGKILL of its group.
_TERM_GRACE_SECONDS = 10.0

# How long a worker is waited for after SIGKILL before the pool gives it up
# (``RenderFuture._reap_killed``).
_REAP_TIMEOUT_SECONDS = 10.0


def _lost_worker_warning(worker: SupervisedWorker) -> str:
    return (
        f"The supervisor of render worker {worker.pid} exited before the "
        "worker (killed from outside?). The worker is killed with it on "
        "Linux; elsewhere it, and anywhere what it started, may still run"
    )


@dataclasses.dataclass
class RenderFuture:
    """One config's render in a forked worker."""

    config: Config
    result_path: str
    timeout: float
    # The worker, from its start until the future is done with it.
    worker: SupervisedWorker | None = None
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
    # Why the worker could not be forked, if it could not (``unavailable``).
    fork_error: str | None = None
    # The worker's wall time for the render (code generation only).
    elapsed: float | None = None
    error: str | None = None

    def seconds_left(self) -> float:
        if self.start_time is None:
            return self.timeout
        return self.timeout - (time.time() - self.start_time)

    def running(self) -> bool:
        return (
            self.worker is not None
            and self.status == "pending"
            and not self.worker.wait()
        )

    def wait(self, log: AutotuningLogger) -> None:
        """Block until the render finished or timed out and record the outcome.

        The timeout is a deadline on this wait, counted from the worker's
        start: a worker that has exited by the time it is waited for is
        accepted however long it ran.
        """
        worker = self.worker
        if worker is None or self.status != "pending":
            return
        if not worker.wait(self.seconds_left()):
            # SIGTERM, then SIGKILL to the worker's group. (What a worker
            # that goes at the SIGTERM leaves there is killed as for any
            # exit.)
            worker.stop(_TERM_GRACE_SECONDS)
            self._reap_killed(log, "timeout")
            if worker.state == "not_started":
                # (told only now)
                self.status = "unavailable"
                self.fork_error = worker.start_error
            self._remove_result()
            return
        self._release_worker()
        if worker.state == "not_started":
            # The supervisor started and could not fork the worker: as a
            # supervisor that could not start, which the pool learns of at
            # once (``RenderAhead._start``).
            self.status = "unavailable"
            self.fork_error = worker.start_error
            self._remove_result()
            return
        error: str | None = None
        try:
            if worker.state == "lost":
                # (killed from outside; what its worker wrote is not
                # known to be whole)
                error = "the render worker's supervisor exited before the worker"
                log.warning(_lost_worker_warning(worker))
            else:
                error = self._read_result()
        finally:
            self._remove_result()
        if error is None:
            self.status = "ok"
        else:
            self.status = "error"
            self.code = None
            self.record = None
            self.error = error

    def _read_result(self) -> str | None:
        """Take the worker's result from its file; the error, if it left
        none that is a render's."""
        try:
            with open(self.result_path, "rb") as f:
                message: dict[str, object] = pickle.load(f)
            if message["status"] == "ok":
                self.code = str(message["code"])
                self.record = message["record"]
                self.elapsed = float(message["elapsed"])  # pyrefly: ignore[bad-argument-type]
                self.rendered_shape_state = message.get("shape_state")
                return None
            return str(message.get("traceback") or message.get("error"))
        except FileNotFoundError:
            return "the render worker exited without writing a result"
        except Exception as load_error:
            # A result that cannot be read (no descriptor left, an I/O error,
            # a damaged or incomplete file), that this process cannot load
            # (the backend's record in it, ``Backend.render_record``) or that
            # is not what a render leaves (no status, no record or time) is
            # a failed render, like every worker problem: the parent renders
            # the config itself.
            return (
                "the render worker's result does not load: "
                f"{type(load_error).__name__}: {load_error}\n"
                f"{traceback.format_exc()}"
            )

    def kill(self) -> None:
        """SIGKILL a render still in flight and what it started, without
        waiting for it."""
        if self.worker is not None and self.status == "pending":
            self.worker.kill()

    def cancel(self, log: AutotuningLogger, deadline: float) -> None:
        """Kill a render still in flight (its source is no longer wanted)
        and wait for it to go, until ``deadline`` (``time.monotonic()``)."""
        if self.worker is not None:
            if self.status == "pending":
                self.kill()
                self._reap_killed(log, "cancelled", deadline)
            else:
                # (its release was interrupted)
                self._release_worker()
        self._remove_result()

    def _reap_killed(
        self,
        log: AutotuningLogger,
        status: RenderStatus,
        deadline: float | None = None,
    ) -> None:
        """Wait for the worker to go after its SIGKILL, until ``deadline``
        (by default ``_REAP_TIMEOUT_SECONDS`` from now); the future then
        gets ``status``.

        A worker that has not gone by then (stuck in uninterruptible I/O:
        the ``fsync`` of its result file) is given up with a warning, as the
        benchmark worker gives up one it cannot reap
        (``benchmark_worker._reap_exiting``): the search goes on without it.
        It holds no device state. Its supervisor exits without it.

        An interrupt (Ctrl-C) during the wait leaves the future as it was,
        pending with its killed worker: a later cancel waits for it again.
        One during the release leaves the worker with the future, for a
        later cancel to release.
        """
        worker = self.worker
        assert worker is not None
        if deadline is None:
            deadline = time.monotonic() + _REAP_TIMEOUT_SECONDS
        gone = worker.wait(deadline - time.monotonic())
        # (before the release: an interrupt inside it leaves a worker that
        # has gone)
        self.status = status
        self._release_worker()
        if worker.state == "lost":
            log.warning(_lost_worker_warning(worker))
        if not gone:
            log.warning(
                f"Render worker {worker.pid} did not exit within "
                f"{_REAP_TIMEOUT_SECONDS:g}s of SIGKILL; the search goes on "
                "without it"
            )

    def _release_worker(self) -> None:
        """Let go of the worker and its supervisor (``SupervisedWorker.close``).

        They hold descriptors until then, and the futures of a batch live
        until the batch is benchmarked: unreleased, a few hundred configs
        reach the usual limit of 1024 open files.
        """
        worker = self.worker
        assert worker is not None
        # Kept until it is closed: a close that was interrupted (Ctrl-C)
        # is made again by ``cancel``.
        worker.close()
        self.worker = None

    def _remove_result(self) -> None:
        # The result, and what a worker killed while writing it left.
        for path in (self.result_path, f"{self.result_path}.tmp"):
            with contextlib.suppress(OSError):
                os.remove(path)


class RenderAhead:
    """Render a batch's configs in forked workers, ``jobs`` ahead of a consumer.

    ``take(i)`` returns the i-th config's future, complete: it starts workers
    for the configs up to ``jobs`` positions ahead (never more than ``jobs``
    alive at once, but for workers given up after their kill:
    ``RenderFuture._reap_killed``) and waits for the i-th. The consumer takes configs in
    order, as the provider's batch loop does, so a budget cut wastes at
    most ``jobs`` renders; ``close`` kills whatever is still running and
    starts no more. Configs the consumer wants no worker for
    (``needs_worker``: the kernel has them compiled, say) get none
    (``cached``). With ``shape_state`` (a function
    of the kernel, such as :func:`shape_env_state`), a worker's source is
    handed out only when the state after its render and the parent's state
    now both equal the parent's state at the fork; otherwise the future is
    ``stale`` and has no source.
    When a worker cannot be forked (an OS limit, a daemonic
    parent that may not have children, ...), or the backend cannot
    prepare what the workers serve (``Backend.render_worker_setup``), its
    future and the ones that
    have no worker yet turn ``unavailable``; whatever a future's status,
    the consumer still compiles the config in-process, loading the
    worker's source when there is one.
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
        # The backend's own answers for the workers
        # (``Backend.render_worker_setup``), asked for when the batch starts
        # its first worker: a batch may start none.
        self._setup: Callable[[], None] | None = None
        self._setup_asked = False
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
        # ``unavailable``: a fork or the backend's setup failed, no more
        # workers for this kernel;
        # ``closed``: the consumer is done with this batch.
        self.unavailable = False
        self.closed = False

    def take(self, index: int) -> RenderFuture:
        self._start_ahead(index)
        future = self.futures[index]
        future.wait(self.log)
        if future.fork_error is not None and not self.unavailable:
            self._give_up(f"Could not fork a render worker ({future.fork_error})")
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
        # A step that raises (an interrupt inside a release) does not keep
        # the other futures from their cancel: the first error is raised
        # afterwards.
        error: BaseException | None = None
        for future in self.futures:
            try:
                future.kill()
            except BaseException as e:
                if error is None:
                    error = e
        deadline = time.monotonic() + _REAP_TIMEOUT_SECONDS
        for future in self.futures:
            try:
                future.cancel(self.log, deadline)
            except BaseException as e:
                if error is None:
                    error = e
        if error is not None:
            raise error

    def _start_ahead(self, index: int) -> None:
        limit = min(len(self.futures), index + self.jobs)
        while self._next < limit and not (self.unavailable or self.closed):
            if sum(1 for future in self.futures[: self._next] if future.running()) >= (
                self.jobs
            ):
                return
            future = self.futures[self._next]
            if future.status == "pending":
                self._start(future)
            self._next += 1

    def _give_up(self, reason: str) -> None:
        """No more workers for this kernel: the futures from the next one on
        turn ``unavailable``."""
        self.unavailable = True
        for pending in self.futures[self._next :]:
            if pending.status == "pending":
                pending.status = "unavailable"
        self.log.warning(f"{reason}; rendering autotune candidates in-process.")

    def _start(self, future: RenderFuture) -> None:
        if self.shape_state is not None:
            future.forked_shape_state = self.shape_state(self.kernel)
        if not self._setup_asked:
            try:
                self._setup = self.kernel.env.backend.render_worker_setup(self.kernel)
            except Exception as error:
                self._give_up(
                    "Could not prepare the render workers "
                    f"({type(error).__name__}: {error})"
                )
                return
            self._setup_asked = True
        try:
            worker = SupervisedWorker(
                "fork",
                _render_in_child,
                (
                    self.kernel,
                    future.config,
                    self.facts,
                    future.result_path,
                    self.shape_state,
                    self._setup,
                ),
            )
        except Exception as error:
            self._give_up(
                f"Could not fork a render worker ({type(error).__name__}: {error})"
            )
            return
        future.worker = worker
        future.start_time = time.time()
