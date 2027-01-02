"""Render autotune candidates in forked worker processes.

CuTe code generation is pure Python that takes seconds per config (15-22 s
for a 128K-row flash kernel), has no Triton-style precompile entry point and
needs only the bound kernel and the config. The CuTe DSL's compile of that
code takes seconds more, and needs no driver either. A batch of candidates
therefore renders in children forked one per config, up to ``jobs`` ahead of
the autotuner, which loads and times other configs meanwhile. A child given
the search's arguments also compiles what it rendered, into the disk cache
(``Backend.compile_in_render_worker``); a launch it cannot compile, and every
launch of a backend that does not compile there, is compiled in the parent
at its first call. Each child is
forked by a supervisor process of its own, which owns its process group
(``process_utils.SupervisedWorker``).

The autotuner waits for a worker still running when it comes to that
worker's config until ``timeout`` (``autotune_compile_timeout``) after the
worker's start, or until twice the longest render it has seen
(``RenderAhead.note_render``) where that is later; past that the worker is
given up and the config rendered in the parent, unless the worker has left its
source and was compiling it. Without the second bound a
kernel whose renders all take longer than the timeout would lose the one
worker the autotuner waits for once every ``jobs`` configs (it catches up
with the pool whenever its configs repeat code it measured) and render that
config a second time, in the parent and serially, while the other workers
sit done.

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
code generation refuses, and a batch of fewer than two (one config gets a worker
where the search asks for it: ``BenchmarkProvider.renders_one_in_worker``). On a backend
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
import os
import pickle
import time
import traceback
from typing import TYPE_CHECKING
from typing import Callable
from typing import Literal

import torch
from torch._dynamo.convert_frame import compile_lock

from . import process_utils
from .logger import capture_output
from .precompile_future import _remove_result_file
from .precompile_future import _write_result_file
from .process_utils import SupervisedWorker
from .process_utils import WorkerGroup
from .process_utils import WorkerOutcome
from .process_utils import isolate_forked_worker

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterator
    from collections.abc import Sequence

    from ..runtime.config import Config
    from ..runtime.kernel import BoundKernel
    from .logger import AutotuningLogger

log = logging.getLogger(__name__)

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
    launch_args: Sequence[object] | None = None,
    search_args: Sequence[Sequence[object]] = (),
) -> None:
    """Fork target: render ``config`` and leave the source at ``result_path``,
    with the kernel's ``shape_state`` after the render, and whether the source serves
    each of ``search_args`` (``BoundKernel._code_serves``); then, with
    ``launch_args``, compile it for a launch with them as far as the backend can
    without the driver (``Backend.compile_in_render_worker``)."""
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
                "serves": all(kernel._code_serves(args) for args in search_args),
                "elapsed": elapsed,
                "shape_state": None if shape_state is None else shape_state(kernel),
            },
        )
        if launch_args is not None:
            try:
                with capture_output():
                    kernel.env.backend.compile_in_render_worker(
                        kernel, config, code, launch_args
                    )
            except Exception as error:
                # The parent compiles what is missing. A kernel for which this
                # happens every time gains nothing here, which the log tells.
                log.debug(
                    f"A render worker did not compile {config!r}: "
                    f"{type(error).__name__}: {error}"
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


def _lost_worker_warning(outcome: WorkerOutcome) -> str:
    worker = (
        "a render worker" if outcome.pid is None else f"render worker {outcome.pid}"
    )
    return (
        f"The supervisor of {worker} exited before the "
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
    # ``time.monotonic()`` at the worker's start: a step of the wall clock
    # moves no deadline.
    start_time: float | None = None
    status: RenderStatus = "pending"
    code: str | None = None
    # What the worker's code generation recorded for the searching process
    # (``Backend.render_record``).
    record: object = None
    # Whether the code is right for all arguments that the search has for the kernel.
    serves: bool = True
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
        return self.timeout - (time.monotonic() - self.start_time)

    def wait(self, log: AutotuningLogger, group: WorkerGroup) -> None:
        """Block until the render finished or timed out and record the outcome.

        The timeout is a deadline on this wait, counted from the worker's
        start: a worker that has exited by the time it is waited for is
        accepted however long it ran. (``RenderAhead.take`` raises it to
        twice the longest render seen before it waits.)
        """
        worker = self.worker
        if worker is None or self.status != "pending":
            return
        # Past its deadline: SIGTERM, then SIGKILL to the worker's group.
        # (What a worker that goes at the SIGTERM leaves there is killed
        # as for any exit.) An interrupt (Ctrl-C) leaves the future
        # pending with its worker, which the group lets go of when the
        # pool is closed.
        outcome = group.finish(worker, self.seconds_left())
        self.worker = None
        self._warn_of(outcome, log)
        if outcome.state == "not_started":
            # The supervisor started and could not fork the worker: as a
            # supervisor that could not start, which the pool learns of at
            # once (``RenderAhead._start``). (Told only now, for one whose
            # deadline passed first.)
            self.status = "unavailable"
            self.fork_error = outcome.start_error
            self._remove_result()
            return
        if outcome.timed_out and not os.path.exists(self.result_path):
            # (A worker that left a result was past its render, compiling.)
            self.status = "timeout"
            self._remove_result()
            return
        error: str | None = None
        try:
            # (also of a worker whose supervisor was killed from outside:
            # a result that is there was written whole, as the precompile
            # queue takes it)
            error = self._read_result()
            if error is not None and outcome.state == "lost":
                error = "the render worker's supervisor exited before the worker"
        finally:
            self._remove_result()
        if error is None:
            self.status = "ok"
        else:
            self.status = "error"
            self.code = None
            self.record = None
            self.error = error

    @staticmethod
    def _warn_of(outcome: WorkerOutcome, log: AutotuningLogger) -> None:
        """What the search should know of a worker that was let go: one
        whose supervisor was killed, and one that outlived its SIGKILL
        and is given up (``process_utils.outlived_kill_warning``), as the
        benchmark worker gives up one it cannot reap
        (``benchmark_worker._reap_exiting``). It holds no device state."""
        if outcome.state == "lost":
            log.warning(_lost_worker_warning(outcome))
        given_up = process_utils.outlived_kill_warning(outcome, "render worker")
        if given_up is not None:
            log.warning(given_up)

    def _read_result(self) -> str | None:
        """Take the worker's result from its file; the error, if it left
        none that is a render's."""
        try:
            with open(self.result_path, "rb") as f:
                message: dict[str, object] = pickle.load(f)
            if message["status"] == "ok":
                self.code = str(message["code"])
                self.record = message["record"]
                self.serves = bool(message.get("serves", True))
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

    def cancel(self, log: AutotuningLogger) -> None:
        """After the pool's group was closed: a render that was still in
        flight (its source is no longer wanted) is ``cancelled``, or a
        ``timeout`` when it had passed its deadline in a ``wait`` that was
        interrupted; and no result file is left."""
        worker = self.worker
        if worker is not None:
            self.worker = None
            outcome = worker.outcome
            timed_out = outcome is not None and outcome.timed_out
            self.status = "timeout" if timed_out else "cancelled"
            if outcome is not None:
                self._warn_of(outcome, log)
        self._remove_result()

    def _remove_result(self) -> None:
        _remove_result_file(self.result_path)


class RenderAhead:
    """Render a batch's configs in forked workers, ``jobs`` ahead of a consumer.

    ``take(i)`` returns the i-th config's future, complete: it starts workers
    for the configs up to ``jobs`` positions ahead (never more than ``jobs``
    alive at once, but for workers given up after their kill:
    ``RenderFuture._warn_of``) and waits for the i-th. The consumer takes the
    configs in order, or in the order in which their workers finish
    (``completion_order``), so a budget cut wastes at
    most ``jobs`` renders; ``close`` kills whatever is still running and
    starts no more. Configs the consumer wants no worker for
    (``needs_worker``: the kernel has them compiled, say) get none
    (``cached``). With ``shape_state`` (a function
    of the kernel, such as :func:`shape_env_state`), a worker's source is
    handed out only when the state after its render and the parent's state
    now both equal the parent's state at the fork; otherwise the future is
    ``stale`` and has no source.
    When a worker cannot be forked (an OS limit, a daemonic
    parent that may not have children, ...) its future and the ones that
    have no worker yet turn ``unavailable``; whatever a future's status,
    the consumer still compiles the config in-process, loading the
    worker's source when there is one.
    ``take`` never raises for a worker problem.
    ``take`` waits for a worker until ``timeout`` after its start, or until
    twice ``longest_render`` where that is later: the longest render the
    consumer has seen, a worker's (taken here) or its own
    (``note_render``), from earlier batches as well (the consumer passes
    it on).
    With ``launch_args`` a worker also compiles what it rendered, for a launch
    with them (``Backend.compile_in_render_worker``), and ``take`` waits for
    that too: the consumer would do the same compile itself. A worker stopped
    during the compile has left its source, which is taken.
    With ``search_args`` a worker also says whether its source serves each of them
    (``RenderFuture.serves``).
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
        longest_render: float = 0.0,
        launch_args: Sequence[object] | None = None,
        search_args: Sequence[Sequence[object]] = (),
    ) -> None:
        self.kernel = kernel
        self.launch_args = launch_args
        self.search_args = search_args
        self.longest_render = longest_render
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
        # The workers in flight.
        self.group = WorkerGroup()

    def note_render(self, seconds: float) -> None:
        """A render of this kernel outside this pool (one the consumer made
        itself) took ``seconds``; later waits allow twice the longest."""
        self.longest_render = max(self.longest_render, seconds)

    def start(self) -> None:
        """Start the workers of the first ``jobs`` configs now, without
        waiting for one (``take`` starts them too), for a consumer that
        works on something else while they render."""
        self._start_ahead(0)

    def completion_order(
        self, stop: Callable[[], bool], last: Collection[int] = ()
    ) -> Iterator[int]:
        """The configs' indices as their workers finish, the earlier first where
        several have, for a consumer that takes each as it comes.  One config can
        compile for half a minute where the others take a second: it then keeps a
        worker busy and not the consumer.  Where ``stop()`` says that the consumer
        wants no more, the next index comes without a wait, one of ``last`` where
        there is any: the consumer still wants those."""
        waiting = list(range(len(self.futures)))
        while waiting:
            self._start_ahead(len(self.futures) - len(waiting))
            wanted = [i for i in waiting if i in last]
            index = wanted[0] if wanted and stop() else None
            if index is None:
                index = next(
                    (i for i in waiting if self._settled(self.futures[i])), None
                )
            if index is None:
                if not stop():
                    self.group.wait_any(0.1)
                    continue
                index = waiting[0]
            waiting.remove(index)
            yield index

    def _settled(self, future: RenderFuture) -> bool:
        """Whether ``take`` has nothing to wait for."""
        if future.status != "pending":
            return True
        worker = future.worker
        if worker is None:
            # Not started yet, or never to be.
            return self.unavailable or self.closed
        return worker.wait() or self._seconds_left(future) <= 0

    def _seconds_left(self, future: RenderFuture) -> float:
        """Until ``future``'s worker is given up.  A worker that runs as long as the
        kernel's renders do is no hung one: rendering its config again in the
        consumer costs a whole render more, serially, while the workers ahead of it
        have finished."""
        future.timeout = max(future.timeout, 2 * self.longest_render)
        return future.seconds_left()

    def take(self, index: int) -> RenderFuture:
        self._start_ahead(index)
        future = self.futures[index]
        self._seconds_left(future)  # (its deadline, moved where renders take long)
        future.wait(self.log, self.group)
        if future.fork_error is not None and not self.unavailable:
            self._give_up(f"Could not fork a render worker ({future.fork_error})")
        if future.status == "ok":
            assert future.elapsed is not None
            self.note_render(future.elapsed)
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
        # Whatever is in flight is killed and let go of, also when a step
        # is interrupted (``WorkerGroup.close``): no other ``close`` may
        # follow this one.
        try:
            self.group.close()
        finally:
            for future in self.futures:
                future.cancel(self.log)

    def _start_ahead(self, index: int) -> None:
        limit = min(len(self.futures), index + self.jobs)
        while self._next < limit and not (self.unavailable or self.closed):
            if self.group.running() >= self.jobs:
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
        worker = self.group.start(
            "fork",
            _render_in_child,
            (
                self.kernel,
                future.config,
                self.facts,
                future.result_path,
                self.shape_state,
                self.launch_args,
                self.search_args,
            ),
        )
        if worker.state == "not_started":
            self._give_up(f"Could not fork a render worker ({worker.start_error})")
            return
        future.worker = worker
        future.start_time = time.monotonic()
