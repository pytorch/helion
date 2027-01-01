from __future__ import annotations

import contextlib
import errno
import gc
import itertools
import logging
import multiprocessing as mp
import multiprocessing.context
import operator
import os
import pathlib
import pickle
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Callable
from unittest.mock import Mock
from unittest.mock import patch
import zlib

import pytest
import sympy
import torch
from torch._dynamo.convert_frame import compile_lock
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import helion
from helion._compiler import inductor_lowering_extra
from helion._compiler.backend import autotune_precompile_mode
from helion._compiler.triton.backend import TritonBackend
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import is_cuda
from helion._testing import onlyBackends
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing.released_process import assert_worker_released
from helion._testing.released_process import recorded_workers
from helion._testing.render_workers import render_all
from helion.autotuner import DifferentialEvolutionSearch
from helion.autotuner import PatternSearch
from helion.autotuner import benchmark_provider as benchmark_provider_module
from helion.autotuner import precompile_future as precompile_future_module
from helion.autotuner import process_utils
from helion.autotuner import render_pool
from helion.autotuner.base_search import PopulationMember
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.precompile_future import PrecompileFuture
from helion.autotuner.process_utils import SupervisedWorker
from helion.autotuner.process_utils import isolate_forked_worker
from helion.autotuner.process_utils import release_exited_process
from helion.autotuner.process_utils import start_without_collection
from helion.autotuner.render_pool import CudaDeviceFacts
from helion.autotuner.render_pool import RenderAhead
import helion.language as hl
from helion.runtime.config_cache import ConfigCache
from helion.runtime.kernel import BoundKernel
from helion.runtime.settings import Settings

if TYPE_CHECKING:
    from collections.abc import Iterator
    from contextlib import AbstractContextManager
    from typing_extensions import Self

    from helion.autotuner.render_pool import RenderFuture

# (``recorded_workers`` replaces the module's name)
_REAL_WORKER = SupervisedWorker


def _write_a_render_and_sleep(result_path: str) -> None:
    precompile_future_module._write_result_file(
        result_path,
        {"status": "ok", "code": "source", "record": None, "elapsed": 0.0},
    )
    time.sleep(600)


class _VaryingDefault(EnumFragment):
    """A tunable whose ``default()`` differs from call to call: a config that
    leaves it out normalizes to another config every time. No fragment may
    do that (``ConfigSpecFragment.default``); here it makes every resolution
    of a default visible to a test."""

    def default(self) -> object:
        return next(_varying_defaults)


# Many more values than a test resolves defaults: none comes around again.
_VARYING_CHOICES = tuple(range(1, 1025))
_varying_defaults = itertools.cycle(_VARYING_CHOICES)


def _kernel_settings(**settings: object) -> dict[str, object]:
    return {
        "autotune_log_level": logging.CRITICAL,
        "autotune_benchmark_subprocess": False,
        "autotune_baseline_fn": operator.add,
        "autotune_random_seed": 1234,
        "autotune_progress_bar": False,
        # The defaults the tests assume, whatever the environment sets
        # (HELION_AUTOTUNE_PRECOMPILE, _COMPILE_TIMEOUT, _BUDGET_SECONDS):
        # render workers need the fork mode, and the tests read the default
        # timeout and search without a budget.
        "autotune_precompile": "fork",
        "autotune_compile_timeout": 60,
        "autotune_budget_seconds": None,
        # A worker for every config of a test's batch (8 at most), whatever
        # the host's CPU count: with one worker a batch renders in the parent.
        "autotune_precompile_jobs": 8,
        **settings,
    }


def _args() -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.randn([1024], device=DEVICE),
        torch.randn([1024], device=DEVICE),
    )


def _make_bound(**settings: object) -> tuple[object, tuple[torch.Tensor, torch.Tensor]]:
    @helion.kernel(**_kernel_settings(**settings))  # pyrefly: ignore[bad-argument-type]
    def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(a)
        for tile in hl.tile(out.size()):
            out[tile] = a[tile] + b[tile]
        return out

    args = _args()
    return add.bind(args), args


def _make_bound_with_varying_default() -> tuple[
    object, tuple[torch.Tensor, torch.Tensor]
]:
    """``_make_bound`` with a tunable ``scale`` whose default varies; the
    kernel's result does not depend on it."""

    @helion.kernel(**_kernel_settings())  # pyrefly: ignore[bad-argument-type]
    def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        scale = hl.register_tunable("scale", _VaryingDefault(_VARYING_CHOICES))
        out = torch.empty_like(a)
        for tile in hl.tile(out.size()):
            out[tile] = a[tile] + b[tile] * (scale // scale)
        return out

    args = _args()
    return add.bind(args), args


def _configs(bound: object, count: int) -> list[helion.Config]:
    gen = bound.config_spec.create_config_generation()  # pyrefly: ignore[missing-attribute]
    return [gen.unflatten(flat) for flat in gen.random_population_flat(count)]


def _normalized(bound: object, config: helion.Config) -> helion.Config:
    return bound._normalized_config_copy(bound._normalize_config(config))  # pyrefly: ignore[missing-attribute]


def _distinct_scale_configs(bound: object) -> list[helion.Config]:
    # Every scale // scale folds to one. Random configs can therefore
    # generate identical source, which the tuner correctly times once.
    # These tests need four independent renders and four timings.
    return [
        _normalized(
            bound, helion.Config.from_dict({"block_sizes": [width], "scale": 5})
        )
        for width in (64, 128, 256, 512)
    ]


def _probe_device_facts(facts: CudaDeviceFacts, conn: object) -> None:
    """Fork target: answer device queries from the facts, then try the driver."""
    facts.install()
    conn.send(  # pyrefly: ignore[missing-attribute]
        (
            torch.cuda.current_device(),
            torch.cuda.get_device_properties(None).multi_processor_count,
            torch.cuda.get_device_capability(torch.device("cuda", facts.current)),
            torch.cuda.get_device_name(facts.current),
        )
    )
    try:
        torch.cuda.synchronize()
        conn.send("synchronized")  # pyrefly: ignore[missing-attribute]
    except RuntimeError as error:
        conn.send(f"refused: {error}")  # pyrefly: ignore[missing-attribute]
    os._exit(0)


def _exit_holding_tqdm_locks(tqdm_std: object) -> None:
    """Fork target: a worker that dies inside tqdm's critical section, through
    the class lock and through a default lock it builds."""
    isolate_forked_worker()
    tqdm_std.tqdm.get_lock().acquire()  # pyrefly: ignore[missing-attribute]
    tqdm_std.TqdmDefaultWriteLock().acquire()  # pyrefly: ignore[missing-attribute]
    os._exit(0)


def _report_inherited_start_state(conn: object) -> None:
    """Fork target: whether collection is on and the start lock is free."""
    lock_free = process_utils._start_without_collection_lock.acquire(timeout=5)
    conn.send((gc.isenabled(), lock_free))  # pyrefly: ignore[missing-attribute]
    os._exit(0)


def _generate_code_collecting_garbage(
    config: helion.Config, emit_repro_caller: bool
) -> str:
    """Stand-in for a render worker's code generation: the garbage collection
    it may run into."""
    gc.collect()
    return "code"


def _render_for_half_a_second(config: helion.Config, emit_repro_caller: bool) -> str:
    """Stand-in for a render worker's code generation that takes longer than
    a test's timeout."""
    time.sleep(0.5)
    return "code"


def _render_until_killed(config: helion.Config, emit_repro_caller: bool) -> str:
    """Stand-in for a render worker's code generation that does not finish."""
    time.sleep(600)
    return "code"


class _SizeRecordingKernel(BoundKernel):
    """A bound kernel without ``__init__`` whose code generation takes 0.2 s
    and, for ``block_sizes=[2]`` only, records a size: it moves the
    kernel's shape state, here ``state``."""

    state: int = 0

    def to_triton_code(  # type: ignore[override]
        self, config: helion.Config, *, emit_repro_caller: bool = False
    ) -> str:
        time.sleep(0.2)
        size = config.block_sizes[0]
        if size == 2:
            self.state += 1
        return f"code {size}"

    def _normalized_config_copy(self, config: helion.Config) -> helion.Config:  # type: ignore[override]
        return helion.Config(**config.config)


@contextlib.contextmanager
def _held_by_another_thread(lock: object) -> Iterator[None]:
    """``lock`` held by another thread: a child forked meanwhile gets a copy
    that stays locked."""
    held = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with lock:  # pyrefly: ignore[bad-context-manager]
            held.set()
            release.wait()

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    held.wait()
    try:
        yield
    finally:
        release.set()
        holder.join()


def _render_statuses_while_held(
    bound: object, configs: list[helion.Config], lock: object
) -> list[str]:
    """Render ``configs`` in workers forked while another thread holds
    ``lock``; every future's status."""
    statuses: list[str] = []
    with _held_by_another_thread(lock):
        render_all(
            bound,
            configs,
            timeout=30,
            each=lambda _index, future: statuses.append(future.status),
        )
    return statuses


def _generate_code_taking_its_locks(
    config: helion.Config, emit_repro_caller: bool
) -> str:
    """Stand-in for a render worker's code generation: the process-wide
    locks it takes."""
    with compile_lock, inductor_lowering_extra._patch_lock:
        return "code"


def _join(process: mp.process.BaseProcess, timeout: float) -> None:
    """Join a forked test worker, killing it if it outlives ``timeout``."""
    process.join(timeout)
    if process.is_alive():
        process.kill()
        process.join()


def _in_the_order_of_the_candidates() -> AbstractContextManager[object]:
    """Time the configs of a batch in its order, not in that of their workers."""
    return patch.object(
        RenderAhead,
        "completion_order",
        lambda self, stop, last: iter(range(len(self.futures))),
    )


def _fail_in_child(
    kernel: object,
    config: helion.Config,
    facts: object,
    result_path: str,
    shape_state: object = None,
    launch_args: object = None,
    search_args: object = (),
) -> None:
    """Fork target standing in for a render that fails in the worker only."""
    render_pool._write_result_file(
        result_path,
        {
            "status": "error",
            "error": "RuntimeError: tensor data is not readable here",
            "traceback": "Traceback\nRuntimeError: tensor data is not readable here",
        },
    )
    os._exit(1)


def _sleep_in_child(
    kernel: object,
    config: helion.Config,
    facts: object,
    result_path: str,
    shape_state: object = None,
    launch_args: object = None,
    search_args: object = (),
) -> None:
    """Fork target standing in for a worker that does not finish."""
    time.sleep(600)
    os._exit(0)


def _leave_a_deaf_sleeper(
    kernel: object,
    config: helion.Config,
    facts: object,
    result_path: str,
    shape_state: object = None,
    launch_args: object = None,
    search_args: object = (),
) -> None:
    """Fork target standing in for a worker whose code generation started a
    process that ignores SIGTERM."""
    # The shell says it is ready once it ignores the signal, which stays
    # ignored in the ``sleep`` it becomes.
    subprocess.Popen(
        [
            "sh",
            "-c",
            'trap \'\' TERM; echo $$ > "$0.part" && mv "$0.part" "$0"; exec sleep 600',
            f"{result_path}.sleeper",
        ]
    )
    time.sleep(600)
    os._exit(0)


def _gone(pid: int) -> bool:
    """Whether process ``pid`` has exited (a zombie counts, and one that is
    being reaped: ``X``, which a read beside the reap finds)."""
    try:
        state = pathlib.Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return True
    return state.rpartition(")")[2].split()[0] in ("Z", "X")


def _render_with_sigchld_ignored(conn: object, tmp: str) -> None:
    """Fork target: a process that ignores SIGCHLD, where the system reaps
    a worker itself and no exit status is to be had, renders one config in a
    stub pool; the render's status, the seconds the pool took, and the
    warnings it logged go to ``conn``."""
    isolate_forked_worker()
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    started = time.monotonic()
    pool = _stub_pool(tmp, count=2, jobs=2, timeout=30)
    try:
        status = pool.take(0).status
    finally:
        # With the second worker still to be reaped.
        pool.close()
    conn.send((status, time.monotonic() - started, pool.log.warning.call_count))  # pyrefly: ignore[missing-attribute]
    os._exit(0)


def _leave_malformed_result(
    kernel: object,
    config: helion.Config,
    facts: object,
    result_path: str,
    shape_state: object = None,
    launch_args: object = None,
    search_args: object = (),
) -> None:
    """Fork target standing in for a worker whose result loads and is not
    what a render leaves: a source without its record and time."""
    render_pool._write_result_file(result_path, {"status": "ok", "code": "source"})
    os._exit(0)


def _close_then_interrupt_once() -> Callable[..., bool]:
    """A ``SupervisedWorker.close`` whose first call is interrupted (Ctrl-C)
    once it has let go of the worker."""
    interrupts = [KeyboardInterrupt()]

    def close(worker: process_utils.SupervisedWorker, timeout: float = 0.0) -> bool:
        released = _REAL_WORKER.close(worker, timeout)
        if interrupts:
            raise interrupts.pop()
        return released

    return close


def _stub_pool(tmp: str, count: int = 1, **kwargs: object) -> RenderAhead:
    """A pool of ``count`` configs over a stub kernel whose code generation
    collects garbage, so its workers need no device."""
    kernel = SimpleNamespace(
        settings=SimpleNamespace(print_output_code=False),
        to_triton_code=_generate_code_collecting_garbage,
        env=SimpleNamespace(
            backend=SimpleNamespace(render_record=lambda kernel, config: None)
        ),
    )
    counter = iter(range(count))
    options: dict[str, object] = {
        "jobs": 1,
        "timeout": 60,
        "facts": None,
        "result_path": lambda: os.path.join(tmp, f"render_{next(counter)}.pkl"),
        "log": Mock(),
        **kwargs,
    }
    return RenderAhead(
        kernel,  # pyrefly: ignore[bad-argument-type]
        [helion.Config() for _ in range(count)],
        **options,  # pyrefly: ignore[bad-argument-type]
    )


def _render_once(tmp: str) -> RenderFuture:
    """Render one config in a forked render worker (a stub kernel); the
    finished future."""
    pool = _stub_pool(tmp)
    try:
        return pool.take(0)
    finally:
        pool.close()


def _start_time(pid: int) -> str:
    """When the process ``pid`` started, as the system counts it."""
    stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
    return stat.rpartition(")")[2].split()[19]


def _kill_if_still(pid: int, started: str) -> None:
    """Kill the process ``pid`` if it is the one that started at
    ``started``: the number alone is another process's once that one was
    reaped."""
    with contextlib.suppress(OSError):
        if _start_time(pid) == started:
            os.kill(pid, signal.SIGKILL)


def _precompile_once(result_path: str) -> int | None:
    """Run a fork-mode precompile worker whose precompiler collects garbage,
    started by ``PrecompileFuture.start``; the worker's exit code."""
    process = process_utils.fork_precompile_worker(
        target=precompile_future_module._run_kernel_in_subprocess_fork,
        args=(gc.collect, helion.Config(), None, result_path, ""),
    )
    future = PrecompileFuture(
        ctx=Mock(),
        config=helion.Config(),
        process=process,
        timeout=60,
        result_path=result_path,
    )
    try:
        future.start()
        assert process.wait(60)
        return process.exitcode
    finally:
        process.close(timeout=30)


class _RecordedPools:
    """``patch`` the provider's pool class to record every pool it builds."""

    def __init__(self) -> None:
        self.created: list[RenderAhead] = []
        created = self.created

        class Recording(RenderAhead):
            def __init__(self, *args: object, **kwargs: object) -> None:
                super().__init__(*args, **kwargs)  # pyrefly: ignore[bad-argument-type]
                created.append(self)

        self._patch = patch.object(benchmark_provider_module, "RenderAhead", Recording)

    def __enter__(self) -> Self:
        self._patch.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._patch.stop()


def _record_pools() -> _RecordedPools:
    return _RecordedPools()


@contextlib.contextmanager
def _parent_cuda_event_garbage() -> Iterator[None]:
    """A recorded CUDA event in a garbage cycle, as benchmarking leaves behind,
    kept from collection until the block exits so that a fork inherits it."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        torch.cuda.synchronize()
        cycle: list[object] = [event]
        cycle.append(cycle)
        del event, cycle
        yield
    finally:
        if enabled:
            gc.enable()
        gc.collect()


@onlyBackends(["triton", "cute"])
class TestForkedWorkerIsolation(TestCase):
    """Forked autotune workers (renders, Triton precompiles) stay off the
    parent state they share through the fork."""

    def test_worker_dying_in_tqdm_lock_leaves_the_parent_lock_free(self) -> None:
        tqdm_std = pytest.importorskip("tqdm.std")
        # tqdm's default write lock includes a semaphore shared across the
        # fork, which torch.fx takes during code generation. A fresh one
        # stands in for it so that a leak cannot reach other tests.
        shared = mp.get_context("fork").RLock()
        self.addCleanup(tqdm_std.tqdm.set_lock, tqdm_std.tqdm.get_lock())
        tqdm_std.tqdm.set_lock(shared)
        default_mp_lock = patch.object(
            tqdm_std.TqdmDefaultWriteLock, "mp_lock", shared, create=True
        )
        default_mp_lock.start()
        self.addCleanup(default_mp_lock.stop)
        process = mp.get_context("fork").Process(
            target=_exit_holding_tqdm_locks, args=(tqdm_std,)
        )
        start_without_collection(process)
        _join(process, 60)
        self.assertEqual(process.exitcode, 0)
        # The nightly b200 CuTe layer_norm autotune hung here: a worker died
        # holding the lock and the parent's next code generation waited on it
        # forever.
        self.assertTrue(
            shared.acquire(timeout=10), "a dead worker left tqdm's lock held"
        )
        shared.release()

    @skipIfNotCUDA()
    def test_render_worker_does_not_collect_the_parents_cuda_objects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _parent_cuda_event_garbage():
            future = _render_once(tmp)
        # Freeing the parent's event in the worker aborts it: its destructor
        # switches devices, which fails in a forked process.
        self.assertEqual((future.status, future.code), ("ok", "code"), future.error)

    @skipIfNotCUDA()
    def test_precompile_worker_does_not_collect_the_parents_cuda_objects(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp, _parent_cuda_event_garbage():
            result_path = os.path.join(tmp, "result.pkl")
            self.assertEqual(_precompile_once(result_path), 0)
            with open(result_path, "rb") as f:
                self.assertEqual(pickle.load(f), {"status": "ok"})

    @pytest.mark.cpu_only
    def test_workers_cannot_collect_before_their_isolation(self) -> None:
        if not gc.isenabled():
            gc.enable()
            self.addCleanup(gc.disable)
        parent_conn, child_conn = mp.get_context("fork").Pipe()
        self.addCleanup(parent_conn.close)
        self.addCleanup(child_conn.close)

        def isolate_reporting() -> None:
            # Whether collection is on when the worker starts and after its
            # isolation, and whether the isolation froze the objects tracked
            # so far.
            at_start = gc.isenabled()
            frozen = gc.get_freeze_count()
            isolate_forked_worker()
            child_conn.send((at_start, gc.isenabled(), gc.get_freeze_count() > frozen))

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(render_pool, "isolate_forked_worker", isolate_reporting),
            patch.object(
                precompile_future_module, "isolate_forked_worker", isolate_reporting
            ),
        ):
            _render_once(tmp)
            _precompile_once(os.path.join(tmp, "precompile.pkl"))
        child_conn.close()
        # Both workers have exited, so their states are in the pipe.
        states = [parent_conn.recv() for _ in ("render", "precompile")]
        self.assertTrue(gc.isenabled())
        # Off from the fork to the freeze, so nothing inherited is collected in
        # between; on afterwards for the worker's own objects.
        self.assertEqual(states, [(False, True, True)] * 2)

    def test_fork_by_another_thread_during_a_start_inherits_no_start_state(
        self,
    ) -> None:
        if not gc.isenabled():
            gc.enable()
            self.addCleanup(gc.disable)
        ctx = mp.get_context("fork")
        inside, release = threading.Event(), threading.Event()
        # A start that stays in progress until released: the lock held,
        # collection off.
        held = ctx.Process(target=os._exit, args=(0,))
        held.start = lambda: (inside.set(), release.wait(60))
        starter = threading.Thread(target=start_without_collection, args=(held,))
        starter.start()
        parent_conn, child_conn = ctx.Pipe()
        self.addCleanup(parent_conn.close)
        self.addCleanup(child_conn.close)
        try:
            self.assertTrue(inside.wait(60))
            # Another thread's fork, not a worker of ours.
            process = ctx.Process(
                target=_report_inherited_start_state, args=(child_conn,)
            )
            process.start()
            _join(process, 60)
        finally:
            release.set()
            starter.join()
        child_conn.close()
        self.assertEqual(parent_conn.recv(), (True, True))


@onlyBackends(["triton", "cute"])
class TestRenderAheadBookkeeping(TestCase):
    """The pool's handling of its workers, and the provider's plan for them."""

    def setUp(self) -> None:
        super().setUp()
        # A supervisor exits a few milliseconds after its worker, on a loaded machine
        # later than the second for which a close waits.
        patience = patch.object(process_utils, "RETIRED_SUPERVISOR_SECONDS", 30.0)
        self._test_stack.enter_context(patience)

    def test_finished_and_cancelled_workers_are_closed(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            recorded_workers() as started,
        ):
            pool = _stub_pool(tmp, count=4, jobs=2)
            try:
                taken = [pool.take(0), pool.take(1)]
                self.assertEqual([f.status for f in taken], ["ok", "ok"])
                # A worker and its supervisor keep descriptors until they
                # are released, and a batch's futures outlive its renders.
                self.assertEqual(len(started), 3)
                for worker in started[:2]:
                    assert_worker_released(worker)
            finally:
                pool.close()
            self.assertEqual(
                [f.status for f in pool.futures], ["ok", "ok", "cancelled", "pending"]
            )
            assert_worker_released(started[2])
            self.assertEqual([f.worker for f in pool.futures], [None] * 4)

    def test_close_releases_the_supervisors_of_its_workers(self) -> None:
        # A search without a precompile phase ends with the pool's close:
        # no later release reaps the supervisors, which exit a few
        # milliseconds after their workers.
        with (
            tempfile.TemporaryDirectory() as tmp,
            recorded_workers() as started,
        ):
            pool = _stub_pool(tmp, count=2, jobs=2)
            try:
                self.assertEqual(pool.take(0).status, "ok")
            finally:
                pool.close()
            self.assertEqual(len(started), 2)
            for worker in started:
                assert worker._retired is not None
                self.assertTrue(worker._retired.released)

    def test_start_interrupted_after_the_worker_was_made_is_cleaned_up(self) -> None:
        # Ctrl-C once the supervisor runs, raised in the pool: its group
        # has the worker by then, and the close lets go of it.
        start = _REAL_WORKER.start

        def start_then_interrupt(worker: process_utils.SupervisedWorker) -> None:
            start(worker)
            raise KeyboardInterrupt

        with (
            tempfile.TemporaryDirectory() as tmp,
            recorded_workers(start=start_then_interrupt) as started,
        ):
            pool = _stub_pool(tmp)
            try:
                with self.assertRaises(KeyboardInterrupt):
                    pool.take(0)
                (worker,) = started
                self.assertEqual(worker.state, "running")
            finally:
                pool.close()
            assert_worker_released(worker)
            self.assertEqual([f.worker for f in pool.futures], [None])
            assert worker._retired is not None
            self.assertTrue(worker._retired.released)
            self.assertEqual(os.listdir(tmp), [])

    def test_error_raised_as_a_start_returns_closes_the_started_worker(self) -> None:
        # A signal handler's exception (a time limit's ``TimeoutError``)
        # raised as the start returns: the pool gives up on workers, as
        # for a start that failed, and lets go of the one that runs.
        start = _REAL_WORKER.start

        def start_then_raise(worker: process_utils.SupervisedWorker) -> None:
            start(worker)
            raise TimeoutError("the caller's time limit")

        with (
            tempfile.TemporaryDirectory() as tmp,
            recorded_workers(start=start_then_raise) as started,
        ):
            pool = _stub_pool(tmp)
            try:
                self.assertEqual(pool.take(0).status, "unavailable")
                (worker,) = started
                assert_worker_released(worker)
                self.assertIsNotNone(worker._retired)
            finally:
                pool.close()
            self.assertTrue(pool.unavailable)
            self.assertEqual([f.worker for f in pool.futures], [None])
            assert worker._retired is not None
            self.assertTrue(worker._retired.released)

    def test_interrupted_release_leaves_the_cleanup_working(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            recorded_workers(close=_close_then_interrupt_once()) as started,
        ):
            pool = _stub_pool(tmp, count=3, jobs=2)
            try:
                # Ctrl-C inside the release of the first worker.
                with self.assertRaises(KeyboardInterrupt):
                    pool.take(0)
            finally:
                # The cleanup does not raise over that worker, and cancels
                # the one in flight.
                pool.close()
            self.assertEqual(len(started), 2)
            assert_worker_released(started[1])
            self.assertEqual([f.worker for f in pool.futures], [None] * 3)
            self.assertEqual(pool.futures[1].status, "cancelled")
            self.assertEqual(os.listdir(tmp), [])

    def test_interrupt_in_a_release_inside_close_reaches_the_other_workers(
        self,
    ) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            recorded_workers(close=_close_then_interrupt_once()) as started,
            patch.object(render_pool, "_render_in_child", _sleep_in_child),
        ):
            pool = _stub_pool(tmp, count=3, jobs=3)
            pool._start_ahead(0)
            self.assertEqual(len(started), 3)
            # Ctrl-C inside the release of the first worker: the other two
            # are cancelled all the same, the first is released again by
            # the same close (no other may follow), and the interrupt is
            # raised then.
            with self.assertRaises(KeyboardInterrupt):
                pool.close()
            self.assertEqual([f.status for f in pool.futures], ["cancelled"] * 3)
            self.assertEqual([f.worker for f in pool.futures], [None] * 3)
            for worker in started:
                assert_worker_released(worker)

    def test_release_interrupted_before_the_close_is_made_again(self) -> None:
        interrupts = [KeyboardInterrupt()]
        close_connection = _REAL_WORKER._close_connection

        def interrupted(worker: process_utils.SupervisedWorker) -> None:
            # Ctrl-C before the worker's connection is closed.
            if interrupts:
                raise interrupts.pop()
            close_connection(worker)

        with (
            tempfile.TemporaryDirectory() as tmp,
            recorded_workers(_close_connection=interrupted) as started,
        ):
            pool = _stub_pool(tmp, count=1, jobs=1)
            pool._start_ahead(0)
            try:
                with self.assertRaises(KeyboardInterrupt):
                    pool.futures[0].wait(Mock(), pool.group)
                self.assertIs(pool.futures[0].worker, started[0])
                self.assertIsNotNone(started[0]._connection)
            finally:
                pool.close()
            self.assertIsNone(pool.futures[0].worker)
            assert_worker_released(started[0])

    def test_only_close_interrupted_before_a_worker_is_let_go_releases_it(
        self,
    ) -> None:
        # The search's one ``close``, with Ctrl-C before the worker's
        # connection is closed: the same close lets go of the worker, and
        # its supervisor is reaped.
        interrupts = [KeyboardInterrupt()]
        close_connection = _REAL_WORKER._close_connection

        def interrupted(worker: process_utils.SupervisedWorker) -> None:
            if interrupts:
                raise interrupts.pop()
            close_connection(worker)

        with (
            tempfile.TemporaryDirectory() as tmp,
            recorded_workers(_close_connection=interrupted) as started,
            patch.object(render_pool, "_render_in_child", _sleep_in_child),
        ):
            pool = _stub_pool(tmp, count=1, jobs=1)
            pool._start_ahead(0)
            with self.assertRaises(KeyboardInterrupt):
                pool.close()
            self.assertIsNone(pool.futures[0].worker)
            (worker,) = started
            assert_worker_released(worker)
            assert worker._retired is not None
            self.assertTrue(process_utils.release_retired_supervisors(30))
            self.assertTrue(worker._retired.released)

    def test_worker_starts_with_the_code_generation_locks_free(self) -> None:
        # Another parent thread may hold either at the fork (a torch.compile,
        # another kernel's render): the worker's copy would stay locked.
        for lock in (compile_lock, inductor_lowering_extra._patch_lock):
            with (
                self.subTest(lock=lock),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(
                    sys.modules[__name__],
                    "_generate_code_collecting_garbage",
                    _generate_code_taking_its_locks,
                ),
                _held_by_another_thread(lock),
            ):
                pool = _stub_pool(tmp, timeout=10)
                try:
                    self.assertEqual(pool.take(0).status, "ok")
                finally:
                    pool.close()

    def test_process_without_an_exit_status_is_dropped(self) -> None:
        # With SIGCHLD ignored the system reaps a supervisor, and its
        # process object never learns that it exited: ``close`` would
        # refuse it.
        process = Mock(exitcode=None)
        children = {process}
        with patch.object(mp.process, "_children", children):
            release_exited_process(process)
        process.close.assert_not_called()
        # Nor does multiprocessing keep it, with its two descriptors.
        self.assertEqual(children, set())

    @pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/<pid>/stat")
    def test_workers_that_outlive_their_kill_are_given_up(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            # Workers that SIGKILL does not end (uninterruptible I/O).
            recorded_workers(kill=lambda self: None) as started,
            patch.object(render_pool, "_render_in_child", _sleep_in_child),
            patch.object(process_utils, "KILL_WAIT_SECONDS", 1.0),
            patch.object(process_utils, "RETIRED_SUPERVISOR_SECONDS", 1.0),
        ):
            pool = _stub_pool(tmp, count=4, jobs=4)
            pool._start_ahead(0)
            self.assertEqual(len(started), 4)
            before = time.monotonic()
            pool.close()
            # One deadline for the batch, not one per worker.
            self.assertLess(time.monotonic() - before, 3.0)
            # Each is reported in the autotuner's log.
            warnings = pool.log.warning.call_args_list  # pyrefly: ignore[missing-attribute]
            self.assertEqual(len(warnings), 4)
            self.assertIn("did not exit", warnings[0].args[0])
            # The search goes on without the workers.
            self.assertEqual([f.status for f in pool.futures], ["cancelled"] * 4)
            self.assertEqual([f.worker for f in pool.futures], [None] * 4)
            # Nothing of them is left to join when the process exits, and
            # their supervisors killed them when they were let go.
            for worker in started:
                assert_worker_released(worker)
                assert worker.pid is not None
                deadline = time.monotonic() + 60
                while not _gone(worker.pid) and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(_gone(worker.pid))

    def test_timeout_whose_release_was_interrupted_stays_a_timeout(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            recorded_workers(close=_close_then_interrupt_once()) as started,
            patch.object(render_pool, "_render_in_child", _sleep_in_child),
        ):
            pool = _stub_pool(tmp, count=1, jobs=1)
            pool._start_ahead(0)
            (future,) = pool.futures
            # Past its deadline, and Ctrl-C once the worker was let go.
            future.timeout = 0.0
            with self.assertRaises(KeyboardInterrupt):
                pool.take(0)
            self.assertEqual(future.status, "pending")
            self.assertIs(future.worker, started[0])
            pool.close()
            self.assertEqual(future.status, "timeout")
            self.assertIsNone(future.worker)
            assert_worker_released(started[0])

    def test_interrupted_reap_inside_close_lets_go_of_the_worker(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            recorded_workers() as started,
            patch.object(render_pool, "_render_in_child", _sleep_in_child),
        ):
            pool = _stub_pool(tmp, count=2, jobs=2)
            pool._start_ahead(0)
            self.assertEqual(len(started), 2)
            # Ctrl-C in the wait for the first killed worker: it is let go
            # of all the same (no other close may follow), the other is
            # cancelled, and the interrupt is raised then.
            with (
                patch.object(started[0], "wait", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                pool.close()
            self.assertEqual([f.status for f in pool.futures], ["cancelled"] * 2)
            self.assertEqual([f.worker for f in pool.futures], [None] * 2)
            for worker in started:
                assert_worker_released(worker)
            # (not reported as one that outlived its kill)
            pool.log.warning.assert_not_called()  # pyrefly: ignore[missing-attribute]
            self.assertTrue(process_utils.release_retired_supervisors(30))

    @pytest.mark.cpu_only
    def test_a_worker_as_slow_as_the_kernels_renders_is_waited_for(self) -> None:
        """A worker still running past the timeout is given up and its
        config rendered in the parent, unless it has run less than twice the
        longest render seen (the consumer's own, ``note_render``, one handed
        on from an earlier batch, or a worker's): a kernel whose renders all
        take longer than the timeout keeps its workers."""

        def pool(
            tmp: str, render: object = _render_for_half_a_second, **kwargs: object
        ) -> RenderAhead:
            rendering = _stub_pool(tmp, timeout=0.1, **kwargs)
            rendering.kernel.to_triton_code = render  # pyrefly: ignore[missing-attribute]
            return rendering

        with tempfile.TemporaryDirectory() as tmp:
            # No render seen yet: past the timeout, the worker is given up.
            given_up = pool(tmp, _render_until_killed)
            try:
                future = given_up.take(0)
                self.assertEqual(future.status, "timeout")
                self.assertEqual(future.timeout, 0.1)
            finally:
                given_up.close()
            # A render of 5 s seen: a worker is waited for 10 s.
            for handed_on in (True, False):
                waited = pool(tmp, longest_render=5.0 if handed_on else 0.0)
                if not handed_on:
                    waited.note_render(5.0)
                try:
                    future = waited.take(0)
                    self.assertEqual(future.status, "ok")
                    self.assertEqual(future.timeout, 10.0)
                finally:
                    waited.close()
            # A worker's render counts once it is taken.
            exited = pool(tmp)
            try:
                exited._start_ahead(0)
                deadline = time.monotonic() + 60
                while exited.group.running() and time.monotonic() < deadline:
                    time.sleep(0.01)
                future = exited.take(0)
                self.assertEqual(future.status, "ok")
                self.assertEqual(exited.longest_render, future.elapsed)
                assert future.elapsed is not None
                self.assertGreaterEqual(future.elapsed, 0.5)
            finally:
                exited.close()

    @pytest.mark.cpu_only
    def test_comparison_renders_run_while_the_parent_works(self) -> None:
        """``LocalBenchmarkProvider.render_for_comparison`` starts a worker
        for every config before it hands over the pool, so the parent can
        render another config meanwhile.  A config the kernel has compiled
        gets no worker, and a worker's source is handed out only where its
        render left the kernel's shape state as it was at the fork; the
        workers' renders, and the parent's meanwhile (``note_render``),
        count toward the longest render, which sets the deadlines of these
        workers and of later ones."""
        kernel = object.__new__(_SizeRecordingKernel)
        compiled = ConfigCache()
        compiled[helion.Config(block_sizes=[1])] = lambda: None
        settings = Settings(autotune_precompile_jobs=4)
        vars(kernel).update(
            kernel=SimpleNamespace(settings=settings),
            _env=SimpleNamespace(
                backend=SimpleNamespace(
                    render_record=lambda kernel, config: None,
                    render_registers_specializations=lambda: True,
                ),
                device=torch.device("cpu"),
            ),
            _compile_cache=compiled,
        )
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        vars(provider).update(
            kernel=kernel,
            settings=settings,
            log=Mock(),
            _precompile_tmpdir=None,
            _precompile_result_counter=itertools.count(),
        )
        configs = [helion.Config(block_sizes=[size]) for size in range(4)]
        try:
            with (
                patch.object(
                    benchmark_provider_module,
                    "shape_env_state",
                    lambda kernel: kernel.state,
                ),
                provider.render_for_comparison(configs) as renders,
            ):
                started = [future.worker is not None for future in renders.futures]
                # A render the parent made meanwhile counts toward the
                # deadline of these workers too.
                provider.note_render(0.1)
                noted = renders.longest_render
                taken = [renders.take(index) for index in range(4)]
        finally:
            if provider._precompile_tmpdir is not None:
                provider._precompile_tmpdir.cleanup()

        self.assertEqual(started, [True, False, True, True])
        self.assertEqual(
            [future.status for future in taken], ["ok", "cached", "stale", "ok"]
        )
        self.assertEqual(
            [future.code for future in taken], ["code 0", None, None, "code 3"]
        )
        self.assertEqual(kernel.state, 0)
        self.assertEqual(noted, 0.1)
        self.assertGreaterEqual(provider._longest_render_seconds, 0.2)
        self.assertIsNone(provider._comparison_renders)
        self.assertEqual([future.worker for future in taken], [None] * 4)

    @pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/<pid>/stat")
    def test_timeout_kills_what_a_worker_that_exited_left_behind(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(render_pool, "_render_in_child", _leave_a_deaf_sleeper),
        ):
            pool = _stub_pool(tmp, count=1)
            pool._start_ahead(0)
            (future,) = pool.futures
            pid_path = pathlib.Path(f"{future.result_path}.sleeper")
            sleeper = None
            try:
                deadline = time.monotonic() + 60
                while not pid_path.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                sleeper = int(pid_path.read_text())
                # Past its deadline: the worker goes at SIGTERM, which the
                # process it started ignores.
                future.timeout = 0.0
                self.assertEqual(pool.take(0).status, "timeout")
                deadline = time.monotonic() + 30
                while not _gone(sleeper) and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(_gone(sleeper))
            finally:
                pool.close()
                if sleeper is not None and not _gone(sleeper):
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(sleeper, signal.SIGKILL)

    def test_worker_is_seen_to_exit_where_sigchld_is_ignored(self) -> None:
        ctx = mp.get_context("fork")
        parent_conn, child_conn = ctx.Pipe()
        with tempfile.TemporaryDirectory() as tmp:
            process = ctx.Process(
                target=_render_with_sigchld_ignored, args=(child_conn, tmp)
            )
            # (it collects nothing of the parent's: see isolate_forked_worker)
            start_without_collection(process)
            child_conn.close()
            try:
                self.assertTrue(parent_conn.poll(120))
                status, seconds, warnings = parent_conn.recv()
            finally:
                _join(process, 60)
        # Not after the render's timeout and the reap's deadlines, and
        # with no worker given up.
        self.assertEqual((status, warnings), ("ok", 0))
        self.assertLess(seconds, 15)

    def test_shape_state_counts_deferred_runtime_asserts(self) -> None:
        # Such an assert adds axioms that later renders prove with, and no
        # guard: a worker whose render deferred one is not used.
        shape_env = ShapeEnv()
        kernel = SimpleNamespace(
            env=SimpleNamespace(
                shape_env=shape_env, keyed_size_equalities=set(), block_sizes=[]
            ),
            host_function=SimpleNamespace(global_imports={}),
            _rolled_fallbacks={},
        )
        state = render_pool.shape_env_state(kernel)  # pyrefly: ignore[bad-argument-type]
        guards = len(shape_env.guards)
        size = shape_env.create_unbacked_symint()
        shape_env.guard_or_defer_runtime_assert(
            sympy.Eq(sympy.Mod(size.node.expr, 2), 0), "even"
        )
        self.assertEqual(len(shape_env.guards), guards)
        self.assertNotEqual(render_pool.shape_env_state(kernel), state)  # pyrefly: ignore[bad-argument-type]

    def test_shape_state_counts_configs_rendered_rolled(self) -> None:
        # A render the backend refused records the rolled config it rendered
        # instead, on the binding, and warns: in a worker both are lost, so
        # its source is not used and the parent renders the config.
        kernel = SimpleNamespace(
            env=SimpleNamespace(
                shape_env=ShapeEnv(), keyed_size_equalities=set(), block_sizes=[]
            ),
            host_function=SimpleNamespace(global_imports={}),
            _rolled_fallbacks={},
        )
        state = render_pool.shape_env_state(kernel)  # pyrefly: ignore[bad-argument-type]
        kernel._rolled_fallbacks[helion.Config(reduction_loops=[None])] = helion.Config(
            reduction_loops=[64]
        )
        self.assertNotEqual(render_pool.shape_env_state(kernel), state)  # pyrefly: ignore[bad-argument-type]

    def test_malformed_result_is_a_failed_render(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(render_pool, "_render_in_child", _leave_malformed_result):
                future = _render_once(tmp)
            # The parent renders such a config itself; ``take`` never raises,
            # and the future keeps nothing of the half-read result.
            self.assertEqual(future.status, "error")
            self.assertIn("KeyError", future.error or "")
            self.assertIsNone(future.code)
            self.assertEqual(os.listdir(tmp), [])

    @skipIfRefEager("A ref eager binding has no config spec to normalize against")
    def test_no_worker_for_a_config_the_parent_cannot_or_need_not_render(
        self,
    ) -> None:
        @helion.kernel(autotune_log_level=logging.CRITICAL)
        def add2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        a = torch.randn([64, 64], device=DEVICE)
        bound = add2d.bind((a, a))
        # A loop order that is no permutation: normalization rejects it.
        # The provider asks for every config of a batch before the first
        # compile: such a config gets no worker, and its own compile
        # reports it.
        malformed = helion.Config(block_sizes=[16, 16], loop_orders=[[0, 0]])
        needs_worker = LocalBenchmarkProvider._needs_render_worker
        self.assertFalse(needs_worker(bound, malformed))
        with self.assertRaises(helion.exc.InvalidConfig):
            bound.compile_config(malformed)
        config = helion.Config(block_sizes=[16, 16])
        self.assertTrue(needs_worker(bound, config))
        # Whatever the error, it stays with that config's own compile.
        with patch.object(
            bound, "_normalized_config_copy", side_effect=ZeroDivisionError
        ):
            self.assertFalse(needs_worker(bound, config))
        # A config that leaves out a user-defined tunable gets a worker on a
        # backend that renders the selected config again (CuTe).
        varying, _args = _make_bound_with_varying_default()
        partial = helion.Config(block_sizes=[16])
        with patch.object(_VaryingDefault, "default", return_value=7) as default:
            worker = needs_worker(varying, partial)  # pyrefly: ignore[bad-argument-type]
        if varying.env.backend.render_registers_specializations():  # pyrefly: ignore[missing-attribute]
            self.assertTrue(worker)
        else:
            # Left to the parent's compile, which renders it (Triton).
            default.assert_not_called()
            self.assertFalse(worker)
        # A compiled config needs no worker either.
        bound.compile_config(config)
        self.assertFalse(needs_worker(bound, config))


@skipIfRefEager("Rendering requires compilation, not supported in ref eager mode")
@onlyBackends(["triton", "cute"])
class TestRenderWorkers(TestCase):
    """What a forked worker renders, on either backend."""

    @skipIfNotCUDA()
    @skipIfTileIR("TileIR renders in the parent")
    def test_forked_renders_match_the_parent(self) -> None:
        bound, _args = _make_bound()
        configs = _configs(bound, 6)

        def check(index: int, future: RenderFuture) -> None:
            self.assertEqual(future.status, "ok", future.error)
            # The parent renders between takes: later workers fork from it.
            self.assertEqual(
                future.code,
                bound.to_triton_code(configs[index]),  # pyrefly: ignore[missing-attribute]
            )
            self.assertGreater(future.elapsed, 0.0)

        self.assertFalse(render_all(bound, configs, timeout=120, each=check))

    @skipIfNotCUDA()
    @skipIfTileIR("TileIR renders in the parent")
    def test_renders_succeed_while_another_thread_holds_the_bind_lock(self) -> None:
        bound, _args = _make_bound()
        configs = _configs(bound, 3)
        self.assertTrue(bound._cache_managed)  # pyrefly: ignore[missing-attribute]
        # Code generation publishes guard facts and specializations under the
        # kernel's bind lock; a worker publishes nothing, so it never waits.
        self.assertEqual(
            _render_statuses_while_held(bound, configs, bound.kernel._bind_lock),  # pyrefly: ignore[missing-attribute]
            ["ok"] * len(configs),
        )

    @skipIfNotCUDA()
    @skipIfTileIR("TileIR renders in the parent")
    def test_renders_succeed_while_another_thread_holds_the_compile_lock(
        self,
    ) -> None:
        bound, _args = _make_bound()
        configs = _configs(bound, 3)
        # Code generation takes Dynamo's compile lock; a worker forked while
        # another thread holds it gets a lock of its own.
        self.assertEqual(
            _render_statuses_while_held(bound, configs, compile_lock),
            ["ok"] * len(configs),
        )


@skipIfRefEager("Autotuning requires compilation, not supported in ref eager mode")
@onlyBackends(["cute"])
class TestRenderPool(TestCase):
    """CuTe candidates render in forked workers; the parent loads the source."""

    def test_device_facts_answer_cuda_queries_in_a_forked_child(self) -> None:
        facts = CudaDeviceFacts.capture(DEVICE)
        assert facts is not None
        ctx = mp.get_context("fork")
        parent_conn, child_conn = ctx.Pipe()
        process = ctx.Process(target=_probe_device_facts, args=(facts, child_conn))
        process.start()
        try:
            answers = parent_conn.recv()
            driver = parent_conn.recv()
        finally:
            process.join()
        self.assertEqual(
            answers,
            (
                facts.current,
                torch.cuda.get_device_properties(facts.current).multi_processor_count,
                torch.cuda.get_device_capability(facts.current),
                torch.cuda.get_device_name(facts.current),
            ),
        )
        # Only the captured facts are served; the driver stays off limits.
        self.assertIn("refused", driver)
        with self.assertRaisesRegex(RuntimeError, "not captured"):
            facts.index(facts.current + 1000)

    def test_renders_succeed_while_another_thread_holds_tqdm_lock(self) -> None:
        tqdm_cls = pytest.importorskip("tqdm").tqdm
        bound, _args = _make_bound()
        configs = _configs(bound, 3)
        # A thread lock, like the thread half of tqdm's default lock, held by
        # another thread while the workers fork: their copies stay locked.
        lock = threading.RLock()
        self.addCleanup(tqdm_cls.set_lock, tqdm_cls.get_lock())
        tqdm_cls.set_lock(lock)
        self.assertEqual(
            _render_statuses_while_held(bound, configs, lock), ["ok"] * len(configs)
        )

    def test_provider_loads_worker_renders_and_rerenders_before_execution(
        self,
    ) -> None:
        bound, args = _make_bound()
        search = PatternSearch(bound, args, initial_population=6, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        self.assertEqual(bound.settings.autotune_precompile, "fork")  # pyrefly: ignore[missing-attribute]
        self.assertTrue(provider._render_pool_enabled())
        self.assertFalse(provider.compiles_ahead)
        configs = _configs(bound, 6)
        parent_renders = Mock(wraps=bound.to_triton_code)  # pyrefly: ignore[missing-attribute]
        with patch.object(bound, "to_triton_code", parent_renders):
            with patch.object(
                LocalBenchmarkProvider, "_benchmark_function", return_value=1.0
            ):
                results = provider.benchmark(configs)
            self.assertEqual([r.status for r in results], ["ok"] * 6)
            # Every render happened in a worker; compile_time is the worker's.
            parent_renders.assert_not_called()
            self.assertTrue(
                all(r.compile_time is not None and r.compile_time > 0 for r in results)
            )
            normalized = [_normalized(bound, config) for config in configs]
            for config in normalized:
                self.assertIn(config, bound._compile_cache)  # pyrefly: ignore[missing-attribute]
                self.assertIn(config, bound._render_only_configs)  # pyrefly: ignore[missing-attribute]
                # The worker's record of the config's reduction extents came
                # with its source (``Backend.render_record``).
                self.assertIn(config, bound._cute_reduction_extents)  # pyrefly: ignore[missing-attribute]
            from_worker = bound._cute_reduction_extents[normalized[0]]  # pyrefly: ignore[missing-attribute]

            # Outside the search the config about to run is rendered here,
            # once, so code generation records its facts on this kernel: the
            # extents that the worker sent among them.
            fn = bound.compile_config(configs[0])  # pyrefly: ignore[missing-attribute]
            parent_renders.assert_called_once()
            self.assertNotIn(normalized[0], bound._render_only_configs)  # pyrefly: ignore[missing-attribute]
            self.assertEqual(
                bound._cute_reduction_extents[normalized[0]],  # pyrefly: ignore[missing-attribute]
                from_worker,
            )
            self.assertIs(fn, bound._compile_cache[normalized[0]])  # pyrefly: ignore[missing-attribute]
            self.assertIs(fn, bound.compile_config(configs[0]))  # pyrefly: ignore[missing-attribute]
            parent_renders.assert_called_once()

    def test_pool_falls_back_to_inline_rendering_when_fork_fails(self) -> None:
        bound, args = _make_bound()
        search = PatternSearch(bound, args, initial_population=4, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        configs = _configs(bound, 4)
        parent_renders = Mock(wraps=bound.to_triton_code)  # pyrefly: ignore[missing-attribute]
        log = Mock(wraps=provider.log)
        with (
            patch.object(bound, "to_triton_code", parent_renders),
            patch.object(provider, "log", log),
            patch.object(
                multiprocessing.context.ForkProcess,
                "start",
                side_effect=OSError("fork refused"),
            ),
            patch.object(
                LocalBenchmarkProvider, "_benchmark_function", return_value=1.0
            ),
        ):
            results = provider.benchmark(configs)
        self.assertEqual([r.status for r in results], ["ok"] * 4)
        self.assertEqual(parent_renders.call_count, 4)
        warnings = [str(call.args[0]) for call in log.warning.call_args_list]
        expected = (
            "Could not fork a render worker (OSError: fork refused); rendering "
            "autotune candidates in-process."
        )
        self.assertEqual(
            [m for m in warnings if m.startswith("Could not fork a render worker")],
            [expected],
        )
        # Later batches do not try again.
        self.assertFalse(provider._render_pool_enabled())
        self.assertFalse([m for m in warnings if m.startswith("Could not fork")][1:])

    def test_render_timeout_falls_back_to_the_parent(self) -> None:
        # One worker never finishes; its config is rendered in-process after
        # the timeout and is not failed. Other workers may also run past the
        # short timeout under load; they fall back the same way.
        bound, args = _make_bound(autotune_compile_timeout=2)
        search = PatternSearch(bound, args, initial_population=3, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        configs = _configs(bound, 3)
        slow = configs[0]
        real_render = render_pool._render_in_child

        def stalling_render(
            kernel: object,
            config: helion.Config,
            facts: object,
            result_path: str,
            shape_state: object = None,
            launch_args: object = None,
            search_args: object = (),
        ) -> None:
            if config == slow:
                time.sleep(3600)
            real_render(  # pyrefly: ignore[bad-argument-type]
                kernel,
                config,
                facts,
                result_path,
                shape_state,
                launch_args,
                search_args,
            )

        parent_renders = Mock(wraps=bound.to_triton_code)  # pyrefly: ignore[missing-attribute]
        log = Mock(wraps=provider.log)
        pools = _record_pools()
        started = time.perf_counter()
        with (
            patch.object(render_pool, "_render_in_child", stalling_render),
            patch.object(bound, "to_triton_code", parent_renders),
            patch.object(provider, "log", log),
            pools,
            patch.object(
                LocalBenchmarkProvider, "_benchmark_function", return_value=1.0
            ),
        ):
            results = provider.benchmark(configs)
        self.assertEqual([r.status for r in results], ["ok", "ok", "ok"])
        self.assertEqual(provider._autotune_metrics.num_compile_failures, 0)
        (pool,) = pools.created
        # CuTe renders the selected config again after the search: its pool
        # takes every worker's source, so the parent's state stays put.
        self.assertIsNone(pool.shape_state)
        self.assertEqual(pool.futures[0].status, "timeout")
        self.assertIn(slow, [call.args[0] for call in parent_renders.call_args_list])
        messages = [str(call.args[0]) for call in log.call_args_list]
        self.assertEqual(
            len([m for m in messages if m.startswith("Render worker exceeded 2s")]),
            1,
            messages,
        )
        self.assertEqual(pool.group.running(), 0)
        self.assertLess(time.perf_counter() - started, 60)

    def test_worker_errors_fall_back_and_disable_the_workers_after_a_streak(
        self,
    ) -> None:
        # A worker for every config: a config without one stays pending.
        bound, args = _make_bound(autotune_precompile_jobs=6)
        search = PatternSearch(bound, args, initial_population=6, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        configs = _configs(bound, 6)
        parent_renders = Mock(wraps=bound.to_triton_code)  # pyrefly: ignore[missing-attribute]
        log = Mock(wraps=provider.log)
        pools = _record_pools()
        with (
            patch.object(render_pool, "_render_in_child", _fail_in_child),
            patch.object(bound, "to_triton_code", parent_renders),
            patch.object(provider, "log", log),
            pools,
            patch.object(
                LocalBenchmarkProvider, "_benchmark_function", return_value=1.0
            ),
        ):
            results = provider.benchmark(configs)
        self.assertEqual([r.status for r in results], ["ok"] * 6)
        # Every config was rendered in-process: three after a failed worker,
        # the rest directly once the workers were given up.
        self.assertEqual(parent_renders.call_count, 6)
        (pool,) = pools.created
        # (The configs are taken as their workers finish: any three of them.)
        statuses = [f.status for f in pool.futures]
        self.assertEqual(statuses.count("error"), 3, statuses)
        self.assertLessEqual(set(statuses), {"error", "cancelled", "unavailable"})
        self.assertFalse(provider._render_pool_enabled())
        warnings = [str(call.args[0]) for call in log.warning.call_args_list]
        streak = [m for m in warnings if m.startswith("Render workers fail")]
        self.assertEqual(len(streak), 1, warnings)
        self.assertIn("3 in a row", streak[0])
        self.assertIn("tensor data is not readable here", streak[0])

    def test_worker_result_that_does_not_load_falls_back_to_the_parent(self) -> None:
        bound, args = _make_bound()
        search = PatternSearch(bound, args, initial_population=6, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        configs = _configs(bound, 2)

        def unreadable_render(
            kernel: object,
            config: helion.Config,
            facts: object,
            result_path: str,
            shape_state: object = None,
            launch_args: object = None,
            search_args: object = (),
        ) -> None:
            # A result with a record of the backend that the searching
            # process cannot unpickle: its class is not importable there.
            pathlib.Path(result_path).write_bytes(
                b"cno_such_module_of_a_render_record\nRecord\n."
            )
            os._exit(0)

        parent_renders = Mock(wraps=bound.to_triton_code)  # pyrefly: ignore[missing-attribute]
        pools = _record_pools()
        with (
            patch.object(render_pool, "_render_in_child", unreadable_render),
            patch.object(bound, "to_triton_code", parent_renders),
            pools,
            patch.object(
                LocalBenchmarkProvider, "_benchmark_function", return_value=1.0
            ),
        ):
            results = provider.benchmark(configs)
        # A failed render like any other: the parent rendered both configs.
        self.assertEqual([r.status for r in results], ["ok"] * 2)
        self.assertEqual(parent_renders.call_count, 2)
        (pool,) = pools.created
        self.assertEqual([f.status for f in pool.futures], ["error"] * 2)
        for future in pool.futures:
            self.assertIn("does not load: ModuleNotFoundError", str(future.error))

    def test_config_leaving_out_a_user_tunable_loads_its_worker_source(self) -> None:
        bound, args = _make_bound_with_varying_default()
        search = PatternSearch(bound, args, initial_population=4, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        complete = _distinct_scale_configs(bound)
        partial = [
            helion.Config(**{k: v for k, v in config.config.items() if k != "scale"})  # pyrefly: ignore[bad-argument-type]
            for config in complete[:2]
        ]
        configs = partial + complete[2:]
        parent_renders = Mock(wraps=bound.to_triton_code)  # pyrefly: ignore[missing-attribute]
        timed: list[helion.Config] = []

        def time_config(config: helion.Config, fn: object, **kwargs: object) -> float:
            timed.append(config)
            return 1.0

        with (
            _record_pools() as pools,
            patch.object(bound, "to_triton_code", parent_renders),
            # One value on every call, as a fragment's default is.
            patch.object(_VaryingDefault, "default", return_value=7),
            patch.object(provider, "_benchmark_function", side_effect=time_config),
        ):
            results = provider.benchmark(configs)
        self.assertEqual([r.status for r in results], ["ok"] * 4)
        futures = pools.created[0].futures
        self.assertEqual([future.status for future in futures], ["ok"] * 4)
        # The worker and the parent's compile each normalize the config as
        # it was given, filling in the default: the compile loads the
        # worker's source, and the parent renders nothing.
        parent_renders.assert_not_called()
        with patch.object(_VaryingDefault, "default", return_value=7):
            compiled = [_normalized(bound, config) for config in partial]
        for config in compiled:
            self.assertEqual(config.config["scale"], 7)
            self.assertIn(config, bound._compile_cache)  # pyrefly: ignore[missing-attribute]
        # The batch hands on, times and reports every config as the caller's
        # object, as it was written.
        for index in range(4):
            self.assertIs(futures[index].config, configs[index])
            self.assertIs(results[index].config, configs[index])
        # (They are timed in the order in which their workers finish.)
        self.assertEqual(sorted(map(id, timed)), sorted(map(id, configs)))
        for config in partial:
            self.assertNotIn("scale", config.config)

    def test_rejected_config_ends_a_run_of_worker_failures(self) -> None:
        bound, args = _make_bound()
        search = PatternSearch(bound, args, initial_population=6, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        good = _configs(bound, 3)
        # A config the strict normalization rejects gets no worker; its
        # compile fails in the parent, as its worker's render would have.
        rejected = helion.Config(block_sizes=["sixteen"])
        with self.assertRaises(helion.exc.InvalidConfig):
            bound.compile_config(rejected)  # pyrefly: ignore[missing-attribute]
        configs = [good[0], rejected, good[1], rejected, good[2]]
        pools = _record_pools()
        with (
            patch.object(render_pool, "_render_in_child", _fail_in_child),
            pools,
            # (A config without a worker is done first in the workers' order.)
            _in_the_order_of_the_candidates(),
            patch.object(
                LocalBenchmarkProvider, "_benchmark_function", return_value=1.0
            ),
        ):
            results = provider.benchmark(configs, raise_if_no_viable_config=False)
        self.assertEqual(
            [r.status for r in results], ["ok", "error", "ok", "error", "ok"]
        )
        (pool,) = pools.created
        self.assertEqual(
            [f.status for f in pool.futures],
            ["error", "cached", "error", "cached", "error"],
        )
        # Three workers failed where the parent rendered, but never three in
        # a row: a config that fails in the parent too ends the run, with or
        # without a worker. The workers stay on.
        self.assertTrue(provider._render_pool_enabled())

    def test_fork_failure_mid_batch_falls_back_for_the_rest(self) -> None:
        bound, args = _make_bound()
        search = PatternSearch(bound, args, initial_population=4, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        configs = _configs(bound, 4)
        real_start = multiprocessing.context.ForkProcess.start
        starts = [0]

        def flaky_start(process: multiprocessing.context.ForkProcess) -> None:
            starts[0] += 1
            if starts[0] > 2:
                raise AssertionError(
                    "daemonic processes are not allowed to have children"
                )
            real_start(process)

        parent_renders = Mock(wraps=bound.to_triton_code)  # pyrefly: ignore[missing-attribute]
        log = Mock(wraps=provider.log)
        pools = _record_pools()
        with (
            patch.object(bound, "to_triton_code", parent_renders),
            patch.object(provider, "log", log),
            patch.object(multiprocessing.context.ForkProcess, "start", flaky_start),
            pools,
            patch.object(
                LocalBenchmarkProvider, "_benchmark_function", return_value=1.0
            ),
        ):
            results = provider.benchmark(configs)
        self.assertEqual([r.status for r in results], ["ok"] * 4)
        (pool,) = pools.created
        self.assertEqual(
            [f.status for f in pool.futures], ["ok", "ok", "unavailable", "unavailable"]
        )
        self.assertEqual(parent_renders.call_count, 2)
        warnings = [str(call.args[0]) for call in log.warning.call_args_list]
        expected = (
            "Could not fork a render worker (AssertionError: daemonic processes "
            "are not allowed to have children); rendering autotune candidates "
            "in-process."
        )
        self.assertEqual(
            [m for m in warnings if m.startswith("Could not fork a render worker")],
            [expected],
        )
        self.assertFalse(provider._render_pool_enabled())

    def test_worker_that_its_supervisor_cannot_fork_falls_back(self) -> None:
        # The supervisor starts and its fork of the worker fails, which is
        # known only when the future is waited for: one warning, the batch
        # rendered in the parent, and no workers for later batches.
        bound, args = _make_bound()
        search = PatternSearch(bound, args, initial_population=4, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        configs = _configs(bound, 4)
        parent_renders = Mock(wraps=bound.to_triton_code)  # pyrefly: ignore[missing-attribute]
        log = Mock(wraps=provider.log)
        pools = _record_pools()
        with (
            patch.object(bound, "to_triton_code", parent_renders),
            patch.object(provider, "log", log),
            patch.object(
                process_utils,
                "_fork_worker",
                side_effect=OSError(errno.EAGAIN, "Resource temporarily unavailable"),
            ),
            pools,
            patch.object(
                LocalBenchmarkProvider, "_benchmark_function", return_value=1.0
            ),
        ):
            results = provider.benchmark(configs)
        self.assertEqual([r.status for r in results], ["ok"] * 4)
        (pool,) = pools.created
        self.assertEqual([f.status for f in pool.futures], ["unavailable"] * 4)
        self.assertEqual(parent_renders.call_count, 4)
        self.assertEqual(provider._autotune_metrics.num_compile_failures, 0)
        warnings = [str(call.args[0]) for call in log.warning.call_args_list]
        self.assertEqual(
            [m for m in warnings if m.startswith("Could not fork a render worker")],
            [
                (
                    "Could not fork a render worker (BlockingIOError: [Errno 11] "
                    "Resource temporarily unavailable); rendering autotune "
                    "candidates in-process."
                )
            ],
        )
        self.assertFalse(provider._render_pool_enabled())

    def test_worker_whose_supervisor_was_killed_is_an_error(self) -> None:
        # Unless the worker had written its result, which is whole when
        # it is there: taken then, as the precompile queue takes it.
        for wrote in (False, True):
            with self.subTest(wrote=wrote):
                self._kill_the_supervisor(wrote)

    def _kill_the_supervisor(self, wrote: bool) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            future = render_pool.RenderFuture(
                config=helion.Config(),
                result_path=os.path.join(tmp, "result.pkl"),
                timeout=60,
            )
            group = process_utils.WorkerGroup()
            self.addCleanup(group.close)
            if wrote:
                worker = group.start(
                    "fork", _write_a_render_and_sleep, (future.result_path,)
                )
            else:
                worker = group.start("fork", time.sleep, (600,))
            future.worker = worker
            future.start_time = time.monotonic()
            process = worker._process
            assert process is not None and process.pid is not None
            deadline = time.monotonic() + 60
            while worker.pid is None and time.monotonic() < deadline:
                self.assertFalse(worker.wait(0.01))
            assert worker.pid is not None
            self.addCleanup(_kill_if_still, worker.pid, _start_time(worker.pid))
            deadline = time.monotonic() + 60
            while wrote and not os.path.exists(future.result_path):
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.01)
            os.kill(process.pid, signal.SIGKILL)
            log = Mock()
            future.wait(log, group)
            self.assertEqual(os.listdir(tmp), [])
        self.assertIn("exited before the worker", log.warning.call_args.args[0])
        if wrote:
            self.assertEqual((future.status, future.code), ("ok", "source"))
        else:
            self.assertEqual(future.status, "error")
            self.assertIn("supervisor exited before the worker", future.error or "")
        self.assertIsNone(future.worker)
        assert_worker_released(worker)

    def test_budget_cut_cancels_workers_in_flight(self) -> None:
        # A worker for every config, whatever the host's CPU count or
        # HELION_AUTOTUNE_PRECOMPILE_JOBS: a config without one stays pending.
        bound, args = _make_bound(autotune_precompile_jobs=8)
        search = PatternSearch(bound, args, initial_population=8, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        configs = _configs(bound, 8)
        # The budget runs out once the first config has been timed.
        provider.set_budget_exceeded_fn(
            lambda: provider._autotune_metrics.num_configs_tested >= 1
        )

        def benchmark_function(
            config: helion.Config, fn: object, **kwargs: object
        ) -> float:
            provider._autotune_metrics.num_configs_tested += 1
            return 1.0

        pools = _record_pools()
        with (
            pools,
            patch.object(
                LocalBenchmarkProvider,
                "_benchmark_function",
                side_effect=benchmark_function,
            ),
        ):
            results = provider.benchmark(configs)
        # (The first whose worker finished, which any of them can be.)
        measured = [i for i, r in enumerate(results) if r.status == "ok"]
        self.assertEqual(len(measured), 1)
        self.assertEqual([r.status for r in results].count("skipped"), 7)
        (pool,) = pools.created
        self.assertTrue(pool.closed)
        self.assertEqual(pool.group.running(), 0)
        self.assertEqual(pool.futures[measured[0]].status, "ok")
        self.assertTrue(
            all(f.status in ("cancelled", "ok") for f in pool.futures),
            [f.status for f in pool.futures],
        )

    def test_exception_in_the_batch_still_stops_the_workers(self) -> None:
        # A worker for every config: a config without one stays pending.
        bound, args = _make_bound(autotune_precompile_jobs=6)
        search = PatternSearch(bound, args, initial_population=6, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        configs = _configs(bound, 6)
        pools = _record_pools()
        with (
            pools,
            patch.object(bound, "compile_config", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            provider.benchmark(configs)
        (pool,) = pools.created
        self.assertTrue(pool.closed)
        self.assertEqual(pool.group.running(), 0)
        self.assertFalse([f for f in pool.futures if f.status == "pending"])

    def test_cached_configs_get_no_worker(self) -> None:
        bound, args = _make_bound()
        search = PatternSearch(bound, args, initial_population=4, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        configs = _configs(bound, 4)
        bound.compile_config(configs[1])  # pyrefly: ignore[missing-attribute]
        self.assertTrue(bound.has_compiled_config(configs[1]))  # pyrefly: ignore[missing-attribute]
        parent_renders = Mock(wraps=bound.to_triton_code)  # pyrefly: ignore[missing-attribute]
        pools = _record_pools()
        with (
            pools,
            patch.object(bound, "to_triton_code", parent_renders),
            patch.object(
                LocalBenchmarkProvider, "_benchmark_function", return_value=1.0
            ),
        ):
            results = provider.benchmark(configs)
        self.assertEqual([r.status for r in results], ["ok"] * 4)
        (pool,) = pools.created
        self.assertEqual([f.status for f in pool.futures], ["ok", "cached", "ok", "ok"])
        self.assertIsNone(pool.futures[1].worker)
        parent_renders.assert_not_called()

    def test_render_jobs_follow_affinity_and_local_ranks(self) -> None:
        # The default count, not the one HELION_AUTOTUNE_PRECOMPILE_JOBS may set.
        bound, args = _make_bound(autotune_precompile_jobs=None)
        search = PatternSearch(bound, args, initial_population=2)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        cpus = len(os.sched_getaffinity(0))
        with patch.dict(os.environ, {"LOCAL_WORLD_SIZE": ""}):
            self.assertEqual(provider._render_jobs(), max(1, min(cpus, 32)))
        with patch.dict(os.environ, {"LOCAL_WORLD_SIZE": "8"}):
            self.assertEqual(provider._render_jobs(), max(1, min(cpus // 8, 32)))
        provider.settings.autotune_precompile_jobs = 5
        with patch.dict(os.environ, {"LOCAL_WORLD_SIZE": "8"}):
            self.assertEqual(provider._render_jobs(), 5)
        # CuTe keeps a single worker: the sources it times must not depend
        # on the number of workers (the parent's renders would move its
        # state, which a worker's leave alone).
        configs = _configs(bound, 3)
        provider.settings.autotune_precompile_jobs = 1
        pool = provider._render_ahead(configs)
        assert pool is not None
        self.assertEqual(pool.jobs, 1)
        pool.close()
        # One config alone has a worker where the search asks for it.
        self.assertIsNone(provider._render_ahead(configs[:1]))
        provider.renders_one_in_worker = True
        pool = provider._render_ahead(configs[:1])
        assert pool is not None
        pool.close()

    def test_adaptive_timeout_and_cache_key_ignore_the_workers(self) -> None:
        bound, args = _make_bound(
            autotune_baseline_fn=None,
            autotune_adaptive_timeout=True,
            autotune_precompile_jobs=5,
        )
        search = PatternSearch(bound, args, initial_population=2)
        search._prepare()
        members = [
            PopulationMember(
                lambda: None, [1.0], (), config, status="ok", compile_time=20.0
            )
            for config in _configs(bound, 3)
        ]
        search.set_adaptive_compile_timeout(members, min_seconds=30, quantile=0.9)
        # Render times do not fit a timeout into the kernel's shared settings.
        self.assertEqual(bound.settings.autotune_compile_timeout, 60)  # pyrefly: ignore[missing-attribute]
        policy = search.cache_policy()
        assert policy is not None
        self.assertIsNone(policy["settings"]["autotune_precompile_jobs"])  # pyrefly: ignore[index-error]

    def test_pool_keeps_the_search_trajectory(self) -> None:
        trajectories: dict[str | None, tuple[list[str], list[str], str]] = {}
        parent_render_calls: dict[str | None, int] = {}
        for mode in ("fork", None):
            bound, args = _make_bound(autotune_precompile=mode)
            search = PatternSearch(
                bound, args, initial_population=8, copies=1, max_generations=2
            )
            search.final_selection = None
            compiled: list[str] = []
            benchmarked: list[str] = []
            real_compile = bound.compile_config  # pyrefly: ignore[missing-attribute]

            def compile_config(
                config: helion.Config,
                *,
                allow_print: bool = True,
                real_compile: Callable[..., object] = real_compile,
                compiled: list[str] = compiled,
            ) -> object:
                compiled.append(repr(config))
                return real_compile(config, allow_print=allow_print)

            def benchmark_function(
                config: helion.Config,
                fn: object,
                search: PatternSearch = search,
                benchmarked: list[str] = benchmarked,
                **kwargs: object,
            ) -> float:
                search._autotune_metrics.num_configs_tested += 1
                benchmarked.append(repr(config))
                return 1.0 + (zlib.crc32(repr(config).encode()) % 1000) / 1000

            parent_renders = Mock(wraps=bound.to_triton_code)  # pyrefly: ignore[missing-attribute]
            with (
                patch.object(bound, "to_triton_code", parent_renders),
                patch.object(bound, "compile_config", side_effect=compile_config),
                patch.object(
                    LocalBenchmarkProvider,
                    "_benchmark_function",
                    side_effect=benchmark_function,
                ),
                patch.object(search, "rebenchmark", lambda *args, **kwargs: None),
                # The candidates are the pool's work.  A search that drops
                # source aliases renders once more after it, in this process,
                # for the config it returns (it has its own tests).
                patch.object(search, "_simplified_selected_config", lambda best: best),
                # In the order of the candidates.  In that of the workers another
                # one of several configs with one source can be the one that is
                # timed for all of them, and the times here are the configs' own.
                _in_the_order_of_the_candidates(),
            ):
                best = search.autotune()
            trajectories[mode] = (compiled, benchmarked, repr(best))
            parent_render_calls[mode] = parent_renders.call_count
        self.assertEqual(trajectories["fork"], trajectories[None])
        self.assertGreater(len(trajectories[None][0]), 8)
        # With workers the parent rendered nothing; without, everything.
        self.assertEqual(parent_render_calls["fork"], 0)
        self.assertEqual(parent_render_calls[None], len(trajectories[None][0]))

    def test_precompile_mode_cache_policy_and_de_update_with_workers(self) -> None:
        # The default baseline (the kernel itself) keeps the cache policy
        # defined; a Python baseline callable makes the search uncacheable.
        bound, args = _make_bound(autotune_baseline_fn=None)
        backend = bound.config_spec.backend  # pyrefly: ignore[missing-attribute]
        self.assertTrue(backend.supports_parallel_render())
        self.assertFalse(backend.supports_precompile())
        self.assertEqual(autotune_precompile_mode(backend, "fork"), "fork")
        self.assertIsNone(autotune_precompile_mode(backend, "spawn"))
        self.assertIsNone(autotune_precompile_mode(backend, None))
        # Any object with a precompile pool stands in for a backend.
        fake = SimpleNamespace(supports_precompile=lambda: True)
        self.assertEqual(autotune_precompile_mode(fake, "spawn"), "spawn")  # pyrefly: ignore[bad-argument-type]
        search = PatternSearch(bound, args, initial_population=2)
        self.assertEqual(bound.settings.autotune_precompile, "fork")  # pyrefly: ignore[missing-attribute]
        # The cache key ignores whether candidates render in workers, so the
        # entries stored under either mode keep loading (``cache_policy``
        # says what the mode can change).
        policy = search.cache_policy()
        assert policy is not None
        self.assertIsNone(policy["settings"]["autotune_precompile"])  # pyrefly: ignore[index-error]
        de = DifferentialEvolutionSearch(
            bound, args, population_size=2, max_generations=1
        )
        self.assertTrue(de.immediate_update)

        spawn_bound, spawn_args = _make_bound(autotune_precompile="spawn")
        PatternSearch(spawn_bound, spawn_args, initial_population=2)
        self.assertIsNone(spawn_bound.settings.autotune_precompile)  # pyrefly: ignore[missing-attribute]

        serial_bound, serial_args = _make_bound(autotune_precompile=None)
        serial = PatternSearch(serial_bound, serial_args, initial_population=2)
        serial._prepare()
        provider = serial.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        self.assertFalse(provider._render_pool_enabled())
        self.assertFalse(provider.compiles_ahead)


@skipIfRefEager("Autotuning requires compilation, not supported in ref eager mode")
@onlyBackends(["triton"])
class TestRenderPoolTriton(TestCase):
    """Triton renders a batch in forked workers ahead of its precompile pool."""

    def test_triton_keeps_its_precompile_pool_and_cache_policy(self) -> None:
        # The default baseline (the kernel itself) keeps the cache policy
        # defined; a Python baseline callable makes the search uncacheable.
        bound, args = _make_bound(autotune_baseline_fn=None)
        backend = bound.config_spec.backend  # pyrefly: ignore[missing-attribute]
        # onlyBackends(["triton"]) also runs under TileIR, whose code
        # generation (like Gluon's) was not measured and renders in the parent.
        workers = backend.name == "triton"
        self.assertEqual(backend.supports_parallel_render(), workers)
        # A backend derived from Triton's (helion.backend_api) may keep state
        # in its code generation hooks: it has to opt in itself.
        plugin = type("PluginBackend", (TritonBackend,), {})()
        self.assertFalse(plugin.supports_parallel_render())
        self.assertEqual(autotune_precompile_mode(backend, "spawn"), "spawn")
        search = PatternSearch(bound, args, initial_population=2)
        self.assertEqual(bound.settings.autotune_precompile, "fork")  # pyrefly: ignore[missing-attribute]
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        # Workers for kernels on NVIDIA GPUs only (not ROCm, XPU, CPU).
        self.assertEqual(provider._render_pool_enabled(), workers and is_cuda())
        self.assertTrue(provider.compiles_ahead)
        # The workers change no result: the cache key is the pool's, as before.
        policy = search.cache_policy()
        assert policy is not None
        self.assertEqual(policy["settings"]["autotune_precompile"], "fork")  # pyrefly: ignore[index-error]

    def test_spawn_mode_renders_in_the_parent(self) -> None:
        bound, args = _make_bound(autotune_precompile="spawn")
        search = PatternSearch(bound, args, initial_population=2)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        self.assertEqual(bound.settings.autotune_precompile, "spawn")  # pyrefly: ignore[missing-attribute]
        self.assertFalse(provider._render_pool_enabled())
        self.assertTrue(provider.compiles_ahead)

    @skipIfNotCUDA()
    @skipIfTileIR("TileIR renders in the parent")
    def test_single_worker_renders_in_the_parent(self) -> None:
        bound, args = _make_bound(autotune_precompile_jobs=1)
        search = PatternSearch(bound, args, initial_population=2)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        # One worker renders nothing concurrently, and with the state check
        # its sources would be the parent's renders in turn anyway.
        self.assertTrue(provider._render_pool_enabled())
        self.assertIsNone(provider._render_ahead(_configs(bound, 3)))

    @skipIfNotCUDA()
    @skipIfTileIR("TileIR renders in the parent")
    def test_no_workers_for_a_device_a_child_cannot_answer_for(self) -> None:
        bound, args = _make_bound()
        search = PatternSearch(bound, args, initial_population=2)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        self.assertTrue(provider._render_pool_enabled())
        for device in ("xpu", "cpu"):
            with patch.object(bound.env, "device", torch.device(device)):  # pyrefly: ignore[missing-attribute]
                self.assertFalse(provider._render_pool_enabled())
        with patch.object(benchmark_provider_module, "is_hip", return_value=True):
            self.assertFalse(provider._render_pool_enabled())

    @skipIfNotCUDA()
    @skipIfTileIR("TileIR renders in the parent")
    def test_pool_batch_renders_in_workers_and_runs_the_kernels_it_timed(
        self,
    ) -> None:
        bound, args = _make_bound()
        search = PatternSearch(bound, args, initial_population=6, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        configs = _configs(bound, 6)
        parent_renders = Mock(wraps=bound.to_triton_code)  # pyrefly: ignore[missing-attribute]
        primes = Mock(wraps=bound.prime_rendered_code)  # pyrefly: ignore[missing-attribute]
        publishes = Mock(wraps=bound._publish_guarded_input_facts)  # pyrefly: ignore[missing-attribute]
        with (
            _record_pools() as pools,
            patch.object(bound, "to_triton_code", parent_renders),
            patch.object(bound, "prime_rendered_code", primes),
            patch.object(bound, "_publish_guarded_input_facts", publishes),
        ):
            with patch.object(
                LocalBenchmarkProvider, "_benchmark_function", return_value=1.0
            ):
                results = provider.benchmark(configs)
            self.assertEqual([r.status for r in results], ["ok"] * 6)
            # One pool for the batch; every render happened in a worker.
            self.assertEqual(len(pools.created), 1)
            # Triton keeps the kernels it loads from the workers' sources, so
            # the pool takes only the source the parent would render now.
            self.assertIs(pools.created[0].shape_state, render_pool.shape_env_state)
            self.assertEqual(
                [future.status for future in pools.created[0].futures], ["ok"] * 6
            )
            parent_renders.assert_not_called()
            normalized = [_normalized(bound, config) for config in configs]
            # A worker is handed its config as the batch has it, and its
            # source is cached under that very config.
            futures = pools.created[0].futures
            for future, config in zip(futures, configs, strict=True):
                self.assertIs(future.config, config)
            self.assertEqual(primes.call_count, 6)
            # The kernel holds each source now; the batch's futures do not.
            self.assertEqual([future.code for future in futures], [None] * 6)
            for call, future in zip(primes.call_args_list, futures, strict=True):
                self.assertIs(call.args[0], future.config)
            # A worker's source is taken only when its render left the
            # checked state (shape_env_state) as it was; the load publishes
            # the guard facts, and nothing is left to render again.
            self.assertEqual(publishes.call_count, 6)
            timed = {}
            for config in normalized:
                timed[config] = bound._compile_cache[config]  # pyrefly: ignore[missing-attribute]
                self.assertNotIn(config, bound._render_only_configs)  # pyrefly: ignore[missing-attribute]
            # Outside the search the config that runs is the kernel that was
            # timed, as it is for a config rendered in this process.
            self.assertIs(bound.compile_config(configs[0]), timed[normalized[0]])  # pyrefly: ignore[missing-attribute]
            parent_renders.assert_not_called()

    @skipIfNotCUDA()
    @skipIfTileIR("TileIR renders in the parent")
    def test_config_leaving_out_a_user_tunable_renders_in_the_parent(self) -> None:
        bound, args = _make_bound_with_varying_default()
        search = PatternSearch(bound, args, initial_population=4, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        complete = _distinct_scale_configs(bound)
        configs = (
            [
                helion.Config(
                    **{k: v for k, v in config.config.items() if k != "scale"}  # pyrefly: ignore[bad-argument-type]
                )
                for config in complete[:2]
            ]
            + complete[2:]
        )
        # Normalized twice, a config without the tunable is two configs: its
        # default differs from call to call.
        self.assertNotEqual(
            _normalized(bound, configs[0]), _normalized(bound, configs[0])
        )
        parent_renders = Mock(wraps=bound.to_triton_code)  # pyrefly: ignore[missing-attribute]
        resolved: list[object] = []
        default = _VaryingDefault.default

        def counted_default(fragment: _VaryingDefault) -> object:
            resolved.append(default(fragment))
            return resolved[-1]

        with (
            _record_pools() as pools,
            patch.object(bound, "to_triton_code", parent_renders),
            patch.object(_VaryingDefault, "default", counted_default),
            patch.object(
                LocalBenchmarkProvider, "_benchmark_function", return_value=1.0
            ),
        ):
            results = provider.benchmark(configs)
        self.assertEqual([r.status for r in results], ["ok"] * 4)
        # No worker for the two configs that leave the tunable out: planning
        # one would resolve its default ahead of the compile, and for the
        # configs a budget cut skips. The parent renders them, resolving the
        # default once each in the compile, as a batch without workers.
        self.assertEqual(
            [future.status for future in pools.created[0].futures],
            ["cached", "cached", "ok", "ok"],
        )
        self.assertIs(pools.created[0].futures[0].config, configs[0])
        self.assertEqual(parent_renders.call_count, 2)
        self.assertEqual(len(resolved), 2)

    @skipIfNotCUDA()
    @skipIfTileIR("TileIR renders in the parent")
    def test_budget_cut_stops_the_workers_before_the_precompiles(self) -> None:
        bound, args = _make_bound()
        search = PatternSearch(bound, args, initial_population=8, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        configs = _configs(bound, 8)
        # The budget runs out once two configs of the batch are compiled.
        compiled_before = len(bound._compile_cache)  # pyrefly: ignore[missing-attribute]
        provider.set_budget_exceeded_fn(
            lambda: len(bound._compile_cache) >= compiled_before + 2  # pyrefly: ignore[missing-attribute]
        )
        pools = _record_pools()
        create_future = provider._create_precompile_future
        stopped_at_precompile: list[bool] = []

        def record(config: helion.Config, fn: object) -> PrecompileFuture:
            (pool,) = pools.created
            stopped_at_precompile.append(pool.closed and not pool.group.running())
            return create_future(config, fn)  # pyrefly: ignore[bad-argument-type]

        with (
            pools,
            patch.object(provider, "_create_precompile_future", side_effect=record),
            patch.object(
                LocalBenchmarkProvider, "_benchmark_function", return_value=1.0
            ),
        ):
            results = provider.benchmark(configs)
        # Two configs compiled before the cut; past it, the first one that
        # times ends the batch.
        self.assertEqual([r.status for r in results], ["ok"] + ["skipped"] * 7)
        # The renders the cut left over were stopped before the first
        # precompile started, not when the batch was done.
        self.assertEqual(stopped_at_precompile, [True, True])

    @skipIfNotCUDA()
    @skipIfTileIR("TileIR renders in the parent")
    def test_stale_render_ends_a_run_of_worker_failures(self) -> None:
        bound, args = _make_bound()
        search = PatternSearch(bound, args, initial_population=6, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        # Told apart in the worker, which gets its config as written.
        configs = [helion.Config(block_sizes=[size]) for size in (8, 16, 32, 64, 128)]
        failing = [repr(config) for config in configs[::2]]
        render = render_pool._render_in_child

        def fail_or_go_stale(
            kernel: object,
            config: helion.Config,
            facts: object,
            result_path: str,
            shape_state: object = None,
            launch_args: object = None,
            search_args: object = (),
        ) -> None:
            """Fork target: every other config fails in the worker; the ones
            between render there to a state the parent does not have."""
            if repr(config) in failing:
                _fail_in_child(kernel, config, facts, result_path)
            else:
                render(kernel, config, facts, result_path, lambda kernel: "changed")  # pyrefly: ignore[bad-argument-type]

        pools = _record_pools()
        parent_renders = Mock(wraps=bound.to_triton_code)  # pyrefly: ignore[missing-attribute]
        with (
            patch.object(render_pool, "_render_in_child", fail_or_go_stale),
            patch.object(bound, "to_triton_code", parent_renders),
            pools,
            patch.object(
                LocalBenchmarkProvider, "_benchmark_function", return_value=1.0
            ),
        ):
            results = provider.benchmark(configs)
        self.assertEqual([r.status for r in results], ["ok"] * 5)
        (pool,) = pools.created
        # Three workers failed, but never three in a row: a stale worker did
        # render, so the workers stay on.
        self.assertEqual(
            [f.status for f in pool.futures],
            ["error", "stale", "error", "stale", "error"],
        )
        self.assertTrue(provider._render_pool_enabled())
        # The parent rendered all five itself: no stale source is loaded.
        self.assertEqual(parent_renders.call_count, 5)

    @skipIfNotCUDA()
    @skipIfTileIR("TileIR renders in the parent")
    def test_worker_failure_falls_back_to_the_parent(self) -> None:
        bound, args = _make_bound()
        search = PatternSearch(bound, args, initial_population=3, copies=1)
        search._prepare()
        provider = search.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        configs = _configs(bound, 3)
        # Every worker fails where the parent renders fine: the parent renders
        # each config itself, and gives the workers up after the streak.
        parent_renders = Mock(wraps=bound.to_triton_code)  # pyrefly: ignore[missing-attribute]
        with (
            patch.object(render_pool, "_render_in_child", _fail_in_child),
            patch.object(bound, "to_triton_code", parent_renders),
            patch.object(
                LocalBenchmarkProvider, "_benchmark_function", return_value=1.0
            ),
        ):
            results = provider.benchmark(configs)
        self.assertEqual([r.status for r in results], ["ok"] * 3)
        self.assertEqual(parent_renders.call_count, 3)
        self.assertTrue(provider._render_pool_unavailable)
