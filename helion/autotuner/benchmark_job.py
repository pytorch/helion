"""Picklable benchmark job executed inside a ``BenchmarkWorker``."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import gc
import os
import traceback
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.utils._pytree import tree_flatten
from torch.utils._pytree import tree_unflatten

from .accuracy import RoundoffLimits
from .accuracy import TensorLimits
from .accuracy import assert_close
from .accuracy import poison_cached_device_memory
from .accuracy import relative_l2_disagreement
from .benchmark_prelude import LoadedPrelude
from .benchmark_prelude import PreludeFailed
from .benchmark_prelude import load_prelude
from .benchmark_prelude import time_sequence_cycles
from .benchmark_worker import PHASE_COMPILED
from .benchmark_worker import PhasedJob
from .benchmarking import KernelTraceUnreadable
from .benchmarking import ReplayTimerArgs
from .benchmarking import _resolve_l2_flush_mode
from .benchmarking import central_mean
from .benchmarking import check_prelude_regime
from .benchmarking import do_bench
from .benchmarking import do_bench_cuda_graph
from .benchmarking import do_bench_generic
from .benchmarking import kernel_timer_unready_reason
from .benchmarking import l2_flush_sweep
from .benchmarking import positive_central_mean
from .benchmarking import prelude_trace_unready_reason
from .benchmarking import steady_graph_dispatch
from .benchmarking import synchronize_device
from .input_banks import InputBankCycle
from .input_banks import InputBankMemoryError
from .input_banks import check_input_bank_mode
from .input_banks import make_input_bank_cycle
from .kernel_args import _clone_args
from .kernel_args import load_private_kernel_args
from .kernel_args import load_trusted_kernel_args
from .kernel_args import resolve_portable_args
from .logger import capture_output
from .logger import runtime_error_message
from .precompile_future import _load_compiled_fn
from .precompile_future import _unload_compiled_fn
from .tensor_serialization import save_tensor_tree

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence
    from typing import TypeGuard

    from ..runtime.kernel import CompiledConfig
    from .precompile_future import SerializedCompiledFunction


# Worker-process phase cache for repeated multi-sweep timings (mirrored bank
# rebenchmarks and multi-round final selection). Holding the loaded modules
# and shared read-only input banks across sweeps avoids re-exec'ing Python
# wrappers, reloading disk-cached CUDA libraries, and re-cloning input banks
# on every (sweep, candidate) job. Cleared by ``release_phase_benchmark_cache``
# when the phase ends, when a new phase or uncached job begins, or on OOM.
_PHASE_CACHE_ID: str | None = None
_PHASE_COMPILED_FNS: dict[int, CompiledConfig] = {}
_PHASE_WARMED_FNS: set[tuple[int, int, str, int | None, str | None]] = set()
_PHASE_SHARED_BANKS: dict[tuple[str, int], InputBankCycle] = {}


def release_phase_benchmark_cache() -> None:
    """Unload every phase-retained compiled module and drop shared input banks."""
    global _PHASE_CACHE_ID
    fns = list(_PHASE_COMPILED_FNS.values())
    _PHASE_COMPILED_FNS.clear()
    _PHASE_WARMED_FNS.clear()
    _PHASE_SHARED_BANKS.clear()
    _PHASE_CACHE_ID = None
    first_error: BaseException | None = None
    for fn in fns:
        try:
            _unload_compiled_fn(fn)
        except BaseException as error:
            if first_error is None:
                first_error = error
    if fns:
        gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    if first_error is not None:
        raise first_error


class CompiledFunctionLoadError(Exception):
    """The benchmark worker could not reconstruct a generated wrapper."""


def _load_compiled_fn_for_worker(
    fn_spec: SerializedCompiledFunction,
) -> CompiledConfig:
    try:
        return _load_compiled_fn(fn_spec)
    except Exception as error:
        raise CompiledFunctionLoadError(
            f"{type(error).__qualname__}: {runtime_error_message(error)}"
        ) from error


@dataclasses.dataclass
class BenchmarkJob(PhasedJob):
    """Load, compile, run once and time one candidate in the worker.

    When ``phase_cache_key`` is ``None`` (the default), the first call (the
    backend JIT -- for CuTe the DSL compile of the generated wrapper -- plus
    one launch) is its own phase, reported to the parent as
    :data:`PHASE_COMPILED` before timing starts, so the parent can hold the
    compile to a deadline of its own and give the timing the whole benchmark
    window, and the temporary module is unloaded before returning.

    When ``phase_cache_key`` is set, the worker retains the loaded wrapper and
    shared read-only input banks across sweeps of one measurement phase and
    skips the warm call on later sweeps only when both the wrapper and the
    exact tensor storage being timed were already warmed for the same retained
    cycle count. :data:`PHASE_COMPILED` is still reported before timing starts.
    """

    fn_spec: SerializedCompiledFunction
    args_path: str
    warmup: int = 1
    rep: int = 50
    use_wall_clock: bool = False
    fixed_repetitions: int | None = None
    probe_long_kernel: bool = False
    # Finalist slot whose private argument copies this job reads (None shares
    # the cached arguments with every other job).
    args_slot: int | None = None
    # Arguments the kernel writes: the job times it on a fresh clone of them,
    # as the in-process path does, so the worker's cached arguments keep
    # their original values for every later job (an accuracy check among
    # them). Private finalist copies are already the finalist's own.
    mutated_arg_indices: tuple[int, ...] = ()
    # L2 regime of the timed calls (``call``, ``off``, ``replay`` or
    # ``kernel``); None reads HELION_AUTOTUNE_L2_FLUSH in the worker. The
    # final selection names its own regime (``final_selection_l2_flush_mode``).
    l2_flush_mode: str | None = None
    input_banks: int = 1
    # Time the window from the CUDA activity trace (``do_bench``'s
    # ``trace_kernel_durations``): the candidates and re-timings of a search
    # that settled on the trace timer, a seed's retry with fixed repetitions
    # included. False keeps the event timer. A window the worker cannot read
    # from the trace raises ``KernelTraceUnreadable`` rather than be timed
    # with CUDA events.
    trace_kernel_durations: bool = False
    # The file of the prelude the candidate is timed behind
    # (``BenchmarkPrelude.save``): the kernels that run before it in a
    # sequence run between the L2 flush and every timed call, and the
    # candidate takes the arguments they leave it instead of the trusted
    # ones. None (the default) times the candidate alone on the trusted
    # arguments.
    prelude_path: str | None = None
    # Follow every L2 flush of the window with the sweep of pinned lines
    # (``benchmarking.l2_flush_sweep``; the search's
    # ``autotune_l2_flush_sweep``).
    l2_flush_sweep: bool = False
    # How the candidate is timed behind the prelude (the search's
    # ``autotune_prelude_regime``): ``flush``, each call after an L2 flush
    # and the prelude's work, or ``cycle``, back-to-back cycles of the work
    # and the candidate (``benchmark_prelude.time_sequence_cycles``).
    prelude_regime: str = "flush"
    # Optional ``(phase_id, fn_slot)`` retaining the loaded module, warm state,
    # and shared read-only input banks in the worker across repeated sweeps of
    # one phase (``_WorkerFinalSelectionMeasurer``). ``None`` unloads the
    # module after this single job.
    phase_cache_key: tuple[str, int] | None = None
    # Read the window from batched graph replays that hold this much kernel
    # time each (``do_bench``'s ``default_cudagraph`` and ``replay_batch_us``):
    # the windows of a search that settled on them in the worker
    # (``PopulationBasedSearch._settle_on_graph_replays``). None keeps the
    # timer of the other fields. With ``replay_batch_only`` a window that no
    # such batch reads returns ``inf`` (``do_bench``'s ``replay_batch_only``),
    # which the parent takes as no reading; without it (a candidate's first
    # reading) such a window is read with CUDA events.
    replay_batch_us: float | None = None
    replay_batch_only: bool = False
    # Read a window of per-call flushed, event-timed calls by the central
    # mean of its samples instead of their median
    # (``benchmarking.positive_central_mean``): the windows of a final
    # selection whose finalists differ by less than a step of the event
    # clock (``PopulationBasedSearch._final_selection_reads_central_mean``).
    # Any other window (the trace, a wall clock, batched graph replays,
    # another L2 regime, rotating banks, a prelude's cycles) is read as
    # without it.
    central_mean: bool = False
    # Displace the L2 lines that earlier windows pinned before this one
    # (``do_bench``'s ``release_l2_pins``): the window of a finalist that
    # shares the cached arguments with its rivals
    # (``PopulationBasedSearch._final_selection_shares_arguments``). A
    # wall-clock window and a bank cycle are timed as without it, and so are
    # a prelude's cycles, which start with a release of their own
    # (``benchmark_prelude.time_sequence_cycles``).
    release_l2_pins: bool = False

    def _check_prelude_mode(self) -> None:
        """A prelude needs a timer that flushes before every call and can
        leave the work out: one input bank, CUDA events or the trace."""
        if self.input_banks > 1 or self.use_wall_clock:
            raise ValueError(
                "a benchmark prelude needs one input bank and a CUDA event or "
                "trace timer"
            )
        check_prelude_regime(_resolve_l2_flush_mode(self.l2_flush_mode))

    def _check_replay_mode(self) -> None:
        """Graph-replay windows (``replay_batch_us``) are ``do_bench``'s, on
        one input bank, without a prelude (a replay would run the candidate
        on the arguments of its capture) and without the trace."""
        if (
            self.use_wall_clock
            or self.input_banks > 1
            or self.prelude_path is not None
            or self.trace_kernel_durations
        ):
            raise ValueError(
                "graph-replay windows (replay_batch_us) need one input bank, "
                "no prelude, the CUDA event timer and no trace"
            )

    def _replay_kwargs(self) -> ReplayTimerArgs:
        """What ``do_bench`` takes to read this job's window from batched
        graph replays (``replay_batch_us``); nothing otherwise."""
        if self.replay_batch_us is None:
            return {}
        return {
            "default_cudagraph": True,
            "replay_batch_us": self.replay_batch_us,
            "replay_batch_only": self.replay_batch_only,
        }

    def _warm_prelude(self, device: torch.device | None) -> LoadedPrelude:
        """The job's prelude, loaded (once per process) and run once on the
        arguments' device before the candidate's first call. A failure here
        is the prelude's, whatever the candidate (``PreludeFailed``)."""
        assert self.prelude_path is not None
        try:
            prelude = load_prelude(self.prelude_path)
            with (
                torch.cuda.device(device)
                if device is not None
                else contextlib.nullcontext()
            ):
                prelude.run()
                # Surface asynchronous prelude errors before the candidate runs.
                synchronize_device()
        except Exception as error:
            raise PreludeFailed(
                "the benchmark prelude failed before the candidate's first "
                f"call: {type(error).__name__}: {runtime_error_message(error)}"
            ) from error
        return prelude

    def __call__(self, report_phase: Callable[[str], None] | None = None) -> float:
        if self.replay_batch_us is not None:
            self._check_replay_mode()
        # Subprocess inherits parent stderr; capture so Triton runtime
        # diagnostics don't leak to the user's terminal.
        check_input_bank_mode(
            self.input_banks,
            wall_clock=self.use_wall_clock,
            l2_flush_mode=self.l2_flush_mode,
        )
        if self.prelude_path is not None:
            self._check_prelude_mode()
        with capture_output(), l2_flush_sweep(self.l2_flush_sweep):
            global _PHASE_CACHE_ID
            phase_key = self.phase_cache_key
            if phase_key is None:
                if _PHASE_CACHE_ID is not None:
                    release_phase_benchmark_cache()
                fn = _load_compiled_fn_for_worker(self.fn_spec)
                loaded_fresh = True
            else:
                phase_id, fn_slot = phase_key
                if phase_id != _PHASE_CACHE_ID:
                    if _PHASE_CACHE_ID is not None:
                        release_phase_benchmark_cache()
                    _PHASE_CACHE_ID = phase_id
                cached_fn = _PHASE_COMPILED_FNS.get(fn_slot)
                if cached_fn is None:
                    fn = _load_compiled_fn_for_worker(self.fn_spec)
                    loaded_fresh = True
                else:
                    fn = cached_fn
                    loaded_fresh = False
            try:
                if self.args_slot is None:
                    args = load_trusted_kernel_args(self.args_path)
                    # (behind a prelude the candidate runs on the prelude's
                    # arguments: these only name the device)
                    if self.mutated_arg_indices and self.prelude_path is None:
                        args = _clone_args(
                            args,
                            None,
                            idx_to_clone=self.mutated_arg_indices,
                            preserve_storage=self.input_banks > 1,
                        )
                else:
                    try:
                        args = load_private_kernel_args(self.args_path, self.args_slot)
                    except torch.OutOfMemoryError as error:
                        if self.input_banks == 1:
                            raise
                        raise InputBankMemoryError(
                            "optional finalist input copies exceed device memory"
                        ) from error
                bench: Callable[..., float | tuple[float, ...]] = (
                    do_bench_generic if self.use_wall_clock else do_bench
                )
                # (the wall-clock timer has no trace path)
                traced = self.trace_kernel_durations and not self.use_wall_clock
                if traced:
                    bench = functools.partial(do_bench, trace_kernel_durations=True)
                # The worker warmed the current device before this job; the
                # kernel's graphs, its warm call (or bank warm-up), the
                # synchronization after it and the timers (which flush, mark
                # and trace the current device) run on its arguments' device.
                device = _cuda_device_of(args)
                benchmark_fn: Callable[[], object] = functools.partial(fn, *args)
                # Behind a prelude the candidate's arguments are the ones
                # the prelude's work leaves (the same tensors a sequence
                # hands it), read at every call.
                prelude = (
                    None if self.prelude_path is None else self._warm_prelude(device)
                )
                if prelude is not None:
                    benchmark_fn = prelude.timed(fn)
                with (
                    torch.cuda.device(device)
                    if device is not None
                    else contextlib.nullcontext()
                ):
                    steady_graph_dispatch(device=device)
                    bank_flush_mode = "replay"
                    pre_timing: Callable[[], object] | None = None
                    if self.input_banks > 1:
                        reuse_shared_banks = (
                            phase_key is not None
                            and self.args_slot is None
                            and not self.mutated_arg_indices
                            and self.prelude_path is None
                        )
                        bank_key = (self.args_path, self.input_banks)
                        reused_shared_banks = (
                            reuse_shared_banks and bank_key in _PHASE_SHARED_BANKS
                        )
                        if reused_shared_banks:
                            cycle = dataclasses.replace(
                                _PHASE_SHARED_BANKS[bank_key], fn=fn
                            )
                        else:
                            cycle = make_input_bank_cycle(fn, args, self.input_banks)
                        benchmark_fn = cycle
                        bank_flush_mode = _resolve_l2_flush_mode(self.l2_flush_mode)
                        if bank_flush_mode == "off":
                            pre_timing = cycle
                        retained_cycles = 2 if pre_timing is not None else 1
                        # Compile and warm once on the exact tensor storage
                        # being captured so timers can skip their setup call.
                        # Only skip when both the wrapper and the shared bank
                        # tensors were already warmed for this retained_cycles
                        # count (fresh clones under private copies or mutated
                        # args always re-warm and re-check the memory budget).
                        if phase_key is not None and reused_shared_banks:
                            warm_key = (
                                phase_key[1],
                                retained_cycles,
                                self.args_path,
                                self.args_slot,
                                self.prelude_path,
                            )
                            if warm_key not in _PHASE_WARMED_FNS:
                                cycle.warm(retained_cycles=retained_cycles)
                                synchronize_device()
                                _PHASE_WARMED_FNS.add(warm_key)
                        else:
                            cycle.warm(retained_cycles=retained_cycles)
                            synchronize_device()
                            if phase_key is not None and reuse_shared_banks:
                                _PHASE_SHARED_BANKS[bank_key] = cycle
                                _PHASE_WARMED_FNS.add(
                                    (
                                        phase_key[1],
                                        retained_cycles,
                                        self.args_path,
                                        self.args_slot,
                                        self.prelude_path,
                                    )
                                )
                    else:
                        reused_single_args = (
                            phase_key is not None
                            and not self.mutated_arg_indices
                            and self.prelude_path is None
                        )
                        if reused_single_args:
                            assert phase_key is not None
                            warm_key = (
                                phase_key[1],
                                0,
                                self.args_path,
                                self.args_slot,
                                self.prelude_path,
                            )
                            if warm_key not in _PHASE_WARMED_FNS:
                                benchmark_fn()
                                synchronize_device()
                                _PHASE_WARMED_FNS.add(warm_key)
                        else:
                            benchmark_fn()
                            synchronize_device()
                    if report_phase is not None:
                        report_phase(PHASE_COMPILED)
                    if self.input_banks > 1:
                        # Event nodes time exactly one complete bank cycle
                        # inside the graph, excluding host dispatch and any
                        # flush/primer. (check_input_bank_mode admits only the
                        # replay and off regimes here, never ``kernel``.)
                        # Those times sit on the device timer's grid, which
                        # the mean of the central samples resolves and their
                        # median does not (``central_mean``).
                        result = central_mean(
                            cast(
                                "list[float]",
                                do_bench_cuda_graph(
                                    benchmark_fn,
                                    return_mode="all",
                                    warmup=self.warmup,
                                    rep=self.rep,
                                    fixed_repetitions=self.fixed_repetitions,
                                    pre_warmed=True,
                                    l2_flush_mode=bank_flush_mode,
                                    pre_timing=pre_timing,
                                ),
                            )
                        )
                    elif prelude is not None and self.prelude_regime == "cycle":
                        # (one input bank, as a prelude requires: the timer
                        # makes the copies it rotates through)
                        result = time_sequence_cycles(
                            fn,
                            prelude,
                            rep=self.rep,
                            warmup=self.warmup,
                            fixed_repetitions=self.fixed_repetitions,
                        )
                    else:
                        kernel_window = (
                            self.l2_flush_mode == "kernel" and not self.use_wall_clock
                        )
                        if kernel_window or traced:
                            reason = kernel_timer_unready_reason()
                            if reason is None and prelude is not None:
                                # (the trace must split off the prelude's
                                # work as well as the flush)
                                reason = prelude_trace_unready_reason(prelude)
                            if reason is not None:
                                if kernel_window:
                                    # The parent labelled this window
                                    # ``kernel``
                                    # (``LocalBenchmarkProvider.worker_kernel_timer_available``):
                                    # a reading timed with CUDA events
                                    # instead must not pass as one.
                                    raise RuntimeError(
                                        f"the kernel trace timer is unavailable "
                                        f"in the benchmark worker: {reason}"
                                    )
                                # The search reads its candidates from the
                                # trace (it asked this worker's probe before
                                # it settled on it): ``do_bench`` would time
                                # this window with CUDA events, a reading on
                                # another scale than the ones it is compared
                                # with. A worker that lost the trace since
                                # (respawned beside a tool that holds the
                                # activity API) gives no reading instead.
                                raise KernelTraceUnreadable(
                                    f"the benchmark worker cannot read the "
                                    f"CUDA activity trace: {reason}"
                                )
                        central = (
                            self.central_mean
                            and not self.use_wall_clock
                            and not kernel_window
                            and not traced
                            and self.replay_batch_us is None
                            and _resolve_l2_flush_mode(self.l2_flush_mode) == "call"
                        )
                        # return_mode="median" guarantees a float return.
                        result = bench(
                            benchmark_fn,
                            return_mode="all" if central else "median",
                            warmup=self.warmup,
                            rep=self.rep,
                            fixed_repetitions=self.fixed_repetitions,
                            probe_long_kernel=self.probe_long_kernel,
                            l2_flush_mode=self.l2_flush_mode,
                            pre_warmed=True,
                            # (named only behind a prelude: a job without
                            # one calls the timer as it always did)
                            **({} if prelude is None else {"prelude": prelude}),
                            # (likewise named only for graph replays)
                            **self._replay_kwargs(),
                            # (the wall-clock timer does not know the pins)
                            **(
                                {"release_l2_pins": True}
                                if self.release_l2_pins and not self.use_wall_clock
                                else {}
                            ),
                        )
                        if central:
                            result = positive_central_mean(cast("list[float]", result))
                latency = cast("float", result) / self.input_banks
            except BaseException as error:
                if phase_key is not None:
                    _PHASE_COMPILED_FNS.pop(phase_key[1], None)
                    _PHASE_WARMED_FNS.clear()
                    if isinstance(
                        error, (InputBankMemoryError, torch.OutOfMemoryError)
                    ):
                        with contextlib.suppress(Exception):
                            _unload_compiled_fn(fn)
                        with contextlib.suppress(Exception):
                            release_phase_benchmark_cache()
                    else:
                        _unload_compiled_fn(fn)
                else:
                    _unload_compiled_fn(fn)
                raise
            if phase_key is None:
                _unload_compiled_fn(fn)
            elif loaded_fresh:
                _PHASE_COMPILED_FNS[phase_key[1]] = fn
            return latency


@dataclasses.dataclass(frozen=True)
class KernelTimerProbeJob:
    """Why the benchmark worker cannot time ``kernel`` windows from the trace
    on ``device``, ``None`` when it can: the profiling session runs in the
    worker, which keeps the learned footprint for the windows that follow in
    that process (a new process learns it in its first such window)."""

    device: int | None = None
    # The file of the prelude the search's candidates are timed behind
    # (``BenchmarkJob.prelude_path``): the trace must then split the
    # prelude's work off a window as well as the flush.
    prelude_path: str | None = None
    # Whether the search's windows follow every flush with the sweep
    # (``BenchmarkJob.l2_flush_sweep``): the trace must then split the sweep
    # off as well, a footprint learned apart from the flush's.
    l2_flush_sweep: bool = False
    # The seconds the worker gives a job (``autotune_benchmark_timeout``):
    # how long the work of a replayed sequence may be for windows of
    # replays; ``None`` for the default's bound.
    timeout_s: float | None = None

    def __call__(self) -> str | None:
        """``kernel_timer_unready_reason``, and behind a prelude
        ``prelude_trace_unready_reason`` as a search asks it when it
        chooses its timer: ``None`` when the worker traces."""
        with (
            capture_output(),
            l2_flush_sweep(self.l2_flush_sweep),
            torch.cuda.device(self.device)
            if self.device is not None
            else contextlib.nullcontext(),
        ):
            reason = kernel_timer_unready_reason()
            if reason is None and self.prelude_path is not None:
                prelude = load_prelude(self.prelude_path)
                prelude.run()
                # (the search's one question: it also decides whether the
                # work of a replayed sequence is short enough for windows
                # of replays, which no window decides again)
                reason = prelude_trace_unready_reason(
                    prelude, settling=True, timeout_s=self.timeout_s
                )
            return reason


def _load_uncached_baseline_output(path: str, device: str | None = None) -> object:
    # Uncached load for per-shape baseline overlay files so the worker never
    # retains unbounded shape-specific GPU tensors in ``@functools.cache``.
    # Onto ``device``, or where each tensor was.
    saved = torch.load(path, map_location=device, weights_only=False)
    return resolve_portable_args(saved)


@functools.cache
def _load_trusted_baseline_output(path: str) -> object:
    # The baseline's post-call arguments carry the same function leaves as
    # the arguments file, always serialized by code (``PortableFunction``);
    # rebuild them as ``load_trusted_kernel_args``
    # does so both sides of the comparison hold the same kinds of leaves.
    return _load_uncached_baseline_output(path)


def _plain_tensor_args(
    args: object, device: torch.device
) -> TypeGuard[Sequence[torch.Tensor]]:
    return (type(args) is tuple or type(args) is list) and all(
        type(t) is torch.Tensor
        and t.device == device
        and t.layout == torch.strided
        and not t.is_nested
        and not t.is_neg()
        and not t._is_zerotensor()
        and t.dtype
        in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
            torch.int8,
            torch.uint8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.bool,
        )
        for t in args
    )


def _restore_view(ref: torch.Tensor, device: torch.device) -> torch.Tensor:
    return torch.empty(0, dtype=ref.dtype, device=device).set_(
        ref.untyped_storage().to(device=device),
        ref.storage_offset(),
        ref.size(),
        ref.stride(),
    )


@functools.cache
def _staged_post_args(path: str, device: torch.device) -> Sequence[torch.Tensor] | None:
    """Cache the decision too: only the first candidate tries the full load."""
    try:
        _load_trusted_baseline_output(path)
        return None  # Fits in the ordinary worker cache.
    except torch.OutOfMemoryError as error:
        message = str(error)
    # Outside the handler, drop any cycles holding the partial load before
    # allocating a single reference on the device.
    gc.collect()

    def on_host(storage: torch.types.Storage, location: str) -> torch.types.Storage:
        # Mapping everything to the CPU must not hide a device mismatch.
        if location != str(device):
            raise torch.OutOfMemoryError(message)
        return storage

    args = torch.load(path, map_location=on_host, mmap=True, weights_only=False)
    if not _plain_tensor_args(args, torch.device("cpu")):
        raise torch.OutOfMemoryError(message)
    return args


@dataclasses.dataclass(frozen=True)
class _PrimaryBaselineLeafRef:
    """Placeholder saved in a shape-matched baseline overlay file where a
    fixed-shape output leaf reuses the primary baseline's cached tensor."""


_PRIMARY_BASELINE_LEAF_REF = _PrimaryBaselineLeafRef()


def _resolve_baseline_overlay(overlay: object, primary_path: str) -> object:
    """Splice cached primary baseline tensors into ``_PrimaryBaselineLeafRef``
    slots of a shape-matched baseline overlay."""
    overlay_leaves, overlay_spec = tree_flatten(overlay)
    if not any(isinstance(leaf, _PrimaryBaselineLeafRef) for leaf in overlay_leaves):
        return overlay
    primary_leaves, primary_spec = tree_flatten(
        _load_trusted_baseline_output(primary_path)
    )
    assert primary_spec == overlay_spec
    resolved = [
        p_leaf if isinstance(o_leaf, _PrimaryBaselineLeafRef) else o_leaf
        for p_leaf, o_leaf in zip(primary_leaves, overlay_leaves, strict=True)
    ]
    return tree_unflatten(resolved, overlay_spec)


def strip_primary_baseline_leaves(
    primary_output: object, merged_output: object
) -> object:
    """Replace any leaf identical to (or same-shape/dtype as) the primary
    baseline with ``_PRIMARY_BASELINE_LEAF_REF`` before writing a shape-matched
    overlay file to disk."""
    prim_leaves, prim_spec = tree_flatten(primary_output)
    merged_leaves, merged_spec = tree_flatten(merged_output)
    if prim_spec != merged_spec:
        return merged_output
    stripped = [
        _PRIMARY_BASELINE_LEAF_REF
        if (
            isinstance(p_leaf, torch.Tensor)
            and isinstance(m_leaf, torch.Tensor)
            and p_leaf.shape == m_leaf.shape
            and p_leaf.dtype == m_leaf.dtype
        )
        else m_leaf
        for p_leaf, m_leaf in zip(prim_leaves, merged_leaves, strict=True)
    ]
    return tree_unflatten(stripped, merged_spec)


def _cuda_device_of(args: object) -> torch.device | None:
    """The CUDA device of the first CUDA tensor in ``args`` (None without one)."""
    for leaf in tree_flatten(args)[0]:
        if isinstance(leaf, torch.Tensor) and leaf.device.type == "cuda":
            return leaf.device
    return None


@dataclasses.dataclass(frozen=True)
class AccuracyCheckResult:
    ok: bool
    message: str = ""


@dataclasses.dataclass
class AccuracyCheckJob:
    """Run one candidate on the trusted arguments and compare it to the baseline.

    A kernel that mutates arguments (``mutated_arg_indices``) runs on a fresh
    clone of those arguments, so every candidate starts from the original
    values; its post-call arguments are then compared against the baseline's
    (``baseline_post_args_path``), the same check the in-process path makes.
    """

    fn_spec: SerializedCompiledFunction
    args_path: str
    baseline_path: str
    atol: float
    rtol: float
    scale_atol: bool = False
    fp8_accuracy: str = "bitwise"
    mutated_arg_indices: tuple[int, ...] = ()
    baseline_post_args_path: str | None = None
    check_input_accuracy: bool = True
    primary_baseline_path: str | None = None
    roundoff: RoundoffLimits = dataclasses.field(default_factory=RoundoffLimits)

    def __call__(self) -> AccuracyCheckResult:
        # Keep compile/launch diagnostics out of the autotune progress stream.
        with capture_output():
            if _PHASE_CACHE_ID is not None:
                release_phase_benchmark_cache()
            fn = _load_compiled_fn_for_worker(self.fn_spec)
            try:
                args = load_trusted_kernel_args(self.args_path)
                if self.mutated_arg_indices:
                    args = _clone_args(
                        args, None, idx_to_clone=self.mutated_arg_indices
                    )
                if (
                    self.primary_baseline_path is not None
                    and self.baseline_path != self.primary_baseline_path
                ):
                    baseline_output = _resolve_baseline_overlay(
                        _load_uncached_baseline_output(self.baseline_path),
                        self.primary_baseline_path,
                    )
                else:
                    baseline_output = _load_trusted_baseline_output(self.baseline_path)
                device = _cuda_device_of(args)
                # The worker ran the previous candidates on these arguments:
                # a fresh output must not inherit their (correct) values.
                poison_cached_device_memory(device)
                # On the arguments' device, as BenchmarkJob calls a candidate:
                # the worker's current device is cuda:0, where the kernel of a
                # candidate whose arguments are on cuda:1 would launch and
                # fault on them (CUDA error: an illegal memory access was
                # encountered), every candidate failing the search.
                with (
                    torch.cuda.device(device)
                    if device is not None
                    else contextlib.nullcontext()
                ):
                    output = fn(*args)
                    synchronize_device()
            finally:
                _unload_compiled_fn(fn)

        try:
            self._check(output, baseline_output, self.roundoff.outputs)
            if (
                self.mutated_arg_indices
                and self.check_input_accuracy
                and self.baseline_post_args_path is not None
            ):
                self._check_post_args(args, self.baseline_post_args_path, device)
        except AssertionError as e:
            return AccuracyCheckResult(ok=False, message=str(e))
        return AccuracyCheckResult(ok=True)

    def _check(
        self, actual: object, expected: object, roundoff: TensorLimits | None
    ) -> None:
        assert_close(
            actual,
            expected,
            atol=self.atol,
            rtol=self.rtol,
            scale_atol_by_expected_rms=self.scale_atol,
            fp8_accuracy=self.fp8_accuracy,
            roundoff=roundoff,
        )

    def _check_post_args(
        self, args: Sequence[object], path: str, device: torch.device | None
    ) -> None:
        if (
            device is not None
            and self.primary_baseline_path in (None, self.baseline_path)
            and _plain_tensor_args(args, device)
        ):
            host = _staged_post_args(path, device)
            if (
                host is not None
                and type(host) is type(args)
                and len(host) == len(args)
                and all(
                    a.shape == b.shape and a.dtype == b.dtype
                    for a, b in zip(args, host, strict=True)
                )
            ):
                # Check every argument, even an input the baseline never wrote.
                # Keep the whole view so the device reductions for scaled atol
                # see exactly the same values, strides and chunk boundaries.
                try:
                    for i, (actual, ref) in enumerate(zip(args, host, strict=True)):
                        limit = (self.roundoff.args or {}).get(i)
                        limits = {0: limit} if limit else None
                        self._check(actual, _restore_view(ref, device), limits)
                except AssertionError as error:
                    # torch.testing can keep the failed pair alive through
                    # a traceback cycle, costing the next candidate a view.
                    traceback.clear_frames(error.__traceback__)
                    raise
                return
        self._check(args, _load_trusted_baseline_output(path), self.roundoff.args)


def merge_shape_matched_baseline(
    primary_output: object,
    new_output: object,
    primary_post_args: Sequence[object] | None,
    new_post_args: Sequence[object],
    mutated_arg_indices: Sequence[int],
    max_relative_l2: float,
    *,
    for_disk_overlay: bool = False,
) -> tuple[object | None, str | None]:
    """Cross-check a shape-matched baseline against the primary baseline on
    every same-shaped output leaf and flattened mutated input argument, then
    reuse the primary baseline's tensor references (or
    ``_PRIMARY_BASELINE_LEAF_REF`` placeholders when ``for_disk_overlay`` is
    set) for all fixed-shape siblings."""
    prim_leaves, prim_spec = tree_flatten(primary_output)
    new_leaves, new_spec = tree_flatten(new_output)
    if prim_spec != new_spec:
        return None, "output pytree structure differs from primary baseline"
    merged_leaves: list[object] = []
    for p_leaf, n_leaf in zip(prim_leaves, new_leaves, strict=True):
        if (
            isinstance(p_leaf, torch.Tensor)
            and isinstance(n_leaf, torch.Tensor)
            and p_leaf.shape == n_leaf.shape
        ):
            if p_leaf.dtype != n_leaf.dtype:
                return (
                    None,
                    f"fixed-shape sibling dtype differed ({n_leaf.dtype} vs {p_leaf.dtype})",
                )
            reason = relative_l2_disagreement(n_leaf, p_leaf, max_relative_l2)
            if reason is not None:
                return None, f"fixed-shape sibling disagreed with primary ({reason})"
            merged_leaves.append(
                _PRIMARY_BASELINE_LEAF_REF if for_disk_overlay else p_leaf
            )
        else:
            merged_leaves.append(n_leaf)
    if mutated_arg_indices and primary_post_args is not None:
        prim_arg_leaves = tree_flatten(primary_post_args)[0]
        new_arg_leaves = tree_flatten(new_post_args)[0]
        if len(prim_arg_leaves) != len(new_arg_leaves):
            return None, "mutated argument tree differs from primary baseline"
        for idx in mutated_arg_indices:
            if idx < len(new_arg_leaves):
                reason = relative_l2_disagreement(
                    new_arg_leaves[idx],
                    prim_arg_leaves[idx],
                    max_relative_l2,
                )
                if reason is not None:
                    return None, f"mutated arg {idx} disagreed with primary ({reason})"
    return tree_unflatten(merged_leaves, new_spec), None


@dataclasses.dataclass(frozen=True)
class ShapeMatchedBaselineResult:
    ok: bool
    message: str = ""


@dataclasses.dataclass(frozen=True)
class ShapeMatchedBaselineJob(PhasedJob):
    """Run one shape-matched baseline template in the killable benchmark worker.

    Inherits ``PhasedJob`` so the first call (backend JIT + launch) runs under
    ``compile_timeout`` (``autotune_compile_timeout``), reports
    :data:`PHASE_COMPILED`, and cross-checks/writes a compact overlay file
    (storing only newly-shaped leaves while fixed-shape siblings reference the
    worker's single cached primary baseline) under ``timeout``.
    """

    fn_spec: SerializedCompiledFunction
    args_path: str
    primary_baseline_path: str
    out_path: str
    max_relative_l2: float
    mutated_arg_indices: tuple[int, ...] = ()
    primary_post_args_path: str | None = None

    def __call__(
        self, report_phase: Callable[[str], None] | None = None
    ) -> ShapeMatchedBaselineResult:
        with capture_output():
            if _PHASE_CACHE_ID is not None:
                release_phase_benchmark_cache()
            fn = _load_compiled_fn_for_worker(self.fn_spec)
            try:
                args = load_trusted_kernel_args(self.args_path)
                if self.mutated_arg_indices:
                    args = _clone_args(
                        args, None, idx_to_clone=self.mutated_arg_indices
                    )
                primary_output = _load_trusted_baseline_output(
                    self.primary_baseline_path
                )
                primary_post_args = (
                    cast(
                        "Sequence[object]",
                        _load_trusted_baseline_output(self.primary_post_args_path),
                    )
                    if self.mutated_arg_indices
                    and self.primary_post_args_path is not None
                    else None
                )
                device = _cuda_device_of(args)
                poison_cached_device_memory(device)
                with (
                    torch.cuda.device(device)
                    if device is not None
                    else contextlib.nullcontext()
                ):
                    output = fn(*args)
                    synchronize_device()
            finally:
                _unload_compiled_fn(fn)

        if report_phase is not None:
            report_phase(PHASE_COMPILED)

        overlay_out, disagreement = merge_shape_matched_baseline(
            primary_output,
            output,
            primary_post_args,
            args,
            self.mutated_arg_indices,
            self.max_relative_l2,
            for_disk_overlay=True,
        )
        if disagreement is not None:
            return ShapeMatchedBaselineResult(ok=False, message=disagreement)
        tmp_path = f"{self.out_path}.tmp.{os.getpid()}"
        try:
            save_tensor_tree(overlay_out, tmp_path)
            os.replace(tmp_path, self.out_path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
            raise
        return ShapeMatchedBaselineResult(ok=True)
