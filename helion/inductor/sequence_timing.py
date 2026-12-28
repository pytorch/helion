"""Recheck dependent launches after the kernels on either side have tiles."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import operator
import statistics
import time
from typing import TYPE_CHECKING
from typing import Any

import torch
from torch._inductor.codecache import write_atomic

from .. import exc
from .._compiler.ast_read_writes import ReadWrites
from ..autotuner import cold_windows
from ..autotuner.base_cache import helion_key
from ..autotuner.base_cache import should_skip_cache
from ..autotuner.base_cache import torch_key_wrapper
from ..autotuner.base_cache import triton_key_wrapper
from ..autotuner.base_search import _BURST_TIEBREAK_IDLE_S
from ..autotuner.base_search import _BURST_TIEBREAK_REP_MS
from ..autotuner.base_search import _FINAL_SELECTION_PREFERENCE_TOLERANCE_DEFAULT
from ..autotuner.benchmark_prelude import _CYCLE_COPIES
from ..autotuner.benchmark_prelude import _CYCLE_L2_MULTIPLE
from ..autotuner.benchmark_prelude import KernelSequence
from ..autotuner.benchmark_prelude import PreludeUnsupported
from ..autotuner.benchmarking import _BATCH_MEMORY_FRACTION
from ..autotuner.benchmarking import _REPLAY_BATCH_MAX_CALLS
from ..autotuner.benchmarking import _capture_stream
from ..autotuner.benchmarking import _graph_capture
from ..autotuner.benchmarking import steady_graph_dispatch
from ..autotuner.local_cache import get_helion_cache_dir
from ..autotuner.logger import match_unrecoverable_runtime_error
from ..runtime.kernel import Kernel
from ..runtime.settings import runs_default_search

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Sequence
    from pathlib import Path

    from ..autotuner.benchmark_prelude import BenchmarkPrelude
    from ..autotuner.benchmark_prelude import LoadedPrelude
    from ..runtime.config import Config
    from ..runtime.kernel import BoundKernel

log = logging.getLogger(__name__)

# What an early launch may cost a loop that leaves out the kernel before this
# one. The loop does not show the time that the launch saves behind that kernel.
# The pad of a kernel that was tuned alone may cost as much on top. It keeps an
# early grid off the few SMs that the kernel before leaves idle. A transposed
# copy in a T5 encoder read 2.42 us without the pad and 2.49 with it. The
# encoder took 38.2 us without it and 36.2 with it.
_PARTIAL_LOOP_TOLERANCE = 0.04

# Kernels in the graph that a loop is timed in. A graph of 168 of them favors
# late launches over one of 500 or more, as a program is. mm, rows and fold
# took 15.9 us in both launched early, and launched late 16.0 in the first
# and 16.3 in the second.
_LOOP_LAUNCHES = 512

# Launches that the host makes one at a time, as torch.compile does. They wait
# behind graph replays until it has made them all, so that the device is timed
# and not the host. A graph hides what a late launch costs there. A matmul of
# [8192, 64] with a pointwise kernel behind it took 3.9 us launched early and
# 3.8 launched late in a graph, and 6.4 and 8.4 called one at a time.
_QUEUED_LAUNCHES = 192
_QUEUED_READINGS = 9
# Replays to wait behind, at most. A slower host leaves the launches alone.
_QUEUED_REPLAYS = 32

# How much slower than the search's launches others may be, in a graph and one
# at a time.
_LAUNCH_TOLERANCE = 0.01


def _local_kernel(kernel: Kernel[Any]) -> Kernel[Any]:
    """Give a wrapper its own config without changing the source the tuner loads.

    PyCodeCache.load(s).kernel can be the same object in A(x); B(y) and
    A(x); C(y). Releasing B early can help where releasing C stalls it.
    The choice behind A must not change another graph's bound kernel. Below
    full effort the graph that tunes B chooses its launch for both.
    """
    if not _can_select(kernel) or kernel.settings.autotune_effort != "full":
        return kernel
    return Kernel(
        kernel.fn,
        settings=kernel.settings.copy(),
        key=kernel._key_fn,
        cute_structural_policy=kernel.cute_structural_policy,
    )


def _can_select(kernel: Kernel[Any]) -> bool:
    """Whether the default search picks the config, its launch included."""
    if not isinstance(kernel, Kernel):
        return False
    s = kernel.settings
    return (
        s.backend == "cute"
        and s.autotune_effort != "none"
        and not kernel.configs
        and not s.autotune_config_overrides
        and s.autotune_config_filter is None
        and s.autotune_benchmark_fn is None
        # The stored heuristic of an exported kernel picks its config.
        and s.autotune_cache != "AOTAutotuneCache"
        and runs_default_search(s.autotuner_fn)
    )


def _copies(
    prelude: BenchmarkPrelude, written: set[torch.UntypedStorage]
) -> list[LoadedPrelude]:
    """Rotate caller buffers but reuse the addresses shared between calls.

    For mm(x,w,tmp); f(tmp[:, :d],tmp[:, d:],out), Inductor allocates tmp
    at the same address on the next iteration. Rotating it with w can flip
    the PDL decision. Even the shared buffer here is a private copy.
    """
    storages: dict[torch.UntypedStorage, int] = {}
    shared: set[torch.UntypedStorage] = set()
    for i, step in enumerate(prelude.steps):
        for arg in step.args:
            if isinstance(arg, torch.Tensor):
                store = arg.untyped_storage()
                if storages.setdefault(store, i) != i:
                    shared.add(store)
    # A shared input in x @ w and y @ w must rotate with the inputs.
    shared.intersection_update(written)
    loaded = prelude.loaded()
    allocations = {t.untyped_storage() for t in loaded.caller_tensors()}
    size = sum(s.nbytes() for s in allocations - shared)
    l2 = torch.cuda.get_device_properties(torch.cuda.current_device()).L2_cache_size
    # In mm(x,w,tmp), mm(y,v,u), f(tmp,u,out), sixteen copies of
    # two 512 by 1536 BF16 weights fit in L2. A launch that loses
    # there can win when loading the weights from device memory.
    # The CUDA graph replays whole sequences, so each replay slot
    # holds one sequence. Cap the bytes used by the cloned storages.
    low, _ = _CYCLE_COPIES
    free, _ = torch.cuda.mem_get_info()
    # While cloning a rotation, both its temporary buffers and the
    # first rotation's shared buffers are live until the views rebind.
    budget = int(free * _BATCH_MEMORY_FRACTION) - 2 * sum(s.nbytes() for s in shared)
    if budget < low * size:
        raise PreludeUnsupported("not enough memory for a private rotation")
    count = low
    if size:
        target = max(low, math.ceil(_CYCLE_L2_MULTIPLE * l2 / size))
        count = min(target, _REPLAY_BATCH_MAX_CALLS, budget // size)
    first = loaded.copy()
    # Resolve views of each common allocation from the same private
    # instance, including distinct storage offsets in the two calls.
    copies = [first]
    for _ in range(1, count):
        other = loaded.copy()
        for step, (_, src), (_, dst) in zip(
            prelude.steps, first._steps, other._steps, strict=True
        ):
            assert isinstance(dst, list)
            for i, arg in enumerate(step.args):
                if isinstance(arg, torch.Tensor) and arg.untyped_storage() in shared:
                    dst[i] = src[i]
        copies.append(other)
    return copies


def _unrecoverable(error: BaseException) -> bool:
    # A capture query can report cudaErrorIllegalAddress as
    # BackendUnsupported. A failing capture exit can also replace the
    # launch error, leaving the original diagnostic in its context.
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if match_unrecoverable_runtime_error(current):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def _choices(
    bound: BoundKernel[Any], free: bool = True
) -> dict[str, tuple[Config, Callable[..., object]]]:
    winner = bound._require_implicit_config()
    options = {"winner": (winner, bound.compile_config(winner, allow_print=False))}
    if not free:
        return options
    for key, config in bound.config_spec.backend.sequence_configs(
        winner, bound.config_spec
    ).items():
        try:
            variant = bound._normalized_config_copy(config)
            # A repair that changes the grid would move the computation,
            # e.g. to a different reduction tree. Keep the searched tile.
            if variant != config:
                continue
            fn = bound.compile_config(variant, allow_print=False)
            # Compiling can register a fallback to a rolled kernel.
            if bound._normalized_config_copy(variant) == variant:
                options[key] = (variant, fn)
        except (exc.BackendUnsupported, exc.InvalidConfig) as error:
            if _unrecoverable(error):
                raise
            # The spread pad may leave too little shared memory.
            continue
    return options


def _cache_path(
    prelude: BenchmarkPrelude,
    bounds: Sequence[BoundKernel[Any]],
    positions: list[int],
    only: BoundKernel[Any] | None = None,
    partial: bool = False,
    keep: Collection[BoundKernel[Any]] = (),
) -> Path | None:
    """A,B and A,C can share A's search result but choose different launches.

    Keep A.best_config intact. Cache each window's decisions together,
    keyed by its compiled steps, input layouts and aliases, by which
    calls share one binding (K,K,G has positions [0,0,1]), by the one
    binding whose launch was free to change, if it was one, by whether
    the graph has a kernel before them, and by the ones that stayed.
    """
    if should_skip_cache() or any(
        b.settings.autotune_cache
        not in ("LocalAutotuneCache", "StrictLocalAutotuneCache")
        or not b.is_cacheable()
        for b in bounds
    ):
        return None
    fingerprint = prelude.fingerprint()
    if fingerprint is None:
        return None
    strict = any(
        b.settings.autotune_cache == "StrictLocalAutotuneCache" for b in bounds
    )
    key = (
        (helion_key(), torch_key_wrapper(), triton_key_wrapper()) if strict else None,
        fingerprint,
        positions,
        None if only is None else bounds.index(only),
        partial,
        [i for i, b in enumerate(bounds) if b in keep],
        "graphs-then-calls",
        _LOOP_LAUNCHES,
        _LAUNCH_TOLERANCE,
        torch.cuda.get_device_name(),
        torch.version.cuda if torch.version.cuda is not None else torch.version.hip,
        [b._require_implicit_config().config for b in bounds],
    )
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return get_helion_cache_dir() / "sequences" / f"{digest}.best_config"


def _restore(path: Path, bounds: Sequence[BoundKernel[Any]]) -> bool:
    try:
        saved = json.loads(path.read_text())["configs"]
        if not isinstance(saved, list) or len(saved) != len(bounds):
            return False
        configs = []
        for b, raw in zip(bounds, saved, strict=True):
            winner = b._require_implicit_config()
            options = b.config_spec.backend.sequence_configs(winner, b.config_spec)
            # Never install an arbitrary tile from disk. Accept only an
            # option the current backend still offers for this search.
            choices = {
                json.dumps(cfg.config, sort_keys=True): cfg
                for cfg in (winner, *options.values())
            }
            cfg = choices[json.dumps(raw, sort_keys=True)]
            if b._normalized_config_copy(cfg) != cfg:
                return False
            if cfg != winner:
                b.compile_config(cfg, allow_print=False)
                if b._normalized_config_copy(cfg) != cfg:
                    return False
                configs.append((b, cfg))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        exc.BackendUnsupported,
        exc.InvalidConfig,
    ) as error:
        if _unrecoverable(error):
            raise
        return False
    for b, cfg in configs:
        b.set_config(cfg)
    return True


def _select(
    calls: Sequence[tuple[BoundKernel[Any], tuple[object, ...], object]],
    only: BoundKernel[Any] | None = None,
    partial: bool = False,
    keep: Collection[BoundKernel[Any]] = (),
) -> None:
    seq = KernelSequence()
    for b, args, out in calls:
        if b.host_function is None:
            return
        seq.record(b.compile_config(allow_print=False), args, out)
    bounds = list(dict.fromkeys(b for b, _, _ in calls))
    positions = [bounds.index(b) for b, _, _ in calls]
    prelude = seq.prelude(())
    path = _cache_path(prelude, bounds, positions, only, partial, keep)
    if (
        path is not None
        and not any(b.settings.force_autotune for b in bounds)
        and _restore(path, bounds)
    ):
        return
    choices = [
        _choices(b, free=b not in keep and (only is None or b is only)) for b in bounds
    ]
    # The loop leaves out what runs before its first kernel, and with it what
    # an early launch of this kernel saves. It can add that launch, not drop it.
    if partial and choices[0]["winner"][0].config.get("cute_pdl"):
        choices[0].pop("off", None)
    if all(len(options) == 1 for options in choices):
        return
    written = set()
    for bound, args, _ in calls:
        host = bound.host_function
        assert host is not None
        writes = ReadWrites.from_list(host.body).inplace_writes
        for name, arg in zip(host.params.arguments, args, strict=True):
            if name in writes and isinstance(arg, torch.Tensor):
                written.add(arg.untyped_storage())
    # In mm(x,w), mm(h,v), gate(...), the same captured graph without
    # PDL took 5.9 us at first and 7.4 us after launches on side streams.
    # Enter the same dispatch state as the individual kernel search, also when
    # the program has left it.
    steady_graph_dispatch(again=True)
    copies = _copies(prelude, written)
    stream = _capture_stream()
    # In act(x); mm(x, w); rows(y); fold(rows); ..., act runs before mm. A loop
    # of the last three runs mm behind fold, which no graph does. Launched
    # early there, mm took 4 us of the loop: 15.3 us, and 10.8 with rows
    # launched late. The graph took 12.4 us, and 13.3 with rows launched late.
    # So start each round behind a kernel that no launch overlaps, unless the
    # calls are the whole graph, which runs again behind its last kernel.
    pause = None
    if partial and only is None:
        pause = torch.zeros((), device=torch.cuda.current_device())

    def run(rotation: Sequence[LoadedPrelude]) -> None:
        for copy in rotation:
            if pause is not None:
                pause.add_(1)
            copy.run()

    graphs: dict[tuple[Callable[..., object], ...], torch.cuda.CUDAGraph] = {}
    rounds = 1

    def install(fns: tuple[Callable[..., object], ...]) -> None:
        for copy in copies:
            copy._steps = [
                (fns[i], args)
                for i, (_, args) in zip(positions, copy._steps, strict=True)
            ]

    def capture(fns: tuple[Callable[..., object], ...]) -> torch.cuda.CUDAGraph:
        if fns not in graphs:
            install(fns)
            try:
                with torch.cuda.stream(stream):
                    # A launcher may cache metadata by tensor identity.
                    # Populate it for every rotation before capture.
                    for copy in copies:
                        copy.run()
            finally:
                torch.cuda.current_stream().wait_stream(stream)
            # A capture can fail on entry or exit. Let errors from the
            # generated launchers inside the capture reach the backend.
            running = False
            try:
                with _graph_capture(stream) as graph:
                    running = True
                    run(copies * rounds)
                    running = False
            except RuntimeError as error:
                if running or _unrecoverable(error):
                    raise
                raise PreludeUnsupported("Could not capture the sequence") from error
            graphs[fns] = graph
        return graphs[fns]

    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )

    def batch(g: torch.cuda.CUDAGraph, reps: int) -> float:
        start.record()
        for _ in range(reps):
            g.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / reps

    # One replay is no longer than a burst: where the kernels take long, how
    # they are launched matters less.
    longer = math.ceil(_LOOP_LAUNCHES / (len(copies) * len(calls)))
    if longer > 1:
        ms = batch(capture(tuple(c["winner"][1] for c in choices)), 1)
        if math.isfinite(ms) and 0 < ms < _BURST_TIEBREAK_REP_MS / 2:
            rounds = min(longer, int(_BURST_TIEBREAK_REP_MS / ms))
            graphs.clear()

    replays = 1

    def queued(fns: tuple[Callable[..., object], ...]) -> float:
        """The device's ms for a round of calls that the host makes in turn."""
        nonlocal replays
        g = capture(fns)
        install(fns)
        rotation = (copies * rounds)[: max(1, _QUEUED_LAUNCHES // len(calls))]
        readings: list[float] = []
        try:
            while len(readings) < _QUEUED_READINGS:
                for _ in range(replays):
                    g.replay()
                start.record()
                run(rotation)
                # Whether the device was there before the host's last call.
                waited = start.query()
                end.record()
                end.synchronize()
                if not waited:
                    readings.append(start.elapsed_time(end) / len(rotation))
                elif replays < _QUEUED_REPLAYS:
                    replays *= 2
                else:
                    raise PreludeUnsupported("the device waits for the host")
        finally:
            # These launches change how the process replays graphs: the next
            # ones here, those of a later window, and the program's own.
            steady_graph_dispatch(again=True)
        return statistics.median(readings)

    # A release can cost a few percent just after idle but save a
    # whole launch delay in a stream of back-to-back replays. Compare
    # the same launches in both states, and outside a graph. Reuse
    # readings across coordinates.
    scores: dict[tuple[Callable[..., object], ...], tuple[float, float]] = {}

    def score(fns: tuple[Callable[..., object], ...]) -> tuple[float, float]:
        """The ms of a replay, and of a round of calls that the host makes."""
        if fns in scores:
            return scores[fns]
        g = capture(fns)
        ms = batch(g, 1)
        if not math.isfinite(ms) or ms <= 0:
            raise PreludeUnsupported("invalid graph duration")
        time.sleep(_BURST_TIEBREAK_IDLE_S)
        burst = batch(g, max(1, round(_BURST_TIEBREAK_REP_MS / ms)))
        batch(g, max(1, round(cold_windows.SETTLE_MS / ms)))
        reps = max(1, round(cold_windows.REP_MS / cold_windows.MIN_SAMPLES / ms))
        sustained = statistics.median(
            batch(g, reps) for _ in range(cold_windows.MIN_SAMPLES)
        )
        single = queued(fns)
        if not (burst > 0 and sustained > 0 and single > 0):
            raise PreludeUnsupported("invalid graph duration")
        scores[fns] = math.sqrt(burst * sustained), single
        return scores[fns]

    early = [
        {k: bool(cfg.config.get("cute_pdl")) for k, (cfg, _) in options.items()}
        for options in choices
    ]

    def late(keys: list[str]) -> int:
        """How many calls of a round launch after the call before them ends."""
        return sum(not early[i][keys[i]] for i in positions)

    original = ["winner"] * len(bounds)
    searched = tuple(c["winner"][1] for c in choices)

    def hidden(keys: list[str]) -> float:
        """What the loop does not show of an early first launch, or its pad."""
        factor = 1.0
        if partial and early[0][keys[0]]:
            factor += _PARTIAL_LOOP_TOLERANCE
            if only is not None and keys[0] == "spread":
                factor += _PARTIAL_LOOP_TOLERANCE
        return factor

    def choose(candidates: list[list[str]]) -> list[str]:
        """The launches with the lowest geometric mean of both readings, of
        those that are no slower than the search's in either."""
        distinct: dict[tuple[Callable[..., object], ...], list[str]] = {}
        for keys in [original, *candidates]:
            fns = tuple(c[k][1] for c, k in zip(choices, keys, strict=True))
            capture(fns)
            distinct.setdefault(fns, keys)
        limit = [
            ms / hidden(original) * (1 + _LAUNCH_TOLERANCE) for ms in score(searched)
        ]
        measured = {}
        for fns, keys in distinct.items():
            times = [ms / hidden(keys) for ms in score(fns)]
            if fns == searched or all(map(operator.le, times, limit)):
                measured[fns] = math.sqrt(math.prod(times))
        # Launch early inside the tuner's preference band, and keep the first
        # of the candidates among equals.
        band = 1 + _FINAL_SELECTION_PREFERENCE_TOLERANCE_DEFAULT
        fastest = min(measured.values())
        return min(
            (distinct[fns] for fns, ms in measured.items() if ms <= fastest * band),
            key=late,
        )

    # When A and B both run without PDL, either launch alone may save
    # nothing. Compare enabling the pair before varying either end.
    modes = [original]
    # The first mode in the band stays. Start with the padded launch of a
    # kernel that was tuned alone: what the pad costs, L1, this loop shows.
    for mode in ("on", "off", "spread") if only is None else ("spread", "on", "off"):
        modes.append(
            [
                mode
                if mode in c
                else "on"
                if mode == "spread" and "on" in c
                else "winner"
                for c in choices
            ]
        )
    if only is not None:
        modes.append(modes.pop(0))
    best = choose(modes)
    for i, options in enumerate(choices):
        best = choose([best, *[[*best[:i], k, *best[i + 1 :]] for k in options]])
    if best != original:
        # The search's launches were measured first. Read both again in the
        # reverse order, and take the others only if the slower of their
        # readings holds against the faster one of the search's.
        fns = tuple(c[k][1] for c, k in zip(choices, best, strict=True))
        first = scores.copy()
        scores.clear()
        for f, pick in ((fns, max), (searched, min)):
            graph, single = map(pick, first[f], score(f))
            scores[f] = graph, single
        best = choose([best])
    for b, c, k in zip(bounds, choices, best, strict=True):
        cfg = c[k][0]
        if cfg != b._require_implicit_config():
            b.set_config(cfg)
    if path is not None:
        data = {
            "positions": positions,
            "kernels": [b.kernel.name for b in bounds],
            "configs": [b._require_implicit_config().config for b in bounds],
        }
        try:
            write_atomic(str(path), json.dumps(data), make_dirs=True)
        except OSError:
            log.debug("Could not cache launch selection", exc_info=True)


def retime_sequence(
    calls: Sequence[tuple[BoundKernel[Any], tuple[object, ...], object]],
    only: BoundKernel[Any] | None = None,
    *,
    partial: bool = False,
    keep: Collection[BoundKernel[Any]] = (),
) -> None:
    """Choose only launch options of searched tiles, once during first use.

    With ``only``, choose those of one kernel, which can be alone in
    ``calls``: it then runs behind its own last call. ``partial`` says that
    ``calls`` leaves out kernels of the graph. The launches of ``keep`` stay.
    """
    if torch.cuda.is_current_stream_capturing() or (
        only is None
        and (len(calls) < 2 or not all(_can_select(b.kernel) for b, _, _ in calls))
    ):
        return
    try:
        _select(calls, only, partial, keep)
    except Exception as error:
        if _unrecoverable(error):
            raise
        if not isinstance(
            error,
            (
                PreludeUnsupported,
                torch.OutOfMemoryError,
                exc.BackendUnsupported,
                exc.InvalidConfig,
            ),
        ):
            backend = calls[0][0].config_spec.backend
            if backend.classify_autotune_exception(error) != "debug":
                raise
        log.debug("Keeping the individual winners", exc_info=True)
