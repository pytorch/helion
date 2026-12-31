"""Time a search's candidates behind the kernels that run before them.

Internal to the autotuner and its harnesses, and free to change; how a
search behind a prelude times its candidates is the setting
``autotune_prelude_regime`` (below).

The per-call flushed regimes (``call`` and ``kernel``, see
``benchmarking._l2_flush_mode``) time a candidate alone: L2 is flushed, then
the candidate runs on arguments nothing has touched since. That is the state
the first kernel of a sequence finds. A later kernel finds another one: the
kernels before it have just written (or read) its operands, so they are in
L2, wholly when they fit and their tail when they do not, and the lines the
flush dirtied are partly gone. Tile shapes and layouts can rank in opposite
orders in the two states. Of 19 configs of a padded 3x3 max pool behind the
BatchNorm that wrote its 12.8 MB input, the one fastest alone (8.1 us) was
among the last five in the sequence, 10% behind the sequence's fastest,
which read 17% slower alone (B200; rank correlation between the two states
-0.81). A search that times such a kernel alone picks for a state the
kernel never runs in.

A *prelude* names the work that precedes the candidate: the earlier kernel
calls of the sequence, each a compiled function with its arguments.
``timed_behind(prelude)`` makes every search started inside it run that work
between the L2 flush and each timed call of a candidate, and hand the
candidate the tensors the work produced. The timed quantity is the time
the candidate adds behind the work: the trace timer reads what the
candidate adds to the sequence's span, the launch gap after the work
included, which a dependent launch overlaps, and any delay of the work
it causes (``benchmarking.KernelSequenceWork``); the event timer leaves
the work out as it leaves the flush out (``benchmarking.do_bench``). ``KernelSequence``
builds preludes for a harness that runs kernels one after another::

    sequence = KernelSequence()
    for kernel, args in calls:  # args: positional, defaults filled in
        with timed_behind(sequence.prelude(args)):
            output = kernel(*args)  # searches here on its first call
        sequence.record(compiled_function_of(kernel), args, output)

A harness that runs its sequence as replays of one CUDA graph says so
(``KernelSequence(replayed=True)``). A window behind its work then replays
a graph of flushed calls of the work and the candidate and one of the work
alone, between CUDA events, and reads what the candidate adds to the
sequence's time on the device (``benchmarking.KernelSequenceWork``), so the
launch gap in it is the device's, as in the sequence. Launched from the
host in turn, a candidate behind work that the device finishes before the
host has queued the candidate reads the host's launch path as well, tens of
microseconds that differ from call to call: a 2 to 5 us kernel of a
better-benchmark port read 40 to 65 us that way, and its search could not
rank its configs. The first kernel of such a sequence has a prelude too,
one without a step: behind it a window replays a graph of flushed calls of
the candidate and one of the flushes, which is how the harness's replay
runs a sequence of that kernel alone. A harness names that prelude
(``timed_behind``) for a kernel that is its sequence's only call; ahead of
other kernels the next flush of such a window stands where the kernel's
successor runs (``benchmarking.KernelSequenceWork``).

The arguments are the ones a compiled function takes, as the search of the
call has them (``Kernel.normalize_args``: positional, with the defaults
filled in): the worker calls the steps' functions and every candidate on
them, and a search refuses a prelude whose timed call is not its own
(``BenchmarkPrelude.mismatch``).

Without a prelude (none named, or one with no steps of a sequence that is
launched call by call) nothing changes: no code of this module runs in a
timer.

A search with a prelude takes every reading in its benchmark worker, as a
search that reads its candidates from the CUDA activity trace does: the
in-process timers have no prelude, and a reading without one is on another
scale. It therefore needs what the worker needs (subprocess benchmarking of
a single kernel on CUDA event or trace timers, one input bank, an NVIDIA
device) and a regime that flushes per call;
``benchmarking.check_prelude_regime`` and ``LocalBenchmarkProvider`` refuse
the rest, CUDA graph replays of the candidate alone among it (a replay runs
the candidate on the arguments of its capture, not on the ones the work has
just made).

The default ``flush`` regime (``autotune_prelude_regime``) times each call
of a candidate after an L2 flush and the work, as above. The ``cycle``
regime times every window of the search, its final selection's too, in the
regime of a sequence that repeats (``time_sequence_cycles``): CUDA graphs
of back-to-back cycles of the work alone and of the work and the
candidate, over rotating copies of the prelude's tensors (aiming at three
times the L2 per round, within 2 to 16 copies and a 20 ms rotation),
without a flush; the reading is the time the candidate adds to a cycle. That counts what the flush regime cannot see:
the L2 lines a candidate leaves the next cycle's work, and the early launch
of that work when the candidate releases its dependents. The capture holds
the work and the candidate together, so the candidate reads what the
captured work made. Its winners get autotune cache keys of their own.

What a prelude's work must be, and what it does to a search:

- The steps launch the same kernels on every run, as compiled kernels on
  fixed arguments do: the trace timer finds a candidate's kernels by the
  number of events the flush and the work issue around its marker (the
  work behind it for a sequence's, ``benchmarking.KernelSequenceWork``),
  learned from two runs. Work whose two runs differ has no trace reading
  (``benchmarking.prelude_trace_unready_reason``).
- The worker holds one copy of the prelude's tensors for the whole search
  (the cycle regime's timer makes its rotating copies of them in each
  window).
  Every run makes the steps' outputs anew, but a tensor the caller gave
  that a step or the candidate writes in place stays written for the next
  run and the next candidate, as when a sequence is replayed on the same
  buffers. Readings do not depend on that unless a kernel's time depends on
  its operands' values. The accuracy check is not behind the prelude: it
  runs every candidate alone on the search's own arguments, as always.
- Every window starts by displacing the L2 lines that earlier windows
  pinned (``benchmarking._release_l2_pins``), the final selection's too,
  whose finalists share the prelude's tensors instead of private copies.
- A search whose backend's searches can read candidates from the CUDA
  activity trace moves to it after its initial population, whatever the
  kernel's length (``PopulationBasedSearch._settle_candidate_timer``).
  Behind work that the device finishes before the host has queued the
  candidate, a sample between two CUDA events also holds the candidate's
  launch on the host (``benchmarking.do_bench``); a search of a backend
  that reads by events only keeps that offset, alike for every config.
- The worker loads the prelude and compiles its steps in the first job
  that names it, inside that job's compile deadline, as it loads the
  kernel arguments. It holds the caller's tensors a second time (the
  candidate's own arguments stay loaded for the accuracy check) and two
  generations of the steps' outputs.
- A prelude that does not load, or whose work fails before a candidate's
  first call, fails that candidate's job with ``PreludeFailed``: the
  candidate has no reading, and the next candidate's job tries again.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import hashlib
import math
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch
from torch.utils._pytree import tree_flatten
from torch.utils._pytree import tree_unflatten

from .. import exc
from .benchmarking import KernelSequenceWork
from .benchmarking import _capture_stream
from .benchmarking import _graph_capture
from .benchmarking import _positive_median
from .benchmarking import release_l2_pins
from .kernel_args import _clone_tensor_leaves
from .kernel_args import _input_tree_leaves
from .kernel_args import _make_portable_args
from .kernel_args import resolve_portable_args
from .precompile_future import _load_compiled_fn
from .precompile_future import _serialize_compiled_fn
from .tensor_serialization import save_tensor_tree

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence


class PreludeUnsupported(Exception):
    """A prelude cannot stand for this call (an argument, or an earlier
    call's, views an earlier output as another dtype), or cannot reach the
    benchmark worker."""


class PreludeFailed(RuntimeError):
    """A prelude did not load in the benchmark worker, or its work raised
    before the candidate's first call: the failure is the prelude's, not the
    candidate's, whose job has no reading."""


class PreludeRefused(exc.InvalidAPIUsage):
    """A search refused to time its candidates behind its prelude: the
    provider's checks (``benchmark_prelude_unsupported``, a prelude not of
    the search's call), a prelude or arguments that cannot reach the
    benchmark worker, or no GPU memory for the search beside the prelude's
    arguments. An ``InvalidAPIUsage``, of its own class for a caller that tunes
    the kernel alone instead."""


class PreludeSearchFailed(exc.NoConfigFound):
    """A search behind a prelude found no config, and the prelude took
    readings from it (``PreludeFailed``, or a candidate the benchmark worker
    could not time behind it): alone, the kernel may find one. A
    ``NoConfigFound``, of its own class for a caller that tunes the kernel
    alone instead."""


@dataclasses.dataclass(frozen=True, slots=True)
class PreludeOutput:
    """Stand-in, among the arguments of a prelude step or of the timed call,
    for a tensor that an earlier step produces: tensor ``leaf`` (in pytree
    order) of the output of step ``step``, viewed with ``size``, ``stride``
    and ``storage_offset`` (the consumer may take a view of the output).
    ``dtype`` is the output's, where the maker knows it (a sequence does):
    a search compares it with its own argument's. It is a note on the
    stand-in, not part of what it stands for: two stand-ins for one view
    are equal with or without it."""

    step: int
    leaf: int
    size: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int
    dtype: torch.dtype | None = dataclasses.field(default=None, compare=False)

    def resolve(self, outputs: Sequence[Sequence[torch.Tensor]]) -> torch.Tensor:
        tensor = outputs[self.step][self.leaf]
        if (
            tuple(tensor.shape) == self.size
            and tuple(tensor.stride()) == self.stride
            and tensor.storage_offset() == self.storage_offset
        ):
            return tensor
        return tensor.as_strided(self.size, self.stride, self.storage_offset)


@dataclasses.dataclass(frozen=True, eq=False)
class PreludeStep:
    """One earlier kernel call: the compiled function of the kernel at the
    config it runs with, and its arguments (``PreludeOutput`` where an
    earlier step produces one)."""

    fn: Callable[..., object]
    args: tuple[object, ...]


def _tensor_leaves(value: object) -> list[torch.Tensor]:
    leaves, _spec = tree_flatten(value)
    return [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]


def _resolved(
    args: Sequence[object], outputs: Sequence[Sequence[torch.Tensor]]
) -> list[object]:
    """``args`` with every ``PreludeOutput`` replaced by its tensor."""
    leaves, spec = tree_flatten(list(args))
    return cast(
        "list[object]",
        tree_unflatten(
            [
                leaf.resolve(outputs) if isinstance(leaf, PreludeOutput) else leaf
                for leaf in leaves
            ],
            spec,
        ),
    )


class LoadedPrelude(KernelSequenceWork):
    """A prelude ready to run in this process: ``run`` makes the steps'
    calls and keeps the timed call's arguments, ``timed(fn)`` is the timed
    call of a candidate on them. One instance serves every candidate of a
    search (the work does not depend on the candidate), so a timer may key
    what it learns about the work on the instance. Its steps are the kernel
    calls right before the candidate's in the sequence, so the trace timer
    reads what a candidate adds to the sequence's span
    (``KernelSequenceWork``)."""

    def __init__(
        self,
        steps: Sequence[tuple[Callable[..., object], Sequence[object]]],
        args: Sequence[object],
        *,
        replayed: bool = False,
    ) -> None:
        self._steps = list(steps)
        self._args = list(args)
        # (``KernelSequenceWork.replayed``: the sequence's, ``KernelSequence``)
        self.replayed = replayed
        # (``KernelSequenceWork.empty``: the prelude of a sequence's first
        # kernel)
        self.empty = not self._steps
        # The outputs of the latest run stay alive until the next one has
        # made its own, so a run never writes where the timed call still
        # reads.
        self._outputs: list[list[torch.Tensor]] = []
        self.args: list[object] | None = None

    def __len__(self) -> int:
        return len(self._steps)

    def run(self) -> None:
        outputs: list[list[torch.Tensor]] = []
        for fn, args in self._steps:
            outputs.append(_tensor_leaves(fn(*_resolved(args, outputs))))
        self.args = _resolved(self._args, outputs)
        self._outputs = outputs

    def timed(self, fn: Callable[..., object]) -> Callable[[], object]:
        def call() -> object:
            assert self.args is not None, "the prelude has not run"
            return fn(*self.args)

        return call

    def caller_tensors(self) -> list[torch.Tensor]:
        """The caller's tensors among the steps' and the timed call's
        arguments (the ones no step produces), those a callback captures
        included (``kernel_args._input_tree_leaves``)."""
        trees = [self._args, *(args for _fn, args in self._steps)]
        return [
            leaf for leaf in _input_tree_leaves(trees) if isinstance(leaf, torch.Tensor)
        ]

    def copy(self) -> LoadedPrelude:
        """The same steps on a copy of every caller tensor, those a callback
        captures included: tensors that share storage here share one copy of
        it there (``kernel_args._clone_tensor_leaves``), so a step that
        writes a buffer the timed call reads still hands it over."""
        args, *steps = _clone_tensor_leaves(
            [self._args, *(args for _fn, args in self._steps)]
        )
        return LoadedPrelude(
            [
                (fn, list(cast("Sequence[object]", step_args)))
                for (fn, _args), step_args in zip(self._steps, steps, strict=True)
            ],
            list(cast("Sequence[object]", args)),
            replayed=self.replayed,
        )


# A cycle timer's copies of a sequence's arguments read at least this many
# times the L2 per round, so every cycle meets its operands in HBM as a
# repeating sequence does across its rotating inputs, between these bounds;
# fewer where one rotation through them would outlast _CYCLE_ROTATION_MS.
_CYCLE_L2_MULTIPLE = 3
_CYCLE_COPIES = (2, 16)
_CYCLE_ROTATION_MS = 20.0
# Cycles per graph replay (the first cycle of a replay starts on an idle
# GPU), fewer where a replay of that many would outlast the batch.
_CYCLES_PER_REPLAY = 16
# Device time of one timed batch of replays, ms.
_CYCLE_BATCH_MS = 2.0
# Timed pairs of batches per window at most: a window asked for seconds (the
# single-pass final verification's 5 s per finalist) stops at about 0.4 s
# of short cycles, where the trace timer stops at 1000 calls
# (``benchmarking._KERNEL_TIMER_MAX_CALLS``).
_CYCLE_MAX_PAIRS = 100


def _accessed_bytes(tensors: Sequence[torch.Tensor]) -> int:
    """The bytes the views ``tensors`` span, each storage counted once (the
    widest view of it, at most the storage)."""
    spans: dict[int, int] = {}
    for tensor in tensors:
        if tensor.numel() == 0:
            continue
        storage = tensor.untyped_storage()
        span = 1 + sum(
            (size - 1) * abs(stride)
            for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
        )
        key = storage.data_ptr()
        spans[key] = min(
            storage.nbytes(), max(spans.get(key, 0), span * tensor.element_size())
        )
    return sum(spans.values())


def _prelude_part(action: str, run: Callable[[], object]) -> object:
    """``run()``, a part of the cycle timer that only the prelude's tensors
    and work take: its failure is the prelude's (``PreludeFailed``)."""
    try:
        return run()
    except PreludeFailed:
        raise
    except Exception as error:
        raise PreludeFailed(
            f"the benchmark prelude's {action} failed in the cycle timer: "
            f"{type(error).__name__}: {error}"
        ) from error


def time_sequence_cycles(
    fn: Callable[..., object],
    prelude: LoadedPrelude,
    *,
    rep: float,
    warmup: float = 1.0,
    fixed_repetitions: int | None = None,
) -> float:
    """Milliseconds the call of ``fn`` adds to a cycle of ``prelude``'s
    work when the two run back to back, the regime of a sequence that
    repeats (``autotune_prelude_regime="cycle"``).

    Two CUDA graphs replay cycles over rotating copies of the prelude's
    caller tensors (``LoadedPrelude.copy``) without an L2 flush: one of the
    work alone, one of the work and the call, each ending with one more run
    of the work, so that every call of a replay has the next cycle's work
    behind it, the last one included. The copies aim at a round
    that reads three times the L2 (of the bytes the views span), within 2
    to 16 copies and fewer where one rotation through them would outlast
    20 ms: for so long a cycle, warm against cold operands is a small share
    of it. Pairs of timed batches of
    their replays, alternating, give the time per cycle of each; the
    reading is the median of the pairs' differences, the time the call
    adds to a cycle. It holds the call's own time and what the call does
    to the next cycle's work: the work meets the L2 the call left, and a
    call that releases its dependents early lets the next cycle's first
    kernel launch under its tail. The flush regime sees neither: its next
    call starts after a flush.

    The window starts by displacing the L2 lines earlier windows pinned
    (``benchmarking.release_l2_pins``). Pairs of batches warm the graphs
    for about ``warmup`` ms of device time, then the timed pairs run for
    about ``rep`` ms, at least five (two when a replay outlasts a fifth of
    ``rep``) and at most a hundred; ``fixed_repetitions`` (a retry of a
    window that timed out) skips the warm pairs and times at most that
    many. A failure of the prelude's part (copying its tensors, any run of
    its work, eager or captured, and the capture of its work alone) is the
    prelude's (``PreludeFailed``); a non-positive median of the
    differences falls back to the positive ones, and to ``inf`` without
    any, so interference never makes a candidate best
    (``benchmarking._positive_median``).
    """
    assert prelude.args is not None, "the prelude has not run"
    produced = [
        tensor for outputs in prelude._outputs for tensor in outputs
    ] + _tensor_leaves(fn(*prelude.args))
    # (a fault of the candidate's call reports here, not at the next run of
    # the prelude's work, which would charge it to the prelude)
    torch.cuda.synchronize()
    per_cycle_bytes = max(_accessed_bytes([*prelude.caller_tensors(), *produced]), 1)
    l2 = torch.cuda.get_device_properties(torch.cuda.current_device()).L2_cache_size
    low, high = _CYCLE_COPIES
    count = min(max(-(-_CYCLE_L2_MULTIPLE * l2 // per_cycle_bytes), low), high)
    copies = [cast("LoadedPrelude", _prelude_part("copy", prelude.copy))]
    # (each copy keeps its call's output until its next cycle, as the
    # sequence keeps the buffers it hands on)
    kept: list[object] = [None] * high

    def cycle(index: int, with_call: bool) -> None:
        copy = copies[index]
        _prelude_part("work", copy.run)
        if with_call:
            assert copy.args is not None
            kept[index] = fn(*copy.args)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    cycle(0, True)
    end.record()
    end.synchronize()
    per_cycle_ms = max(start.elapsed_time(end), 1e-6)
    count = min(count, max(low, int(_CYCLE_ROTATION_MS / per_cycle_ms)))
    copies += [
        cast("LoadedPrelude", _prelude_part("copy", prelude.copy))
        for _ in range(count - 1)
    ]
    rounds = max(
        1,
        min(
            -(-_CYCLES_PER_REPLAY // count),
            int(_CYCLE_BATCH_MS / (per_cycle_ms * count)),
        ),
    )

    def cycles(with_call: bool, repeats: int) -> None:
        for _ in range(repeats):
            for index in range(count):
                cycle(index, with_call)
        # The work once more: the last call then has the next cycle's work
        # behind it, as every other call has. What a call does to that
        # work (the L2 it leaves, the early launch of the work under the
        # call's tail when the call releases its dependents) shows only in
        # the work's time, and a replay of a long cycle holds as few as two
        # cycles (``rounds``), so without it half of a replay's calls would
        # show none of it. The graph of the work alone runs it as well,
        # and the difference still counts only the calls.
        cycle(0, False)

    def capture(with_call: bool) -> torch.cuda.CUDAGraph:
        stream = _capture_stream()
        with torch.cuda.stream(stream):
            cycles(with_call, 1)
        torch.cuda.current_stream().wait_stream(stream)
        with _graph_capture(stream) as graph:
            cycles(with_call, rounds)
        return graph

    graphs = (
        cast("torch.cuda.CUDAGraph", _prelude_part("capture", lambda: capture(False))),
        capture(True),
    )
    calls = rounds * count

    def batch(graph: torch.cuda.CUDAGraph, replays: int) -> float:
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / (replays * calls)

    release_l2_pins()
    work_replay, per_replay = (max(batch(graph, 1) * calls, 1e-6) for graph in graphs)
    replays = max(1, round(_CYCLE_BATCH_MS / per_replay))
    pair_ms = (work_replay + per_replay) * replays
    pairs = 5 if per_replay * replays <= rep / 5 else 2
    if fixed_repetitions is not None:
        pairs = max(1, min(fixed_repetitions, pairs))
    else:
        for _ in range(max(1, math.ceil(warmup / pair_ms))):
            for graph in graphs:
                batch(graph, replays)
    added: list[float] = []
    spent = 0.0
    while len(added) < pairs or (
        fixed_repetitions is None and spent < rep and len(added) < _CYCLE_MAX_PAIRS
    ):
        work, both = (batch(graph, replays) for graph in graphs)
        added.append(both - work)
        spent += (work + both) * replays * calls
    return _positive_median(added)


@dataclasses.dataclass(frozen=True, eq=False)
class BenchmarkPrelude:
    """The work a search's candidates are timed behind: ``steps``, and the
    timed call's arguments ``args`` (``PreludeOutput`` where a step produces
    one; the other arguments are the caller's tensors, which the steps'
    arguments may alias, as in the sequence). ``replayed`` says that the
    sequence runs as replays of one CUDA graph (``KernelSequence``): a
    window behind the work then replays the work and the candidate from
    CUDA graphs (``benchmarking.KernelSequenceWork``)."""

    steps: tuple[PreludeStep, ...]
    args: tuple[object, ...]
    replayed: bool = False

    def loaded(self) -> LoadedPrelude:
        """The prelude as this process runs it (the steps' own functions)."""
        return LoadedPrelude(
            [(step.fn, step.args) for step in self.steps],
            self.args,
            replayed=self.replayed,
        )

    def mismatch(self, args: Sequence[object]) -> str | None:
        """How the timed call's arguments differ from ``args``, the arguments
        of a search that would time its candidates behind this prelude; None
        when they are that call's. The worker runs every candidate on the
        prelude's arguments, so they must be the ones the search specialized
        and checked its candidates on: the same tree, every tensor with the
        search's shape, strides and dtype (a stand-in with its view's), and
        every other leaf of the same type, equal where it is a plain value."""
        mine, my_spec = tree_flatten(list(self.args))
        theirs, their_spec = tree_flatten(list(args))
        if my_spec != their_spec:
            return (
                f"its timed call takes {len(self.args)} argument(s) of another "
                f"structure than the search's {len(args)}"
            )
        for index, (own, other) in enumerate(zip(mine, theirs, strict=True)):
            if isinstance(other, torch.Tensor):
                if isinstance(own, PreludeOutput):
                    dtype = other.dtype if own.dtype is None else own.dtype
                    layout = (own.size, own.stride, dtype)
                elif isinstance(own, torch.Tensor):
                    layout = (tuple(own.shape), tuple(own.stride()), own.dtype)
                else:
                    return f"leaf {index} is no tensor where the search's is one"
                expected = (tuple(other.shape), tuple(other.stride()), other.dtype)
                if layout != expected:
                    return (
                        f"tensor leaf {index} is {layout}, the search's {expected} "
                        "(shape, strides, dtype)"
                    )
            elif isinstance(own, (PreludeOutput, torch.Tensor)):
                return f"leaf {index} is a tensor where the search's is none"
            elif type(own) is not type(other) or (
                isinstance(other, (bool, int, float, str))
                and own != other
                and not (own != own and other != other)  # (two NaNs)
            ):
                return f"leaf {index} is {own!r}, the search's {other!r}"
        return None

    def fingerprint(self) -> str | None:
        """The work's identity for the autotune cache, or None when a step's
        function has no source to name it by or an argument is neither a
        tensor nor a plain value (a callback, a stateful object: its type's
        name would not tell two apart): each step's compiled kernel (the
        function's name and the code of its module, which spells the config
        it runs with) and the layout of every argument of the steps and of
        the timed call, a stand-in by the step, leaf and view it names and a
        tensor by the order in which its storage first appears, so two calls
        that share a buffer differ from two that do not. A search timed behind the same work in
        another process (the same kernels before it, at the same configs,
        on the same buffers) finds the winner it cached
        (``local_cache._search_policy_hash``). A sequence that runs from a
        CUDA graph (``replayed``) is read by another timer than one launched
        call by call, so its work has another identity."""
        storages: dict[int, int] = {}
        unknown: list[str] = []

        def layout(args: Sequence[object]) -> list[object]:
            leaves, spec = tree_flatten(list(args))
            out: list[object] = [str(spec)]
            for leaf in leaves:
                if isinstance(leaf, PreludeOutput):
                    # (equal views of an output at other offsets read other
                    # lines of it)
                    out.append(
                        (
                            "output",
                            leaf.step,
                            leaf.leaf,
                            leaf.size,
                            leaf.stride,
                            leaf.storage_offset,
                        )
                    )
                elif isinstance(leaf, torch.Tensor):
                    address = leaf.untyped_storage().data_ptr()
                    storage = storages.setdefault(address, len(storages))
                    out.append(
                        (
                            "tensor",
                            storage,
                            tuple(leaf.shape),
                            tuple(leaf.stride()),
                            leaf.storage_offset(),
                            str(leaf.dtype),
                        )
                    )
                elif leaf is None or isinstance(leaf, (bool, int, float, str)):
                    out.append(leaf)
                elif isinstance(leaf, (torch.dtype, torch.device)):
                    out.append(str(leaf))
                else:
                    unknown.append(type(leaf).__qualname__)
            return out

        parts: list[object] = []
        for step in self.steps:
            try:
                serialized = _serialize_compiled_fn(cast("Any", step.fn))
            except RuntimeError:
                # (no source to name it by: a builtin, a nested function)
                return None
            # The generated code's comments quote the kernel's source file.
            code = "\n".join(
                line
                for line in serialized.source_code.splitlines()
                if not line.lstrip().startswith("#")
            )
            # (a module may define several functions: the step runs one)
            parts.append(
                (
                    serialized.function_name,
                    hashlib.sha256(code.encode()).hexdigest(),
                    layout(step.args),
                )
            )
        parts.append(layout(self.args))
        if self.replayed:
            # (named only here: a sequence launched call by call keeps the
            # fingerprint, and the cached winners, it had)
            parts.append("replayed")
        if unknown:
            return None
        return hashlib.sha256(repr(parts).encode()).hexdigest()

    def save(self, path: str, *, search_args: Sequence[object] | None = None) -> None:
        """Write the prelude for the benchmark worker (``load_prelude``): the
        steps' functions as the worker loads a candidate's, and one tree of
        all arguments, so tensors that share storage across the steps and
        the timed call still share it there. Raises ``PreludeUnsupported``
        when a function or an argument cannot cross."""
        trees = [list(self.args), *(list(step.args) for step in self.steps)]
        # In `ws = dot(a, b); fold(ws, out)`, the worker needs a
        # PreludeOutput for ws so every replay reads the dot it just ran.
        # The tuner must bind fold to the actual ws: a PreludeOutput
        # cannot be subscripted by ws[tile_x, :]. Save the binding in the
        # same tree to preserve aliases, only when a tensor was replaced.
        has_search_args = (
            search_args is not None
            and bool(self.steps)
            and any(
                isinstance(leaf, PreludeOutput) for leaf in tree_flatten(self.args)[0]
            )
        )
        if has_search_args:
            assert search_args is not None
            trees.append(list(search_args))
        try:
            specs = [_serialize_compiled_fn(step.fn) for step in self.steps]
            portable = _make_portable_args(trees)
            save_tensor_tree(
                {
                    "functions": specs,
                    "args": trees if portable is None else portable,
                    "has_search_args": has_search_args,
                    "replayed": self.replayed,
                },
                path,
            )
        except Exception as error:
            raise PreludeUnsupported(
                f"the benchmark prelude cannot reach the benchmark worker: "
                f"{type(error).__name__}: {error}"
            ) from error


def read_prelude(path: str) -> BenchmarkPrelude:
    """The prelude ``BenchmarkPrelude.save`` wrote, as one a search in this
    process can be timed behind (``timed_behind``): the steps' functions
    loaded as the worker loads a candidate's, the arguments with the storage
    they shared where they were saved. helion.inductor's tuner process reads
    the prelude its parent's kernel sequence built this way
    (``helion.inductor.tuner``); its fingerprint is the parent's, since the
    steps keep their functions' source files and the arguments their layouts
    and shared storage. The file is a trusted temporary artifact of the
    parent process, as the kernel arguments are
    (``kernel_args.load_trusted_kernel_args``)."""
    return read_prelude_and_args(path)[0]


def read_prelude_and_args(
    path: str,
) -> tuple[BenchmarkPrelude, tuple[object, ...]]:
    """The prelude to replay and the arguments to bind in the tuner."""
    payload = torch.load(path, weights_only=False)
    trees = cast("list[list[object]]", resolve_portable_args(payload["args"]))
    functions = [_load_compiled_fn(spec) for spec in payload["functions"]]
    search_args = (
        tuple(trees.pop()) if payload.get("has_search_args") else tuple(trees[0])
    )
    prelude = BenchmarkPrelude(
        tuple(
            PreludeStep(fn, tuple(args))
            for fn, args in zip(functions, trees[1:], strict=True)
        ),
        tuple(trees[0]),
        replayed=bool(payload.get("replayed", False)),
    )
    return prelude, search_args


@functools.cache
def load_prelude(path: str) -> LoadedPrelude:
    """The prelude ``BenchmarkPrelude.save`` wrote, once per process: every
    job of the worker runs the same steps on the same tensors."""
    return read_prelude(path).loaded()


class KernelSequence:
    """The kernel calls of a sequence so far, from which the prelude of the
    next kernel is built (module docstring). Tensors are followed by their
    storage: an argument whose storage is an earlier call's output becomes
    that output (a ``PreludeOutput``, with the argument's view of it), and
    every other tensor stays itself, so a buffer that one call fills and a
    later one reads is the same buffer in the prelude. A view of an output
    as another dtype has no stand-in, and neither has an output that a
    callback or a record among the arguments holds (a closure cell, a
    default, a field: no pytree leaf): the kernel about to be called gets
    no prelude (``PreludeUnsupported``), and neither does any call after it.
    The call that read such a tensor cannot be replayed on what the earlier
    calls make (it would read, and write, the tensor it was given, a copy
    the later calls never see), so the sequence stops making preludes
    there. The sequence keeps the outputs alive: an address is one tensor
    for as long as it is used. Arguments are given as a compiled function
    takes them (module docstring).

    ``replayed`` says that the harness runs the sequence as replays of one
    CUDA graph, as better-benchmark's bench replays a port: its preludes
    say so, and a window behind their work replays the work and the
    candidate from CUDA graphs instead of launching them from the host
    (``benchmarking.KernelSequenceWork``). The prelude of such a
    sequence's first kernel has no step, and a search behind it replays
    the candidate from a CUDA graph too, which is how the harness runs a
    kernel that is the sequence's only call; a kernel that is searched
    without a prelude is timed alone, from the trace or between events."""

    def __init__(self, *, replayed: bool = False) -> None:
        self._replayed = replayed
        self._steps: list[PreludeStep] = []
        # storage address -> (step, leaf, the output tensor)
        self._produced: dict[int, tuple[int, int, torch.Tensor]] = {}
        # storage addresses of the tensors the sequence was given
        self._given: set[int] = set()
        # why no later call gets a prelude (a recorded call that cannot be
        # replayed), None while every call can
        self._unreplayable: str | None = None

    def __len__(self) -> int:
        return len(self._steps)

    def _stand_ins(self, args: Sequence[object], *, given: bool) -> tuple[object, ...]:
        leaves, spec = tree_flatten(list(args))
        # A callback or a record among the arguments may hold a tensor too
        # (a closure cell, a default, a field). It is no pytree leaf, so it
        # cannot become a stand-in: where it is an earlier output, the call
        # would be replayed on the copy it was given, also when the same
        # output is an argument of its own beside it.
        for leaf in leaves:
            if isinstance(leaf, torch.Tensor):
                continue
            for held in _input_tree_leaves([leaf]):
                if (
                    isinstance(held, torch.Tensor)
                    and held.numel() > 0
                    and held.untyped_storage().data_ptr() in self._produced
                ):
                    reason = (
                        "a callback or a record among the arguments holds the "
                        "output of an earlier kernel call"
                    )
                    if not given:
                        raise PreludeUnsupported(reason)
                    self._unreplayable = f"an earlier kernel call's arguments: {reason}"
        out: list[object] = []
        for leaf in leaves:
            if not isinstance(leaf, torch.Tensor) or leaf.numel() == 0:
                out.append(leaf)
                continue
            address = leaf.untyped_storage().data_ptr()
            produced = self._produced.get(address)
            if produced is None:
                if given:
                    self._given.add(address)
                out.append(leaf)
                continue
            step, index, tensor = produced
            if leaf.dtype != tensor.dtype:
                if given:
                    # A recorded call that read an earlier output as another
                    # dtype: the calls after it get no prelude (class
                    # docstring), so the tensor it keeps is never replayed.
                    self._unreplayable = (
                        f"an earlier kernel call read the {tensor.dtype} output "
                        f"of a call before it as {leaf.dtype}"
                    )
                    out.append(leaf)
                    continue
                raise PreludeUnsupported(
                    f"an argument views the {tensor.dtype} output of an earlier "
                    f"kernel call as {leaf.dtype}"
                )
            out.append(
                PreludeOutput(
                    step,
                    index,
                    tuple(int(size) for size in leaf.shape),
                    tuple(int(stride) for stride in leaf.stride()),
                    int(leaf.storage_offset()),
                    leaf.dtype,
                )
            )
        return tuple(cast("list[object]", tree_unflatten(out, spec)))

    def prelude(self, args: Sequence[object]) -> BenchmarkPrelude:
        """The prelude of a kernel about to be called with ``args``: every
        call recorded so far, in order. ``PreludeUnsupported`` when a call
        cannot be replayed or an argument has no stand-in."""
        if self._unreplayable is not None:
            raise PreludeUnsupported(self._unreplayable)
        return BenchmarkPrelude(
            tuple(self._steps),
            self._stand_ins(args, given=False),
            replayed=self._replayed,
        )

    def record(
        self, fn: Callable[..., object], args: Sequence[object], output: object
    ) -> None:
        """Add a call that has run: ``fn`` is the compiled function of the
        kernel at the config it ran with, ``output`` what it returned."""
        step = len(self._steps)
        self._steps.append(PreludeStep(fn, self._stand_ins(args, given=True)))
        for index, tensor in enumerate(_tensor_leaves(output)):
            if tensor.numel() == 0:
                continue
            address = tensor.untyped_storage().data_ptr()
            # An output that is one of the call's arguments (written in
            # place) or an earlier output stays what it was.
            if address not in self._given and address not in self._produced:
                self._produced[address] = (step, index, tensor)


_active: contextvars.ContextVar[BenchmarkPrelude | None] = contextvars.ContextVar(
    "helion_benchmark_prelude", default=None
)


@contextlib.contextmanager
def timed_behind(prelude: BenchmarkPrelude | None) -> Iterator[None]:
    """Time the candidates of every search started inside the block behind
    ``prelude`` (module docstring). None, or a prelude without steps, names
    nothing: searches inside time their candidates alone, as outside. A
    prelude without steps of a sequence that runs from a CUDA graph
    (``replayed``) does name one: the sequence's first kernel, whose
    candidates are then replayed from a CUDA graph as later kernels'
    are (``benchmarking.KernelSequenceWork.empty``; for a harness to
    name where that kernel is the sequence's only call)."""
    if prelude is not None and not prelude.steps and not prelude.replayed:
        prelude = None
    token = _active.set(prelude)
    try:
        yield
    finally:
        _active.reset(token)


def active_prelude() -> BenchmarkPrelude | None:
    """The prelude of the enclosing ``timed_behind`` block, None outside."""
    return _active.get()


_replaced: contextvars.ContextVar[BenchmarkPrelude | None] = contextvars.ContextVar(
    "helion_replaced_prelude", default=None
)


@contextlib.contextmanager
def alone_in_place_of(prelude: BenchmarkPrelude | None) -> Iterator[None]:
    """Mark the searches started inside the block, which run alone, as those
    a caller falls back to after a search behind ``prelude`` that found no
    config (``PreludeRefused``, ``PreludeSearchFailed``). The caller looks
    behind the prelude first in a later process too, so the autotune cache
    saves their config for that lookup as well
    (``AutotuneCacheBase._save_for_replaced_search``)."""
    token = _replaced.set(prelude)
    try:
        yield
    finally:
        _replaced.reset(token)


def replaced_prelude() -> BenchmarkPrelude | None:
    """The prelude of the enclosing ``alone_in_place_of`` block, None
    outside."""
    return _replaced.get()


_followed: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "helion_followed_in_sequence", default=False
)


@contextlib.contextmanager
def followed_in_sequence(followed: bool = True) -> Iterator[None]:
    """Mark the searches started inside the block as those of a kernel that
    another kernel of its sequence runs right behind (``KernelSequence``'s
    harnesses know it). The final verification of a search that ends in it
    (``PopulationBasedSearch.final_rebenchmark_best``, reached through
    ``_finalize``: LFBOTreeSearch and the searches that share that tail)
    then times the releasing twin of its fastest finalist
    (``_releasing_twins``; none where the search gives that twin back as
    the finalist) and lets the backend's preference break ties
    down to the trace clock's resolution
    (``_prefer_backend_preference_within_tolerance``). Beyond that
    verification, the mark is read only where a search under a time budget
    sizes the share it keeps back for it (``_twin_survivors``, at an effort
    with a final selection). No step of HeuristicSearch reads it: that
    search ends in a confirmation of its own, holds the mark and does
    neither where it is named for such a kernel.
    So the mark also decides the default search on CuTe at "quick" effort:
    a kernel inside the block keeps LFBOTreeSearch, where a kernel outside
    it gets HeuristicSearch (``CuteBackend.default_autotuner``, which
    ``default_autotuner_fn`` asks inside the block)."""
    token = _followed.set(followed)
    try:
        yield
    finally:
        _followed.reset(token)


def is_followed_in_sequence() -> bool:
    """Whether the enclosing ``followed_in_sequence`` block marks its
    searches, False outside."""
    return _followed.get()
