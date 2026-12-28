"""Tune each Helion kernel of a compiled graph behind the kernel that runs
before it.

A graph's later kernels meet their operands as the kernel before them left
them: the sums over y of a GELU backward read the gradient its pointwise kernel
has just written, much of it still in L2. Searched alone, after an L2 flush, a
kernel picks a config for a state it never runs in. So the generated code wraps
every kernel (``in_sequence``): the first call of each one, during the graph's
first run, is timed behind the call before it (``benchmark_prelude``'s
``timed_behind``, the regime of better-benchmark's ports), and later calls go
to the kernel itself. For two consecutive consumers of a tuple, replay
the producer as well when tuning the second consumer. In the output code::

    helion_fused_sum_view_1 = PyCodeCache.load(
        helion_fused_sum_view_1_source, "7c1f0d2a9b3e5f64"
    ).kernel
    helion_fused_sum_view_1 = helion_in_sequence(
        helion_fused_sum_view_1,
        globals(),
        "helion_fused_sum_view_1",
        after="helion_fused_add_0",
    )

``after`` names the preceding kernel where the code is written
(``codegen.sequence``). The module key accounts for its predecessors
(``module_key``). For consecutive calls of one kernel, ``after_repeats``
counts the extra calls to observe before restoring the bare kernel.
Only the last call supplies the prelude. Another launch between the
calls, such as an extern kernel, breaks the sequence. The first call is
timed behind the call the module recorded last only when that call is
``after``'s: a kernel in a branch the run skips leaves another kernel's
call there. When a deferred input alignment check between the calls copies
the input, the runtime discards the recorded call and tunes the next
kernel alone.

A kernel without a prelude is tuned alone: the first of a graph, or one
behind an extern kernel. Every timed call of its search starts on an idle
device, where a dependent launch (``cute_pdl``) has nothing to overlap. The
graph runs the kernel behind other work, the first one behind the last one
of the call before. So the search keeps its tile, and
``retime_sequence`` then compares the launches of that tile in a loop with
the kernel behind it, or by itself where the graph has none there.

The prelude is the one call before, not every earlier call: a kernel's search
replays its prelude before each timed call, so a longer one would make the
searches of a long graph's last kernels slower without changing the state
they find much. A search behind a prelude caches its winner under the
prelude's fingerprint (``local_cache._search_policy_hash``). Where such a
search finds none (the prelude's copies do not fit on the GPU), the kernel is
tuned alone, and its config is saved under both keys: the next process looks
behind the prelude first (``benchmark_prelude.alone_in_place_of``).

A kernel timed behind the call before searches in the cycle regime
(``autotune_prelude_regime="cycle"``): back-to-back cycles of that call and
the candidate over rotating copies of their arguments, without a flush
before every timed call. A flushed call starts its successor after a
flush, so its reading cannot count what the candidate does to the call
after it in the graph: the L2 lines it leaves, and the early launch of that
call when the candidate releases its dependents. In a cycle the next run of
the call before stands in for that call (the call after it in a graph of
two kernels, and the next run of the graph's first kernel). The kernel's
setting stays as it is where the user chose: ``HELION_AUTOTUNE_PRELUDE_REGIME``
set, or ``HELION_BENCHMARK_CUDAGRAPH`` off (the cycle timer captures CUDA
graphs).
"""

from __future__ import annotations

import contextlib
import logging
import os
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple

import torch

from ..autotuner.benchmark_prelude import KernelSequence
from ..autotuner.benchmark_prelude import PreludeRefused
from ..autotuner.benchmark_prelude import PreludeSearchFailed
from ..autotuner.benchmark_prelude import PreludeUnsupported
from ..autotuner.benchmark_prelude import alone_in_place_of
from ..autotuner.benchmark_prelude import followed_in_sequence
from ..autotuner.benchmark_prelude import timed_behind
from ..autotuner.benchmark_provider import benchmark_prelude_unsupported
from ..autotuner.benchmarking import _BENCHMARK_CUDAGRAPH_ENV
from ..runtime.ref_mode import is_ref_mode_enabled
from ..runtime.settings import _env_get_bool
from ..runtime.settings import runs_default_search
from .sequence_timing import _can_select
from .sequence_timing import _local_kernel
from .sequence_timing import retime_sequence

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from ..runtime.kernel import BoundKernel
    from ..runtime.kernel import Kernel

log = logging.getLogger(__name__)


def _times_in_cycles() -> bool:
    """Whether a kernel timed behind the call before searches in the cycle
    regime: unless the user chose its regime (``HELION_AUTOTUNE_PRELUDE_REGIME``
    set; empty is unset, as for ``Settings``) or opted out of timing CUDA
    graphs (``HELION_BENCHMARK_CUDAGRAPH`` off), which the cycle timer
    captures."""
    if os.environ.get("HELION_AUTOTUNE_PRELUDE_REGIME", "").strip():
        return False
    return _env_get_bool(_BENCHMARK_CUDAGRAPH_ENV, True)


def times_short_kernels(bound: BoundKernel[Any]) -> bool:
    """Whether ``bound``'s backend has its searches read a short kernel's
    candidates from the CUDA activity trace
    (``Backend.autotune_short_kernel_below_us``), as CuTe's does. A search
    that reads them between CUDA events, as Triton's does, reads a short
    kernel behind a prelude in the event clock's steps of about 2 us, the
    host launch included: better-benchmark's harness read a 6 us max pool at
    18 to 19 us that way, uncorrelated with how it runs, and tunes such a
    backend's kernels alone (``default_regime``). (The cycle regime, which
    such a kernel would now search in, times batches of CUDA graph replays
    instead; the gate stays because no Triton chain was measured in it.)
    This asks the backend, not
    the search: on CuTe, a search that reads no initial population (the
    LLM-guided one) keeps the event timer and is still timed behind a
    prelude. Triton names a bound on ROCm too, where its searches read a
    short kernel from batched graph replays instead of the trace
    (``PopulationBasedSearch._settle_on_graph_replays``, which keeps the
    events behind a prelude). No ROCm kernel is timed behind a prelude
    (``benchmark_prelude_unsupported`` refuses ROCm), so this says True
    there without effect; relaxing that refusal has to settle which timer
    such a search reads a short kernel with."""
    spec = bound.config_spec
    return spec.backend.autotune_short_kernel_below_us(spec) is not None


class _Call(NamedTuple):
    bound: BoundKernel[Any]
    args: tuple[object, ...]
    output: object
    searched: Callable[..., object] | None
    # This call chose the config, from readings that start on an idle device.
    alone: bool = False
    # Where the module defines the kernel, in the order of the calls.
    index: int = 0
    # The first call of this graph chose the config, not that of another one.
    tuned: bool = False

    def record(self, sequence: KernelSequence) -> None:
        assert self.searched is not None
        sequence.record(self.searched, self.args, self.output)

    def feeds(self, args: Sequence[object]) -> bool:
        return isinstance(self.output, tuple) and any(
            # A batched fold takes rows.flatten(0, 1). Match the storage
            # and dtype that KernelSequence uses to replay this view.
            isinstance(arg, torch.Tensor)
            and arg.dtype == item.dtype
            and arg.untyped_storage() is item.untyped_storage()
            for item in self.output
            if isinstance(item, torch.Tensor)
            for arg in args
        )


class GraphKernels:
    """The initial run of one generated module. Keep the last call, including
    a repeat, for the next kernel's search and launch comparison. A
    first run that fails between the two (an allocation out of memory)
    leaves the call kept, with its tensors, until the next first call, in a
    later run, which is then timed behind it."""

    def __init__(self) -> None:
        self.alignment_check: Callable[[object], object] | None = None
        self.registered = 0
        self.launched = 0
        # Predecessors named by ``after`` and their remaining repeats.
        self.wanted: dict[str, int] = {}
        # Keep at most two previous calls for the next launch comparison, or
        # three where they are the first ones of the graph.
        # Sibling consumers of a tuple also replay their common producer.
        self.last: tuple[str, _Call, _Call | None, _Call | None] | None = None

    def launch(
        self,
        kernel: Kernel[Any],
        args: tuple[object, ...],
        index: int,
        name: str,
        after: str | None,
        *,
        followed: bool = False,
    ) -> object:
        """Observe the initial calls of ``kernel``, defined ``index``-th in
        the module as ``name``. Time its first call behind ``after`` where
        that is the call before and the search can take it."""
        # Whatever this call does, the call before it is no one's prelude
        # after it: taken now, it is let go also when binding the kernel or
        # building the prelude fails, which leaves the bare kernel in the
        # module's globals, and nothing would replace it.
        last, self.last = self.last, None
        repeating = last is not None and last[0] == name and self.wanted[name] > 0
        previous = (
            last if last is not None and (last[0] == after or repeating) else None
        )
        if repeating:
            # The first call selected the config. Replace its arguments,
            # output and compiled specialization with this call's.
            self.wanted[name] -= 1
            last = None
        producer = first = None
        call_args = kernel.normalize_args(*args)
        prelude = None
        bound = kernel.bind(call_args)
        if is_ref_mode_enabled(bound.settings):
            # Reference mode (HELION_INTERPRET=1) runs the kernel eagerly:
            # there is no search to time behind a prelude, and no config to
            # record for one (compile_config() would raise "no config
            # provided and no implicit config available").
            self.launched += 1
            return kernel(*args)
        # A search that cannot time behind a prelude (HELION_AUTOTUNE_L2_FLUSH=0,
        # graph replays, timing in this process, a distributed kernel:
        # benchmark_prelude_unsupported; a custom autotuner, whose provider
        # may not run one: runs_default_search, which the tuner process's
        # hook passes, since it runs the default search behind the prelude
        # it is sent) would refuse it, and one that reads its candidates
        # between CUDA events could not resolve a short kernel behind it
        # (times_short_kernels): the kernel is tuned alone, as without the
        # sequence.
        if (
            after is not None
            and last is not None
            and last[0] == after
            and runs_default_search(bound.settings.autotuner_fn)
            and benchmark_prelude_unsupported(bound.settings, bound.config_spec, bound)
            is None
            and times_short_kernels(bound)
        ):
            sequence = KernelSequence()
            # rows, cols = mm(a, b); fold_rows(rows); fold_cols(cols)
            # Measuring just fold_rows -> fold_cols misses the overlap of
            # both PDL launches with mm. Replay the producer for siblings
            # that take its outputs directly, keeping other preludes short.
            if (
                last[2] is not None
                and last[2].feeds(last[1].args)
                and last[2].feeds(call_args)
            ):
                last[2].record(sequence)
            last[1].record(sequence)
            if last[1].feeds(call_args):
                producer = last[1]
            with contextlib.suppress(PreludeUnsupported):
                prelude = sequence.prelude(call_args)
        # The prelude and producer now hold any calls still needed.
        del last
        # A kernel that a later kernel's first call is timed behind, or that
        # has consecutive calls of itself with no intervening launch
        # (``followed=True``), has a successor in the graph whose launch the
        # kernel's release of its dependents brings forward
        # (followed_in_sequence). The mark is read
        # by the final verification of the searches that end in it
        # (final_rebenchmark_best: LFBOTreeSearch), not by HeuristicSearch.
        # So on CuTe at "quick" effort the kernel under the mark keeps
        # LFBOTreeSearch as its default search, and a kernel without it, one
        # that no kernel names as ``after`` and that is not ``followed``,
        # gets HeuristicSearch (CuteBackend.default_autotuner): of the
        # kernels that the wrapper code does not call back to back, the last
        # or only kernel of a graph, and also a kernel whose successor's
        # first call the wrapper code tunes alone (codegen.sequence;
        # codegen.scheduling for a successor that zeroes a workspace first).
        wanted = name in self.wanted
        has_successor = wanted or followed
        followed_ctx = followed_in_sequence(has_successor)
        # PyCodeCache gives A(x); B(y) and A(x); C(y) one Kernel for A. The
        # graph that tunes it chooses its launch for both.
        tunes = _can_select(kernel) and bound._config is None and _times_in_cycles()
        try:
            with timed_behind(prelude), followed_ctx:
                output = kernel(*args)
        except (PreludeRefused, PreludeSearchFailed) as error:
            # The search could not time behind the call before: the provider
            # refused the prelude (it cannot reach the benchmark worker), or
            # the prelude failed there and left the search without a config
            # (out of memory with its arguments). The kernel is tuned alone,
            # as without the sequence, and its config saved for this lookup
            # behind the call before too, where the next process finds it.
            # Any other failure is the kernel's own.
            log.warning(
                "Tuning %s alone: its search behind the kernel before it "
                "failed (%s: %s)",
                kernel.name,
                type(error).__name__,
                error,
            )
            refused, producer, prelude = prelude, None, None
            with followed_in_sequence(has_successor), alone_in_place_of(refused):
                output = kernel(*args)
        # In A -> B -> C -> D, the launch selected for C with A,B may
        # vary between runs. D's search must replay (and key on) C's
        # individual search winner. Freeze that function before re-timing.
        searched = None
        if wanted:
            if repeating and previous is not None and previous[1].bound is bound:
                searched = previous[1].searched
            else:
                searched = bound.compile_config(allow_print=False)
        alone = tunes and prelude is None
        if repeating:
            assert previous is not None
            alone, tunes = previous[1].alone, previous[1].tuned
        current = _Call(bound, tuple(call_args), output, searched, alone, index, tunes)
        if alone and not wanted:
            calls = [(bound, current.args, output)]
            retime_sequence(calls, bound, partial=self.registered > 1)
        if previous is not None:
            # Compare a launch with both neighbours once we know their
            # winning tiles. For mm(x); mm(y); gate(x,y) keep both dots.
            _, before, left, start = previous
            if (
                (repeating or prelude is not None)
                and bound.config_spec is not None
                and _can_select(kernel)
                and _can_select(before.bound.kernel)
                and _times_in_cycles()
            ):
                producer = before
                if left is not None and left.index == 0:
                    first = left
                # In rows(x); fold(x); fold(y); gate(x, y), the window of
                # gate holds the two folds. This one is the last with rows.
                if repeating:
                    retime = left is not None and left.bound is not bound
                else:
                    retime = left is not None or not wanted
                if retime:
                    window = [before, current]
                    if left is not None:
                        window.insert(0, left)
                        # A graph of act(x); mm(x, w); rows(y); fold(rows)
                        # runs in this loop as it does in the program.
                        if start is not None:
                            window.insert(0, start)
                    head = window[0]
                    partial = len({c.index for c in window}) < self.registered
                    # The window before chose the launch of its first kernel,
                    # behind the one that this window leaves out. Of two folds
                    # the second is behind the first here as well.
                    known = head.index > 0 and not head.alone
                    if any(c.bound is head.bound for c in window[1:]):
                        known = False
                    # Below full effort another graph can have tuned a kernel,
                    # and chosen its launch.
                    tuned = [c.bound for c in window if c.tuned]
                    keep = [c.bound for c in window if c.bound not in tuned]
                    if known:
                        keep.append(head.bound)
                    retime_sequence(
                        [(c.bound, c.args, c.output) for c in window],
                        partial=partial,
                        keep=keep,
                    )
            elif before.alone and not repeating:
                calls = [(c.bound, c.args, c.output) for c in (before, current)]
                retime_sequence(calls, before.bound, partial=self.registered > 2)
            elif (
                not repeating
                and left is not None
                and start is None
                and (left.alone or left.index == 0)
                and (left.tuned or before.tuned)
            ):
                # In act(x); mm(x, w); topk(y), the window of act and mm waited
                # for topk, whose search cannot be timed behind mm.
                window = [left, before]
                retime_sequence(
                    [(c.bound, c.args, c.output) for c in window],
                    partial=True,
                    keep=[c.bound for c in window if not c.tuned],
                )
        if not repeating:
            self.launched += 1
        # This call is kept for a prelude only while a kernel may still be
        # timed behind it: not when no kernel names it, every kernel has run,
        # or the last one the module defines has. (A kernel that skipped the
        # first run, one in a branch not taken, is tuned alone when it first
        # runs, not behind a call of an earlier run.)
        if wanted and self.launched < self.registered and index < self.registered - 1:
            self.last = (name, current, producer, first)
        return output


class SequencedKernel:
    """Observe a kernel until its last consecutive call needed for a
    prelude. The generated code then calls the kernel directly."""

    def __init__(
        self,
        kernel: Kernel[Any],
        graph: GraphKernels,
        module_globals: dict[str, object],
        name: str,
        after: str | None,
        *,
        followed: bool = False,
        after_repeats: int = 0,
    ) -> None:
        self.kernel = kernel
        self.graph = graph
        self.module_globals = module_globals
        self.name = name
        self.after = after
        self.followed = followed
        # the order in which the module defines its kernels
        self.index = graph.registered
        graph.registered += 1
        if after is not None:
            graph.wanted[after] = after_repeats

    def __call__(self, *args: object) -> object:
        self.module_globals[self.name] = self.kernel
        graph = self.graph
        if (
            graph.last is not None
            and graph.last[0] != self.name
            and graph.wanted[graph.last[0]]
        ):
            # A different first call interrupted the expected repeats.
            # Retire their wrapper and discard the incomplete run.
            pending = self.module_globals.get(graph.last[0])
            if isinstance(pending, SequencedKernel):
                self.module_globals[pending.name] = pending.kernel
            graph.last = None
        if graph.alignment_check is not None:
            self.module_globals["copy_if_misaligned"] = graph.alignment_check
            graph.alignment_check = None
        result = graph.launch(
            self.kernel,
            args,
            self.index,
            self.name,
            self.after,
            followed=self.followed,
        )
        if graph.last is not None and graph.wanted[self.name]:
            self.module_globals[self.name] = self
        # Inductor can defer an alignment check to the first user of a
        # graph input, between this call and the next. Observe that guard
        # while the prelude is live. The next kernel's first call
        # restores the original guard before its search.
        check = self.module_globals.get("copy_if_misaligned")
        if graph.last is not None and callable(check):
            graph.alignment_check = check

            def align(value: object) -> object:
                aligned = check(value)
                if aligned is not value:
                    graph.last = None
                    self.module_globals[self.name] = self.kernel
                return aligned

            self.module_globals["copy_if_misaligned"] = align
        return result


def in_sequence(
    kernel: Kernel[Any],
    module_globals: dict[str, object],
    name: str,
    after: str | None = None,
    *,
    followed: bool = False,
    after_repeats: int = 0,
) -> SequencedKernel:
    """``kernel``, defined as ``name`` in the generated module whose globals
    are ``module_globals``, wrapped for its first call, which is timed behind
    the last of ``1 + after_repeats`` calls of ``after`` or, None, alone.
    ``followed=True`` marks a kernel with consecutive repeat calls so its
    first call runs inside ``followed_in_sequence(True)`` even when no
    distinct kernel names it as ``after``."""
    if after is not None and _times_in_cycles():
        # PyCodeCache can return the very same Kernel in two wrappers.
        # Fork both ends when the first edge appears. An isolated
        # kernel never gets a copy.
        first = module_globals.get(after)
        if isinstance(first, SequencedKernel) and first.after is None:
            first.kernel = _local_kernel(first.kernel)
        kernel = _local_kernel(kernel)
        # (before any binding: the setting enters the search's key, which the
        # tuner process recomputes from the settings this one sends it)
        kernel.settings.autotune_prelude_regime = "cycle"
    graph = module_globals.setdefault("_helion_graph_kernels", GraphKernels())
    assert isinstance(graph, GraphKernels)
    return SequencedKernel(
        kernel,
        graph,
        module_globals,
        name,
        after,
        followed=followed,
        after_repeats=after_repeats,
    )
