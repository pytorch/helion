# Autotuner Module

The `helion.autotuner` module provides automatic optimization of kernel configurations.

The autotuner searches configurations within the selected backend; it does
not choose the backend. See {doc}`../backends` for hardware recommendations
and {doc}`../deployment_autotuning` for tuning and deployment guidance.

Autotuning effort can be adjusted via :attr:`helion.Settings.autotune_effort`, which configures how much each algorithm explores (``"none"`` disables autotuning, ``"quick"`` runs a smaller search, ``"full"`` uses the full search budget). Users may still override individual autotuning parameters if they need finer control.

Before final selection, full-effort CuTe population searches jointly try compiler
pipeline and supported schedule choices on up to four distinct layouts found by
the search. Paired attention includes early TMEM retirement when the layout
supports it, along with the value-ring lag. Refinement adds at most 64 new trials:
up to 16 joint choices for each of four retained layouts. It reuses matching
measured results and preserves all other config values. It tries changes to one option
before joint changes, alternating layouts so a short budget reaches multiple
parents. Joint products larger than 16 values use only single-option changes.
These trials compile and run sequentially within the remaining search budget;
the time reserved for final selection stays reserved. Their results enter the
same final comparison as the main search's candidates.

This refinement is skipped when final selection or autotuner heuristics are
disabled, and for custom benchmark functions, multiple-shape searches, and
distributed searches. Explicit config overrides and restricted search domains
remain in effect. Other backends retain their existing search behavior.

Set `HELION_BENCHMARK_CUDAGRAPH=1` before starting autotuning to use Helion's
CUDA graph benchmark mode.

```{note}
**Guard your entry script with `if __name__ == "__main__":`.** By default Helion
benchmarks (and may precompile) candidate configs in a *spawned* subprocess,
which re-imports your entry module. If the top-level kernel call is not under an
`if __name__ == "__main__":` guard, the worker re-runs it on import and
autotuning aborts with `NoConfigFound` (often with `failed to send job to
worker`). Either add the guard, or set `HELION_AUTOTUNE_BENCHMARK_SUBPROCESS=0`
to benchmark in-process. The kernels that `torch.compile(backend="helion")`
generates need no guard: they search in a tuner process of their own, whose
workers re-run nothing of your script (`options={"helion.tune_in_subprocess":
False}` searches in your process instead).
```

```{eval-rst}
.. currentmodule:: helion.autotuner

.. automodule:: helion.autotuner
   :members:
   :undoc-members:
   :show-inheritance:
```


## Accuracy Checks

### AccuracyCheck

```{eval-rst}
.. autoclass:: helion.autotuner.AccuracyCheck
   :members: cache_policy
```

## Configuration Classes

### Config

```{eval-rst}
.. autoclass:: helion.runtime.config.Config
   :members:
   :undoc-members:
```

## Search Algorithms

The autotuner supports multiple search strategies:

### Pattern Search

```{eval-rst}
.. automodule:: helion.autotuner.pattern_search
   :members:
```

### LFBO Pattern Search

```{eval-rst}
.. automodule:: helion.autotuner.surrogate_pattern_search
   :members:
   :exclude-members: LFBOTreeSearch
```

### LFBO Tree Search (Default)

{py:class}`~helion.autotuner.surrogate_pattern_search.LFBOTreeSearch` is the default autotuner:
the search that runs where `HELION_AUTOTUNER` names none, except on the CuTe backend at
`quick` effort, whose default is Heuristic Search with a budget of 100 timed configs
([The default search at quick effort on CuTe](#the-default-search-at-quick-effort-on-cute)).
It extends LFBO Pattern Search with tree-guided neighbor generation, using greedy decision tree
traversal to focus search on parameters the surrogate model has identified as important.

```{eval-rst}
.. autoclass:: helion.autotuner.surrogate_pattern_search.LFBOTreeSearch
   :members:
   :show-inheritance:
```

### Heuristic Search

{py:class}`~helion.autotuner.heuristic_search.HeuristicSearch` spends a fixed, small
number of timed configs, or runs until nothing it tries helps any more. Where the
surrogate-driven searches learn a kernel's space from a large random population, it
starts from what is already known: the user's `autotune_seed_configs` and the
compiler's seed configs first (the promoted default, then the seeds the compiler ranks
first for the kernel, then the others, most different first), then what earlier searches
of the same kernel returned (timed on top of that number), then the single changes
a backend lists as the ones that paid off on kernels measured before
({py:class}`~helion.autotuner.heuristic_policy.HeuristicPolicy`), a
coordinate walk over the remaining knobs and a short search around each alternative
structure. What is left of the budget goes to the seeds that were not timed and then to
random configs, which end once half or more of the configs that a batch of them counted
timed out (except in the search of a kernel of a process group). Every step is decided by
re-timing the candidate beside the incumbent.
A backend names the few changes that gained most as lead moves
(`HeuristicPolicy.lead_moves`): they are tried ahead of its other changes.
A search starts from no seed when the kernel has none, neither the compiler's nor the
user's, or when none of them compiled and ran; what an earlier search of the kernel
returned is no seed here. Nothing chose the loop geometry of the config such a search
starts from (the default config, the config the kernel runs with untuned, or such an
earlier result where it is faster), so it goes through that geometry before its other
changes, which can take a budget of 10 configs whole, with the lead moves ahead of it.
A seed that ran
chose the geometry, the user's as much as the compiler's: a search that starts from one
keeps to the order above. Where the backend names the kernel's loops (below), the
geometry of a search that starts from no seed begins with loop layouts: each loop that
a config sizes in turn whole in a block and read in lanes, with the other loops at
their smallest size, and, for three such loops or more, every sized loop but the first
one the backend lists whole; a layout that the backend declines or that does not run is
tried again with one element per thread. That last layout takes the first sized loop
the backend lists for the outermost one, so it is every loop inside the outermost
whole where the backend lists a kernel's loops from the outside in. The CuTe backend
lists them by block id: the nesting order of nested `hl.tile` loops, and the
registration order where a kernel registers its block sizes itself
(`hl.register_block_size`). For a kernel that registers an inner loop's block size
first, the layout can hold the outermost loop whole instead, which costs one trial and
gives no wrong result. A layout keeps a thread count or a lane width that the user
pinned and is made around it. The layouts contest the incumbent together, and the walk
of the geometry knobs goes on from the winner.
A config whose generated code was already timed is not counted against the budget.
Neither is one the backend declines before anything is compiled, for as many of them
as the budget has timed configs: the ones after that count as failed trials, as every
such config does in a multi-shape search and under a process group. The search chooses
the timer of its candidates from the first batch in which a config runs; a config of
that one batch that the chosen timer cannot read is not kept and not counted, and is
timed like any other config where the search comes back to it.
Where none of the first configs compiles and runs, the search times the config the
kernel runs with untuned and then random configs, a batch at a time, until one runs or
the budget is spent (one batch once `autotune_budget_seconds` has run out). Seeds that
still wait for a place among the first configs, which a config that cost nothing left
free, take it after the first batch of random configs, and the further batches are
drawn only where none of those seeds ran either. The search tries at most as many
configs this way as the budget has left after its first configs, and at most 100
however large the budget is; as many again are free where the backend declines them
before anything is compiled. So a kernel on which nothing compiles reports that after
100 failed attempts and not after the cap of a search that runs until it converges
(below), which is 40 configs per generation. When no config runs, the search ends
with a compile error of the first batch of configs that kept one (a batch of which
nothing compiled keeps one of its compile errors), and with `NoConfigFound` where no
batch kept one, as when every config gives a wrong result. A search that times its
configs behind another kernel call ends with `NoConfigFound` too where that call took
the reading of a config, which may run without it. Under a process group the
search times the untuned config and one batch of random configs, and no further batch;
where a batch kept a compile error by then and no config ran, it ends with that error
there, before any seeds that still wait.

Where the backend names the loops a config lays out on threads
({py:class}`~helion.autotuner.heuristic_policy.LoopAxis`: a size, a thread count and
the width of the lane loop each thread walks its elements in), the search also steps
what no single knob does: a loop's size and its threads together, a lane loop together
with its width and, in a search that starts from no seed, a thread count
away from automatic. These geometry steps run after the
backend's single changes and again after the walk, a step that wins is followed, and
all of them together time at most `geometry_trials` configs (12 of the 100; none of
the 10) and at most an eighth of the budget. Any step that changes a lane loop keeps
a width that divides it: a backend ignores one that does not, and the step would be
judged with a scalar loop. The search reads a lane loop off the config; where the
config does not say what the backend generates (a thread count the backend lowers to
fit the loop beside the others), it leaves the width and the loop as they are, and
where the backend runs a loop on fewer threads than its config asks for and reads the
width there, a step of the width alone keeps the width it asks for.

A backend can also list single changes for a search that is timed behind the kernels
that run before its kernel in a sequence and reads its candidates from the CUDA
activity trace (`HeuristicPolicy.sequence_moves`). A reading there runs from where the
kernel before the candidate ends when it runs alone (its start plus its duration
without the candidate behind it), so it holds the gap between the two launches and any
delay of that kernel the candidate causes, and what a config does about its launch
shows in it. (A harness whose sequence runs as replays of one CUDA graph says so,
`KernelSequence(replayed=True)`, and the reading is then the difference, between CUDA
events, of a graph of flushed replays of those kernels with the candidate and one
without it: what the candidate adds on the device, where behind kernels that the device
finishes before the host has queued the candidate a launch from the host adds the
host's own time, and where the kernels of a replayed graph run longer under a trace,
by more in some captures than in others. A kernel that is such a sequence's only call
can be read the same way, behind no kernel: flushed replays of the candidate less the
flushes.)
Such a search tries these changes
ahead of all others: on CuTe, the incumbent launched as a programmatic dependent
(`cute_pdl`), while the incumbent reads under 100 us. (A search keeps `cute_pdl` off
for a threaded resident or reload reduction sequence, so for an incumbent that is one
the change is no trial.) A search that keeps CUDA events
behind the same kernels reads no such gap and tries none of them. Neither does a search
that is timed behind them in back-to-back cycles (`autotune_prelude_regime="cycle"`),
whose readings are CUDA-graph replays, or a search that is timed alone.

```bash
export HELION_AUTOTUNER=HeuristicSearch
export HELION_AUTOTUNE_EFFORT=quick        # 10 timed configs
export HELION_AUTOTUNE_EFFORT=full         # 100 timed configs (the default effort)
export HELION_AUTOTUNE_MAX_GENERATIONS=25  # until the search converges
```

These are the budgets of the search where it is named. The CuTe backend's default
search at `quick` effort is this search with the 100 configs of `full` effort
([The default search at quick effort on CuTe](#the-default-search-at-quick-effort-on-cute)).

`autotune_max_generations`, which caps the generations of the other searches, asks
this one to run until it converges instead of timing a fixed number of configs. Its
generation is a window of 40 timed configs, first of its seeds and then of the stages
after them, and it goes on for as long as a generation makes the best config 2% faster
(the best config before and after it are timed together), at most as many generations
as the setting says and at least one: `autotune_max_generations=0`, which gives the
other searches no generation, gives this one a generation of 40 timed configs. Two
generations of seeds are always timed where the cap allows,
which is every seed of most kernels; the seeds of a kernel with more wait, like those a
fixed budget leaves out, for what the stages leave. Another fixed budget is the
search's `max_trials` argument.

`autotune_budget_seconds` bounds every mode. Once it is spent the search times no
further candidates and returns the best config it has; a batch that the budget ran
out in is still decided, by one reading of its fastest candidates beside the best
config. It ends otherwise by reading
its three fastest configs again, twice, and returning the fastest of them; it asks the
time budget before each of those two rounds, and once the budget is spent it returns
its best config without them. A search whose budget is spent before its first config
still hands over its seeds, the user's `autotune_seed_configs` ahead of the
compiler's, a batch at a time, until one of them was attempted: a batch of which the
user's filter dropped every config does not end them. They are attempted as far as a
search goes past its budget while it has measured nothing: up to three configs of a
batch, until one runs. So such a search returns the first of its seeds that runs
among those. A seed that was attempted ends the seeds whatever came of it, also one
that the backend declined before anything was compiled. Where none of them runs the
search still tries the config the kernel runs with untuned and one batch of random
configs, with as many attempts for each of the two batches: up to seven configs in
all. (Seeds that wait behind a batch take the places that are left among the first
configs, as in a search with time: the untuned config and the random configs count
against those places, and can leave none where there are four or fewer of them.) A
multi-shape search (`Kernel.autotune_multi`) has three attempts for all its batches,
those two included, and times every one of them: it returns the fastest of its first
three seeds that run. (Where it starts again at other bindings of the kernel, it has
three more.)

What earlier searches of the kernel returned is timed behind that first batch, and takes
none of these attempts. The newest of it is timed also when the time budget is spent, so
such a search returns that result where it is faster than the seed or config above.

```{eval-rst}
.. automodule:: helion.autotuner.heuristic_search
   :members: HeuristicSearch

.. automodule:: helion.autotuner.heuristic_policy
   :members: HeuristicMove, HeuristicPolicy, LoopAxis
```

#### The default search at quick effort on CuTe

On the CuTe backend, a kernel at `autotune_effort="quick"` for which `HELION_AUTOTUNER`
names no search is tuned by `HeuristicSearch` with the budget of `full` effort: 100 timed
configs (`HEURISTIC_SEARCH_DEFAULTS`), where naming the search at `quick` effort gives 10.
It runs under the time budget that CuTe gives every effort below `full` when
`autotune_budget_seconds` is unset, 600 seconds. Every other backend, and CuTe at `full`
effort, keeps `LFBOTreeSearch`. `helion.inductor`'s kernels
(`torch.compile(backend="helion")`) are tuned at `quick` effort. On CuTe a kernel that
another kernel of its graph runs right behind, or that the graph calls back to back,
keeps `LFBOTreeSearch`, and this is the
search of the graph's other kernels, the last or only one among them unless it is
called back to back (below).

What was measured, on B200s, is this search and budget run by name at `full` effort
under a budget of 600 seconds (`HELION_AUTOTUNER=HeuristicSearch`,
`HELION_AUTOTUNE_BUDGET_SECONDS=600`), against the search that was the default until
then, `LFBOTreeSearch` at `quick` effort. The default as it ships differs from the
measured search in one input, the effort's re-timing threshold, which this search reads
in one place, as one term of a cutoff that it applies when it changes timers (below:
for a call that launches one kernel the term changes nothing in the first pass while the
kernel's fastest first reading is 409 us or less). It was then run on 117 of the 323
targets (the matmul shapes and the
attention variants, a quarter of the ports and a third of the example modules): over 171
kernels its choices read 0.997 of the named search's at the geometric mean and 1.000 at
the median, and its searches took 148 s a kernel where the named search took 142 s and
`LFBOTreeSearch` at `quick` effort 364 s.

Over the 554 kernels whose two choices were timed side by side, its choices run as fast
as the other's (0.999 of their time at the geometric mean, 1.000 at the median); single
kernels differ both ways: 35 chose a config 10% or more slower, 72 one 3% or more
faster. Over the 572 kernels that both searches tuned, it took 31% of the search time
(116 s a kernel against 379 s), and 4 searches ran past the 600 seconds where 92 did.
The kernels of the example modules, 214 of the first count and 215 of the second, were
searched by both under
`HELION_AUTOTUNE_L2_FLUSH=replay` with `HELION_BENCHMARK_CUDAGRAPH=1`, the regime of the
example catalogue, which times candidates as bursts of CUDA graph replays where a
default search flushes before every timed call; they carry most of the gain in search
time. Over the other 357 kernels, searched in the default regime, it took 42% of the
search time (113 s a kernel against 271 s; 37% to 84% by suite), and 3 searches ran past
the 600 seconds where 45 did. The searches were run cold, with no earlier results in the
autotune cache.

With a time budget so short that it is spent before the first seed is timed (a search
of a small kernel is a few tenths of a second old by then), this search still hands
over its seeds and returns the first of them that runs within the attempts a search
has there (above), as `LFBOTreeSearch` returned the first config of its population
that ran: a seed of the user's where the kernel has one, and otherwise one of the
compiler's. Where no seed runs, both go on to one batch of random configs, which has
three attempts of its own, and this search tries the config the kernel runs with
untuned before that batch: up to seven attempts, where `LFBOTreeSearch` had up to six.
(`LFBOTreeSearch` has that batch behind the population it starts from at `quick`
effort, `from_best_available` without random padding, and not for a kernel with the
flash search surface: there, and where a kernel asks for a `from_random` population,
it ends with its population, after up to three attempts.) These are the attempts of a
single-shape search. In a multi-shape search the three attempts are those of the
whole search and are all timed: this search returns the fastest of its first three
seeds that ran, and a further batch of either search has the attempts that the first
batch left, which is none behind a first batch of which three configs or more reach
the provider. This search, and `LFBOTreeSearch` from a `from_random` population, also
time the newest result of an earlier search of the kernel, as one attempt more if they
have not tried it yet, and return it where it is faster.

What the user says about the search still decides:

- A search named with `HELION_AUTOTUNER` is built from the effort profile as on any
  backend. `HELION_AUTOTUNER=LFBOTreeSearch` is the search that `quick` effort ran
  before; `HELION_AUTOTUNER=HeuristicSearch` at `quick` effort keeps its 10 configs.
- A kernel keeps `LFBOTreeSearch` when it asks for something that only that search
  takes: a keyword argument of `kernel.autotune(args, ...)` that `HeuristicSearch` does
  not have (`initial_population`, `copies`, ...), an initial population strategy
  (`autotune_initial_population_strategy`, `HELION_AUTOTUNER_INITIAL_POPULATION`), or
  `HELION_CAP_AUTOTUNE_NUM_NEIGHBORS`. A kernel that asks for
  `from_best_available` therefore still starts from the cached configs of other
  kernels with the same specialization and structural fingerprint, which
  `HeuristicSearch` does not read.
- `max_generations` and `finishing_rounds` are the two keyword arguments that both
  searches take. A kernel that passes `max_generations`, or sets it
  (`autotune_max_generations`), stays with `HeuristicSearch`, which then runs until it
  converges, at most that many generations of 40 timed configs and at least one (also
  for 0), instead of timing 100.
- `HeuristicSearch` takes `finishing_rounds` and runs no finishing rounds, so a kernel
  that asks for some keeps `LFBOTreeSearch`, which runs them: a positive
  `finishing_rounds` keyword, or without the keyword a positive
  `HELION_AUTOTUNE_FINISHING_ROUNDS`. 0, which asks for none, changes nothing, like
  leaving both unset.

Two kinds of kernel keep `LFBOTreeSearch` as their default search, with the effort
profile's arguments and every setting that shapes it (`autotune_max_generations` caps
its generations):

- The kernel of a `torch.distributed` process group: `HeuristicSearch` has not been run
  across real ranks.
- A kernel that another kernel of its sequence runs right behind. `helion.inductor`
  marks these kernels of a compiled graph (`followed_in_sequence`): each kernel that
  the next kernel's first call is timed behind, and each kernel that the graph calls
  back to back, with no other launch between two of its calls. The final verification of
  `LFBOTreeSearch` reads the mark and `HeuristicSearch` does not (below). So the
  kernels of one compiled graph can have two default searches on CuTe: `LFBOTreeSearch`
  for the kernels under the mark, `HeuristicSearch` for the others. Of the kernels that
  the graph does not call back to back, a kernel without
  the mark is the last or only kernel of a graph, and also a kernel whose successor's
  first call the graph's code does not time behind it: for example where another
  launch runs between the two calls (an operator that is not a Helion kernel, the
  zeroing of a workspace of the successor) or where the call before the successor's
  first is a later call of a kernel. With `helion.inductor`'s `tune_in_sequence` off,
  no kernel has the mark.

Settings that shape only the steps of `LFBOTreeSearch` have no effect on this default:
`autotune_best_available_max_cache_scan` (read for a `from_best_available` population;
of `autotune_best_available_max_configs` this default takes the limit on the results of
earlier searches of the kernel), and the knobs of the single-pass final
verification (`HELION_AUTOTUNE_FINAL_REBENCHMARK_*`); `HeuristicSearch` reads its three
fastest configs again instead, unless its time budget is spent by then.

`autotune_rebenchmark_threshold` (`HELION_REBENCHMARK_THRESHOLD`), which decided which
configs `LFBOTreeSearch` timed again, is read in one place by this search, and it is
the one input in which the default differs from the measured search: 0.9 at `quick`
effort, 1.5 at `full`. When a search moves from CUDA events to the trace timer or,
timed in its own process, to graph replays, it reads the configs of its first batch
again on the new timer, in passes, up to a cutoff of their first readings. The cutoff
is the larger of 1,024 us and the sum of two terms: the fastest first reading times
the kernels that one call of the config launches, and the threshold (taken as at least
1.0) times the best reading so far. That is the best reading of the new timer once it
has read a config, and until then the fastest first reading among the configs that
were not read again yet. So at either effort every config that first read within
1,024 us is read again. In the first pass, for a call that launches one kernel, the
cutoff is the larger of 1,024 us and 2.0 times the fastest first reading at `quick`
effort, 2.5 times at `full`: the threshold decides nothing there while that reading
is 409 us or less (1,024 / 2.5). Above that the measured search read again up to 2.5
times the fastest first reading, where the default reads again up to 1,024 us, and up
to twice that reading once it is above 512 us. The threshold decides from a lower
reading for a call of several launches, whose count multiplies the first term (two
launches: above 292 us), and in a later pass where the new timer read no config of
the passes before it: the best reading so far is then one beyond the first cutoff.
Once the new timer has read a config, the 409 us stand as long as its best reading is
no more than the fastest first reading, which the search assumes (a pair of CUDA
events reads what the other timers read plus the cost of the launch) and does not
check. Of the searches that
change timers, only two kinds have such readings: one that times its candidates in
its own process, which moves to graph replays below 1,024 us, and one that is timed
behind a flushed prelude in a sequence, which moves to the trace at any
reading. A search behind a prelude with `autotune_prelude_regime="cycle"`
keeps the cycle timer for every reading, including final selection. It uses
the fixed improvement threshold and the same contest slack as event timings.
A search that is timed alone in the benchmark worker moves to the trace
below 64 us, and a kernel with the flash search surface keeps the events.

The single-pass final verification of `LFBOTreeSearch` also lets the backend's
preference decide among the finalists
it cannot tell apart, those within 0.5% of the fastest: on CuTe a config that
releases its dependents early (`cute_pdl`) ranks ahead, because the release lets the
kernel launched behind it start earlier, which the kernel's own timing cannot see. And
at `quick` effort it is the one step that reads the mark `helion.inductor` gives a
kernel of a compiled graph that another kernel runs right behind
(`followed_in_sequence`): for such a kernel it times the releasing twin of the fastest
finalist (the same config with `cute_pdl` on) and widens the band to at least three
ticks of the trace clock, a release costing the kernel's own reading a tick or two.
(There is no twin to time where that finalist is a threaded resident or reload
reduction sequence: a search keeps `cute_pdl` off for one, so its twin is the finalist
itself.)
`LFBOTreeSearch` runs the verification where its time budget leaves room for it.
`HeuristicSearch` has no such step and reads the mark nowhere, and no kernel of the
measurement above carried the mark: its kernels are hand-written, and
`helion.inductor`'s generated kernels were not measured. That is why a kernel under the
mark keeps `LFBOTreeSearch`, with the twin and the band. Named for such a kernel
(`HELION_AUTOTUNER=HeuristicSearch`), `HeuristicSearch` searches it as any other kernel,
with neither.

The mark chooses the search that runs for a kernel, not the result the kernel uses.
An ordinary kernel's cache entry names neither its search nor the mark. So a result
that a search outside the mark stored in the same cache is a hit under the mark, and
is used as stored, without the twin and the band, where the rest of the key is the
same. The key also names the kernels that a search is timed behind (the kernels
before it, at their configs, on its buffers). So for the first kernel of a graph such
a result is one of the kernel tuned on its own (by a call outside a compiled graph,
or as the only kernel of another graph), and for a later kernel it is one that was
stored behind the same kernels, for example as the last kernel of another graph. That
was so before this default as well: both
searches were `LFBOTreeSearch` then, and the entry of the search outside the mark had
no releasing twin either. What is new is that such an entry can be `HeuristicSearch`'s.

A kernel without the mark that gets this default loses the 0.5% preference with the
verification. `HeuristicSearch` tries the release first in a search that is timed
behind the kernel before its own and read from the trace (above, with the same
exception for a threaded resident or reload reduction sequence); in the search of a
kernel that is tuned alone, a releasing config is judged by the kernel's own timing
alone. `HELION_AUTOTUNER=LFBOTreeSearch` restores the preference.

A kernel with the CuTe flash search surface loses the structural coverage rows with
this default. The population that `LFBOTreeSearch` starts from at `quick` effort
(`from_best_available`) puts the surface's deterministic coverage rows first, which is
how that search measures every pipeline family of a surface wider than its
population. `HeuristicSearch` starts from the user's
and the compiler's seed configs and does not ask for that design: a pipeline family
that no seed holds can go unmeasured at `quick` effort. What was measured of it: 23
kernels of the comparison above have that surface, 6 of the 16 attention-gym kernels
and 17 kernels of the attention example modules, and with this search they chose
configs that read 0.990 of the `quick` search's choice at the geometric mean (between
0.935 and 1.013). The other attention-gym kernels have no flash surface, and a fused
attention backward kernel has another one, without such rows: neither had rows to
lose. `HELION_AUTOTUNER=LFBOTreeSearch` keeps the rows.

An ordinary kernel's entry in the default cache, `LocalAutotuneCache`, and the
corresponding `RemoteAutotuneCache` entry include a fingerprint of
`autotune_config_filter` and `autotune_benchmark_fn`. Two wrappers around the same
kernel can choose different candidates or use different timing objectives. Editing
either callback's source file can cause another search. Unsupported callback state
disables automatic reuse. For external dependencies such as files opened by the
callback, retune with `kernel.autotune(args)` after a change. See {doc}`settings`
for which inputs the fingerprint covers.

For ordinary kernels, default and unchecked searches used to share a key.
Both now miss the old key because it could name an unchecked winner.
Retune affected kernels once. Use an empty directory for a new AOT
collection. CuTe flash searches already recorded the accuracy setting.

An entry written under the current policy can serve another search algorithm.
For example, a result that `LFBOTreeSearch` stored at `quick` effort can still
be a hit. The new default runs when a kernel is tuned for the first time or again
(`HELION_FORCE_AUTOTUNE=1`, `kernel.autotune(args)`, another `HELION_CACHE_DIR`). A CuTe
kernel with the flash search surface keys its entry by the search and its arguments:
where its default search is now `HeuristicSearch` it is tuned once more, and its
earlier entry is read again under `HELION_AUTOTUNER=LFBOTreeSearch`. The strict caches
(`StrictLocalAutotuneCache`, `StrictRemoteAutotuneCache`) key every entry by Helion's
source as well, so they miss after any upgrade, this one included, and no setting
brings back an entry that an earlier version stored.

### Loop Search

On the CuTe backend each top-level loop of a kernel can be launched on its own, with its
own config (`cute_loop_configs`). {py:class}`~helion.autotuner.loop_search.LoopSearch`
is the default search of such a kernel: it tunes each loop as the kernel that holds only
this loop, with the default search of its effort. One launch for all loops is tuned as well
where it takes at most twice as long as the separate launches, all untuned, and for loops
over few elements (fewer than 2^18 in all) whatever it takes: the time of such a kernel is
mostly that of its launches. These searches get equal parts of `autotune_budget_seconds`.
Where that is less than 20 seconds each, one form alone is tuned: the one that is faster
untuned, or one launch for loops over few elements. No search starts with fewer than 5
seconds; the loops behind that point keep their defaults. What the searches chose is timed
side by side, together with the fastest of the two starting configs and the user's
`autotune_seed_configs`. The searches leave 8 seconds of the budget for that, and it runs
also where they took longer. With `autotune_best_of_k`, each trial runs all of these
searches.

An elementwise loop over some of the axes, or over axes in another order than the memory,
can also run over tiles of all axes in the order of the memory. A kernel with this loop alone
is tuned in this way as well, and its config then has one item in `cute_loop_configs`; the
loop as written takes the place of the one launch for all loops above. Whether a loop has the
other form depends on the shapes and strides of the arguments (with two whole slices of one
length, or in the order of the memory already, it has none), and a kernel whose loop has
none rejects such a config.

A filter, a baseline or a benchmark function that the user gives a kernel is asked about
the configs of the kernel, not about those of its loops. Another search that
`HELION_AUTOTUNER` names, and `Kernel.autotune_multi`, tune one launch for all loops; the
separate launches, each loop with its default, are one choice among theirs.

```{eval-rst}
.. automodule:: helion.autotuner.loop_search
   :members: LoopSearch
```

### LLM-Guided Search

{py:class}`~helion.autotuner.llm_search.LLMGuidedSearch` uses a large language model to
iteratively propose kernel configurations. It sends the kernel source, config space, GPU
hardware info, and benchmark results to the LLM, which suggests promising configurations
across multiple refinement rounds.

`autotune_config_overrides` hold here as for the candidates every other search
generates: they are layered over each config the LLM proposes, so a proposal is
benchmarked, and can be returned, only with the overridden values, whatever its reply
names for those options. A config on which the overrides are not legal is dropped. If
that leaves the search no config to benchmark in its first round, it raises
`NoConfigFound`, which names the setting and says why the configs were dropped. One
case ends earlier: a CuTe flash-attention kernel designs the random seed configs of the
first round as a population, and that design raises its own `AutotuneError` or
`InvalidConfig` where no config of it is legal under the overrides.

Under overrides, seed configs that all fail to compile do not end the search: it goes on
with the configs the LLM proposes, and raises a compile error only when none of those
compiles either or the first reply holds no new config.

```{eval-rst}
.. automodule:: helion.autotuner.llm_search
   :members:
```

#### LLM Environment Variables

| Variable | Default | Description |
|---|---|---|
| `HELION_LLM_PROVIDER` | | LLM provider: `anthropic`, `openai`, `bedrock`, or `vertex` |
| `HELION_LLM_MODEL` | | Model name (e.g. `claude-opus-4-7`, `gpt-4o`) |
| `HELION_LLM_API_KEY` | | API key (falls back to `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`). Optional for `vertex`/`bedrock`, which authenticate by client identity. |
| `HELION_LLM_API_BASE` | | Custom API base URL |
| `HELION_LLM_VERTEX_PROJECT` | | Cloud project id for the `vertex` provider (falls back to `ANTHROPIC_VERTEX_PROJECT_ID`) |
| `HELION_LLM_VERTEX_LOCATION` | `global` | Vertex AI location for the `vertex` provider (falls back to `CLOUD_ML_REGION`) |
| `HELION_LLM_EXTRA_HEADERS` | | Extra HTTP headers as a JSON object or newline-separated `Header: value` lines (for gateways that require custom routing/identity headers) |
| `HELION_LLM_COMPILE_TIMEOUT_S` | `15` | Compile timeout (seconds) for LLM-proposed configs |
| `HELION_LLM_CA_BUNDLE` | | Custom CA bundle path (for corporate proxies that do TLS inspection) |
| `HELION_LLM_CLIENT_CERT` | | Client certificate path (for proxies requiring mutual TLS) |
| `HELION_LLM_CLIENT_KEY` | | Client key path (for proxies requiring mutual TLS) |

The proxy/TLS variables are only needed in corporate environments where a proxy intercepts
HTTPS traffic. Most users connecting directly to the LLM API can ignore them.

The `vertex` provider talks to Anthropic models hosted on Google
[Vertex AI](https://docs.anthropic.com/en/api/claude-on-vertex-ai) (the publisher
`rawPredict` endpoint). It is the analog of `bedrock`: the model is named in the
URL and authentication is by client identity (a bearer token via
`HELION_LLM_API_KEY`, and/or mTLS via the client-cert variables), so it also
works behind an API-compatible gateway. The endpoint, project, and location each
fall back to the standard Anthropic-on-Vertex SDK variables
(`ANTHROPIC_VERTEX_BASE_URL`, `ANTHROPIC_VERTEX_PROJECT_ID`, `CLOUD_ML_REGION`)
when the helion-specific knob is unset, so an environment already configured for
Anthropic-on-Vertex needs only `HELION_LLM_PROVIDER=vertex` and a model. Example:

```bash
export HELION_AUTOTUNER=LLMGuidedSearch
export HELION_LLM_PROVIDER=vertex
export HELION_LLM_MODEL=claude-sonnet-4-5
export HELION_LLM_API_BASE=https://<your-vertex-endpoint>/v1
export HELION_LLM_VERTEX_PROJECT=<your-project>
export HELION_LLM_VERTEX_LOCATION=us-east5  # optional, default: global
```

### LLM-Seeded Search (Hybrid)

{py:class}`~helion.autotuner.llm_seeded_lfbo.LLMSeededSearch` is a two-stage hybrid approach:

1. **Stage 1 (LLM)**: Run LLM-guided search for a configurable number of rounds to find good
   initial configs.
2. **Stage 2 (Surrogate)**: Run a non-LLM search algorithm (default: `LFBOTreeSearch`),
   seeded with the best LLM config and trained on all LLM benchmark results.

This combines the LLM's ability to make informed initial guesses with the surrogate model's
efficient local search.

If stage 1 ends in `NoConfigFound`, for example because `autotune_config_overrides` left
it no config to benchmark, a search over one shape raises it, and a multi-shape search
runs stage 2 without a seed.

{py:class}`~helion.autotuner.llm_seeded_lfbo.LLMSeededLFBOTreeSearch` is a convenience subclass
that locks stage 2 to `LFBOTreeSearch`.

```{eval-rst}
.. automodule:: helion.autotuner.llm_seeded_lfbo
   :members:
```

#### Hybrid Environment Variables

| Variable | Default | Description |
|---|---|---|
| `HELION_HYBRID_SECOND_STAGE_ALGORITHM` | `LFBOTreeSearch` | Override the second-stage search algorithm |
| `HELION_HYBRID_LLM_MAX_ROUNDS` | *(effort-dependent)* | Override the number of LLM rounds in stage 1 |

To use the LLM-guided autotuner, set the `HELION_AUTOTUNER` environment variable:

```bash
# Pure LLM-guided search
export HELION_AUTOTUNER=LLMGuidedSearch

# LLM-seeded hybrid (recommended)
export HELION_AUTOTUNER=LLMSeededLFBOTreeSearch
```

#### Example: Using Claude as the LLM provider

```bash
export HELION_AUTOTUNER=LLMSeededLFBOTreeSearch
export HELION_LLM_PROVIDER=anthropic
export HELION_LLM_MODEL=claude-opus-4-7
export HELION_LLM_API_KEY=your-key-here
```

Then run your kernel as usual — the autotuner will use Claude to propose initial configs
before handing off to the surrogate-based search:

```python
out = matmul(torch.randn([2048, 2048], device="cuda"),
             torch.randn([2048, 2048], device="cuda"))
```

### DE Surrogate Hybrid

```{eval-rst}
.. automodule:: helion.autotuner.de_surrogate_hybrid
   :members:
```

### Differential Evolution

```{eval-rst}
.. automodule:: helion.autotuner.differential_evolution
   :members:
```

### Random Search

```{eval-rst}
.. automodule:: helion.autotuner.random_search
   :members:
```

### Finite Search

```{eval-rst}
.. automodule:: helion.autotuner.finite_search
   :members:
```

### Local Cache

```{eval-rst}
.. automodule:: helion.autotuner.local_cache
    :members:
```

### Search Space Logger

The `search_space_logger` module provides tools to analyze and log the valid search space during autotuning, including which features are enabled/disabled, total search space size, coverage metrics, and per-feature exploration tracking.

```{eval-rst}
.. automodule:: helion.autotuner.search_space_logger
    :members:
    :undoc-members:
    :show-inheritance:
```

#### Search Space Analysis Example

When search space logging is enabled (opt-in), you'll see output like:

```
============================================================
Autotune Search Space Analysis
============================================================
Search space for flash_attention_fwd:
  Backend: cute, Hardware: NVIDIA H100
  Total search space size: 2,457,600
  Search dimensions: 8
  Disabled features (12):
    - num_warps: CuTe backend (uses num_threads)
    - pallas_loop_type: CuTe backend (no Pallas loops)
    ...
  Search algorithm: DifferentialEvolutionSearch
  Time: 245.3s, Configs tested: 128
  Configs attempted: 512 (500 valid, 12 invalid, 97.7% valid)
  Overall search space coverage: 0.005208%
  Per-feature exploration:
    Average feature coverage: 31.2%
    Minimum feature coverage: 8.3%
    - loop_orders: 12/120 options tested (10.0%)
    - pid_type: 2/8 options tested (25.0%)
    - num_threads: 128/256 options tested (50.0%)

  Features with <50% exploration:
    - loop_orders: only 12 of 120 values tested
    - pid_type: only 2 of 8 values tested

Search Coverage:
  Configs tested: 128
  Total space: 2,457,600
  Coverage: 0.005208%
  Search algorithm: DifferentialEvolutionSearch
  Time elapsed: 245.3s
```

This helps identify if the search algorithm is properly exploring the space or getting stuck in local optima.
