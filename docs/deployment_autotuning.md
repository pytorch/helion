# Deployment and Autotuning

Helion’s autotuner explores a large search space which is a
time-consuming process, so production deployments should generate
autotuned configs **ahead of time**. Run the autotuner on a development
workstation or a dedicated tuning box that mirrors your target
GPU/accelerator. Check tuned configs into your repository alongside the kernel,
or package them as data files and load them with `helion.Config.load`
(see {doc}`api/config`). This keeps production kernel startup fast and
deterministic, while also giving explicit control over when autotuning
happens.

If you don't specify pre-tuned configs, Helion will autotune on the
first call for each specialization key. This is convenient for
experimentation, but not ideal for production since the first call
pays a large tuning cost.  Helion writes successful tuning results to
an on-disk cache (overridable with `HELION_CACHE_DIR`, skippable
with `HELION_SKIP_CACHE`, see {doc}`api/settings`) so repeated
runs on the same machine can reuse prior configs.  For more on
caching see {py:class}`~helion.autotuner.local_cache.LocalAutotuneCache`
and {py:class}`~helion.autotuner.local_cache.StrictLocalAutotuneCache`.

The rest of this document covers strategies for pre-tuning and deploying
tuned configs, which is the recommended approach for production workloads.

## Run Autotuning Jobs

Select the backend before tuning, and use the same backend in production.
On NVIDIA B200/B300, we recommend `HELION_BACKEND=cute` for better
performance, with the {ref}`CuTe dependencies <cute-backend-installation>`
installed. Set the environment variable before importing your kernel module;
an explicit `backend=` decorator argument overrides it.

Retune when changing backend or target hardware. Explicit `Config` objects
may contain backend-specific options, and should not be copied between
backends as performance presets. See {doc}`backends` for selection guidance.

The simplest way to launch autotuning straight through the kernel call:

```python
import torch, helion

@helion.kernel()
def my_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    ...

example_inputs = (
    torch.randn(1048576, device="cuda"),
    torch.randn(1048576, device="cuda"),
)

# First call triggers autotuning, which is cached for future calls, and prints the best config found.
my_kernel(*example_inputs)
```
Set `HELION_FORCE_AUTOTUNE=1` to re-run tuning even when cached configs
exist; the new result is saved back to the cache.
A kernel's call, `Kernel.autotune_multi(force=False)` and fusion autotuning
do the same, once in a process for a binding's entry, for a cached config
that code generation refuses with `BackendUnsupported` (one that an
earlier version stored): where that one search ends without a config the
later calls raise the refusal, as every call does under
`HELION_ASSERT_CACHE_HIT=1`, for a distributed kernel and with
`autotune_handoff`.
Use `HELION_SKIP_CACHE=1` to skip both reading and writing the cache
entirely (documented in {doc}`api/settings`).

Call `my_kernel.autotune(example_inputs)` explicitly to separate
tuning from execution (see {doc}`api/kernel`).
`autotune()` returns the best config found, which you can save for
later use.  Tune against multiple sizes by invoking `autotune` with
a list of representative shapes, for example:

```python
datasets = {
  "s": (
      torch.randn(2**16, device="cuda"),
      torch.randn(2**16, device="cuda"),
  ),
  "m": (
      torch.randn(2**20, device="cuda"),
      torch.randn(2**20, device="cuda"),
  ),
  "l": (
      torch.randn(2**24, device="cuda"),
      torch.randn(2**24, device="cuda"),
  ),
}

for tag, args in datasets.items():
  config = my_kernel.autotune(args)
  config.save(f"configs/my_kernel_{tag}.json")
```

### Direct Control Over Autotuners

When you need more control, construct autotuners
manually. {py:class}`~helion.autotuner.surrogate_pattern_search.LFBOTreeSearch` is the default
autotuner (on the CuTe backend at `quick` effort the default is
{py:class}`~helion.autotuner.heuristic_search.HeuristicSearch`, see
[Autotuning Effort](#autotuning-effort); a CuTe kernel whose top-level loops are launched
one after another is tuned loop by loop with
{py:class}`~helion.autotuner.loop_search.LoopSearch`):

```python
from helion.autotuner import LFBOTreeSearch

bound = my_kernel.bind(example_inputs)
tuner = LFBOTreeSearch(
    bound,
    example_inputs,
    # Double the defaults to explore more candidates:
    initial_population=200,  # Default is 100.
    copies=10,               # Default is 5.
    max_generations=40,      # Default is 20.
)
best_config = tuner.autotune()
best_config.save("configs/my_kernel.json")
```

- Adjust `initial_population`, `copies`, or `max_generations` to trade
tuning time versus coverage, or try different search algorithms.

- Use different input tuples to produce multiple saved configs
(`my_kernel_large.json`, `my_kernel_fp8.json`, etc.).

- Tuning runs can be seeded with `HELION_AUTOTUNE_RANDOM_SEED` if you
need more reproducibility; see {doc}`api/settings`.  Note this only
affects which configs are tried, not the timing results.

## Effort Profiles and Initial Population Strategies

### Autotuning Effort

The `autotune_effort` setting controls how much work the autotuner does.
Each effort level configures the search algorithm with a different budget
and a default **initial population strategy** that determines how the
starting configs are generated:

| Effort | Initial Population Strategy | Use Case |
|--------|---------------------------|----------|
| `"none"` | N/A (no autotuning) | Development iteration — uses the default config only |
| `"quick"` | `from_best_available` (no random padding); none on CuTe, whose default search there has no initial population | Fast development tuning — reuses cached configs and default, no random exploration |
| `"full"` | `from_random` | Production tuning — explores the full search space randomly |

Set the effort via the decorator or an environment variable:

```python
@helion.kernel(autotune_effort="quick")
def my_kernel(x: torch.Tensor) -> torch.Tensor:
    ...
```

```bash
export HELION_AUTOTUNE_EFFORT=quick
```

The `"quick"` preset is a practical middle ground: it seeds the initial
population with the default configuration plus any matching cached configs
from prior runs, without adding random exploration.  A typical `quick` run
finishes in seconds (e.g. ~3s / ~32 configs for a simple kernel),
compared to `"full"` which generates a large random initial population
and runs many more generations (often ~10 minutes).

**CuTe at quick effort.** On the CuTe backend the default search at `"quick"` effort is
{py:class}`~helion.autotuner.heuristic_search.HeuristicSearch` with a budget
of 100 timed configs, not `LFBOTreeSearch`. It has no initial population: it
starts from the kernel's seed configs (`autotune_seed_configs`, then the
compiler's) and from what earlier searches of the kernel returned (below), and
reads no cached config of another kernel. Like every
CuTe search below `"full"` effort it runs under a time budget of 600 seconds
unless `autotune_budget_seconds` is set. `helion.inductor`'s kernels are
tuned at `"quick"` effort: on CuTe a kernel that another kernel of its
graph runs right behind, or that the graph calls back to back, keeps
`LFBOTreeSearch`, and this is the search of
the graph's other kernels: the last or only one, and a kernel whose
successor's first call the graph's code does not time behind it (another
launch runs between the two, for example). The measurement
behind the default, on B200s, ran this search and budget by name at
`"full"` effort under a budget of 600 seconds; the default as it ships,
which differs in the effort's re-timing threshold (one term of a cutoff
that the search applies when it changes timers; {doc}`api/autotuner` says
from which readings the term decides), was then run on 117 of
the targets and chose configs as fast (0.997 of the named search's). Over
the 554 kernels whose two choices were timed side by side, the named
search's choices ran as fast as those of `LFBOTreeSearch` at `"quick"` effort (0.999
of their time at the geometric mean), and over the 572 that both searches
tuned it took 31% of the search time (116 s a kernel against 379 s; 42% over
the 357 that are not kernels of the example modules, which both searches
timed as bursts of CUDA graph replays, not in the default regime).

A kernel keeps `LFBOTreeSearch` when it asks for something only that search
takes: an initial population strategy
(`autotune_initial_population_strategy`,
`HELION_AUTOTUNER_INITIAL_POPULATION`, so a kernel that asks for
`from_best_available` by name still warm-starts from the cache),
`HELION_CAP_AUTOTUNE_NUM_NEIGHBORS`, a keyword argument of
`kernel.autotune(...)` that `HeuristicSearch` does not have, or finishing
rounds (a positive `finishing_rounds` keyword or
`HELION_AUTOTUNE_FINISHING_ROUNDS`), which `HeuristicSearch` does not run.
So do the kernel of a `torch.distributed` process group and a kernel that another
kernel of its sequence runs right behind, which `helion.inductor` marks in
a compiled graph: the final verification of `LFBOTreeSearch` times the
releasing twin of such a kernel's fastest finalist (where a search keeps one:
{doc}`api/autotuner`) and prefers a releasing
config within a wider band, `HeuristicSearch` has no such step, and no
kernel of the measurement carried the mark.

A kernel with the CuTe flash search surface is no longer sure to have
every pipeline family measured at `"quick"` effort: the population of
`LFBOTreeSearch` starts with the surface's structural coverage rows, and
`HeuristicSearch` starts from the seed configs and does not time those
rows, so a family that no seed holds can go unmeasured. The 23 kernels
of the comparison that have that surface (6 of the attention-gym kernels
and 17 kernels of the attention example modules) chose configs with
`HeuristicSearch` that read 0.990 of the choice of `LFBOTreeSearch` at the
geometric mean.
`HELION_AUTOTUNER=LFBOTreeSearch` selects the search that ran at `"quick"`
effort before, for every kernel. {doc}`api/autotuner` has the details,
among them what `autotune_max_generations` does there, which cached
results are reused (an ordinary kernel's cached result is used whichever
search stored it, also for a kernel that keeps `LFBOTreeSearch`) and what
a time budget that is already spent leaves of the search.

`"full"` also ends with a **final selection**: after the search (and after
the finishing phase and any backend-specific refinement) the retained
shortlist is re-timed in the clock regime a deployment timer sees, with a
thermal warmup, one screen when the shortlist is long, and four rounds of
500+500 ms steady windows per finalist in alternating order; the median
across rounds picks the returned config.  On an NVIDIA CUDA device, where
the selection flushes L2 before every timed call in every regime it may
time in (the default) and CUDA events or the activity trace time its
windows, its finalists are timed on one set of the kernel's arguments,
each window after the L2 lines that earlier windows pinned with evict-last
hints were displaced: a kernel's time depends on where its operands sit
(by up to 2.8% for a 5 us GEMM on a GB300, more than finalists differ), so
a private copy per finalist would rank them by their copies.  A selection
in a warm regime, one timed by a wall-clock worker or by a backend's own
steady timer, one on a ROCm build, one of a kernel whose
`autotune_baseline_fn` left alone an argument that the kernel writes, and
one in the autotuning process of a kernel that takes the caller's tensor
objects alone keep the private copies, where device memory allows them.
(The CuTe backend times each
window in the benchmark worker per call flushed from the CUDA activity
trace instead: the warmup and at most 1000 timed calls, traced in one
session.  A CuTe search that kept CUDA events for its candidates, because
its kernel is long against a step of the event clock (64 us or more in the
benchmark worker), ranks its finalists per flushed call between CUDA events
as well, each window read by the central mean of its event times, unless
the environment names an L2 regime or the search's best reading has come
under that bound by the time it selects (its finalists are then read from
the trace, as above); see `HELION_AUTOTUNE_TARGET_REGIME`.)
This adds roughly 60-150 s
to every full-effort autotune on every backend (the search's own 50-200 ms
windows mis-rank finalists by 3-6% on power-limited GPUs such as B200, and
a window needs about 500 ms of warmup after the idle gap between windows
before the B200 power limiter settles).  When the selection times in a
warm L2 regime (`HELION_AUTOTUNE_L2_FLUSH=replay` or `0`), finalists tied
within 1% are timed again per call flushed and the cold readings break the
tie; `HELION_AUTOTUNE_TARGET_REGIME=call|replay|0|kernel` names the regime
the kernel is scored in and selects by that column outright, except that
rotating-bank `0` selections (`HELION_AUTOTUNE_BENCHMARK_INPUT_BANKS > 1`
with `HELION_AUTOTUNE_FINAL_L2_FLUSH=0` and `HELION_AUTOTUNE_TARGET_REGIME=0`)
break sustained ties within 1% whose settled search readings diverge using
alternating rested burst rounds (see [Settings](api/settings.md)).  Where the kernel's surface names family
knobs (knobs whose value picks a distinct kernel body, such as the CuTe
flash pipeline family), the best shortlisted config of up to two families
the ranking would drop, each within 1.25x of the best reading, joins the
shortlist and the survivors of the screen, so the steady windows, which
run at the sustained power-capped clock, see every body in contention and
not only the one the search's boost-clock windows preferred. The
shortlist holds the search's best configs and the configs the search
pinned, whatever it read for them. The pattern searches (the default
search among them) pin the compiler's seeds, the user's seed configs,
the autotuning reference config and, where they start `from_random`, what
earlier searches of the kernel returned; a differential-evolution search
pins the first three, and only when it starts from the best available
configs (`from_best_available`).
On the CuTe backend, whose heuristics plant 50 to 170 seeds for a
tensor-core kernel, a compiler seed read beyond 1.25x of the search's
best reading loses its pinned place, except the best four compiler
seeds, the seed that stands for the kernel's default (next) and a seed
that still holds a CUDA-event reading: where the search moved to the
trace or to graph replays and did not read a seed again, that
reading holds the launch's time on the host and is not compared with
readings that leave it out, so the seed is read in the screen, or in the
rounds where the shortlist is too short for a screen (where a budget sheds
the screen, in the rounds only if their ranking takes it). The rounds of
such a short shortlist take every shortlisted config that still holds a
CUDA-event reading, a seed or not.
On the CuTe backend the code a kernel runs without autotuning, when a
compiler seed was
promoted to its default config, runs the rounds as well whatever its screen
reading, under the default's config or, where a search does not time
repeats of generated code (see below), under whichever config with that
code is among the finalists, so the code of the returned config was timed
against it in the same windows. The final selection's table marks that
finalist with `D`, and its rows in the autotune metrics carry
`defending_default`. That does not cover a default whose code
is no live finalist (it was not shortlisted, or its timing failed before
the rounds), or one whose config the search never compiled
(`autotune_config_filter` dropped or rewrote it, the budget ran out before
it, its compile failed, or the search's population never held it), where
the search cannot tell which finalist has the default's code. That rule is
part of no cache identity: a result cached before it is returned as it is.
Set `HELION_AUTOTUNE_FINAL_SELECTION_ROUNDS=0` to fall back to the cheaper
single-pass final verification; under `HELION_AUTOTUNE_BUDGET_SECONDS` the
search stops early enough for the phase (its estimate plus one generation
of overrun, together at most a quarter of the budget but never less than
the phase's smallest plan) and the phase is sized to the time left (see
[Settings](api/settings.md)). Without a precompile pool a budget whose
quarter does not cover that plan, about a minute or less, goes to the
search alone.

The L2 flush before a timed call writes ordinary lines, so lines that a
candidate loaded or stored with an evict-last hint survive it, and from its
second call on a hinted candidate reads part of its operands warm. A kernel
that runs between other kernels in a model rarely finds those lines again.
`autotune_l2_flush_sweep=True` (or `HELION_AUTOTUNE_L2_FLUSH_SWEEP=1`)
follows every flush of the search and the final selection with a sweep that
displaces such lines, and the readings leave the sweep out as they leave the
flush out. On a GB300 the searched configs of memory-bound reductions read
14-33% slower per call flushed without their hints than with them (6.87
against 5.25 us), and about the same once every flush is followed by the
sweep. The option is off by default,
and searches with it keep their winners apart in the autotune cache.
Without the option, the windows that share arguments between candidates
(a search that times its candidates from the CUDA activity trace or, in
the autotuning process, from batched CUDA graph replays, a search behind a
benchmark prelude that flushes before every call, a final selection that
flushes before every call) displace such lines once, before the window,
with the same sweep over a buffer of its own. A sweep leaves the lines it read in L2 for as
long as something touches them, so it must not read the buffer the
window's flushes write: behind one sweep of that buffer a GB300 ran
cuBLAS's 5 us GEMM 5% slower for the rest of the window, a kernel that
loads its operands plainly 4% and one that loads them with evict-first
hints 1%, an order no process that only runs the kernel sees.

Several CuTe configs can generate the same program. When
`torch.distributed` is initialized, every rank times every config.
Each config remains a separate candidate for the shortlist, even when
two configs happen to generate identical code on one rank.

Without distributed execution, the search can reuse a program's first
successful timing. The flash search has its own policy for repeats.
For other single-input searches, the shortlist keeps one config per
program. If a seed or default repeats a program, the config representing
that program inherits its place among the finalists.

A multi-input search keeps a separate result and shortlist entry for
each config. Two configs may generate identical code on one input and
different code on another. Outside the flash search, each verification
round takes a fresh timing of each distinct CuTe program on each input.
Configs that produce the same program on that input share its successful
timing for that round.

If you supply `autotune_benchmark_fn`, return one time in milliseconds for
each callable. A nonpositive value or NaN leaves the previous reading in
place. Positive infinity marks a failure. For example, `[0.0, 1.5, math.inf]`
keeps the first candidate's previous reading, records 1.5 ms for the second
and drops the third from contention.

An explicit benchmark error or timeout during the primary thermal warmup,
screen or steady rounds makes that finalist ineligible for fallback, even if
it had a finite search measurement. If no eligible configuration remains,
autotuning raises `NoConfigFound` instead of returning a configuration that
failed final selection. This applies to every backend. An unavailable reading
without an explicit failure still permits the search-best fallback when no
finalist has complete steady readings.

During isolated remeasurement, an explicit runtime error in either timing
regime retires the configuration and known aliases of its compiled kernel
for the rest of that search. Earlier timings can no longer put them on its
shortlist. Stages of a hybrid search and trials in one best-of-K run
share failed configurations, generated source hashes and weak references
to compiled functions. A timeout or a
missing reading in a secondary regime leaves the primary median eligible.
A temporary input-bank memory shortage counts as an unavailable timing.

Benchmark providers return `None` for an unavailable reading,
`IsolatedBenchmarkFailure("error")` for a runtime error and
`IsolatedBenchmarkFailure("timeout")` for a timeout.

### Rotating benchmark inputs

`autotune_benchmark_input_banks=N` (or
`HELION_AUTOTUNE_BENCHMARK_INPUT_BANKS=N`) uses independent, alias-preserving
argument banks in the isolated CUDA benchmark worker. The default is one bank.
For multiple banks, every sample times a complete cycle and reports milliseconds
per call. `HELION_BENCHMARK_CUDAGRAPH=1` is required. Event times of a captured
cycle sit on the device timer's grid (about 2 us per replay on a B200), so a
bank-cycle reading is a mean instead of the window's median: of the samples
that did not stall (a replay that read more than a quarter above the window's
median is left out, in a window of any length), without their lowest and
highest tenth (fewer than ten samples are averaged whole). The final selection
breaks exact ties between the medians of its rounds by the mean of the rounds;
in `HELION_AUTOTUNE_FINAL_L2_FLUSH=0` with `HELION_AUTOTUNE_TARGET_REGIME=0`
(no second L2 regime), finalists tied within `tie_tolerance` (1%) at sustained
clocks whose settled search readings diverge by more than `tie_tolerance` also
run `tiebreak_rounds` alternating rested burst rounds (0.25 s idle, 0+5 ms
windows) so power-capped ties do not pick a slower boost-clock config. A
cycle that reads less than four timer steps per replay is read low, at most
its median: there a sample one step above the median counts as stalled.

A search over bank cycles also keeps the windows of its search phases at the
candidates' length. When it re-times the configs near its best (after the
initial population, in every generation and polish round), each of them is
timed in two more 50 ms windows, one in each of two sweeps over those configs,
and reads the median of the two and the reading it had: one of the three that
sits apart does not become the config's reading. The second sweep runs in
reverse order, so a config's two windows are taken at different places of the
two sweeps and what a place in a sweep does to a window reaches one of them,
not both. A one-bank search times one 200 ms window per config instead and
reads that. A bank cycle is a burst of back-to-back launches, and a burst of
200 ms outlasts the fast state of a power-limited GPU. Measured on a B200 with
a paged attention kernel: the driver's software power cap engages 50-75 ms
into a continuous burst and the SM clock falls from 1965 MHz to 1220-1590 MHz,
a second, deeper level follows after about 400 ms, and the cap clears
0.2-0.4 s after the burst ends. Re-timing windows of 50, 100, 150 and 200 ms
read 1.002, 1.028, 1.061 and 1.083 times the candidates' readings of the same
configs, and one config's consecutive 200 ms re-timings sat 3-6% apart, so
the paths of a search started from, and moved by, readings the candidates'
windows did not repeat. The 50 ms window has no margin: on a kernel of 28 us
whose windows carry data the cap begins 45-50 ms into a burst, and its
re-timing windows read 0.4-1.0% above the readings they repeat. Single windows
also read high, which is what the median of three readings is for: in 140
sweeps of 14 searches, 6.5% of the windows read more than 1% above the reading
they repeat, most of them one window at a time, while the medians of the
sweeps stayed within 0.15% of those readings. Two windows take about what the
long one did (18.1 s against 17.2 s for a sweep of 46 configs). A sweep whose
windows read 2% or more from the readings they repeat is reported in the
autotune log; at debug level every sweep is, with the share of configs whose
two windows sit more than 1% apart and each config's raw windows (a config's
`rebenchmark` row in the trace holds the reading it takes).

That timing policy has a version in the cache identity of every search with
more than one bank, on every backend: results such searches cached under an
earlier rule (the window's median, the single long re-timing window, or
before rested burst tie-breaking for `L2 off` sustained ties) are searched
again once, AOT tuning data collected with banks needs regenerating, and
one-bank identities do not change.

With `HELION_AUTOTUNE_L2_FLUSH=replay`, each complete cycle starts after an L2
clear. To measure a resident cycle instead, set `HELION_AUTOTUNE_L2_FLUSH=0`,
`HELION_AUTOTUNE_FINAL_L2_FLUSH=0`, and `HELION_AUTOTUNE_TARGET_REGIME=0`.
The resident graph runs one complete untimed cycle immediately before the timed
cycle, with no L2 clear. Both cycles retain their outputs and count toward the
memory budget. The primer invokes the kernel normally, including any mutations;
bank cloning separates arguments between banks and benchmark jobs, not between
successive calls within one bank. Per-call flushing remains unsupported for
multiple banks, and final selection requires an explicit matching target regime.

A bank cycle is also the one benchmark in which a call can overlap its
predecessor the way back-to-back calls of an application's captured graph do,
so it is the only regime in which the CuTe backend searches the
dependent-launch policy of a proved paired attention kernel
([Capture overlap of paired attention kernels](#capture-overlap-of-paired-attention-kernels)).

This option does not change the default timer or existing replay behavior.
Resident bank searches have separate cache identities. Saved configurations
remain valid, but older replay-only autotune cache entries are invalidated by
the clone-semantics version described below. Bank count and cache regime are
part of the measurement objective and should match the intended workload.

These timing-policy cache identities apply to all kernels using input banks,
not only attention kernels. Non-attention kernels with an explicitly changed
final-selection policy also get distinct local and AOT cache identities.
The clone-semantics version invalidates older loose local, remote and AOT
autotune cache entries across backends, including one-bank searches. Those
entries may have been validated with changed metadata identity or incorrect
callback tensor aliases. Version `input_clone.v6` also detects writes to tensors
held only in function closures and defaults, keeps candidate storage private,
and checks those operands after each call. Shared closure cells remain shared
within each private copy and across serialization to the benchmark worker,
including callbacks connected only through those cells. Unrelated callbacks
retain their identity during private copying. This version applies even with
a custom accuracy checker. `AccuracyCheck` versions its policy separately.
Alias-preserving copies use the callback's original argument position before
creating input banks. AOT users may need to regenerate their tuning data. Saved
`Config` syntax, equality and loading remain unchanged, as do explicitly fixed
configurations and the timing/search policy itself.

Default and disabled accuracy checks used to share a cache key on ordinary
kernels. Both now miss that ambiguous key. Retune affected kernels once.
For AOT, collect checked winners into an empty data directory and use that
directory for measurement and training. Avoid mixing in old measurements or
unchecked runs. Existing `Config` values and deployed heuristics still load,
but the upgrade does not revalidate them.

AOT collection fingerprints `autotune_config_filter` and `autotune_benchmark_fn`
together, including their Python code, entire source files when available,
defaults, closure values and directly read globals. Use the same callbacks and
settings for collection and measurement. Collection stores each winner and
the distinct proposals that the filter mapped to it. Both measurement paths
apply the current filter to those proposals, skip rejected configs and time
each distinct result once per shape. They can try proposals from other shapes with the same user policy even
when the compiler supplied different seeds for each shape.

An opaque callback prevents reuse of a collected winner. Restarting collection
can retune the same shapes and add new entries. Use a separate run directory for
each measurement and training run. A measurement CSV and the resulting
heuristic represent one policy per kernel. Regenerate them after changing
untracked inputs such as files opened by a callback or environment variables
it reads. See {doc}`api/settings` for callback and prewarming limitations.

Benchmark argument files are private, trusted worker messages. The parent and
worker must use matching Helion versions for the cell records in new payloads.
The reader still accepts older closure-value payloads, but those files do not
contain the cell identities needed to recover sharing. Direct recursive
function closures and empty closure cells retain the in-process fallback.

If optional private finalist copies exhaust the bank memory budget, the worker
logs the reason and restarts the entire selection phase once without those
copies. Readings from the abandoned phase are discarded. An unsupported timing
context remains an error; a memory-budget failure is reported as resource
exhaustion rather than API misuse.

### Dependent launches for batched block-scaled GEMMs

On SM100 and SM103, a CuTe batched MXFP8 or NVFP4 product can use
`cute_pdl=True` to overlap its launch with the preceding kernel. Choose
a persistent direct schedule with one CTA per tile. Each warp waits before
reading the batch metadata. The kernel releases dependents after reserving
tensor memory, so `cute_pdl_release` and `cute_pdl_spread` have no effect
on this native launch. Set `cute_pdl=False` to opt out.

Two-CTA tiles and block-scaled companion pipelines require `cute_pdl=False`.
Measure the complete sequence when tuning this option. A timing of the
product alone can miss the cost or benefit of overlapping launches.

### Capture overlap of paired attention kernels

On the CuTe backend a proved single-root paired attention kernel launches by
default as a programmatic dependent with guarded capture overlap
(`cute_pdl=True`, `cute_pdl_capture_overlap=True` and
`cute_pdl_release="loader_tail"`): inside a captured CUDA graph a call may read
its inputs before the call ahead of it has completed, when a capture-time
guard proves that call writes none of them. The overlap requires that captured
topology and pointer arguments stay fixed (tensor contents may change between
replays), so an application that edits captured graphs opts out.

The policy has two costs outside a replay, and the opt-outs below remove
both. An eager launch of such a kernel asks whether its stream is capturing:
about 1.2 us of host time per launch, measured on a B200 against a kernel
without the policy. A launch inside a capture reads the capturing graph's
node list before and after it is enqueued, to find the node it added, and
then that node's dependency edges, so capturing N launches into one graph
takes time quadratic in N. That is bounded: a launch captured into a graph of
more than 4,096 nodes is not examined and keeps the wait at its entry, with no
overlap and no message. Replaying a captured graph costs nothing extra.

A config the application passes to the kernel is compiled as written: one
that names none of `cute_pdl`, `cute_pdl_capture_overlap`, `cute_pdl_release`
and `cute_pdl_spread` gets the default policy, and one that names any of them
keeps exactly what it states, so `cute_pdl=False` or
`cute_pdl_capture_overlap=False` opts it out.

For the configs a kernel selects itself, the opt-out is one of those two
entries in `autotune_config_overrides`:

- `cute_pdl=False` and `cute_pdl_capture_overlap=False` are the opt-outs.
  Either keeps the overlap out of every candidate of a search, with any
  number of benchmark input banks, and out of every config the kernel
  selects without one (below). In a search without rotating input banks the
  compiler's paired seeds then start without dependent launch, and
  `cute_pdl`, unless it is the option overridden, is searched as on any
  other kernel. A search with rotating input banks samples the policy
  (below), and under `cute_pdl_capture_overlap=False` its seed with the
  automatic release stays in as ordinary dependent launch.
- A `cute_pdl_release` of `auto`, `entry` or `last_wave` named beside
  `cute_pdl_capture_overlap=False` keeps ordinary dependent launch on that
  release, which holds without the overlap: a paired seed that carries the
  default policy then starts with `cute_pdl=True`, and `cute_pdl` is searched
  from there. `cute_pdl=True` beside that opt-out keeps it as well.
- `cute_pdl_spread=True` and a `cute_pdl_release` other than `auto`, `entry`,
  `loader_tail` or `last_wave` decline the policy as well.
- Any other override of these options (`cute_pdl=True`,
  `cute_pdl_capture_overlap=True`, `cute_pdl_spread=False`, a
  `cute_pdl_release` of `auto`, `entry`, `loader_tail` or `last_wave`) fixes
  the option it names. In a search without rotating input banks the others
  keep their default; with rotating input banks the search samples them.
- An override that selects another schedule is no opt-out. It takes every
  candidate a search draws, every seed and cached config it starts from and
  every config that the model of an LLM-guided search proposes off the
  paired schedule, and so leaves none of them with the policy; like every
  override of another option it acts on a search only (below).

A config the kernel selects without a search (a result read back from a local
or remote autotune cache or from AOT tuning data, the default of a kernel with
`autotune_effort="none"`) is taken as written in the same way, with one
exception: an override of those four options that declines the policy for a
search declines it there too. An override of the schedule does not: such a
config keeps the schedule it selects, and its policy with it. The cache
identity does not hold `autotune_config_overrides`, so a
kernel that adds an opt-out can read back the result of an earlier search
without it. It then compiles that result without the overlap and leaves the
cache entry as it is. A result that carries the default policy loses it as a
compiler seed does in a search: `cute_pdl` is off unless an override sets it
or names a release beside `cute_pdl_capture_overlap=False`, which keeps
dependent launch on that release. A lead of the tail release that the result
names (`cute_mma_dag_release_lead`) goes with the policy it belongs to, and so
do its boundary prefetch pages (`cute_mma_dag_boundary_prefetch`) and their
depth in a launch without a head start (`cute_mma_dag_boundary_prefetch_cold`)
on a grid of fewer units than SMs, where they serve the units that wait for
the previous launch's SMs and need that policy; on a grid of more units than
SMs the pages stay.
A result with the overlap on an `entry`, `last_wave` or automatic release keeps
`cute_pdl=True` and that release under `cute_pdl_capture_overlap=False`
(ordinary dependent launch, which holds without the overlap), and loses
dependent launch under `cute_pdl=False`. Every other override, and whatever
else a declining override names, acts on a search only and reaches a cached
result through a new search (`HELION_FORCE_AUTOTUNE=1`). A kernel reads its
overrides when it selects a config; one that already runs keeps its config
until `reset()`. An AOT standalone export follows the same rule: the
declining overrides a kernel exports under are part of the entry its variants
are kept in, as its heuristic and its hardware are. No call counts as
exported on what other declining overrides generated, and no file holds the
variants of two sets. An export under other declining overrides than the file
was written with is an export from another entry. Without a structural
policy the file is then written again, without a warning, from the entry of
the kernel that exports. With `static_shapes=True` it holds the calls
exported under that kernel's declining overrides so far and no others, and
every entry keeps its variants for its next turn (a dynamic export, which
keeps one table per file, generates its table again). Two live kernels over
one function whose declining overrides differ therefore write the file again
each time they take turns, and leave the variants of the one that exported
last.
A CuTe structural export keeps the entry that wrote its file first: an
export under other declining overrides raises `StructuralPolicyError` ("...
already owns this standalone file") and leaves the file as it is, until the
AOT cache is cleared or the export gets a new output location
([Ahead-of-Time (AOT) Heuristic Tuning](#ahead-of-time-aot-heuristic-tuning)).
What counts as declining is read off the overrides alone: the
four options above as they are named. Overrides that decline the policy of
no result count as none, such as `cute_pdl=True`, a `cute_pdl_release` of
`auto`, `entry`, `loader_tail` or `last_wave`, the default restated, or an
override of the schedule: a kernel under them shares the export of a kernel
without overrides.
The rule does not look at the kernel, so it also covers kernels that have no
capture policy to decline, a plain matmul among them: a kernel under a
declining override and one without it export from two entries, as above,
although both generate the same code. Whether a kernel has the policy depends
on the shape it is bound for, and entries that followed the shape would keep
the shapes of one kernel that have the policy and those that have not out of
one file.

The autotuner a kernel builds for itself (`settings.autotuner_fn(bound,
args)`, by default a cache around a search) applies the same rule in
`autotune()`: it returns what the kernel compiles on a cache hit as after a
search. An application that calls it directly and passes the result to
`set_config` therefore gets the opt-out too, and so does the native source
that `autotune_handoff` exports from a cached result. A cache's `get()`
returns the entry as stored; a config your code takes from there, like any
config it passes to the kernel, is compiled as written. A custom
`autotuner_fn` that returns stored configs is held to the opt-out where the
kernel calls it, not where your code does.

How a search treats the policy depends on whether its benchmark can observe
it. With [rotating benchmark inputs](#rotating-benchmark-inputs) the calls of
a bank cycle run back to back inside one captured graph, so the search samples
the policy: the seeds cover no dependent launch, the overlap with the
automatic release and the overlap with the loader-tail release; the search
samples those three and ordinary dependent launch (`cute_pdl=True` without
the overlap), and a seed or a cached config keeps the policy it names. Past
one wave of resident CTAs both overlap releases generate the same code (the
loader-tail release is then placed where the automatic one is: one unit per
CTA releases at entry in every CTA, since each CTA holds an SM and the
dependents then launch as the last CTA enters), so the search times that
code once and a win returns the spelling it timed first. A saved config that
names `auto` or `loader_tail` on such a grid compiles to that release;
`cute_pdl_release="last_wave"` names the release from the CTAs of the last
wave only (no search samples it). The benchmark graph is captured once and
only replayed, with one node per bank at that bank's addresses, which is what
the overlap's storage proof requires.

With one bank, eager timing cannot rank the policy, so the search does not
sample it. Unless its overrides decline the policy or select another schedule
(above), every candidate on the paired schedule carries the default policy,
and so does the config the search returns, whatever the candidate was built
from: a compiler seed, a config in `autotune_seed_configs`, a cached config of
an earlier search, a random draw, a mutation or a config that the model of an
LLM-guided search proposes. That includes a candidate that an override, not
its own knobs, puts on the paired schedule. A seed or cached config that names
`cute_pdl=False` therefore does not opt a search out. Only
`autotune_config_overrides` does.

An application that never captures its calls in a CUDA graph gets nothing
from the policy and still pays its eager cost, about 1.2 us of host time per
launch (above): such a search returns the policy also where eager timing read
the kernel without dependent launch as faster. To leave it out, put
`cute_pdl_capture_overlap=False` in `autotune_config_overrides`, under which
the search ranks `cute_pdl` by its eager timing as on any other kernel, or
`cute_pdl=False`, which keeps dependent launch out altogether.

### Initial Population Strategies

The initial population strategy determines how the autotuner generates
its starting set of configurations before beginning the search:

- **`from_random`** (default for `"full"`): Generates a random initial
  population behind the seeds and the default configuration, maximizing
  diversity in the search space, and adds what earlier searches of the
  same kernel returned (below).

- **`from_best_available`** (default for `"quick"`; on the CuTe backend
  where the kernel keeps `LFBOTreeSearch` or names another search that
  has an initial population, see
  [Autotuning Effort](#autotuning-effort)): Seeds the initial
  population with the default configuration plus the best configs from
  previous autotuning runs found in the local cache.  When used with the
  `"full"` effort, the remainder of the population budget is filled with
  random configs.  When used with `"quick"`, only the default and cached
  configs are used (no random padding).  This strategy is useful when:

  - You are **iterating on a kernel** and want to warm-start from what
    previously worked rather than searching from scratch.
  - You are **tuning across similar problem sizes** on the same
    hardware — configs that worked for one size are often good starting
    points for another.
  - You want **incremental improvement** over multiple tuning sessions
    without repeating work already done.

  The strategy matches cached configs by hardware, specialization key,
  and structural fingerprint, so it only reuses results that are
  structurally compatible with the current kernel.  If
  `HELION_REMOTE_CACHE_BACKEND` is configured *and* the backend overrides
  the optional `list()` method, remote entries are merged in to fill the
  remaining slots up to `autotune_best_available_max_configs` (default
  20) after the local scan — see [Remote Autotune Cache](#remote-autotune-cache).

Override the default strategy for any effort level with the
`HELION_AUTOTUNER_INITIAL_POPULATION` environment variable:

```bash
# Use from_best_available with the full search budget
export HELION_AUTOTUNE_EFFORT=full
export HELION_AUTOTUNER_INITIAL_POPULATION=from_best_available
```

With `from_random` a search also starts from what earlier searches of the same
kernel left in the local cache. A cache key names more than the kernel: the
kernels that run ahead of it, as `A` in `A; B`, the compiler's seeds and the
CUDA version, for example. When one of these changes, the old result is no
cache hit any more, but the new search times it behind its own first configs,
which stay as they are. The kernel's source, the specialization of its
arguments, the backend and the GPU must be the same. (With
`static_shapes=False`, sizes that are not specialized can differ, so an old
result can be one of another size.) The search must also be able to hold the
config as it was saved, within the limits that you set now: the values of
`hl.register_tunable`, the bounds of `hl.register_block_size`,
`autotune_force_persistent` and the files of `autotune_search_acf`.

This is so in `LFBOTreeSearch`, `LFBOPatternSearch`, `PatternSearch`, the
differential evolution searches and `HeuristicSearch`, which has no such
strategy. In the first three the fastest old result also starts a search path
of its own, beside the `copies` others (not for flash attention on the CuTe
backend, whose paths follow its pipelines).
`HELION_BEST_AVAILABLE_MAX_CONFIGS=0` keeps every search from the cached
configs, also one that starts `from_best_available`, unless it is given a limit
of its own (`helion.from_cache(max_configs=5)`). A forced search
(`HELION_FORCE_AUTOTUNE=1`) and the search of a process group use no old
results of the kernel. But with `from_best_available` they still look for
cached configs, except a forced search for flash attention on the CuTe
backend.

Related settings (see {doc}`api/settings`):

| Setting | Environment Variable | Default | Description |
|---------|---------------------|---------|-------------|
| `autotune_best_available_max_configs` | `HELION_BEST_AVAILABLE_MAX_CONFIGS` | 20 | Maximum cached configs to seed, and maximum old results of the kernel |
| `autotune_best_available_max_cache_scan` | `HELION_BEST_AVAILABLE_MAX_CACHE_SCAN` | 500 | Maximum cache files that `from_best_available` scans |

A backend can decline the random draws that pad the initial population of
an iterative search, under either strategy: the draws behind the seeds, the
refill after a rejected initial config, and the pads of pattern search and
differential evolution behind the best available configs
(`ConfigGenerationExtension.admits_random_initial_flat`; the default admits
every draw). A declined draw is not replaced, so the initial population can
come out smaller than the effort profile asks for. Only the CuTe backend
declines any: for a folded-storage attention kernel that starts from at
least 16 seeds on an attention schedule, it declines the draws that render
the generic lowering, which read 2.6-46 ms per call on a B200 where the
seeds read 25-430 us and so cannot win. A search with an
`autotune_config_filter` keeps every draw: a seed that the filter drops or
rewrites starts no search, and the filter is asked about the seeds only
when they are benchmarked. The fragment default, the
seeds and the compiler-coverage witnesses are not draws and stay; every
candidate of `RandomSearch`, and of the fallback for a search whose seeds all
failed, stays as well.

### Autotune budget

Set ``autotune_budget_seconds`` (or
``HELION_AUTOTUNE_BUDGET_SECONDS``) to cap autotune wall time and
return the best configuration found so far when the budget elapses:

```bash
export HELION_AUTOTUNE_BUDGET_SECONDS=300
```

```python
@helion.kernel(autotune_budget_seconds=300)
def my_kernel(x: torch.Tensor) -> torch.Tensor:
    ...
```

The time that a call waits for another one that searches for the same
inputs is no part of it. The budget is checked between generations and
before each config's
compile (with a precompile pool also before each config's timing;
without one a config is timed right after its compile). Once it is out
nothing further is compiled or timed, except that while no config has
been measured successfully the search still attempts up to three more
candidates of a batch, so a budget that runs out early returns a config
when one of those works; the overrun is bounded by those attempts (and,
with a pool, by the precompile wait of the batch in flight). Where
candidates are timed as their workers finish (CuTe), the config that the
kernel runs with untuned can still wait when the budget of the first
batch is spent, because others compiled sooner: it gets one attempt
then, however long it compiles and past the share below as well, and so
does the search's default. A search that starts from old results of its
kernel ([above](#initial-population-strategies)) times the newest of them
also when the budget is spent, and the others if time is left (for one
shape and without a precompile pool in a share of it, as below). A search that
hands over another batch while none of them worked has three more for it:
`LFBOTreeSearch` goes on from a `from_best_available` population without
random padding, the one it starts from at `"quick"` effort, to
one batch of random configs (not for a kernel with the CuTe flash search
surface), and `HeuristicSearch` from its seeds to the config the kernel
runs with untuned and to one batch of random configs. A multi-shape
search (`Kernel.autotune_multi`) has three for all its batches, a
further batch included, and times each of them (three more where it starts
again at other bindings of the kernel). Backends without
a precompile pool (CuTe) compile and time one config at a time (CuTe
generates and compiles each candidate in forked workers and times it once
its worker is done, so only the module load and the timing are serial),
and each batch of their initial population may take at most half of
what its first config leaves of the search phase (the budget minus the
time kept for the final selection): once a few configs have been timed
and one has succeeded, the measured cost per config decides how many
more are attempted and the rest are skipped, which keeps time for the
search generations on kernels whose code generation is slow. Where
`LFBOTreeSearch` runs, the cut is never below a CuTe flash surface's
structural coverage rows, with which its population starts; the first
batch of `HeuristicSearch`, the default search on CuTe at `"quick"`
effort, holds seed configs and none of those rows
([Autotuning Effort](#autotuning-effort)). A population that fits its
share is evaluated in full. The default is ``None`` (no
budget). While the setting is unset, the CuTe backend (600 seconds) and
the Metal backend (300 seconds) search under a default budget at an
effort below ``"full"``.

## Search Space Analysis

Helion can log a search space analysis after each autotune run (opt-in, disabled by default). This feature helps you understand:

- **Which features are being searched** — Shows enabled/disabled config keys and why (backend constraints, hardware limits, kernel properties)
- **Total search space size** — The exact combinatorial product of all search dimensions' cardinalities (an arbitrary-precision integer that can be very large; reported as ``unknown`` only when a dimension's cardinality can't be determined)
- **Coverage metrics** — How many configs were tested vs. total space
- **Per-feature exploration** — Exactly how many options of each feature were tested (e.g., "pid_type: 2/8 options tested (25.0%)")

The report is also emitted when autotuning fails (for example when no working
config is found and ``NoConfigFound`` is raised): coverage up to the failure is
often exactly what is needed to diagnose it. The saved JSON then carries
``"outcome": "failed"`` and an ``"error_type"`` naming the exception; a
``find_handoff`` early stop is reported as ``"outcome": "handoff"``. With
``"outcome": "left"`` the code of a config gave arguments of the search another binding of
the kernel. The search starts again there, and reports on that one as well (in the same
file, if kernel and shapes have the same key).

Two verbosity levels are available:

- **Summary** (``autotune_log_search_space``) — the end-of-run report shown below.
- **Verbose** (``autotune_log_search_space_verbose``) — additionally logs each restriction *live* at ``INFO`` the moment it is applied during compilation, so you can see *why* the search space shrank as it happens. Enabling verbose implies the summary. Example live lines:

  ```
  Autotuner feature restriction: pid_type='xyz' disabled (data-dependent loop bounds require a persistent kernel ...)
  Autotuner feature restriction: tcgen05 search narrowed to validated configs (matmul kernel with CuTe tcgen05 backend)
  ```

### Example Output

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
    - epilogue_subtile: flash attention search (disabled)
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

### Configuration

Control via environment variables or settings:

```bash
# Enable search space logging (disabled by default)
export HELION_AUTOTUNE_LOG_SEARCH_SPACE=1

# Additionally log each restriction live as it is applied during compilation
# (implies HELION_AUTOTUNE_LOG_SEARCH_SPACE=1). Useful for seeing *why* the
# search space shrank, e.g. which pid_types were disabled and why.
export HELION_AUTOTUNE_LOG_SEARCH_SPACE_VERBOSE=1

# Save analysis to JSON files (also requires HELION_AUTOTUNE_LOG_SEARCH_SPACE=1).
# The kernel name and autotuner cache hash are injected into the filename stem,
# so distinct kernels/shapes write separate files instead of overwriting.
export HELION_AUTOTUNE_LOG_SEARCH_SPACE_PATH=/tmp/analysis.json
# Creates, per kernel/shape:
#   /tmp/analysis.<kernel>.<hash>.json  (search space + exploration report)
```

Best-of-K trials (``autotune_best_of_k > 1``) share one report file per
kernel/shape — the cache hash does not include the per-trial seed — so the last
trial's report is the one kept.

Or via decorator:

```python
@helion.kernel(
    autotune_log_search_space=True,
    autotune_log_search_space_verbose=True,
    autotune_log_search_space_path="/tmp/analysis.json",
)
def my_kernel(x: torch.Tensor) -> torch.Tensor:
    ...
```

### Use Cases

1. **Debugging search quality** — Identify if the search algorithm is getting stuck (e.g., only testing 2 of 8 PID types)
2. **Budget tuning** — Low overall coverage suggests increasing `autotune_budget_seconds`
3. **Backend comparison** — Compare search spaces across different backends or hardware
4. **Constraint validation** — Verify that shape-dependent constraints are working as expected

See :py:mod:`helion.autotuner.search_space_logger` for API details.

## Remote Autotune Cache

Helion ships an ABC, `RemoteCacheBackend`, so the autotune cache can
be backed by any remote store (Redis, S3, HTTP service, shared
filesystem, etc.). Helion does not ship a concrete backend — you
provide the class and point Helion at it.

Useful when:

- **Teams share autotune results across machines** — one developer
  autotunes; the rest get the result without re-running the search.
- **CI/CD warm-starts production deployments** — a nightly tuning job
  populates the remote cache; runtime sees cache hits.
- **Multi-node clusters avoid duplicate autotuning** — every node hits
  the same shared cache instead of independently re-tuning identical
  kernels on identical hardware.

### Setup

Implement `RemoteCacheBackend` somewhere on your import path:

```python
from helion.autotuner.remote_cache import RemoteCacheBackend

class MyBackend(RemoteCacheBackend):
    def get(self, key: str) -> str | None: ...
    def put(self, key: str, data: str) -> None: ...
    # Optional: implement to enable warm-start lookups
    # (from_best_available / helion.from_cache pull from the remote
    # when local matches are below autotune_best_available_max_configs).
    def list(self, max_results: int | None = None): ...
```

Point Helion at it via env vars:

```bash
# Required: load the backend class.
export HELION_REMOTE_CACHE_BACKEND=mypackage.cache.MyBackend

# Optional: also write the winning config back to the remote on every
# autotune. Without this, the remote is read-only from this machine
# (warm-start still works, exact-match still hits).
export HELION_AUTOTUNE_CACHE=RemoteAutotuneCache
```

### Two layers

The two env vars are independent and address different needs:

| Goal | Env vars needed |
|------|------------------|
| Exact-match cache (skip autotuning when a previous run produced a config) | `HELION_REMOTE_CACHE_BACKEND` + `HELION_AUTOTUNE_CACHE=RemoteAutotuneCache` |
| Warm-start from remote (seed initial population from prior runs) | `HELION_REMOTE_CACHE_BACKEND` + a backend that overrides `list()` |
| Both | All of the above |

### Behavior

`RemoteAutotuneCache` is **read-through / write-through**: reads
consult the remote first and materialize hits locally; writes go to
both local disk and the remote.  Local disk remains the source of
truth on this machine, so a remote outage degrades gracefully — local
cached configs still serve hits, and `put` failures only log a warning
(the local write still succeeds).

Warm-start scans local first; if there are fewer than
`autotune_best_available_max_configs` compatible entries, it merges
remote entries (deduplicated against local) to fill the remainder.
Both sides apply the same filtering (hardware, specialization key,
`config_spec_hash`).

`StrictRemoteAutotuneCache` exists for users who want the strict key
semantics (invalidate on Helion/PyTorch/Triton source changes) — same
read-through / write-through behavior.

See {py:class}`~helion.autotuner.remote_cache.RemoteCacheBackend` for
the ABC and {py:class}`~helion.autotuner.remote_cache.RemoteAutotuneCache`
for the wrapper class.

## Deploy a Single Config

If one configuration wins for every production call, bake it into the decorator:

```python
best = helion.Config.load("configs/my_kernel.json")

@helion.kernel(config=best)
def my_kernel(x, y):
    ...
```

The supplied `config` applies to **all** argument shapes, dtypes, and
devices that hit this kernel. This is ideal for workloads with a single
critical path or when you manage routing externally. `helion.Config.save`
/ `load` make it easy to copy configs between machines; details live
in {doc}`api/config`.  One can also copy and paste the config from the
autotuner output.


## Deploy Multiple Configs

When you expect variability, supply a small list of candidates:

```python
candidate_configs = [
    helion.Config.load("configs/my_kernel_small.json"),
    helion.Config.load("configs/my_kernel_large.json"),
]

@helion.kernel(configs=candidate_configs, static_shapes=True)
def my_kernel(x, y):
    ...
```

Helion performs a lightweight benchmark (similar to Triton’s autotune)
the first time each specialization key is seen, running each provided
config and selecting the fastest.

A key detail here is controlling the specialization key, which
determines when to re-benchmark. Options include:

- **Default (`static_shapes=True`):** Helion shape-specializes on the exact
  shape/stride signature, rerunning the selection whenever those shapes
  differ. This delivers the best per-shape performance but requires all calls
  to match the example shapes exactly.

- **`static_shapes=False`:** switch to bucketed dynamic shapes. Helion
  reuses results as long as tensor dtypes and device types stay constant.
  A change of dimension bucket `{0, 1, ≥2}` triggers a new selection.
  Helion checks the argument pytree and unregistered dataclass fields.
  It regenerates code with 64-bit indexing when a tensor's element count,
  a dimension or the offset from the first to the last element of a strided
  view exceeds ``2**31 - 1``. Pallas checks sizes
  alone because its launcher makes inputs contiguous. It does not see a
  tensor that the kernel creates. Use this
  mode when you need one compiled kernel to handle many input sizes, and pin
  ``@helion.kernel(..., index_dtype=torch.int64)`` if large tensors are the norm
  so you avoid an extra specialization boundary.

- **Custom keys:** pass `key=` to add a hashable value to the specialization
  key. Calls with different values trigger separate selections.

As an example, you could trigger re-tuning with power-of-two bucketing:

```python
@helion.kernel(
    configs=candidate_configs,
    key=lambda x, y: helion.next_power_of_2(x.numel()),
    static_shapes=False,
)
def my_kernel(x, y):
    ...
```

Helion passes kernel arguments to `key` positionally. If you omit trailing
defaults, the callback may run several times during binding and dispatch,
both with the arguments you supplied and with all defaults filled in. Use
a callback that gives a consistent answer on repeated calls. Once Helion observes
different results for these two forms, subsequent lookups for that number of
supplied arguments include the defaults until you call `kernel.reset()`.
A bind may still check both forms when a function default's code changes.

Give the callback the same defaults as the kernel so both forms agree.
For example, `scale(x)` can call `scale_key(x)` or `scale_key(x, 1.0)`.
Both return the same custom key as an explicit `scale(x, 1.0)` call.

```python
def scale_key(x, factor=1.0):
    return helion.next_power_of_2(x.numel()), factor

@helion.kernel(configs=candidate_configs, key=scale_key, static_shapes=False)
def scale(x, factor=1.0):
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * factor
    return out

# Given an input vector x, this call omits factor.
y = scale(x)
```

See {doc}`api/kernel` for the full decorator reference.

## Selective Shape Specialization

The `static_shapes` setting is all-or-nothing: either every dimension is
specialized (`static_shapes=True`) or dimensions are bucketed dynamically
(`static_shapes=False`). Sometimes you want finer control - specializing
only specific dimensions while keeping others dynamic.

Helion provides two APIs for selective shape specialization:

| API | Location | Effect |
|-----|----------|--------|
| `hl.specialize()` | Inside kernel | Dimension always specialized for all calls |
| `torch._dynamo.mark_static()` | Outside kernel | Dimension specialized only for marked tensors |

### `hl.specialize()` - Internal Specialization

Use {func}`~helion.language.specialize` inside the kernel to make specific
dimensions compile-time constants. This applies to **every call** to the kernel:

```python
import torch
import helion
import helion.language as hl

@helion.kernel(static_shapes=False)
def rms_norm_fwd(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    m, n = x.size()
    hl.specialize(n)  # hidden dimension becomes a compile-time constant
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        x_tile = x[tile_m, :].to(torch.float32)
        x_squared = x_tile * x_tile
        mean_x_squared = torch.mean(x_squared, dim=-1)
        inv_rms = torch.rsqrt(mean_x_squared + eps)
        normalized = x_tile * inv_rms[:, None]
        out[tile_m, :] = (normalized * weight[:].to(torch.float32)).to(out.dtype)
    return out

# Every call specializes on n - different hidden sizes = different cache entries
weight_4096 = torch.randn([4096], device="cuda")
weight_2048 = torch.randn([2048], device="cuda")
result1 = rms_norm_fwd(torch.randn([2048, 4096], device="cuda"), weight_4096)  # compiles for n=4096
result2 = rms_norm_fwd(torch.randn([1024, 4096], device="cuda"), weight_4096)  # reuses n=4096
result3 = rms_norm_fwd(torch.randn([2048, 2048], device="cuda"), weight_2048)  # compiles for n=2048
```

Use `hl.specialize()` when a dimension is performance-critical and you want
it specialized regardless of how the kernel is called.

Tensor strides can be specialized in the same way, for example
`row_stride = hl.specialize(x.stride(0))`. The stride is inlined in generated
code and included in the kernel cache key, so inputs with different layouts
compile separate variants.

### `torch._dynamo.mark_static()` - External Specialization

Use `torch._dynamo.mark_static()` **before** calling the kernel to specialize
dimensions on specific tensors. This is useful when you want the **same kernel**
to serve both dynamic and specialized code paths:

```python
@helion.kernel(static_shapes=False)
def matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    k2, n = y.size()
    out = torch.empty([m, n], device=x.device, dtype=x.dtype)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out

# Dynamic call - all dimensions remain symbolic
x_dyn = torch.randn([m, k], device="cuda", dtype=torch.float16)
y_dyn = torch.randn([k, n], device="cuda", dtype=torch.float16)
result = matmul(x_dyn, y_dyn)

# Specialized call - mark specific dimensions as compile-time constants
x_opt = torch.randn([64, 128], device="cuda", dtype=torch.float16)
y_opt = torch.randn([128, 56], device="cuda", dtype=torch.float16)
torch._dynamo.mark_static(x_opt, [0, -1])  # specialize dims 0 and -1 (M and K)
torch._dynamo.mark_static(y_opt, 1)        # specialize dim 1 (N)
result = matmul(x_opt, y_opt)  # generates code with 64, 128, 56 as constants
```

This pattern enables a **single kernel definition** to serve both:
- Fully dynamic fallback paths (for rare edge-case shapes)
- Optimized hot paths (with shape constants baked into generated code)

### Combining Both APIs

The two APIs form a **union** - you can use `hl.specialize()` for dimensions
that should always be specialized, and `mark_static()` for additional
per-call specialization:

```python
@helion.kernel(static_shapes=False)
def fn(x: torch.Tensor) -> torch.Tensor:
    hl.specialize(x.size(0))  # dim 0 always specialized (internal)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] * 2
    return out

# mark_static on dim 1 combines with hl.specialize on dim 0
x = torch.randn([320, 640], device="cuda")
torch._dynamo.mark_static(x, -1)  # specialize dim 1 (external)
result = fn(x)  # both 320 and 640 become constants
```

### Cache Behavior

Each unique combination of specialized dimension values creates a separate
cache entry:
- Unspecialized calls share one dynamic cache entry
- Calls with `mark_static()` create entries keyed by the specialized values
- Different specialized values (e.g., `[64, 128]` vs `[48, 96]`) create separate entries

## Advanced Manual Deployment

Some teams prefer to skip all runtime selection, using Helion only as
an ahead-of-time compiler.  For this use case we provide `Kernel.bind`
and `BoundKernel.compile_config`, enabling wrapper patterns that let
you implement bespoke routing logic.  For example, to route based on
input size:

```python
bound = my_kernel.bind(example_inputs)

small_cfg = helion.Config.load("configs/my_kernel_small.json")
large_cfg = helion.Config.load("configs/my_kernel_large.json")

small_run = bound.compile_config(small_cfg)  # Returns a callable
large_run = bound.compile_config(large_cfg)

def routed_my_kernel(x, y):
    runner = small_run if x.numel() <= 2**16 else large_run
    return runner(x, y)
```

`Kernel.bind` produces a `BoundKernel` tied to sample
input types. You can pre-compile as many configs as you need using
`BoundKernel.compile_config`.  **Warning:** `kernel.bind()` specializes,
and the result will only work with the same input types you passed.

The callable returned by `compile_config` does not rebind its arguments. Manual
routing must preserve all specialization facts, including storage-disjointness
predicates when the compiler reorders input loads around output stores. Call the
`Kernel` or configured `BoundKernel` when these relationships can change: their
dispatch guards select a separately compiled binding for overlapping inputs.
That binding has a config of its own: a `set_config` on the `BoundKernel` that
was called does not reach it, and its first call selects a config as any first
call of a binding does, which can be an autotune search. Configure it as well
(`kernel.bind(overlapping_inputs).set_config(...)`) where the search must not run.

- With `static_shapes=True` (default) the bound kernel only works for the
exact shape/stride signature of the example inputs.  The generated code
has shapes baked in, which often provides a performance boost.

- With `static_shapes=False` it will specialize on the input dtypes,
  device types, and whether each dynamic dimension falls into the 0, 1,
  or ≥2 bucket.  Python types are also specialized.  For dimensions that
  can vary across those buckets, supply representative inputs ≥2 to avoid
  excessive specialization.  Just like the autotuning flow above, Helion
  records whether any tensor crosses the int32 indexing limit when
  `static_shapes=False`; explicitly set `index_dtype=torch.int64` if your
  deployment commonly exceeds that threshold to avoid recompilation.

If you need to support multiple input types, bind multiple times with
representative inputs.

Alternatively, export source for the selected backend with
`bound.to_code(small_cfg, options=helion.OutputCodeOptions(allow_helion_deps=False))`
to remove Helion from the serving environment. The exported module still
needs PyTorch and that backend's runtime dependencies. Supported export paths
and specialization constraints are described in
{ref}`standalone-export`.

## Ahead-of-Time (AOT) Heuristic Tuning

A dynamic standalone export checks the index width of its inputs. An empty
tensor can still contribute a live launch dimension: for example, `(7, 0)`
and `(2**31 + 7, 0)` may need different index widths. A non-structural
export raises `ValueError` before launch if the inputs need a wider index
than its one compiled binding; a wide binding can still serve narrower inputs.
CuTe structural exports require a matching binding for each width class.
Regenerate the file from the additional binding to enable that width. Use one configured
`index_dtype` per output file. Keep each structural file with the source and
heuristic model that produced its variants; use a new output location or
clear the AOT cache to intentionally start a replacement file.

An ordinary dynamic export also checks the values of `hl.constexpr`
arguments against the values used at compile time. A Python `range`, for
example, can be used in a Helion kernel but cannot be saved in this
dispatch key. Export raises `InvalidAPIUsage` naming the argument and
leaves an existing artifact in place.

A dynamic standalone heuristic choosing among several configurations applies the same
custom key and flattens its results just as runtime AOT does. Use a named,
source-defined key with portable captures. Export rejects unsupported keys
(such as lambdas) before replacing the file. A dynamic artifact also requires
one custom key, including its captured values, across its variants. Write to
a different file or clear the AOT cache to change that key. Runtime AOT still
accepts opaque callables.

Helion's standard autotuning runs at the first call to a kernel and tunes
for the *exact* arguments seen.  That is great for development, but it
forces every cold-start invocation to pay a long tuning cost, and it does
not help when a deployed kernel needs to serve many different input shapes
without retuning each one.

The **AOT autotuning workflow** addresses both problems.  Offline, you
sweep a kernel over a representative shape set, tune each shape, then
distill the (shape → best-config) table into a small **decision-tree
heuristic**.  At runtime, the heuristic picks a tuned config for the
caller's shape in microseconds — no autotuner involved.  The pretuned
kernels under [`pretuned_kernels/`](https://github.com/pytorch/helion/tree/main/pretuned_kernels)
ship pretuned heuristic files that demonstrate this end-to-end.
To publish a kernel together with its heuristic files on the Hugging Face
Kernel Hub, see {doc}`hf_kernels`.

### When to use AOT

- You ship Helion in a service or library that handles a wide range of
  input shapes (e.g., variable token counts in an LLM serving stack,
  variable matmul dimensions).
- You want zero-cost (or near-zero-cost) per-shape config selection at
  runtime — neither full autotuning nor a small benchmark sweep.
- You can identify a representative shape sweep at offline tuning time.
  AOT generalizes by *interpolating* the decision tree over input
  features (shape sizes, dtype, etc.); shapes outside the tuned regime
  may still pick a reasonable config but are not guaranteed optimal.

### Quick start: decorate a kernel for AOT

Use {py:func}`helion.aot_kernel` instead of
{py:func}`helion.kernel`.  The decorator wires the kernel into an
{py:class}`~helion.autotuner.aot_cache.AOTAutotuneCache`, which is what
loads the generated heuristic at runtime:

```python
import torch
import helion
import helion.language as hl


@helion.aot_kernel()
def vector_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y[tile]
    return out
```

Until you generate a heuristic, calling `vector_add` falls back to the
default Helion config and prints a one-time warning telling you to run the
AOT runner.

The decorator accepts a few extras:

- `batched=...` marks tensor dimensions whose size does not affect the
  optimal config (e.g., the batch dimension of an attention kernel), so
  the heuristic key ignores them and config selection generalizes
  across batch sizes.
- `key=fn` lets you supply a custom feature extractor when the default
  shape-feature extraction is not what you want (for example, deriving
  `(M, N, K)` from a custom argument layout).
- `collect_fn` / `measure_fn` define the input sweeps the offline
  workflow uses for each phase, so the workflow can run end-to-end from
  a single benchmark invocation.

See [`examples/aot_example.py`](https://github.com/pytorch/helion/blob/main/examples/aot_example.py)
for runnable demonstrations of each option, and
[`helion/autotuner/aot_kernel.py`](https://github.com/pytorch/helion/blob/main/helion/autotuner/aot_kernel.py)
for the full decorator reference.

### Offline workflow: collect → measure → evaluate

The AOT runner orchestrates a three-phase workflow over a benchmark
script that exercises the kernel across the shapes you care about:

```bash
python -m helion.autotuner.aot_runner -- python my_benchmark.py
```

`my_benchmark.py` is *your* script — it imports the kernel and calls it
on every shape in the sweep.  The runner re-invokes the script three
times with different `HELION_AOT_MODE` settings:

1. **`collect`** — for each unique shape, autotune the kernel from
   scratch and record `(kernel, shape, config, timing)` triples in
   `tuned_configs_<hardware_id>.json`.
2. **`measure`** — replay the benchmark on every shape with the
   collected configs admitted by the current policy and record the timings
   in `measurements_<hardware_id>.csv`.  This step is what lets the
   heuristic generator pick a small config subset that performs well
   *across all shapes*, not just on the shape it was originally tuned
   for.
3. **`evaluate`** — first the runner's `build` step, which runs no
   benchmark, fits a decision tree over the measurement matrix and
   emits the heuristic file (see *Generated artifacts* below for the
   layout).  Each tree leaf names a config index, and the companion
   list of configs is the output of subset selection from the measure
   phase.  The runner then scores the heuristic against the
   measurements and runs the benchmark once more, with
   `HELION_AOT_MODE=evaluate`.

Useful runner flags (run `python -m helion.autotuner.aot_runner --help`
for the full list):

- `--kernel <name>` — restrict the workflow to specific kernels.
- `--output-dir <dir>` — where to drop `tuned_configs_*.json`,
  `measurements_*.csv`, and per-phase logs.
- `--threshold` / `--max-configs` — performance target for subset
  selection; trade off heuristic size vs. how close every shape gets to
  its individually-tuned best config (default: at most 10x slowdown
  vs. best, no more than 10 configs).

You can also run any phase manually if you only need one:

```bash
HELION_AOT_MODE=collect HELION_AOT_DATA_DIR=./aot_data python my_benchmark.py
HELION_AOT_MODE=measure HELION_AOT_DATA_DIR=./aot_data python my_benchmark.py
# ...then call the heuristic generator directly via aot_runner.
```

### Generated artifacts

The runner emits two kinds of output: per-run *data files* (collected
configs, raw measurements, logs) under the data directory, and the
*heuristic file* itself, which lands next to the kernel source so the
AOT cache can find it at runtime.

```
.helion_aot/                                 # default --output-dir
└── 20260505_120000_ab12cd/                  # one subdir per runner invocation
    ├── logs/
    │   ├── collect_<hardware_id>.log        # stdout/stderr of the collect phase
    │   └── measure_<hardware_id>.log        # stdout/stderr of the measure phase
    ├── tuned_configs_<hardware_id>.json     # collect output: best config per shape
    ├── measurements_<hardware_id>.csv       # measure output: timing matrix
    ├── heuristic_<kernel>.py                # build output: per-kernel copy, the lookup's last resort
    └── heuristic_summary_<hardware_id>.json # build output: subset-selection report

<your kernel source dir>/
├── my_kernel.py                             # kernel source
└── _helion_aot_my_kernel_<device>_<cc>.py   # generated heuristic (commit this)
```

`<hardware_id>` is `<device_kind>_<sanitized_device_name>_<runtime_version>`
(e.g. `cuda_NVIDIA_B200_13.1`).  `<device>_<cc>` is the device kind and
compute capability used for runtime lookup (e.g. `cuda_sm100`,
`rocm_gfx950`).

Only the heuristic file is meant to be checked in — it is the entire
runtime artifact.  Everything under the data directory is disposable
per-run state used to build the heuristic.  That includes the per-kernel
copy `heuristic_<kernel>.py`: it is what the runner's evaluate phase
scores against the measurements, and what a benchmark run with
`HELION_AOT_DATA_DIR` naming the run directory falls back to when no
heuristic is found in `$HELION_HEURISTIC_DIR` or next to the kernel's
source (see *Runtime lookup* below).

### Heuristic file format

The generated heuristic file is plain Python — no JSON, no pickled
objects.  For a kernel `foo` it exposes two top-level functions:

```python
def key_foo(*args) -> int:
    """Decision-tree-derived config index for the given args."""
    ...

def autotune_foo(*args) -> dict:
    """Return the config dict for the given args."""
    _C = [
        {"block_sizes": [...], "num_warps": ...},  # config 0
        {"block_sizes": [...], "num_warps": ...},  # config 1
        # ...
    ]
    return _C[key_foo(*args)]
```

In evaluate mode, `key_foo` contributes to the kernel's specialization
key. Calls with the same specialization can reuse a bound kernel and its
compiled code. When `AOTAutotuneCache` needs a config, it runs the
selector from the cached Python module. Equal shapes can select different
configs, for example when the model uses tensor strides.

Because the file is plain Python, it is easy to inspect, hand-edit, or
regenerate.  Helion ignores `_helion_aot_*.py` for ruff and pyrefly so
they do not need to follow the project's lint rules.

When `torch.compile` captures a call, Helion pins the selected model bytes
or the absence of a model. Delayed lowering uses that snapshot. The graph
key includes the model digest and the fingerprint of a user-supplied `key=`.
In evaluate mode, Helion keeps the directory settings in the graph key
when a user key or model code could call a helper that reads them.
Without a user key, a missing model or a simple constant selector can move
between directories with the same graph key. Keep external inputs stable
through lowering. A user key with changed Python state runs on a private
copy of its captured state, as described in {doc}`api/settings`.
Compile mode also tracks the export location.
An existing compiled function keeps its selection. To pick up an edited
model, start a new process. Inductor can keep its cache.

### Runtime lookup and compute-capability fallback

At kernel-call time, `AOTAutotuneCache` and, in evaluate mode, the key
function of an `aot_kernel` look for a heuristic file in this order, so
a kernel's cache key and its config come from one file:

1. `$HELION_HEURISTIC_DIR` if set (useful for A/B-comparing heuristics
   generated under different conditions).
2. `_helion_aot_<kernel>_<device_kind>_<compute_capability>.py` next
   to the kernel's source file.
3. The same filename but with older compatible compute capabilities
   within the same device family — e.g. on `sm120`, Helion tries
   `sm120`, `sm100`, `sm90`, ... in order.  A single tuned heuristic
   can therefore serve multiple GPU generations with the same ISA.
4. `heuristic_<kernel>.py` in the AOT data directory:
   `$HELION_AOT_DATA_DIR`, by default `.helion_aot` under the working
   directory.  The runner writes this file into its run directory, a
   subdirectory of `--output-dir`, so a deployment finds it only when
   `HELION_AOT_DATA_DIR` names that directory.  Like every heuristic
   file it is Python that Helion executes, and by default it is found
   under the working directory of the process.  Its name carries no
   device or compute capability, so keep it to the hardware it was
   tuned on.

An `aot_kernel` uses the device of the call's arguments to choose a
heuristic. It remembers the AOT mode of its first call and reads the key
function once per hardware ID and compute capability. In evaluate mode
it keeps the bytes of a plain model together with that key. Two GPUs of the
same model share the file even if `HELION_AOT_DATA_DIR` or the working
directory changes between calls. Distinct hardware targets keep separate
bindings even when their selectors return the same config index.
A kernel with a CuTe structural policy keeps its key function in the
same way but looks up its model file for each binding.

Collection and measurement produce a run for the hardware of the first
visible GPU. Use the same type of GPU for every benchmark and every
input yielded by `collect_fn` or `measure_fn` in that run. Helion rejects
inputs targeting other GPU types in these modes. For a mixed CUDA host,
launch the runner separately for each target, setting
`CUDA_VISIBLE_DEVICES` before starting the runner. For example, setting
`CUDA_VISIBLE_DEVICES=1` makes physical GPU 1 the run's visible GPU 0.

If no file is found, the cache falls back to the kernel's default
config and prints a one-time warning naming the AOT runner.

A hand-written table for a static kernel without a structural policy
can return `None` for an input it has no entry for. Helion runs the
default configuration without the missing-file warning. In compile
mode that input adds no standalone variant.

### Pretuning a kernel for new hardware

A heuristic file is specific to one device kind + compute capability —
to add support for a new GPU, generate a fresh heuristic on that
hardware and commit it alongside any existing files.  The recipe works
for any GPU; the device-kind / compute-capability suffix is whatever
{py:class}`~helion._hardware.HardwareInfo` reports for the
target.

#### Step-by-step

1. **Get on the target GPU.**  The runner detects the device with
   `torch.cuda.get_device_capability()` (or the ROCm / XPU equivalent)
   and bakes that into the emitted filename, so this must run on the
   actual hardware you are targeting — not the laptop you happen to
   be editing on.

2. **Confirm the kernel uses `@helion.aot_kernel(...)`**
   (see *Quick start* above).

3. **Run the AOT workflow.**  Point the runner at any benchmark script
   that exercises the kernel across the shape sweep you want covered:

   ```bash
   # Tutorial example: tune layer_norm on the current GPU.
   python -m helion.autotuner.aot_runner -- python pretuned_kernels/layer_norm/layer_norm.py

   # User-authored kernel: same pattern.
   python -m helion.autotuner.aot_runner -- python my_benchmark.py
   ```

   The three phases run back-to-back.  Plan for a long wall-clock —
   `collect` runs full autotuning on every distinct shape, which is
   typically 5–15 minutes per shape on a recent GPU.

4. **Locate the emitted heuristic file.**  See *Generated artifacts* —
   the heuristic file lands next to the kernel source (e.g.
   `pretuned_kernels/layer_norm/_helion_aot_layer_norm_cuda_sm90.py`); the
   data dir holds disposable intermediates.

5. **Commit the heuristic file.**  Keep the existing pretuned files
   for other compute capabilities — the runtime picks the right one
   per GPU.

6. **Verify.**  Re-run the benchmark on the target GPU; the
   `[0s] Found cached config for <kernel>, skipping autotuning.` line
   in the output confirms the new heuristic is being used.

#### Adding shapes to the sweep

If you add new shapes to the kernel's benchmark, regenerate the
heuristic the same way — Helion does not extrapolate cleanly outside
the shapes used during `collect`/`measure`.  Tuning on a sweep that
covers the small / medium / large regimes you expect at serving time
gives the decision tree the leverage it needs to generalize within
those bounds.
