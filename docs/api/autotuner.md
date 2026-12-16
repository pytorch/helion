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

{py:class}`~helion.autotuner.surrogate_pattern_search.LFBOTreeSearch` is the default autotuner.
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
first for the kernel, then the others, most different first), then the single changes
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
user's, or when none of them compiled and ran. Nothing chose the loop geometry of the
config such a search starts from (the default config, or the config the kernel runs
with untuned), so it goes through that geometry before its other changes, which can
take a budget of 10 configs whole, with the lead moves ahead of it. A seed that ran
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
batch kept one, as when every config gives a wrong result. Under a process group the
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
shows in it. Such a search tries these changes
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

`autotune_max_generations`, which caps the generations of the other searches, asks
this one to run until it converges instead of timing a fixed number of configs. Its
generation is a window of 40 timed configs, first of its seeds and then of the stages
after them, and it goes on for as long as a generation makes the best config 2% faster
(the best config before and after it are timed together), at most as many generations
as the setting says. Two generations of seeds are always timed where the cap allows,
which is every seed of most kernels; the seeds of a kernel with more wait, like those a
fixed budget leaves out, for what the stages leave. `autotune_budget_seconds` bounds
every mode. Another fixed budget is the search's `max_trials` argument.

```{eval-rst}
.. automodule:: helion.autotuner.heuristic_search
   :members: HeuristicSearch

.. automodule:: helion.autotuner.heuristic_policy
   :members: HeuristicMove, HeuristicPolicy, LoopAxis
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
