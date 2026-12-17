# Autotune search study (CuTe backend)

Tooling for one question: how few configs does a search have to time to find
what the full autotuner finds? It records what the existing tuners do on a
corpus of kernels, sweeps every knob around tuned configs, derives a search
policy from those sweeps, and compares budgeted searches with the tuners:
the prototype `StagedSearch` of this directory and Helion's
`HeuristicSearch`, whose CuTe policy
(`helion/_compiler/cute/autotune/heuristic_search_policy.py`) is generated
here.

The searches run checkouts that nothing edits (`--worktree`; a job names its
own, so arms of one run can compare two versions of Helion) under
`instrument.py`, which loads the study's search classes as a plugin. Results
go to a run directory outside version control.

## Scripts

- `collect.py`: the job queue. `plan` appends jobs (one cold autotune of one
  benchmark target under one arm) to `RUN/jobs.jsonl`; `run` is one runner per
  GPU (start it under `scripts/gpu_board.py run --gpus N -- ...`); `status`
  summarizes. `RUN/control.json` redirects runners between jobs (per GPU:
  `arms` in priority order, `targets` as job-name prefixes in the order the
  runner takes them, `stop`). Corpora: `bb` (the better-benchmark ports),
  `examples` (the example catalogue, every Helion kernel of a module through
  `run_example.py`), `matmul` (the shapes of `cute_autotune_sweep.py`),
  `attngym` (the attention-gym variants), `attnbwd` (the attention backward
  variants) and `bbverify`. A job that exits cleanly counts as finished,
  except that an attention job also needs a passing verdict in its result
  line (those harnesses catch a failed tune and exit 0). The analysis reads
  finished jobs only: a failed one can hold readings of a config that
  failed validation (`dataset.load_run(..., failed=True)` loads them).
- `instrument.py`: runs a script with every search described on disk
  (`space-<n>.json`: flat coordinates, default, compiler seeds;
  `result-<n>.json`: metrics, selected config) next to Helion's own
  `search.trace.jsonl`, which has every timed config.
- `study_search.py`: the plugin. `OATSearch` times every single-coordinate
  change of given base configs. `StagedSearch` is the budgeted prototype:
  seeds (most different first), the policy's moves, a walk of the remaining
  knobs, branches into other structures, random restarts with what is left.
- `compare_search.py`: a plugin. `CompareSearch` times the configs several
  arms selected for a kernel, the compiler's seeds and the untuned config in
  one process and reads them again, interleaved. `compare_report.py`
  tabulates those jobs by corpus.
- `make_plans.py`: the per-job inputs of those classes (`oat`: bases;
  `staged`: reference configs and a policy; `compare`: each arm's selected
  config; `freeze`: policies derived once, per fold and from all kernels).
- `policy.py`: derives a policy from the sweeps (move order by average gain
  per attempt, knobs to walk early, knobs to leave alone, structure knobs to
  branch on, bundles). `policy_module.py POLICY.json` prints Helion's CuTe
  policy module from one. It also reads what the sweeps do not derive and
  `HeuristicSearch` alone has: a move's `together` (more switches set in the
  same config), its `keep` (the config stays unless it reads slower), its
  `below_us` (the incumbent's duration below which it is tried),
  `lead_moves` (the moves a search tries ahead of the others, and ahead of
  the loop geometry where it starts from no seed: the kernel has none, or
  none of them compiled and ran), `burst_moves` (the moves of a search that
  times bursts of back-to-back calls, which go ahead of its lead moves) and
  `sequence_moves` (those of a search that reads its candidates from the
  trace behind the kernels that run before them in a sequence).
  `StagedSearch` takes such a move as a change of its own key and no lead,
  burst or sequence moves. A step that a policy says to take once (`follow`
  false, which `StagedSearch` honours: a step is otherwise repeated while it
  helps) is one the module's move does not repeat either. The module's
  docstring says of the lead moves and of the burst moves what the policy
  says: each move's bound and its
  `measured` text and, ahead of the lead moves, the policy's
  `lead_moves_measured`, so those numbers are held in the policy file alone.
- `dataset.py`, `analyze.py`: load a run and tabulate it (`convergence`,
  `oat`, `knobs`, `staged`, `compare`, `verify`, `phases`).
- `verify_port.py`: times a better-benchmark port under several autotune
  records with `better_benchmark/bench.py`, in alternating rounds.
- `provenance.py`: a plugin that records which compiler heuristic plants
  which seed (for jobs whose timings are not used).
- `policies/`: policies derived on a B200 (2026-11-29).
  `b200-bb29-budget10.json` and `b200-bb29-budget100.json` are single
  policies from the first 29 better-benchmark ports, for budgets of 10 and
  100 timed configs. They are not `freeze` output, which
  `make_plans.py staged --frozen-policies` expects: a `StagedSearch` job
  reads one through `--arm-env AUTOTUNE_STUDY_POLICY=<file>`.
  `b200-bb33-budget100.json` is `freeze` output from 33 ports (a policy per
  fold and one from all of them). `b200-bb33-budget100-round5.json` is its
  policy from all of them with moves that were measured in ten-config
  searches instead of derived from the sweeps (its `changes` list them, each
  such move says what was `measured`). `b200-fullset-round7.json` is that
  policy with `lead_moves`, measured in the configs that 100-config searches
  of 842 kernels of the whole benchmark set timed, and a wider bound of the
  burst move, measured in pairs of configs that searches timing bursts
  timed (its `changes` list them, each such move says what was `measured`):
  the one Helion's CuTe policy module is generated from. Its `changes` also
  say why `flatten_loops` is not a lead move, and what it would be as one.
  The three derived ones come from sweeps whose records did not
  yet name a base's other labels (`aliases`): a kernel whose tuned config is
  its best seed has no `best_seed` rows there, so their gains are over the
  kernels where the two differ.

## A run, end to end

```bash
RUN=artifacts/<name>/main; WT=../helion-<frozen worktree>; S=benchmarks/cute/autotune_study
python $S/collect.py plan --run-dir $RUN --worktree $WT --arm lfbo-full --corpus bb --shuffle
scripts/gpu_board.py run --gpus 0 --purpose "..." -- \
    python $S/collect.py run --run-dir $RUN --worktree $WT --gpu 0 --wait &
# sweeps around what the tuner found
python $S/make_plans.py oat --run-dir $RUN --from-arm lfbo-full
python $S/collect.py plan --run-dir $RUN --worktree $WT --arm oat --corpus bb \
    --after lfbo-full --arm-env HELION_AUTOTUNER=OATSearch \
    --arm-env "AUTOTUNE_STUDY_PLAN={run}/plans/oat/{target}.json" --plugin $S/study_search.py
python $S/analyze.py knobs --run-dir $RUN
# the budgeted search, each kernel under a policy derived without its fold
python $S/make_plans.py staged --run-dir $RUN --name staged-100 --policy-budget 100
python $S/collect.py plan --run-dir $RUN --worktree $WT --arm staged-100 --corpus bb \
    --after lfbo-full --arm-env HELION_AUTOTUNER=StagedSearch \
    --arm-env "AUTOTUNE_STUDY_PLAN={run}/plans/staged-100/{target}.json" \
    --arm-env AUTOTUNE_STUDY_BUDGET=100 --plugin $S/study_search.py
python $S/analyze.py compare --run-dir $RUN --arm staged-100
```

Helion's CuTe policy module, from the sweeps of a run:

```bash
python $S/make_plans.py freeze --run-dir $RUN --budget 100 --out $S/policies/<name>.json
python $S/policy_module.py $S/policies/<name>.json --source "<what it was derived from>" \
    > helion/_compiler/cute/autotune/heuristic_search_policy.py
./lint.sh helion/_compiler/cute/autotune/heuristic_search_policy.py
```

`--source` becomes the "This one:" sentence of the module's docstring and has
to name the policy file; `test/test_cute_heuristic_search_policy.py` reads it
back from there and checks that the module is what the generator prints from
that file with it. Point the test's `POLICY_FILE` at a new file.

`HeuristicSearch` against the tuners (`--worktree` a checkout that has it):

```bash
python $S/collect.py plan --run-dir $RUN --worktree $WT --arm HS100 --corpus bb \
    --arm-env HELION_AUTOTUNER=HeuristicSearch --arm-env HELION_AUTOTUNE_EFFORT=full
python $S/make_plans.py compare --run-dir $RUN --name cmp --arm full=lfbo-full --arm HS100=HS100
python $S/collect.py plan --run-dir $RUN --worktree $WT --arm cmp --corpus bb \
    --with-plan $RUN/plans/cmp --arm-env HELION_AUTOTUNER=CompareSearch \
    --arm-env "AUTOTUNE_STUDY_PLAN={run}/plans/cmp/{target}.json" --plugin $S/compare_search.py
python $S/compare_report.py --run-dir $RUN --arm cmp --reference full
```

Run planned jobs from a copy of this directory that nothing edits: a job's
command names the scripts by path.

## Reading the timings

- A search's first reading of a config and its later re-readings are not on
  one scale (`dataset.Search.regime_factors`): above about 64 us the
  interleaved re-timing reads the same config 9-18% slower than its candidate
  window, by a factor that varies from config to config. The tables calibrate
  per search; `StagedSearch` decides every step on interleaved re-readings of
  candidate and incumbent, never on candidate readings.
- Two arms' picks are compared in one process, re-read together: the
  prototype times the tuner's pick in its own search, `CompareSearch` times
  every arm's pick in a job of its own. Better-benchmark ports are also
  checked in the benchmark harness (`verify_port.py`).
- Many configs generate the code of a config already timed (a third of the
  full tuner's proposals). Such a config costs no timing and is not counted
  against a budget.
