---
name: cute-hillclimb
description: Optimize a Helion kernel, or a corpus of kernels, under HELION_BACKEND=cute through general compiler and autotuner changes. Verify against the fastest baseline, publish successful public kernels with their tuned configs, and check for regressions in earlier kernels.
hooks:
  Stop:
    - hooks:
        - type: command
          # Does nothing when the session's project directory holds no such checker.
          command: 'f="$CLAUDE_PROJECT_DIR/.claude/skills/cute-hillclimb/scripts/check_goal.py"; [ ! -f "$f" ] || python3 "$f" --gate'
---

Your task is to make a Helion kernel under `HELION_BACKEND=cute` match the state of the art through changes to the CuTe backend and the autotuner. Keep the Helion language unchanged. Make changes general, so that an optimization applies to many kernels. Where the best choice differs between kernels, add an autotuner knob. Hardcode nothing by shape or kernel except autotuner seeds, which give the search a head start without fixing its answer. If the CuTe backend's design is the limit, change the design.

# Goal contract

- **Done:** every variant's ratio (best baseline's time / Helion time on the same GPU; above 1 Helion is faster) is at least 0.99 and the geomean is at least 1.0. Ratios come from cold full autotunes; an interleaved verify run, where one exists, replaces the autotune's number. A geomean above 1 with variants behind is not done.
- **Goal file:** Step 1 creates `artifacts/goal.json` with one entry per variant. After every measurement you report, update that variant's `ratio` and `artifact`, the raw result file behind it. Record no ratio without an artifact. The checker in this skill's directory documents the schema and computes the verdict: run `python3 .agents/skills/cute-hillclimb/scripts/check_goal.py` rather than counting by hand, and trust its output over any summary in your context.
- **Stop gate:** invoking this skill registers a Stop hook that runs the checker when you try to end a turn. The hook runs the checker under the session's project directory, so start the session in this checkout: started in a directory without the skill the hook does nothing (run the checker yourself), and started in another checkout it reads that checkout's goal file. While the goal is unmet, the turn can end in three states of the goal file:
  - `waiting`, with `waiting_for` and `wake_by`: jobs are running and you armed a wake-up (Working through a long run). `wake_by` is when that wake-up fires at the latest, as an ISO time at most 12 hours ahead; the gate blocks again once it has passed.
  - `paused`, with the user's instruction to stop quoted in `paused_reason`.
  - `blocked`, with `question_for_user`: you need the user. That is any stop `AGENTS.md` asks for (a tool you cannot fix, a security alert, a decision that is theirs), and it is the remaining gap once you have evidence about it: a hand edit of the worst failing variant's generated kernel toward the baseline's structure, timed on the same GPU. When the baseline is another backend, first ablate its winning config to find the features that carry its edge and transplant those. A hand edit that reaches parity is the specification of the next compiler change: build it, unless it is large enough that the user should choose (days of work, or a capability no other kernel would use). One that does not reach parity shows what is missing. When you ask, the question gives the measurements and what each remaining variant would cost.
- Do not lower the goal or present a final report while the checker says a variant fails.
- **Log:** long runs get compacted. At the start of each iteration re-read the goal file and the log in your plan document; after each iteration add one line (worst variant, idea, result, checker verdict).

# Working through a long run

A run over many variants takes days. What costs the most then is not a slow kernel but a stalled run.

- **Decide once.** At the start ask the user what you can foresee, and record the answers under `decisions` in the goal file: the time or GPU budget, whether defects found on the way are fixed in this stack or left out and reported to them with a reproduction (`AGENTS.md`, Fix What You Find), whether you hand back each proven compiler change for submission when it is ready or all as one stack at the end. When the recorded budget is spent, set `paused` and quote that decision.
- **Keep working.** Do not end a turn while work the user has authorized can run. Put a question in your message with the default you will follow and carry on; what `AGENTS.md` reserves to the user still waits for them. An odds threshold you set for yourself is not a reason to stop, and compiler work this skill puts in scope needs no further approval.
- **Arm a wake-up before you wait.** A job that hangs never notifies you. When a turn ends with jobs running, start `scripts/gpu_board.py wait --timeout 4h --pid <job>` in the background so that the job's end, a board message or the timeout wakes you, and set the goal status to `waiting`; set it back to `running` when you wake. Report a blocked resource (a GPU that stays busy with no visible process, a tool you cannot fix) to the user when you see it, not when the work that needed it is due.
- **Budget searches and kernels.** Give every search a time budget (`HELION_AUTOTUNE_BUDGET_SECONDS`; a search ended by its recorded budget counts as a cold full autotune) and look at a long search's phases: one far past its estimate is a defect to investigate. Give each failing kernel a budget as well. When it is spent without a crossing, stop trying variations and make the hand edit of the goal contract: one that reaches parity is built, and otherwise the status is `blocked`.
- **Many variants.** Group them by the kernel that decides them (shapes often share one), take a timeline of each failing group's region on the GPU, and work on the largest measured gap. Reuse the harnesses in `benchmarks/cute/`; `better_benchmark/` has a campaign runner across GPUs, an interleaved bench with pinned configs and a port checker. (Its runner starts every search without the `HELION_*` settings of your shell, a search budget included; its own job timeout kills a search and loses the picks.) A driver script written for one job is where measurement mistakes come from.

# General notes

## Subagents

Use subagents for self-contained side tasks (babysitting a long autotune, sweeping shapes across GPUs, comparing generated code against the baseline, running a test suite) and have them report conclusions, not raw logs. Keep the optimization loop itself (idea selection, measurements you will report, goal-file updates) in the main session, and keep it moving while helpers run: prepare the next GPU job while this one runs. An independent check is worth its cost before GPU time, a compiler commit or a number you report; a git step or a reworded message needs none.

## Scratch artifacts

Pick a run name at the start (e.g. `softmax-2026-08-30`) and write all uncommitted outputs (raw benchmark JSON, winning configs, probe logs) under `artifacts/<run-name>/` in the repo root; the goal file sits at `artifacts/goal.json`. `artifacts/` is gitignored. Never delete or overwrite the raw files behind reported numbers.

## Shared machine

Follow GPU Usage in `AGENTS.md`. Compare a variant's Helion and baseline times on one GPU in one window. A variant may move to another idle GPU of the same model when its baseline is measured again there and a known config reads the same on both. Spare GPUs are for trying ideas, for other shapes, and for repeating a search to check that its result is robust (autotuning is randomized).

## Measurement pitfalls

Each of these has produced a convincing but fake result:

- **Different timers.** Time every implementation with the same CUDA-event `do_bench`. A wall-clock timer charges per-launch host overhead (about 0.2 ms per CuTe launch) to the kernel.
- **Thermal drift.** Under a power cap a GPU slows while it heat-soaks (about 1% per minute on a B200 at 750 W), so a measurement right after a long autotune reads low. Let the GPU cool to near its startup temperature before any measurement you compare or report, and interleave the implementations (ABAB) so drift hits both.
- **Two configs in one process.** `kernel.bind(args)` memoizes by args, so a second `set_config` replaces the first and an in-process A/B times one config twice. Compare configs in separate processes.
- **An edited tree under a running job.** Benchmark and autotune subprocesses import the repo when they start. Leave the tree alone while one runs; experiment in a separate `git worktree`.
- **Short kernels.** Kernels of tens of microseconds can flip between two stable readings across processes (up to 2x apart), and the timer moves in steps. Where one step is more than 1% of the region, a margin of less than a step decides nothing. Anchor each batch with a known config and discard the batch if the anchor moved. Never act on a single reading, and before counting a result near the bar, see it in three separate processes.
- **Work pushed out of the timed window.** A cache hint can defer work (an evict-last store leaves its write-back for later). Check such a gain with back-to-back calls or with the consumer in the timed region.
- **A result without its compiler.** Record the compiler commit, the CUDA toolkit and the GPU with every counted result, and judge "same kernel" by the generated code, not by the config text. After a rebase or a compiler change, compare the generated code of counted kernels at their saved configs and time again only what changed.

## Check previously tuned kernels

When a commit changes the compiler (the CuTe backend included), the runtime or the autotuner, run `python scripts/pretuned_codegen.py compare` for each hardware with records: B200 by default, then `--hardware gb300` (CPU only; `--kernels a,b` narrows it while developing). Run it before the commit's first review and once more on the finished stack. It compares recorded launches against the merge base with `origin/main` at fixed configs: generated source, imported helpers and compiler dependencies. It says nothing about numerical correctness, speed or what a fresh search selects.

- `IDENTICAL`: the comparable launches matched. Read the coverage notes for stale or missing records and launches the CPU could not reproduce.
- `DIFFERENT`: inspect the diffs and time the affected kernels on their hardware. Claim one idle GPU for both worktrees, alternate base and candidate, and run `env -u HELION_BACKEND python pretuned_kernels/run.py --kernels <names> --output <unique-path>` in each, with the outputs under `artifacts/<run-name>/`. Check the outputs for skipped kernels, errors and missing baselines. Fix confirmed regressions before handoff. If the hardware is unavailable, name the unmeasured kernels and the missing coverage in the PR.
- `INCOMPLETE`: investigate the failed comparisons and rerun; report what remains.

The comparison holds configs fixed, so for a change to the search also verify the affected selections with fresh full searches, whatever the verdict.

## Compiler work and commits

Build a compiler change once a hand edit of the generated code has reached the bar on the GPU: a design that was not measured is a guess, and a few minutes of timing decide more than a day of design. Before building for a hazard read from documentation, test the hazard on the device. Commit logical, working chunks as you go (`AGENTS.md`, Commits and the Stack) and use the verify skill on each; for CuTe changes that includes the GPU lane before review, because the CPU lane skips GPU-only tests and the reviewers run none.

# Hillclimbing task

## Step 1: Establish a target kernel and baseline

The prompt should name the target; if not, ask. Pick the variants to optimize (8 if nothing else is said): input shapes or minor variations of the kernel. Choose realistic, memory- or compute-bound shapes with some variety, from existing benchmarks or the baselines' own benchmark setups. Shapes that are too small are overhead-bound and say little.

Find or write the Helion kernel (`examples/` and `benchmarks/cute/` may have it) and check that it is correct under both `HELION_BACKEND=triton` and `HELION_BACKEND=cute`.

Find fair baselines: at least PyTorch and a kernel written in CuTe. The CuTe baseline matters most, because you can read Helion's generated code against it. Quack (https://github.com/Dao-AILab/quack) is a good source; otherwise search or write one, and spend a little time making sure it is solid.

Put the benchmark in `benchmarks/cute/`, reusing what is there. Report TFLOPS or GB/s, whichever bounds the kernel. Make it possible from the start to pin each implementation's config independently: the verify runs of Step 3 alternate implementations at their own winners.

Create the goal file before the first search, with every variant listed and no ratio yet, so that the gate and the `waiting` state cover that search too. A goal file already at `artifacts/goal.json` is another run's. Move it into that run's directory only when the run left it behind: its status is `running`, no job of it is alive and nothing was written to its run directory lately. A `waiting`, `paused` or `blocked` file belongs to a run that is not over: ask, and so too when you cannot tell. While that run goes on, work in a worktree of your own with the session started there, since a checkout has one goal file.

Then measure the starting performance from a cold full autotune (fresh random seed, autotune cache bypassed; never a warm cache for a reported number) and save the raw output and every implementation's winning config, baselines included, under `artifacts/<run-name>/`. They are the "before" column of the final report and the input of later ablations. The search reads the working tree, so let it finish before changing sources, or work in a worktree. Fill in the starting ratios and their artifacts:

```json
{
  "task": "softmax",
  "status": "running",
  "criteria": {"geomean_min": 1.0},
  "shapes": [
    {"name": "32768x4096",
     "ratio": 0.87, "artifact": "artifacts/softmax-2026-08-30/before_gpu5.jsonl"}
  ]
}
```

## Step 2: Optimize the worst variant

Take the variant with the largest gap to its best baseline. A quick way to find ideas is to edit Helion's generated code by hand and time it, reading it against the handwritten CuTe baseline; this needs no compiler pass. Then implement what wins as generally as you can, with knobs for the choices. If the autotuner does not find the best config, improve its seeding.

Keep a ranked list of ideas in your plan document. Running out of knob- and seed-level ideas is not the end: compare the generated kernel with the baseline down to the instructions, transplant the baseline's structure by hand, and turn what reaches parity into a compiler pass or a redesigned lowering.

An optimization counts once a cold full autotune finds it. A config that wins only when hand-picked is a hardcoded heuristic: fix the search space or the seeds until the search finds it.

## Step 3: Check, then loop or finish

Update `artifacts/goal.json` from the newest cold-autotune numbers and run the checker. The bar of 0.99 is a 1% noise margin, about the run-to-run spread on a power-capped B200; on other hardware measure the spread and the timer's step and say in the report how they compare. Settle a variant within about 2% of the bar with an interleaved verify run on one GPU and record that ratio.

If the checker fails, go back to Step 2 with the lowest ratio. A gap that stays on some variants usually means the backend lacks a capability the baseline has, and another knob sweep will not close it. When the checker passes, spend a bounded effort on the leads still open, then go on.

## Step 4: Publish each successful kernel

Add every successfully tuned public kernel to `pretuned_kernels/`, extending the kernel's existing entry where there is one. Keep private code, data, exploratory configs and held-out cases out.

1. Follow `pretuned_kernels/README.md`. Keep a single kernel definition: for an existing example reuse the wrapper in `pretuned_kernels/_example_kernel.py` as `rms_norm_bwd_cute` does; define a standalone kernel beside its heuristic with `@helion.aot_kernel(backend="cute", ...)`. Preserve the settings used for tuning.
2. Check in the winning configs of the verified cold searches for the measured hardware and shapes. Guard their inputs, keep the fallback for other shapes, and add a correctness test that exercises a saved config.
3. Provide a `main()` that times the tuned shapes against the named baselines, register the entry once in `KERNELS` in `pretuned_kernels/run.py`, and update the README.
4. Run the registered benchmark on the target GPU through the board with `HELION_BACKEND` unset. Check that it uses the saved configs and reproduces the final numbers within noise; save the JSON under `artifacts/<run-name>/`. Record launch data on that device as the README describes and inspect the record for skipped launches and private data. If the device has no CPU model, report the gap.

Commit the entry with its tests above the compiler changes it needs, and name the kernel, shapes, device, baselines and measured speedup in the message.

## Step 5: Clean up git history

Rewrite the history above `origin/main` into reviewable commits (stack-history skill; `AGENTS.md` has the rules for messages, review and submission):

- Shared harnesses and baselines come before the optimizations that use them; each published entry comes after the changes it needs.
- Raw logs, exploratory configs and plans stay under `artifacts/`, with the final checker output.
- Near its top each message says which kernels the commit makes faster and by how much (before and after against the baseline, shapes, GPU), or that it changes no performance by itself.
- A `Regression check:` paragraph on the relevant PR gives the base revision, the verdict, coverage gaps and timings of changed kernels. Keep stack-wide measurements apart from the effect of one commit.

## Step 6: Final report

Write it once the checker prints GOAL MET or the user has accepted a paused or blocked outcome, and include the checker's output. Give a table of every variant against every baseline, with Helion CuTe before and after, and a summary row (geomean for ratios, arithmetic mean for GB/s or TFLOPS). Name the raw artifact behind each row, the versions, the GPU model and its power cap. Then summarize the changes, the entries added to `pretuned_kernels/`, the regression check, and risks for other kernels or backends.

When the run is over (the report is written, or the user dropped the run), move `artifacts/goal.json` into `artifacts/<run-name>/` beside the checker's last output. A goal file left in place gates every later session that uses this skill in the checkout.
