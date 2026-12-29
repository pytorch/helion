---
name: verify
description: Verify a change before committing it or handing it back — lint, choose the test lanes that match what changed, run them with scripts/run_tests.py on GPUs from the board, review with autoreview when the change warrants it, then fix and repeat. Use when a change is ready to commit, after a rebase, or before a stack is handed back for submission.
---

# Verify a change

The policy is in `AGENTS.md` (How Much to Test, GPU Usage, Code Review); this
skill is the procedure. Run the checks that fit the change, fix what they
find at the root (never by suppressing a test), and rerun only what is
affected.

## 1. Lint

`./lint.sh` runs the pre-commit hooks the Lint CI job runs, with their pinned
tool versions, and applies their fixes; `./lint.sh check <paths>` is CI's
single pass: it fails when a hook reports a problem or changes a file and
shows the change. A clean tree before you start makes the `git status`
afterwards meaningful.

## 2. Decide the lanes

Write the decision down in one line before running anything, for example
"core change (compile_environment.py): Triton and CuTe lanes, PR tier" or
"test-only change: that module on cute". The table in `AGENTS.md` maps changed
paths to lanes; `scripts/run_tests.py --changed` lists the modules that name
your changed sources and runs them, and tells you when a change is too broad
for a selection.

Include the slow tier (`--slow`) for slow tests you touched and for autotune
search or interpreter-spawning changes. New test files need a
`pytest --durations=20` look, and heavy ones a `scripts/shard_durations.py`
re-record.

## 3. GPUs

`scripts/gpu_board.py status` shows what is free. `run_tests.py` picks and
claims GPUs itself (`-n K`, or `--gpus 2,5` for specific ones) and releases
them when it finishes; it refuses to start when nothing is free, or when a GPU
you named is claimed by another account or busy, rather than piling onto
someone's GPU (`--force` overrides, for GPUs you know are yours). The CPU
lane needs no GPU. Never run two
suites on one GPU.

## 4. Run

```
scripts/run_tests.py --changed                              # modules naming the sources changed since origin/main
scripts/run_tests.py --changed --since HEAD~1               # ... changed by the last commit
scripts/run_tests.py --backend cute --lane cpu               # CuTe codegen check, no GPU
scripts/run_tests.py --backend cute --gpus 2,5               # CuTe lanes, GPU lane over two GPUs
scripts/run_tests.py --backend triton,cute -n 2              # core change: both backends
scripts/run_tests.py --slow test/test_autotuner.py           # one module including its slow tier
scripts/run_tests.py --backend cute test/test_cute_x.py -- -k softmax   # pytest options after --
```

Each run writes logs, junit files, the exact commands and `summary.txt` under
`.logs/tests/<timestamp>-<tag>/`, and prints a `VERDICT` line (if the
script itself fails rather than reporting a verdict, fix or report it, per
`AGENTS.md`):

- `PASS`: everything passed.
- `FAIL`: a test still fails alone, or a job crashed (read its log; an
  out-of-memory failure includes a GPU memory report).
- `FLAKY`: every failure passed in isolation. That is order dependence, usually
  state hung on a cached compiled kernel that an earlier test left behind; make
  the test independent of earlier launches instead of retrying.

Long runs go in a worktree if you want to keep editing meanwhile; editing the
checkout a run reads corrupts its results.

## 5. Review

`scripts/autoreview.py` (uncommitted changes) or `scripts/autoreview.py
--head` (the last commit) when the change is a complete logical unit; skip it
for trivial fixes and run it once over the finished stack
(`scripts/autoreview.py origin/main..HEAD`) before handing a larger project
back. Each finding is labelled a defect or a suggestion. Fix every defect,
classify it as invalid with an explanation in the commit message's `Review
notes:` paragraph, or defer a pre-existing defect whose fix is too large to
`KNOWN_GAPS.md` with a `Deferred:` item in that paragraph (AGENTS.md,
Answering the findings); do not make a change you believe is wrong to get a
pass. Suggestions are yours to take or leave. Then continue the same review rather than
starting a new one: the run ends by naming its session, and
`scripts/autoreview.py --resume <id> -m "what you changed, and your reply to
findings you dispute"` runs the next round in the same reviewer sessions,
which re-read only what changed (AGENTS.md, Continuing a review). When it passes,
add the `autoreview passed: ...` line it prints as the last line of each commit
it covered (above any `stack-info:` line, per AGENTS.md, Recording the review).

If review fails or the combined result is incomplete, retry once on
unchanged work as described in AGENTS.md, Code Review. If a reviewer’s
session expired, there is no saved session or the script directs you to
start over, start a new review without `--resume`. Otherwise use the
printed `scripts/autoreview.py --resume <id>` for a half-done round or
repeat the failed autoreview command for an unchanged saved session.
The interactive Claude command cannot complete the review.

Report a persistent failure and continue local fixes, tests and commits.
Check partial findings and review the updated work. Resume when possible.
Start a new review if there is no saved session or the script directs
you to. Keep review pending until it passes.

The reviewers read the change and run nothing: the lanes above are its testing,
and a finding that reading could not settle names a command for you to run
(AGENTS.md, Code Review). If it
warns that only one reviewer (Claude or Codex) is installed, say so to the
user.

## 6. Report

A short table of what ran: backend, lane, GPUs, result, and the review
outcome, plus anything deliberately not run and why.

Notes:

- Don't pass `HELION_AUTOTUNE_EFFORT=none` to a lane run; it changes execution
  paths and breaks tests. Use it only for targeted local iteration.
- `pytest -ra` prints skip reasons when a skip count looks suspicious.
