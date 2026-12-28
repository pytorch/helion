#!/usr/bin/env python3
"""Goal gate for the cute-hillclimb skill.

Reads `artifacts/goal.json` (created in Step 1 of the skill) and decides
whether the hillclimb goal is met: EVERY variant's helion/baseline ratio is
at least 1.0 minus a fixed 1% noise margin (bar 0.99), each ratio is backed
by an artifact file that exists on disk, and the geomean of the ratios meets
`criteria.geomean_min`.

Modes:
  check_goal.py            PASS/FAIL line per variant, a SUMMARY line with the
                           counts, then the verdict. Exit 0 iff met.
  check_goal.py --gate     Stop-hook mode. Exit 0 to allow the turn to end;
                           exit 2 with a reason on stderr to block it. A
                           missing goal file allows the stop, so the hook is
                           inert until Step 1 creates the file.

The goal file is `artifacts/goal.json` of the checkout that holds this
script, wherever the script is run from. The Stop hook runs the checker under
the session's project directory: this one in a session started in this
checkout, another checkout's in a session started there, and none where that
directory holds no such script.

Goal file schema:
  {
    "task": "softmax",
    "status": "running",            # or "waiting" / "paused" / "blocked"
    "waiting_for": null,            # with "waiting": the jobs being awaited
    "wake_by": null,                # with "waiting": ISO time of the wake-up
    "paused_reason": null,          # required when status == "paused"
    "question_for_user": null,      # required when status == "blocked"
    "decisions": {},                # the user's standing decisions; not read
    "criteria": {"geomean_min": 1.0},
    "shapes": [
      {"name": "32768x4096",
       "ratio": 1.044, "artifact": "artifacts/<run-name>/x.jsonl",
       "caveat": null}              # optional: what this ratio still rests on
    ]
  }

`ratio` is helion throughput / best-baseline throughput (equivalently
baseline time / helion time; >1 means helion is faster) from the newest
cold-full-autotune measurement (interleaved ABAB verify runs when they
exist). "Met" is never declared: it is computed here. While the goal is
unmet, `status` says why a turn may end all the same:

- "waiting" while jobs run and a wake-up is armed: `waiting_for` names the
  jobs and `wake_by` is a time ahead, at most MAX_WAIT_HOURS, in ISO form
  (local time, or with an offset or Z). Once it has passed, the gate blocks
  again.
- "paused" when the user said to stop: quote them in `paused_reason`.
- "blocked" when you need the user: for a stop AGENTS.md asks for, or with
  the hand-edit evidence in and a choice to make. The question, with the
  evidence behind it, goes in `question_for_user`.

The goal file of a run that is over, yours or another's, moves into that
run's `artifacts/<run-name>/` directory: left in place it gates every later
session. A live run's file stays.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import sys

# Run-to-run spread on a power-capped B200 is about 1%.
NOISE_MARGIN_PCT = 1.0
# A wait has to be looked at again within this many hours.
MAX_WAIT_HOURS = 12.0
GOAL_FILE = os.path.join("artifacts", "goal.json")


def repo_root() -> str:
    """The checkout that holds this script
    (<root>/.agents/skills/cute-hillclimb/scripts/check_goal.py): a session
    started in a parent directory has another project directory, and git
    cannot always read a mounted checkout."""
    here = os.path.realpath(__file__)
    for _ in range(5):
        here = os.path.dirname(here)
    return here


def text(goal: dict, key: str) -> str:
    value = goal.get(key)
    return value.strip() if isinstance(value, str) else ""


def shape_problems(
    root: str, shape: dict, bar: float
) -> tuple[float | None, list[str]]:
    """A variant's measured ratio, or None, and why the variant fails: no
    finite positive ratio (JSON true, Infinity and NaN are not measurements),
    a ratio under the bar, or no artifact file."""
    ratio = shape.get("ratio")
    problems = []
    measured = None
    if not (
        isinstance(ratio, (int, float))
        and not isinstance(ratio, bool)
        and math.isfinite(ratio)
        and ratio > 0
    ):
        problems.append(f"no measured ratio ({ratio!r})")
    else:
        measured = float(ratio)
        if measured < bar:
            problems.append(f"ratio {measured:.3f} < bar {bar:.3f}")
    artifact = shape.get("artifact")
    path = os.path.join(root, artifact) if isinstance(artifact, str) else ""
    if not artifact or not os.path.isfile(path):
        problems.append("no artifact on disk")
    elif os.path.realpath(path) == os.path.realpath(os.path.join(root, GOAL_FILE)):
        problems.append("the goal file is not an artifact")
    return measured, problems


def evaluate(goal: dict, root: str) -> tuple[bool, list[str], list[str]]:
    """Returns (met, table_lines, failure_summaries)."""
    lines: list[str] = []
    fails: list[str] = []
    ratios: list[float] = []
    shapes = goal.get("shapes") or []
    bar = 1.0 - NOISE_MARGIN_PCT / 100.0
    if not shapes:
        lines = ["goal file lists no variants", "SUMMARY 0 of 0 variants pass"]
        return False, lines, ["no variants listed"]
    failing: list[str] = []
    caveats = 0
    for shape in shapes:
        if not isinstance(shape, dict):
            shape = {"name": repr(shape)}
        name = str(shape.get("name", "?"))
        measured, problems = shape_problems(root, shape, bar)
        if measured is not None:
            ratios.append(measured)
        if problems:
            fails.append(f"{name} ({'; '.join(problems)})")
            failing.append(name)
            lines.append(f"FAIL {name}: {'; '.join(problems)}")
        else:
            lines.append(
                f"PASS {name}: ratio {shape['ratio']:.3f} >= bar {bar:.3f}"
                f"  [{shape['artifact']}]"
            )
        caveat = shape.get("caveat")
        if caveat:
            caveats += 1
            lines.append(f"     caveat: {str(caveat).strip()}")
    geomean_min = float((goal.get("criteria") or {}).get("geomean_min", 1.0))
    if len(ratios) == len(shapes):
        geomean = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
        ok = geomean >= geomean_min
        geomean_text = f"geomean {geomean:.4f} (min {geomean_min})"
        lines.append(
            f"{'PASS' if ok else 'FAIL'} geomean: {geomean:.4f} (min {geomean_min})"
        )
        if not ok:
            fails.append(f"geomean {geomean:.4f} < {geomean_min}")
    else:
        geomean_text = "geomean not computable (unmeasured variants)"
        lines.append("geomean: not computable (unmeasured variants)")
    # The counts, so that nobody counts PASS lines (the geomean has one too).
    summary = (
        f"SUMMARY {len(shapes) - len(failing)} of {len(shapes)} variants pass "
        f"(ratio >= {bar:.2f} with an artifact on disk); {geomean_text}"
    )
    if caveats:
        summary += f"; {caveats} with a caveat"
    if failing:
        summary += f"; failing: {', '.join(failing)}"
    lines.append(summary)
    return not fails, lines, fails


# Each hillclimb skill ships its own checker: keep this in step with the
# copy in the other skill's check_goal.py.
def waiting_problem(goal: dict, now: datetime.datetime | None = None) -> str | None:
    """Why status "waiting" does not hold, or None when it does."""
    if not text(goal, "waiting_for"):
        return "waiting_for is empty: name, as a string, the jobs you wait for"
    stamp = goal.get("wake_by")
    try:
        # Python before 3.11 does not read a trailing Z.
        wake = datetime.datetime.fromisoformat(
            stamp[:-1] + "+00:00" if stamp.endswith("Z") else stamp
        )
    except (AttributeError, ValueError):
        return "wake_by is not an ISO time such as 2026-08-30T17:00"
    now = now or datetime.datetime.now(wake.tzinfo)
    if wake <= now:
        return (
            f"wake_by {wake.isoformat()} has passed: look at the jobs, then "
            "set status 'running', or a new wake_by if they still run"
        )
    if wake - now > datetime.timedelta(hours=MAX_WAIT_HOURS):
        return f"wake_by is more than {MAX_WAIT_HOURS:g} hours ahead"
    return None


def escape(goal: dict) -> tuple[str | None, str | None]:
    """(why the turn may end with the goal unmet, what is wrong with the
    status): at most one of the two is set."""
    status = goal.get("status", "running")
    if status == "paused":
        if text(goal, "paused_reason"):
            return "PAUSED at the user's instruction", None
        return None, (
            "status is 'paused' but paused_reason is empty. Quote the user's "
            "instruction to pause there, or set status back to 'running'"
        )
    if status == "blocked":
        if text(goal, "question_for_user"):
            return "BLOCKED, awaiting the user's decision", None
        return None, (
            "status is 'blocked' but question_for_user is empty. State the "
            "question (with the evidence behind it), or set status back to "
            "'running'"
        )
    if status == "waiting":
        problem = waiting_problem(goal)
        if problem is None:
            return (
                f"WAITING for {text(goal, 'waiting_for')} until {goal['wake_by']}",
                None,
            )
        return None, f"status is 'waiting' but {problem}"
    return None, None


# Each hillclimb skill ships its own checker: keep this in step with the
# copy in the other skill's check_goal.py.
def owner_hint(goal: dict, goal_path: str) -> str:
    """For a session that did not write the goal file, or whose run the user
    dropped: the task and the last write tell a file left behind from a live
    run's."""
    try:
        written = datetime.datetime.fromtimestamp(os.path.getmtime(goal_path))
        when = f"{written:%Y-%m-%d %H:%M}"
    except OSError:  # moved away since it was read
        when = "unknown"
    return (
        f"This goal file's task is {goal.get('task')!r}, status "
        f"{goal.get('status', 'running')!r}, last written {when}. "
        "If the run is yours and over (the report is written, or the user "
        f"dropped it), move the file into its artifacts/<run-name>/ "
        "directory. If it is another run's, move it there only when that run "
        "left it behind (its status is 'running', no job of it alive and "
        "nothing written to its run directory lately); otherwise ask the "
        "user, or work in a worktree of your own."
    )


def gate(goal_path: str, root: str) -> int:
    if not sys.stdin.isatty():
        sys.stdin.read()  # consume the hook's JSON payload
    if not os.path.exists(goal_path):
        return 0  # no active hillclimb in this repo
    try:
        return _gate_verdict(goal_path, root)
    except Exception as e:  # fail closed: a malformed goal file must block
        print(
            f"cute-hillclimb stop gate: cannot evaluate {goal_path} ({e}); "
            "fix the goal file.",
            file=sys.stderr,
        )
        return 2


def _gate_verdict(goal_path: str, root: str) -> int:
    goal = json.loads(open(goal_path).read())
    reason, problem = escape(goal)
    if reason is not None:
        return 0
    met, _lines, fails = evaluate(goal, root)
    if met:
        return 0
    if problem is not None:
        print(
            f"cute-hillclimb stop gate: {problem}. {owner_hint(goal, goal_path)}",
            file=sys.stderr,
        )
        return 2
    n = len(goal.get("shapes") or [])
    print(
        f"cute-hillclimb stop gate: goal NOT met — {len(fails)} failing: "
        + "; ".join(fails)
        + ". Return to Step 2 of the skill and keep optimizing the worst "
        "failing variant; do not write a final report or describe the work "
        "as done. A turn may end with the goal unmet in three states of "
        "artifacts/goal.json: 'waiting' + waiting_for + wake_by while jobs "
        "run and a wake-up is armed; 'paused' + paused_reason when the user "
        "told you to stop; 'blocked' + question_for_user when you need the "
        "user (a stop AGENTS.md asks for, or the hand edit of the generated "
        "kernel toward the baseline's structure is measured and they have "
        "to choose). "
        + owner_hint(goal, goal_path)
        + (f" ({n} variants total.)" if n else ""),
        file=sys.stderr,
    )
    return 2


def main() -> int:
    root = repo_root()
    goal_path = os.path.join(root, GOAL_FILE)
    if "--gate" in sys.argv[1:]:
        return gate(goal_path, root)
    if not os.path.exists(goal_path):
        print(f"no goal file at {goal_path} (Step 1 of the skill creates it)")
        return 1
    goal = json.loads(open(goal_path).read())
    status = goal.get("status", "running")
    if status != "running":
        print(f"status: {status}")
    met, lines, _fails = evaluate(goal, root)
    print("\n".join(lines))
    if met:
        print("GOAL MET")
        return 0
    reason, problem = escape(goal)
    if reason is not None:
        print(f"GOAL NOT MET — {reason} (the stop gate allows ending the turn)")
    elif problem is not None:
        print(f"GOAL NOT MET — {problem} (the stop gate blocks ending the turn)")
    else:
        print("GOAL NOT MET")
    return 1


if __name__ == "__main__":
    sys.exit(main())
