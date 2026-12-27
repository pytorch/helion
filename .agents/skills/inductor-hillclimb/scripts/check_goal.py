#!/usr/bin/env python3
"""Goal gate for the inductor-hillclimb skill.

Reads `inductor_artifacts/goal.json` (created in Step 1 of the skill) and
decides whether the run's goal is met: EVERY target's ratio is at least 1.0
minus a fixed 1% noise margin (bar 0.99), and every ratio is a finite positive
number backed by an artifact file under `inductor_artifacts/` (not the goal
file itself). The regression corpus is one more target: its worst
before / after time ratio.

Modes:
  check_goal.py            Human-readable PASS/FAIL table. Exit 0 iff met.
  check_goal.py --gate     Stop-hook mode. Exit 0 to allow the turn to end;
                           exit 2 with a reason on stderr to block it. A
                           missing goal file allows the stop, so the hook is
                           inert until Step 1 creates it.

Goal file:
  {
    "task": "llama MLP block, bf16",
    "backend": "cute",
    "baseline": "inductor max_autotune + coordinate_descent_tuning",
    "status": "running",            # or "waiting" / "paused" / "blocked"
    "waiting_for": null,            # with "waiting": the jobs being awaited
    "wake_by": null,                # with "waiting": ISO time of the wake-up
    "paused_reason": null,          # required when status == "paused"
    "question_for_user": null,      # required when status == "blocked"
    "targets": [
      {"name": "mlp fwd 8x4096",
       "ratio": 1.044, "artifact": "inductor_artifacts/<run-name>/x.json"},
      {"name": "regression corpus (worst of 51)",
       "ratio": 0.997, "artifact": "inductor_artifacts/<run-name>/corpus.json"}
    ]
  }

A target's `ratio` is baseline time / helion.inductor time from one process on
one GPU (above 1 means helion.inductor is faster). `status` is only an escape
hatch: "waiting" while jobs run and a wake-up is armed (`waiting_for` names
the jobs; `wake_by` is an ISO time ahead, at most MAX_WAIT_HOURS, and the gate
blocks again once it has passed), "paused" when the user explicitly said to
stop (quote them in
paused_reason), "blocked" when the goal is unreachable within scope (the
question, with the evidence, in question_for_user). The goal file of a run
that is over, yours or another's, moves into that run's
`inductor_artifacts/<run-name>/`: left in place it gates every later session.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import sys

BAR = 0.99  # 1.0 minus the 1% run-to-run noise of a power-capped GPU
# A wait has to be looked at again within this many hours.
MAX_WAIT_HOURS = 12.0
ARTIFACT_DIR = "inductor_artifacts"
GOAL_FILE = os.path.join(ARTIFACT_DIR, "goal.json")


def repo_root() -> str:
    """The checkout that holds this script
    (<root>/.agents/skills/inductor-hillclimb/scripts/check_goal.py): a
    session started in a parent directory has another project directory, and
    git cannot always read a mounted checkout."""
    here = os.path.realpath(__file__)
    for _ in range(5):
        here = os.path.dirname(here)
    return here


def text(goal: dict, key: str) -> str:
    value = goal.get(key)
    return value.strip() if isinstance(value, str) else ""


def artifact_problem(root: str, artifact: object) -> str | None:
    """Why `artifact` cannot back a ratio, or None: it must name a file under
    the repo's inductor_artifacts/ directory."""
    if not isinstance(artifact, str) or not artifact:
        return "no artifact"
    base = os.path.realpath(os.path.join(root, ARTIFACT_DIR))
    path = os.path.realpath(os.path.join(root, artifact))
    if os.path.commonpath([base, path]) != base:
        return f"artifact outside {ARTIFACT_DIR}/"
    if path == os.path.realpath(os.path.join(root, GOAL_FILE)):
        return "the goal file is not an artifact"
    if not os.path.isfile(path):
        return "no artifact file on disk"
    return None


def target_problems(root: str, target: object) -> list[str]:
    """Why `target` fails: no finite positive ratio (JSON true, Infinity and
    NaN are not), a ratio under the bar, or no artifact."""
    if not isinstance(target, dict):
        return ["not an object with a ratio and an artifact"]
    ratio = target.get("ratio")
    problems = []
    if not (
        isinstance(ratio, (int, float))
        and not isinstance(ratio, bool)
        and math.isfinite(ratio)
        and ratio > 0
    ):
        problems.append(f"no measured ratio ({ratio!r})")
    elif ratio < BAR:
        problems.append(f"ratio {ratio:.3f} < bar {BAR:.2f}")
    problem = artifact_problem(root, target.get("artifact"))
    if problem:
        problems.append(problem)
    return problems


def load_goal(goal_path: str) -> dict:
    """The goal file's object; ValueError for a file that is not JSON, not an
    object, or whose targets are not a non-empty list."""
    goal = json.loads(open(goal_path).read())
    if not isinstance(goal, dict):
        raise ValueError("the goal file is not a JSON object")
    if not isinstance(goal.get("targets"), list) or not goal["targets"]:
        raise ValueError("targets is not a non-empty list")
    return goal


def evaluate(goal: dict, root: str) -> tuple[list[str], list[str]]:
    """The table lines and the failing targets."""
    lines, fails = [], []
    for target in goal["targets"]:
        name = target.get("name", "?") if isinstance(target, dict) else "?"
        problems = target_problems(root, target)
        if problems:
            fails.append(f"{name} ({'; '.join(problems)})")
            lines.append(f"FAIL {name}: {'; '.join(problems)}")
        else:
            lines.append(f"PASS {name}: {target['ratio']:.3f}  [{target['artifact']}]")
    return lines, fails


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


def escape(goal: dict) -> str | None:
    """Why the turn may end with the goal unmet, or None; raises ValueError
    for an escape hatch without its explanation."""
    status = goal.get("status", "running")
    if status == "waiting":
        problem = waiting_problem(goal)
        if problem is not None:
            raise ValueError(f"status is 'waiting' but {problem}")
        return f"WAITING for {text(goal, 'waiting_for')} until {goal['wake_by']}"
    if status == "paused":
        if not text(goal, "paused_reason"):
            raise ValueError("status is 'paused' but paused_reason is empty")
        return "PAUSED at the user's instruction"
    if status == "blocked":
        if not text(goal, "question_for_user"):
            raise ValueError("status is 'blocked' but question_for_user is empty")
        return "BLOCKED, awaiting the user's decision"
    return None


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
        f"dropped it), move the file into its inductor_artifacts/<run-name>/ "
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
        goal = load_goal(goal_path)
        _lines, fails = evaluate(goal, root)
    except Exception as e:  # fail closed: a malformed goal file blocks
        print(
            f"inductor-hillclimb stop gate: cannot evaluate {goal_path} ({e}); "
            "fix the goal file.",
            file=sys.stderr,
        )
        return 2
    if not fails:
        return 0
    try:
        if escape(goal) is not None:
            return 0
    except ValueError as e:  # an escape hatch that does not hold, a wait included
        print(
            f"inductor-hillclimb stop gate: {e}. {owner_hint(goal, goal_path)}",
            file=sys.stderr,
        )
        return 2
    print(
        f"inductor-hillclimb stop gate: goal NOT met, {len(fails)} failing: "
        + "; ".join(fails)
        + ". Go back to Step 2 and keep optimizing the worst failing target (or "
        "fix the regression); do not write a final report. Only with cause: set "
        f"status 'waiting' + waiting_for + wake_by in {GOAL_FILE} while jobs run "
        "and a wake-up is armed, 'paused' + paused_reason if the user told you to "
        "stop, or 'blocked' + question_for_user if the goal contract's evidence "
        "says the goal is unreachable within scope. " + owner_hint(goal, goal_path),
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
    try:
        goal = load_goal(goal_path)
    except ValueError as e:
        print(f"invalid goal file: {e}")
        return 1
    lines, fails = evaluate(goal, root)
    print(f"baseline: {goal.get('baseline')!r}, backend: {goal.get('backend')!r}")
    print("\n".join(lines))
    if not fails:
        print("GOAL MET")
        return 0
    try:
        reason = escape(goal)
    except ValueError as e:
        reason = str(e)
    print(f"GOAL NOT MET — {reason}" if reason else "GOAL NOT MET")
    return 1


if __name__ == "__main__":
    sys.exit(main())
