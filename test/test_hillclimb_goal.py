"""Tests of the hillclimb skills' goal checkers
(``.agents/skills/{cute,inductor}-hillclimb/scripts/check_goal.py``) and of
the Stop hooks that run them."""

from __future__ import annotations

import datetime
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import types

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLS = REPO_ROOT / ".agents/skills"
SKILL_NAMES = ("cute-hillclimb", "inductor-hillclimb")


def _load(skill: str) -> types.ModuleType:
    script = SKILLS / skill / "scripts/check_goal.py"
    spec = importlib.util.spec_from_file_location(skill.replace("-", "_"), script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_goal = _load("cute-hillclimb")
inductor_goal = _load("inductor-hillclimb")
NOW = datetime.datetime(2026, 8, 30, 12, 0)


def _goal(tmp_path: Path, **fields: object) -> dict:
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    (tmp_path / "artifacts/raw.json").write_text("{}")
    shapes = [
        {"name": "a", "ratio": 1.30, "artifact": "artifacts/raw.json"},
        {"name": 4096, "ratio": 0.80, "artifact": "artifacts/raw.json"},
        {
            "name": "c",
            "ratio": 0.995,
            "artifact": "artifacts/raw.json",
            "caveat": "replay pending",
        },
    ]
    return {"task": "t", "status": "running", "shapes": shapes, **fields}


def test_the_summary_line_carries_the_counts(tmp_path: Path) -> None:
    # Counting PASS lines counts the geomean's line as a variant.
    met, lines, fails = check_goal.evaluate(_goal(tmp_path), str(tmp_path))
    assert not met and fails == ["4096 (ratio 0.800 < bar 0.990)"]
    assert sum(line.startswith("PASS") for line in lines) == 3
    assert lines[-1] == (
        "SUMMARY 2 of 3 variants pass (ratio >= 0.99 with an artifact on disk); "
        "geomean 1.0115 (min 1.0); 1 with a caveat; failing: 4096"
    )
    assert "     caveat: replay pending" in lines
    met, lines, fails = check_goal.evaluate({"shapes": []}, str(tmp_path))
    assert not met and lines[-1] == "SUMMARY 0 of 0 variants pass"


def test_a_geomean_below_its_minimum_fails_alone(tmp_path: Path) -> None:
    goal = _goal(tmp_path)
    for shape in goal["shapes"]:
        shape["ratio"] = 0.995
    met, lines, fails = check_goal.evaluate(goal, str(tmp_path))
    assert not met and fails == ["geomean 0.9950 < 1.0"]
    assert lines[-1].startswith("SUMMARY 3 of 3 variants pass")


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"ratio": True}, "no measured ratio (True)"),
        ({"ratio": float("inf")}, "no measured ratio (inf)"),
        ({"ratio": float("nan")}, "no measured ratio (nan)"),
        ({"ratio": None}, "no measured ratio (None)"),
        ({"artifact": "artifacts/missing.json"}, "no artifact on disk"),
        ({"artifact": "artifacts"}, "no artifact on disk"),
        ({"artifact": "artifacts/goal.json"}, "the goal file is not an artifact"),
    ],
)
def test_a_variant_needs_a_measured_ratio_and_its_artifact(
    tmp_path: Path, change: dict[str, object], problem: str
) -> None:
    goal = _goal(tmp_path)
    (tmp_path / "artifacts/goal.json").write_text("{}")
    goal["shapes"][0].update(change)
    met, lines, _fails = check_goal.evaluate(goal, str(tmp_path))
    assert not met
    assert f"FAIL a: {problem}" in lines
    assert lines[-1].startswith("SUMMARY 1 of 3 variants pass")


# Both modules: each skill ships its own copy of waiting_problem. The field
# sets are the ways a wait fails to hold, and one that holds.
@pytest.mark.parametrize("module", [check_goal, inductor_goal])
@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"waiting_for": "", "wake_by": "2026-08-30T15:00"}, "waiting_for is empty"),
        ({"waiting_for": ["a"], "wake_by": "2026-08-30T15:00"}, "waiting_for is"),
        ({"waiting_for": "search", "wake_by": "soon"}, "not an ISO time"),
        ({"waiting_for": "search", "wake_by": None}, "not an ISO time"),
        ({"waiting_for": "search", "wake_by": "2026-08-30T11:59"}, "has passed"),
        ({"waiting_for": "search", "wake_by": "2026-08-31T00:01"}, "hours ahead"),
        ({"waiting_for": "search", "wake_by": "2026-08-30T15:00"}, None),
    ],
)
def test_waiting_needs_a_wake_up_time_ahead(
    module: types.ModuleType, fields: dict[str, object], problem: str | None
) -> None:
    found = module.waiting_problem(fields, NOW)
    assert (found is None) if problem is None else (problem in (found or ""))


@pytest.mark.parametrize("module", [check_goal, inductor_goal])
def test_a_wake_up_time_may_carry_an_offset_or_z(module: types.ModuleType) -> None:
    now = datetime.datetime(2026, 8, 30, 12, 0, tzinfo=datetime.timezone.utc)
    for stamp in ("2026-08-30T15:00:00Z", "2026-08-30T08:00:00-07:00"):
        fields = {"waiting_for": "search", "wake_by": stamp}
        assert module.waiting_problem(fields, now) is None


def _gate(tmp_path: Path, goal: dict) -> int:
    path = tmp_path / "artifacts/goal.json"
    path.write_text(json.dumps(goal))
    return check_goal._gate_verdict(str(path), str(tmp_path))


def test_the_gate_lets_a_turn_end_while_waiting(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    soon = datetime.datetime.now() + datetime.timedelta(hours=3)
    waiting = _goal(
        tmp_path, status="waiting", waiting_for="search", wake_by=soon.isoformat()
    )
    assert _gate(tmp_path, waiting) == 0
    assert capsys.readouterr().err == ""

    past = datetime.datetime.now() - datetime.timedelta(minutes=1)
    waiting["wake_by"] = past.isoformat()
    assert _gate(tmp_path, waiting) == 2
    assert "has passed" in capsys.readouterr().err
    # A goal that is met needs no state to end the turn.
    for shape in waiting["shapes"]:
        shape["ratio"] = 1.2
    assert _gate(tmp_path, waiting) == 0

    assert _gate(tmp_path, _goal(tmp_path)) == 2
    assert "'waiting' + waiting_for + wake_by" in capsys.readouterr().err
    assert _gate(tmp_path, _goal(tmp_path, status="paused")) == 2
    assert _gate(tmp_path, _goal(tmp_path, status="paused", paused_reason="x")) == 0
    assert _gate(tmp_path, _goal(tmp_path, status="blocked")) == 2
    assert "the evidence behind it" in capsys.readouterr().err
    blocked = _goal(tmp_path, status="blocked", question_for_user="which?")
    assert _gate(tmp_path, blocked) == 0


def test_the_inductor_gate_waits_too(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))  # the hook's payload
    directory = tmp_path / inductor_goal.ARTIFACT_DIR
    directory.mkdir()
    (directory / "raw.json").write_text("{}")
    artifact = f"{inductor_goal.ARTIFACT_DIR}/raw.json"
    soon = datetime.datetime.now() + datetime.timedelta(hours=3)
    goal = {
        "status": "waiting",
        "waiting_for": "the corpus run",
        "wake_by": soon.isoformat(),
        "targets": [{"name": "t", "ratio": 0.5, "artifact": artifact}],
    }
    path = tmp_path / inductor_goal.GOAL_FILE

    def gate() -> int:
        path.write_text(json.dumps(goal))
        return inductor_goal.gate(str(path), str(tmp_path))

    assert gate() == 0
    goal["wake_by"] = (soon - datetime.timedelta(hours=4)).isoformat()
    assert gate() == 2
    assert "has passed" in capsys.readouterr().err
    goal["targets"][0]["ratio"] = 1.1
    assert gate() == 0  # met: a stale wait does not block
    goal["targets"][0]["ratio"] = 0.5
    goal["status"] = "running"
    assert gate() == 2
    assert "'waiting' + waiting_for + wake_by" in capsys.readouterr().err


@pytest.mark.parametrize("module", [check_goal, inductor_goal])
def test_a_blocked_stop_says_whose_goal_file_it_is(
    module: types.ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A later session in the checkout is gated by a run it did not start:
    # the task and the last write tell a run that is over from a live one.
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    entry = {"name": "a", "ratio": 0.5, "artifact": "x.json"}
    path = tmp_path / module.GOAL_FILE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"task": "sm", "shapes": [entry], "targets": [entry]}))
    written = datetime.datetime(2026, 8, 30, 12, 0).timestamp()
    os.utime(path, (written, written))
    assert module.gate(str(path), str(tmp_path)) == 2
    err = capsys.readouterr().err
    assert "task is 'sm', status 'running', last written 2026-08-30 12:00" in err
    assert "left it behind (its status is 'running'," in err and "ask the user" in err
    # A wait whose wake-up time has passed is another run's too: the message
    # gives its status beside the condition for moving the file.
    expired = {
        "status": "waiting",
        "waiting_for": "a search",
        "wake_by": "2026-08-30T13:00",
    }
    path.write_text(
        json.dumps({"task": "sm", "shapes": [entry], "targets": [entry], **expired})
    )
    assert module.gate(str(path), str(tmp_path)) == 2
    err = capsys.readouterr().err
    assert "has passed" in err and "status 'waiting'" in err
    assert "left it behind (its status is 'running'," in err
    # Moved away since it was read: no traceback from the hook.
    assert "last written unknown" in module.owner_hint({}, str(tmp_path / "gone"))


@pytest.mark.parametrize("module", [check_goal, inductor_goal])
def test_the_goal_file_is_the_scripts_checkout(
    module: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A session started in a parent directory has another project directory,
    # and the lookup must not depend on git reading the checkout.
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert Path(module.repo_root()) == REPO_ROOT


def _hook_command(skill: str) -> str:
    text = (SKILLS / skill / "SKILL.md").read_text()
    front_matter = text.split("---")[1]
    found = re.search(r"^\s*command: '(.*)'$", front_matter, re.MULTILINE)
    assert found is not None
    return found.group(1)


@pytest.mark.parametrize("skill", SKILL_NAMES)
def test_the_stop_hook_runs_the_project_directorys_checker(
    skill: str, tmp_path: Path
) -> None:
    command = _hook_command(skill)
    # A stand-in for the interpreter, which says what it was asked to run.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python3").write_text('#!/bin/sh\necho "ran $1 $2" >&2\nexit 2\n')
    (bin_dir / "python3").chmod(0o755)
    project = tmp_path / "project"
    project.mkdir()
    env = {"CLAUDE_PROJECT_DIR": str(project), "PATH": f"{bin_dir}:/usr/bin:/bin"}

    def run() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["sh", "-c", command],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )

    # No checker under the session's project directory (a session started
    # above the checkout): the stop goes through.
    missing = run()
    assert (missing.returncode, missing.stdout, missing.stderr) == (0, "", "")
    # A checker there is run, whichever checkout that directory is, and its
    # exit status is the hook's.
    script = project / ".claude/skills" / skill / "scripts/check_goal.py"
    script.parent.mkdir(parents=True)
    script.write_text("")
    blocking = run()
    assert blocking.returncode == 2
    assert blocking.stderr == f"ran {script} --gate\n"


def test_the_skill_names_the_checker_and_its_states() -> None:
    skill = (SKILLS / "cute-hillclimb/SKILL.md").read_text()
    assert ".agents/skills/cute-hillclimb/scripts/check_goal.py" in skill
    for state in ("`waiting`", "`paused`", "`blocked`"):
        assert state in skill
    for field in ("waiting_for", "wake_by", "paused_reason", "question_for_user"):
        assert f"`{field}`" in skill and f'"{field}"' in (check_goal.__doc__ or "")
    inductor = (SKILLS / "inductor-hillclimb/SKILL.md").read_text()
    for field in ("waiting", "waiting_for", "wake_by"):
        assert f'"{field}"' in inductor
        assert f'"{field}"' in (inductor_goal.__doc__ or "")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
