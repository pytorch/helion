"""Reproduce the Helion-on-Metal blog's numbers from this checkout: every
track of the benchmark campaign (benchmarks/metal/campaign), the DRAM copy
roofline, then the reduced tables and the report.

usage:
  python benchmarks/run_metal_campaign.py run OUT [--tracks N,...] [--cells TRACK=CELLS]
      [--extra-cells TRACK=CELLS] [--no-retry] [--foreign-gate PROC,TOTAL] [report options]
  python benchmarks/run_metal_campaign.py report OUT [report options]

report options: [--findings MD] [--previous-t1 DIR] [--previous-t2 DIR] [--session2 DIR]
  [--archive-url URL] [--t1-rerun OUT2 ...]; report alone: [--t4-run DIR ...]
  [--t4-verify-run DIR ...] [--t4-prefill-run DIR ...] [--t4-msl-identity JSON]

``run`` is the whole campaign, about 11 hours on an M5 Max without Track 4, which adds its
tune phases and cooled timing rounds (a 24-hour wall budget, past which it stops after the
unit in progress).  It needs the GPU
to itself: keep other GPU work (and heavy CPU work) off the machine for the
duration; it takes no GPU lock, so wrap it in yours.  In order:

  1. it refuses to start unless the checkout is clean (no local changes or
     untracked files), since every record names the commit it measured, and
     records the machine, the commit and the runtime versions in
     OUT/environment.json;
  2. Track 1 (OUT/t1): the tune phase, then the time phase: the operator
     suite plus the int4 fixed-(K, N) row sweep, A/A arms (helion, mlx) on the
     guard cells, cell order shuffled with seed 2026;
  3. every other track registered in ``supervisor.TRACKS`` that ``--tracks``
     names, likewise into OUT/t<N>, with its own default and A/A cells;
  4. one retry pass: cells that ended without enough clean blocks (or
     crashed, timed out, compiled or re-tuned while timing) run once more;
     the first record moves to time/attempts/;
  5. Track 3 (OUT/t3, ``campaign/track3``): the TorchInductor graphs, each in
     a fresh process; it needs better-benchmark at its pinned commit (the
     run refuses to start without it unless ``--tracks`` leaves 3 out);
  6. Track 4 (OUT/t4, ``campaign/track4``): Transformers + Helion against
     llama.cpp and mlx-lm on their own checkpoints, each engine in a fresh
     process; it needs the pinned checkpoints, llama.cpp build and hub of
     Helion kernels (the run refuses to start without them unless
     ``--tracks`` leaves 4 out);
  7. the DRAM copy roofline (OUT/roof.jsonl), measured once;
  8. ``report``: reduce into OUT/report (per-cell CSVs, reduced.json, Track
     3's t3_summary.json against the roofline, Track 4's t4_summary.json),
     the run's pins.json, and report.md with its charts.

It is resumable: rerun the same command after an interruption; finished
cells are skipped (the supervisor's fingerprints) and the report is redone.
TERM, INT or HUP stop the running step's process group, then this script.
Every step's output goes to OUT/campaign.log; OUT/campaign.lock (holding
the running command's pid) keeps a second command out of OUT.  The exit
status is nonzero when a step failed, after the report of what finished.

``--cells TRACK=CELLS`` (repeatable; CELLS comma-separated) times those
cells instead of the track's suite (``t3=ID,...``: those graphs of Track 3;
``t4=NAME,...``: those checkpoints of Track 4); ``--extra-cells TRACK=CELLS`` (CELLS
';'-separated) replaces its supplementary cells (Track 1's default: the int4
row sweep, none with --cells).  ``--foreign-gate PROC,TOTAL`` raises the
foreign-CPU gate for a machine whose own background services pass the
default (80 % for one process, 300 % in total) all the time.

``report --t4-run DIR`` (repeatable) takes Plot 4 from those Track 4 run directories (each
made by ``python -m benchmarks.metal.campaign.track4 run``) instead of OUT/t4: the report
step reduces them into one summary (``--t4-msl-identity JSON``: the MSL-identity record a
join of runs at different Helion heads cites).  Each must have run on OUT's machine with
its Python and torch; its Helion commit may differ, and the report names each directory's
(one directory alone must be at the campaign's commit).  ``--t4-verify-run DIR`` (repeatable,
with ``--t4-run``) adds a verify-only Track 4 run (``track4 run --verify-only``) whose verify
rows replace those of its checkpoints, and ``--t4-prefill-run DIR`` a prefill-only one
(``track4 run --prefill-only``) whose prefill rows do, under the same machine check.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import time
from typing import IO
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.metal.campaign import roofline  # noqa: E402
from benchmarks.metal.campaign import track3  # noqa: E402
from benchmarks.metal.campaign import track4  # noqa: E402
from benchmarks.metal.campaign.supervisor import TRACKS  # noqa: E402
from benchmarks.metal.campaign.supervisor import t2_mlx_lm_problem  # noqa: E402
from benchmarks.metal.campaign.track3 import reduction as track3_reduction  # noqa: E402
from benchmarks.metal.campaign.track4 import reduction as track4_reduction  # noqa: E402

CAMPAIGN = REPO_ROOT / "benchmarks" / "metal" / "campaign"
INT4_SWEEP = ";".join(
    f"int4_gemm:@B={m},L=1,K=8192,N=7168" for m in (1, 2, 4, 8, 16, 32, 64)
)
RETRY = (
    "unavailable_thermal,foreign_cpu,deadline,incomplete,timeout,crash,"
    "compiled_during_timing,missing_gpu_time,retuned"
)
# Settings the campaign sets itself, or that change a provider (Inductor's
# and Dynamo's, for torch.compile); stray ones in the caller's environment
# would change what is measured.  HELION_METAL_BENCH_HOME (where the timer's
# build is cached) is kept.
STRAY = (
    "HELION_",
    "METAL_CAMPAIGN_",
    "MLX_",
    "PYTORCH_MPS_",
    "TORCHINDUCTOR_",
    "TORCHDYNAMO_",
)


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout
    except OSError:
        return ""


def _field(text: str, key: str) -> str | None:
    match = re.search(rf"^\s*{re.escape(key)}: (.+)$", text, re.MULTILINE)
    return match[1].strip() if match else None


def machine() -> dict[str, Any]:
    """The Mac this process runs on, for the report's machine table."""
    hw = _run(["system_profiler", "SPHardwareDataType"])
    uuid = _field(hw, "Hardware UUID")
    gpu = _run(["system_profiler", "SPDisplaysDataType"])
    chip = (
        _field(hw, "Chip") or _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
    )
    cores = _field(gpu, "Total Number of Cores")
    cpu = _field(hw, "Total Number of Cores")
    memory = _field(hw, "Memory") or ""
    xcode = " ".join(_run(["xcodebuild", "-version"]).split())
    battery = _run(["pmset", "-g", "batt"])
    return {
        "chassis": ", ".join(
            x for x in (_field(hw, "Model Name"), _field(hw, "Model Identifier")) if x
        ),
        "chip": chip,
        "soc": chip
        + (f" ({cores}-core GPU" if cores else "")
        + (f"; {cpu} CPU cores)" if cpu else (")" if cores else "")),
        "ram_gb": int(memory.split()[0]) if memory.split() else None,
        "macos": f"{platform.mac_ver()[0]} ({_run(['sw_vers', '-buildVersion']).strip()})",
        "metal": xcode or "Command Line Tools (no Xcode)",
        "power": "AC power" if "AC Power" in battery else "battery power",
        # Tells two Macs of one model apart without publishing either's
        # hardware UUID (None when system_profiler does not show it).
        "id": hashlib.sha256(uuid.encode()).hexdigest()[:12] if uuid else None,
    }


# What makes two runs' machines the same machine.
MACHINE_IDENTITY = ("id", "chassis", "chip", "soc", "ram_gb", "macos")


def git(*args: str) -> str:
    return _run(["git", "-C", str(REPO_ROOT), *args]).strip()


def helion_ref(sha: str) -> str:
    """The commit as the report names it: sha, its place on main, subject, date."""
    subject = git("log", "-1", "--format=%s", sha)
    date = git("log", "-1", "--format=%cd", "--date=format:%Y-%m-%d %H:%M %z", sha)
    base = git("merge-base", sha, "origin/main")
    ahead = git("rev-list", "--count", f"{base}..{sha}") if base else ""
    if base and ahead not in ("", "0"):
        on = f"pytorch/helion main {base[:9]} + {ahead} commits; "
    else:
        on = "pytorch/helion main; " if base else ""
    return f"{sha} ({on}'{subject}', {date})"


def runtime_versions(python: str) -> dict[str, str | None]:
    probe = (
        "import json, platform, importlib.metadata as m\n"
        "def v(name):\n"
        "    try:\n"
        "        return m.version(name)\n"
        "    except m.PackageNotFoundError:\n"
        "        return None\n"
        "print(json.dumps({'python': platform.python_version(), 'torch': v('torch'),"
        " 'mlx': v('mlx'), 'mlx_lm': v('mlx-lm')}))"
    )
    return json.loads(_run([python, "-c", probe]) or "{}")


def clean_env(foreign_gate: str | None) -> tuple[dict[str, str], list[str]]:
    env = dict(os.environ)
    dropped = sorted(
        k
        for k in env
        if (k.startswith(STRAY) and k != "HELION_METAL_BENCH_HOME") or k == "PYTHONPATH"
    )
    for k in dropped:
        del env[k]
    env.update(
        METAL_CAMPAIGN_SPINNER="1",
        METAL_CAMPAIGN_SPINNER_MODE="dual",
        METAL_CAMPAIGN_BLOCKS_PER_REGIME="3",
        PYTHONUNBUFFERED="1",
    )
    if foreign_gate:
        proc, total = foreign_gate.split(",")
        env.update(
            METAL_CAMPAIGN_FOREIGN_PROC_PCT=proc, METAL_CAMPAIGN_FOREIGN_TOTAL_PCT=total
        )
    return env, dropped


class Steps:
    """Runs each step in its own process group, logging to OUT/campaign.log.

    A signal stops the running step's whole group (a supervisor kills its
    worker's own session on TERM), then this process."""

    def __init__(self, out: Path, env: dict[str, str]) -> None:
        self.out = out
        self.env = env
        self.log = out / "campaign.log"
        self.child: subprocess.Popen[bytes] | None = None
        self.failed: list[str] = []
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            # Under nohup a hangup stays ignored.
            if signal.getsignal(sig) is not signal.SIG_IGN:
                signal.signal(sig, self._on_signal)

    def say(self, text: str) -> None:
        line = f"=== {time.strftime('%F %T')} {text}"
        print(line, flush=True)
        with open(self.log, "a") as f:
            f.write(line + "\n")

    def run(self, name: str, cmd: list[str]) -> int:
        self.say(name)
        with open(self.log, "ab") as f:
            self.child = subprocess.Popen(
                cmd,
                cwd=REPO_ROOT,
                env=self.env,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            rc = self.child.wait()
        self.child = None
        if rc:
            self.failed.append(name)
            self.say(f"{name}: exit status {rc}")
        return rc

    def _on_signal(self, signum: int, frame: object) -> None:
        child = self.child
        if child is not None and child.returncode is None:
            self.say(f"signal {signum}: stopping process group {child.pid}")
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)
            # Reap with os.waitpid, not child.wait(): the main thread may be
            # inside child.wait(), holding Popen's (non-reentrant) waitpid lock.
            end = time.time() + 60
            while time.time() < end:
                try:
                    if os.waitpid(child.pid, os.WNOHANG)[0]:
                        break
                except ChildProcessError:
                    break
                time.sleep(0.05)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
        raise SystemExit(128 + signum)


def t4_checkpoints(args: argparse.Namespace) -> list[str]:
    """Track 4's checkpoints: ``--cells t4=NAME,...`` or all of them."""
    cells = dict(x.split("=", 1) for x in args.cells)
    return cells["t4"].split(",") if "t4" in cells else list(track4.pins.CHECKPOINTS)


def track_args(args: argparse.Namespace, name: str, out: Path) -> list[str]:
    cells = dict(x.split("=", 1) for x in args.cells)
    extra = dict(x.split("=", 1) for x in args.extra_cells)
    sel = ["--cells", cells[name]] if name in cells else []
    default_extra = INT4_SWEEP if name == "t1" and name not in cells else ""
    return [
        "--track",
        name,
        "--out",
        str(out / name),
        "--cache",
        str(out / name / "helion_cache"),
        *sel,
        "--extra-cells",
        extra.get(name, default_extra),
        "--cap-s",
        "1800",
    ]


TIME_ARGS = ["--shuffle-seed", "2026", "--aa", "helion,mlx", "--aa-cells", "guard"]


def pins_for_run(out: Path) -> dict[str, Any]:
    """benchmarks/metal/campaign/pins.json plus this run's machine, commit and
    measured runtime versions (warning where they differ from the pins)."""
    pins = json.loads((CAMPAIGN / "pins.json").read_text())
    env_path = out / "environment.json"
    environment: dict[str, Any]
    if env_path.exists():
        environment = json.loads(env_path.read_text())
    else:
        # Records from elsewhere: the machine and commit that took them are
        # not known here, so the report says so rather than naming this one.
        print(f"report: {env_path} is missing; machine and commit unknown")
        environment = {
            "machine": {
                "chip": None,
                "chassis": "unknown machine (no environment.json)",
            },
            "helion_ref": "unknown (no environment.json)",
            "runtime_versions": {},
        }
    # The machine id only tells resumes apart; it is not published.
    pins["machine"] = {k: v for k, v in environment["machine"].items() if k != "id"}
    pins["pinned_versions"]["helion_ref"] = environment["helion_ref"]
    if environment.get("helion_commit"):
        pins["helion_commit"] = environment["helion_commit"]
    runtime = environment["runtime_versions"]
    pins["runtime_versions"] = runtime
    for key, want in pins["install"]["versions"].items():
        if runtime.get(key) != want:
            print(f"pins: WARNING {key} {runtime.get(key)} differs from the pin {want}")
    return pins


def provenance(
    out: Path, environment: dict[str, Any]
) -> tuple[dict[str, Any], str | None]:
    """OUT's environment.json, written on the first run; a resumed run must
    match its machine, commit and software stack (the supervisors'
    fingerprints cover the commit and torch and MLX, not the machine).
    Returns the recorded environment and a reason to refuse, if any."""
    env_path = out / "environment.json"
    if env_path.exists():
        before = json.loads(env_path.read_text())
        if (before.get("machine") or {}).get("id") is None or environment[
            "machine"
        ].get("id") is None:
            return before, f"{out}: no machine id to resume by (Hardware UUID)"
        for key in ("helion_commit", "machine", "runtime_versions"):
            was, now = before.get(key), environment[key]
            if key == "machine":  # its identity; the power source may change
                was, now = (
                    {k: m.get(k) for k in MACHINE_IDENTITY} for m in (was or {}, now)
                )
            if was != now:
                return (
                    before,
                    f"{out} holds a run with another {key}: {was} (now {now})",
                )
        return before, None
    if (
        any(out.glob("t*/*/*.json"))
        or (out / "t3" / "settings.json").exists()
        or (out / "t4" / "settings.json").exists()
        or (out / "roof.jsonl").exists()
    ):
        return environment, (
            f"{out} holds records but no environment.json, so where they were "
            "measured is unknown; use a new output directory"
        )
    env_path.write_text(json.dumps(environment, indent=2) + "\n")
    return environment, None


def writing_supervisor(out: Path, held: list[IO[str]]) -> Path | None:
    """A track directory of OUT whose supervisor is still running (a run
    whose driver was killed outright); the free locks are taken into
    ``held`` and kept while their records are read."""
    for lock_path in sorted(out.glob("t*/supervisor.lock")):
        lock = open(lock_path)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            return lock_path.parent
        held.append(lock)
    return None


def joined_run_directories(summary: Path) -> list[str]:
    """The run directories ``summary``, a Track 4 summary, joins (empty when it holds one and
    no verify-only or prefill-only run, or is missing or unreadable: the report step then
    reduces OUT/t4 again)."""
    try:
        data = json.loads(summary.read_text())
    except (FileNotFoundError, ValueError):
        return []
    runs = data.get("runs") or []
    phase_runs = (data.get("verify_runs") or []) + (data.get("prefill_runs") or [])
    # A recorded path is relative to the summary's directory (track4's reduce writes it so).
    return (
        [
            str((summary.parent / r["path"]).resolve()) if r.get("path") else r["dir"]
            for r in runs
        ]
        if len(runs) + len(phase_runs) > 1
        else []
    )


def joined_entry_problem(summary: Path, t4: Path) -> str | None:
    """Why the entry of ``summary`` (a Track 4 summary joining run directories) for ``t4`` is
    not that run as its settings now hold it (Helion head, checkpoints, Python, torch, chip),
    so that a summary copied from another campaign is not kept; None when it is."""
    settings = json.loads((t4 / "settings.json").read_text())
    have = {
        "helion_head": settings["request"].get("helion_head"),
        "checkpoints": settings["request"].get("checkpoints"),
        "python": settings["request"].get("python"),
        "torch": settings["request"].get("torch"),
        "chip": settings.get("chip"),
    }
    for run in json.loads(summary.read_text()).get("runs") or []:
        if run.get("path") and (summary.parent / run["path"]).resolve() == t4.resolve():
            differ = [k for k, v in have.items() if run.get(k) != v]
            return (
                f"{summary}'s entry for {t4} differs from it: {', '.join(differ)}"
                if differ
                else None
            )
    return f"{summary} records no path to {t4}"


def t1_rerun_problem(main: dict[str, Any], rerun: Path) -> str | None:
    """Why ``rerun``, a later run directory whose Track 1 cells the report
    takes in place of the main run's, cannot be joined to the run whose
    environment is ``main``: it holds no Track 1 records or no
    environment.json, either environment records no machine id or no
    runtime versions, or it ran on another machine or software stack. Its
    Helion commit and macOS may differ: the report names them."""
    if not any((rerun / "t1" / "time").glob("*.json")):
        return f"{rerun} holds no Track 1 records (t1/time)"
    env_path = rerun / "environment.json"
    if not env_path.exists():
        return f"{rerun} has no environment.json to check the join against"
    envs = (main, json.loads(env_path.read_text()))
    for env, name in zip(envs, ("the main run", str(rerun)), strict=True):
        # The same machine and stack are shown by recorded values only.
        if (env.get("machine") or {}).get("id") is None:
            return f"{name}: no machine id to check the join by (Hardware UUID)"
        if not env.get("runtime_versions"):
            return f"{name}: no runtime versions to check the join by"
    for key in ("machine", "runtime_versions"):
        was, now = envs[0].get(key), envs[1].get(key)
        if key == "machine":
            was, now = (
                {k: m.get(k) for k in MACHINE_IDENTITY if k != "macos"}
                for m in (was or {}, now or {})
            )
        if was != now:
            return f"{rerun} ran with another {key}: {now} (the main run: {was})"
    return None


def t1_rerun_pins(rerun: Path, cells: list[str], held: list[str]) -> dict[str, Any]:
    """What the report says of a joined re-run: its directory, the Helion
    commit and macOS it ran with, when it started, the cells (and their
    operators) the report takes from it, and every cell it holds (the
    selection that reproduces it)."""
    env = json.loads((rerun / "environment.json").read_text())
    return {
        "dir": str(rerun),
        "helion_commit": env.get("helion_commit"),
        "macos": (env.get("machine") or {}).get("macos"),
        "started": env.get("started"),
        "cells": cells,
        "kernels": sorted({c.partition(":")[0] for c in cells}),
        "held": held,
    }


def t4_run_problem(main: dict[str, Any], t4: Path) -> str | None:
    """Why ``t4``, a Track 4 run directory the report takes Plot 4 from in place of OUT/t4
    (``--t4-run``), cannot join the campaign whose environment is ``main``: it is no Track 4
    run directory (no settings.json), or it ran on another machine or chip, with another
    Python or torch, or either side records no machine id.  Its Helion commit may differ:
    the report names each directory's."""
    if not (t4 / "settings.json").is_file():
        return f"--t4-run {t4} has no settings.json (not a Track 4 run directory)"
    if (main.get("machine") or {}).get("id") is None:
        return "the campaign records no machine id to check --t4-run by"
    return track4.provenance_problem(t4, main, commit=False)


def t4_writing(runs: list[Path], held: list[IO[str]]) -> Path | None:
    """A ``--t4-run`` directory whose Track 4 driver still holds its supervisor lock; the free
    locks are taken into ``held`` and kept while its records are read (a lock already held,
    such as OUT/t4's from ``writing_supervisor``, is not taken twice)."""
    taken = {Path(lock.name).resolve() for lock in held}
    for t4 in runs:
        lock_path = t4 / track4.LOCK
        if not lock_path.exists() or lock_path.resolve() in taken:
            continue
        taken.add(lock_path.resolve())
        lock = open(lock_path)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            return t4
        held.append(lock)
    return None


def t4_input_problem(
    runs: list[Path],
    identity: Path | None,
    out: Path,
    verify: list[Path] | None = None,
    prefill: list[Path] | None = None,
) -> str | None:
    """Why ``--t4-run``/``--t4-verify-run``/``--t4-prefill-run``/``--t4-msl-identity`` cannot
    be used: a record, verify-only or prefill-only runs without directories, a record naming
    no file, or one directory at another Helion commit than the campaign's (the report would
    credit Plot 4 to the campaign's commit: join it with another run directory, or measure it
    as OUT/t4)."""
    if identity and not runs:
        return "--t4-msl-identity needs --t4-run"
    if verify and not runs:
        return "--t4-verify-run needs --t4-run"
    if prefill and not runs:
        return "--t4-prefill-run needs --t4-run"
    if identity and not identity.is_file():
        return f"--t4-msl-identity {identity} is not a file"
    env_path, settings = (
        out / "environment.json",
        runs[0] / "settings.json" if runs else None,
    )
    if len(runs) == 1 and settings and settings.is_file() and env_path.is_file():
        head = json.loads(settings.read_text())["request"].get("helion_head")
        if head != json.loads(env_path.read_text()).get("helion_commit"):
            return (
                f"--t4-run {runs[0]} alone is at Helion {str(head)[:9]}, not the campaign's "
                "commit: join it with another run directory, or measure it as OUT/t4"
            )
    return None


def report(args: argparse.Namespace, out: Path, steps: Steps) -> int:
    held: list[IO[str]] = []
    for d in (out, *args.t1_rerun):
        busy = writing_supervisor(d, held)
        if busy is not None:
            steps.say(f"REFUSED: a supervisor is still writing {busy}")
            return 2
    busy = t4_writing([*args.t4_run, *args.t4_verify_run, *args.t4_prefill_run], held)
    if busy is not None:
        steps.say(f"REFUSED: a supervisor is still writing {busy}")
        return 2
    if args.t1_rerun and not (out / "environment.json").exists():
        steps.say(f"REFUSED: {out} has no environment.json to check the join against")
        return 2
    for rerun in args.t1_rerun:
        main_env = json.loads((out / "environment.json").read_text())
        problem = t1_rerun_problem(main_env, rerun)
        if problem:
            steps.say(f"REFUSED: {problem}")
            return 2
    given: list[dict[str, Any]] = []
    if args.t1_rerun:
        # The join's own refusals (reduce applies them too), before any step;
        # and the cells the report takes from each directory.
        from benchmarks.metal.campaign import reduce as t1_reduce

        _, given, problems = t1_reduce.join_reruns(
            t1_reduce.load_rows(out / "t1"), [d / "t1" for d in args.t1_rerun]
        )
        if problems:
            steps.say(f"REFUSED to join: {'; '.join(problems)}")
            return 2
    # Imported here: the report pulls in matplotlib and torch, which the
    # driver's measurement steps do not need in this process.
    from benchmarks.metal.campaign.report import input_problem

    problem = input_problem(args.findings, args.session2) or t4_input_problem(
        args.t4_run, args.t4_msl_identity, out, args.t4_verify_run, args.t4_prefill_run
    )
    if problem:
        steps.say(f"REFUSED: {problem}")
        return 2
    rdir = out / "report"
    rdir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    cmd = [py, "-m", "benchmarks.metal.campaign.reduce", "--out", str(rdir)]
    for name in ("t1", "t2"):
        if (out / name / "time").exists():
            cmd += [f"--{name}", str(out / name)]
    for rerun in args.t1_rerun:
        cmd += ["--t1-rerun", str(rerun / "t1")]
    if (out / "roof.jsonl").exists():
        cmd += ["--roof", str(out / "roof.jsonl")]
    for flag in ("previous_t1", "previous_t2"):
        if getattr(args, flag):
            cmd += [f"--{flag.replace('_', '-')}", str(getattr(args, flag))]
    rc = steps.run("reduce", cmd)
    if rc:
        return rc
    # Track 3's outputs in report/ come from this call's reduction or not
    # at all: a summary left there by an earlier or standalone reduction
    # did not pass the check.
    for name in track3_reduction.OUTPUTS:
        (rdir / name).unlink(missing_ok=True)
    reduced_t3 = False
    if (out / "t3" / "matrix.csv").exists():
        env_path = out / "environment.json"
        t3_problem = (
            track3.provenance_problem(out / "t3", json.loads(env_path.read_text()))
            if env_path.exists()
            else f"{out} has no environment.json to check Track 3 against"
        )
        if t3_problem:
            steps.say(f"t3 reduce: REFUSED: {t3_problem}")
            steps.failed.append("t3 reduce")
        else:
            roof = (
                ["--roof-gbps", repr(roofline.roof_gbps(out / "roof.jsonl"))]
                if (out / "roof.jsonl").exists()
                else []
            )
            rc = steps.run(
                "t3 reduce",
                [
                    py,
                    "-m",
                    "benchmarks.metal.campaign.track3",
                    "reduce",
                    str(out / "t3"),
                    *roof,
                    "--to",
                    str(rdir),
                ],
            )
            if rc:
                return rc
            reduced_t3 = True
    # Track 4 likewise, but a summary that joins several run directories (made by
    # track4's reduce of them) is kept: reducing OUT/t4 alone would drop the join.  With
    # --t4-run, Plot 4 comes from the directories given instead, whatever OUT/t4 holds.
    joined = rdir / "t4_summary.json"
    dirs = [] if args.t4_run else joined_run_directories(joined)
    env_path = out / "environment.json"
    reduced_t4 = False
    if args.t4_run:
        main_env = json.loads(env_path.read_text()) if env_path.exists() else None
        problem = (
            f"{out} has no environment.json to check --t4-run against"
            if main_env is None
            else next(
                filter(
                    None,
                    (
                        t4_run_problem(main_env, t4)
                        for t4 in [
                            *args.t4_run,
                            *args.t4_verify_run,
                            *args.t4_prefill_run,
                        ]
                    ),
                ),
                None,
            )
        )
        for name in track4_reduction.OUTPUTS:
            (rdir / name).unlink(missing_ok=True)
        if problem:
            steps.say(f"t4 reduce: REFUSED: {problem}")
            steps.failed.append("t4 reduce")
        else:
            cmd = [py, "-m", "benchmarks.metal.campaign.track4", "reduce"]
            cmd += [*map(str, args.t4_run), "--to", str(rdir)]
            for v in args.t4_verify_run:
                cmd += ["--verify-run", str(v)]
            for v in args.t4_prefill_run:
                cmd += ["--prefill-run", str(v)]
            if args.t4_msl_identity:
                cmd += ["--msl-identity", str(args.t4_msl_identity)]
            rc = steps.run("t4 reduce", cmd)
            if rc:
                return rc
            reduced_t4 = True
    elif dirs:
        # A joined summary is kept, never reduced over: it counts with OUT/t4 among its
        # directories (which agree on machine and Python side: track4's reduce) and OUT/t4
        # matching this run's environment; otherwise Plot 4 is left out, and the summary kept.
        problem = (
            f"{joined} joins run directories without {out / 't4'}"
            if (out / "t4").resolve() not in {Path(d).resolve() for d in dirs}
            else f"{out / 't4'} has no settings.json to check against"
            if not (out / "t4" / "settings.json").exists()
            else joined_entry_problem(joined, out / "t4")
            or (
                track4.provenance_problem(out / "t4", json.loads(env_path.read_text()))
                if env_path.exists()
                else f"{out} has no environment.json to check Track 4 against"
            )
        )
        if problem:
            steps.say(f"t4 reduce: REFUSED: {problem}")
            steps.failed.append("t4 reduce")
        else:
            steps.say(
                f"t4 reduce: kept {joined}, which joins {len(dirs)} run directories"
            )
            reduced_t4 = True
    else:
        for name in track4_reduction.OUTPUTS:
            (rdir / name).unlink(missing_ok=True)
    if not args.t4_run and not dirs and (out / "t4" / "settings.json").exists():
        t4_problem = (
            track4.provenance_problem(out / "t4", json.loads(env_path.read_text()))
            if env_path.exists()
            else f"{out} has no environment.json to check Track 4 against"
        )
        if t4_problem:
            steps.say(f"t4 reduce: REFUSED: {t4_problem}")
            steps.failed.append("t4 reduce")
        else:
            rc = steps.run(
                "t4 reduce",
                [
                    py,
                    "-m",
                    "benchmarks.metal.campaign.track4",
                    "reduce",
                    str(out / "t4"),
                    "--to",
                    str(rdir),
                ],
            )
            if rc:
                return rc
            reduced_t4 = True
    pins = pins_for_run(out)
    if args.t1_rerun:
        pins["t1_reruns"] = [
            t1_rerun_pins(d, g["cells"], g["held"])
            for d, g in zip(args.t1_rerun, given, strict=True)
        ]
    (rdir / "pins.json").write_text(json.dumps(pins, indent=2) + "\n")
    cmd = [py, "-m", "benchmarks.metal.campaign.report", str(rdir), "--out", str(rdir)]
    cmd += ["--pins", str(rdir / "pins.json")]
    if reduced_t3:
        cmd += ["--t3", str(rdir / "t3_summary.json")]
    if reduced_t4:
        cmd += ["--t4", str(rdir / "t4_summary.json")]
    for flag in ("findings", "session2", "archive_url"):
        value = getattr(args, flag)
        if value:
            cmd += [f"--{flag.replace('_', '-')}", str(value)]
    rc = steps.run("report", cmd)
    if not rc:
        steps.say(f"report: {rdir / 'report.md'}")
    return rc


def run(args: argparse.Namespace, out: Path, steps: Steps) -> int:
    held: list[IO[str]] = []
    busy = writing_supervisor(out, held)
    for lock in held:
        lock.close()
    if busy is not None:
        steps.say(f"REFUSED: a supervisor is still writing {busy}")
        return 2
    dirty = _run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"])
    if dirty:
        steps.say(
            "REFUSED: the checkout has local changes or untracked files "
            "(the records name its commit; put OUT outside it):\n" + dirty
        )
        return 2
    # The tracks and their prerequisites, before provenance() records this run.
    wanted = (
        args.tracks.split(",")
        if args.tracks
        else [*(t[1:] for t in sorted(TRACKS)), "3", "4"]
    )
    # Tracks 3 and 4 are no supervisor tracks: their own drivers run them after the others.
    with_t3 = "3" in wanted
    with_t4 = "4" in wanted
    tracks = [f"t{n}" for n in wanted if n not in ("3", "4")]
    unknown = [t for t in tracks if t not in TRACKS]
    if unknown:
        steps.say(f"REFUSED: no track {unknown} in this checkout ({sorted(TRACKS)})")
        return 2
    problem = t2_mlx_lm_problem() if "t2" in tracks else None
    if problem:
        steps.say(
            f"REFUSED: Track 2: {problem}; install it (benchmarks/metal/README.md) "
            "or leave Track 2 out with --tracks"
        )
        return 2
    problem = track3.better_benchmark_problem() if with_t3 else None
    if problem:
        steps.say(
            f"REFUSED: Track 3: {problem}; check it out (benchmarks/metal/README.md) "
            "or leave Track 3 out with --tracks"
        )
        return 2
    t4_names = t4_checkpoints(args)
    if with_t4:
        unknown = sorted(set(t4_names) - set(track4.pins.CHECKPOINTS))
        found = (
            [f"no checkpoints {unknown} ({sorted(track4.pins.CHECKPOINTS)})"]
            if unknown
            else track4.quick_problems(t4_names)
        )
        if found:
            steps.say(
                f"REFUSED: Track 4: {'; '.join(found)}; set it up (benchmarks/metal/README.md) "
                "or leave Track 4 out with --tracks"
            )
            return 2
    sha = git("rev-parse", "HEAD")
    environment: dict[str, Any] = {
        "machine": machine(),
        "helion_ref": helion_ref(sha),
        "helion_commit": sha,
        "runtime_versions": runtime_versions(sys.executable),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    # The report step joins these: refuse one from elsewhere before
    # provenance() records this run, so a refusal leaves OUT as it was.
    for rerun in args.t1_rerun:
        problem = t1_rerun_problem(environment, rerun)
        if problem:
            steps.say(f"REFUSED: {problem}")
            return 2
    environment, refusal = provenance(out, environment)
    if refusal:
        steps.say(f"REFUSED: {refusal}")
        return 2
    steps.say(f"helion {environment['helion_ref']}; {environment['runtime_versions']}")
    sup = [sys.executable, "-m", "benchmarks.metal.campaign.supervisor"]
    for name in tracks:
        base = track_args(args, name, out)
        steps.run(f"{name} tune", [*sup, *base, "--phase", "tune"])
        steps.run(f"{name} time", [*sup, *base, "--phase", "time", *TIME_ARGS])
    if not args.no_retry:
        for name in tracks:
            steps.run(
                f"{name} retry pass",
                [
                    *sup,
                    *track_args(args, name, out),
                    "--phase",
                    "time",
                    *TIME_ARGS,
                    "--retry",
                    RETRY,
                    "--only-retry",
                ],
            )
    if with_t3:
        cells = dict(x.split("=", 1) for x in args.cells)
        ids = ["--ids", cells["t3"]] if "t3" in cells else []
        steps.run(
            "t3",
            [
                sys.executable,
                "-m",
                "benchmarks.metal.campaign.track3",
                "run",
                str(out / "t3"),
                "--expected-head",
                sha,
                *ids,
            ],
        )
    if with_t4:
        steps.run(
            "t4",
            [
                sys.executable,
                "-m",
                "benchmarks.metal.campaign.track4",
                "run",
                str(out / "t4"),
                "--expected-head",
                sha,
                "--checkpoints",
                ",".join(t4_names),
            ],
        )
    if not (out / "roof.jsonl").exists():
        steps.run(
            "copy roofline",
            [
                sys.executable,
                "-m",
                "benchmarks.metal.campaign.roofline",
                str(out / "roof.jsonl"),
            ],
        )
    if (out / "roof.jsonl").exists():
        steps.say(f"roofline {roofline.roof_gbps(out / 'roof.jsonl'):.1f} GB/s")
    return report(args, out, steps)


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Reproduce the Helion-on-Metal blog's numbers from this checkout."
    )
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("out", type=Path)
        p.add_argument("--previous-t1", type=Path, help="earlier snapshot's Track 1")
        p.add_argument("--previous-t2", type=Path, help="earlier snapshot's Track 2")
        p.add_argument(
            "--findings", type=Path, help="narrative Markdown for the report"
        )
        p.add_argument("--session2", type=Path, help="a second session's report dir")
        p.add_argument("--archive-url", help="the data archive's URL")
        p.add_argument(
            "--t1-rerun",
            type=Path,
            action="append",
            default=[],
            metavar="OUT2",
            help="a later run directory on the same machine and software stack "
            "whose Track 1 cells replace OUT's same cells (repeatable)",
        )
        if name == "report":
            p.add_argument(
                "--t4-run",
                type=Path,
                action="append",
                default=[],
                metavar="DIR",
                help="Track 4 run directory for Plot 4 instead of OUT/t4 (repeatable)",
            )
            p.add_argument(
                "--t4-verify-run",
                type=Path,
                action="append",
                default=[],
                metavar="DIR",
                help="a verify-only Track 4 run whose verify rows replace its "
                "checkpoints' (repeatable)",
            )
            p.add_argument(
                "--t4-prefill-run",
                type=Path,
                action="append",
                default=[],
                metavar="DIR",
                help="a prefill-only Track 4 run whose prefill rows replace its "
                "checkpoints' (repeatable)",
            )
            p.add_argument(
                "--t4-msl-identity",
                type=Path,
                metavar="JSON",
                help="the MSL-identity record a join of --t4-run directories cites",
            )
        else:
            # run's report step takes Plot 4 from OUT/t4, which it measures.
            p.set_defaults(
                t4_run=[], t4_verify_run=[], t4_prefill_run=[], t4_msl_identity=None
            )
        if name == "run":
            p.add_argument(
                "--tracks", help="track numbers, comma-separated (default: all)"
            )
            p.add_argument(
                "--cells", action="append", default=[], metavar="TRACK=CELLS"
            )
            p.add_argument(
                "--extra-cells", action="append", default=[], metavar="TRACK=CELLS"
            )
            p.add_argument("--no-retry", action="store_true")
            p.add_argument("--foreign-gate", metavar="PROC,TOTAL")
    args = ap.parse_args(argv)
    # Steps run from the checkout's root: resolve paths against the caller's.
    for name in (
        "previous_t1",
        "previous_t2",
        "findings",
        "session2",
        "t4_msl_identity",
    ):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    args.t1_rerun = [d.resolve() for d in args.t1_rerun]
    args.t4_run = [d.resolve() for d in args.t4_run]
    args.t4_verify_run = [d.resolve() for d in args.t4_verify_run]
    args.t4_prefill_run = [d.resolve() for d in args.t4_prefill_run]
    return args


def main(argv: list[str]) -> None:
    args = parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # One command per output directory, for its whole life.
    lock = open(out / "campaign.lock", "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.seek(0)
        raise SystemExit(
            f"REFUSED: {lock.read().strip() or 'another command'} holds {out}"
        ) from None
    lock.seek(0)
    lock.truncate()
    lock.write(f"pid {os.getpid()}\n")
    lock.flush()
    env, dropped = clean_env(args.foreign_gate if args.command == "run" else None)
    steps = Steps(out, env)
    if dropped:
        steps.say(f"unset from the environment: {' '.join(dropped)}")
    rc = run(args, out, steps) if args.command == "run" else report(args, out, steps)
    if not rc and steps.failed:
        steps.say(
            f"FAILED steps: {', '.join(steps.failed)} (the report covers what finished)"
        )
        rc = 1
    sys.exit(rc)


if __name__ == "__main__":
    main(sys.argv[1:])
