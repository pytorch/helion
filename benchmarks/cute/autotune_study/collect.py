"""Run instrumented autotune jobs for the search study, one GPU per runner.

    python collect.py plan --run-dir RUN --worktree WT --arm lfbo-full --corpus bb
    scripts/gpu_board.py run --gpus 0 --purpose "..." -- \\
        python collect.py run --run-dir RUN --worktree WT --gpu 0 --wait
    python collect.py status --run-dir RUN

A job is one cold autotune of one benchmark target under one arm (a search
algorithm with its effort and environment), in a fresh process under
``instrument.py``. ``plan`` appends jobs to ``RUN/jobs.jsonl``, each with its
whole environment, so a runner never has to be restarted to learn of a new
arm. Any number of ``run`` processes, one per GPU, take the jobs. A job's
directory (``RUN/jobs/<arm>/<name>``) is its claim: a runner skips a job whose
directory exists, unless the process that claimed it is gone and left no
``status.json``, in which case it sets the directory aside
(``<name>.stale<k>``) and runs the job again.

A runner reads ``RUN/control.json`` before every job, and nothing else
redirects it::

    {"default": {"arms": ["oat", "lfbo-full"]},
     "gpus": {"1": {"arms": ["heur10"], "stop": false}}}

``arms`` lists the arms the runner takes, the first one with a job left
first (no list: every arm, in the order of ``jobs.jsonl``); ``stop`` ends the
runner after its current job, which gives its GPU back. SIGTERM ends it at
once: it ends its job's process group and leaves the job for another runner.

The jobs run the code of ``--worktree`` (a checkout nothing edits while the
study runs), not of the checkout this script is in.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any

HERE = Path(__file__).resolve().parent
INSTRUMENT = HERE / "instrument.py"

# Preset arms: the environment of every job of the arm and the wall-clock
# limit of one job. ``plan --arm NAME --arm-env KEY=VALUE`` defines others.
ARMS: dict[str, dict[str, Any]] = {
    "lfbo-full": {
        "env": {"HELION_AUTOTUNER": "LFBOTreeSearch", "HELION_AUTOTUNE_EFFORT": "full"},
        "timeout_s": 4 * 3600,
    },
    "lfbo-quick": {
        "env": {
            "HELION_AUTOTUNER": "LFBOTreeSearch",
            "HELION_AUTOTUNE_EFFORT": "quick",
        },
        "timeout_s": 3600,
    },
    "random-full": {
        "env": {"HELION_AUTOTUNER": "RandomSearch", "HELION_AUTOTUNE_EFFORT": "full"},
        "timeout_s": 4 * 3600,
    },
    "random-quick": {
        "env": {"HELION_AUTOTUNER": "RandomSearch", "HELION_AUTOTUNE_EFFORT": "quick"},
        "timeout_s": 3600,
    },
    "pattern-full": {
        "env": {"HELION_AUTOTUNER": "PatternSearch", "HELION_AUTOTUNE_EFFORT": "full"},
        "timeout_s": 4 * 3600,
    },
    "de-full": {
        "env": {
            "HELION_AUTOTUNER": "DifferentialEvolutionSearch",
            "HELION_AUTOTUNE_EFFORT": "full",
        },
        "timeout_s": 4 * 3600,
    },
    "dehybrid-full": {
        "env": {
            "HELION_AUTOTUNER": "DESurrogateHybrid",
            "HELION_AUTOTUNE_EFFORT": "full",
        },
        "timeout_s": 4 * 3600,
    },
}
DEFAULT_TIMEOUT_S = 4 * 3600


def job_seed(arm: str, name: str, repeat: int) -> int:
    digest = hashlib.sha256(f"{arm}\0{name}\0{repeat}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def bb_targets(worktree: Path) -> list[dict[str, Any]]:
    selection = json.loads(
        (worktree / "benchmarks/cute/better_benchmark/selection.json").read_text()
    )
    return [
        {
            "name": f"bb__{point['repro']}",
            "kind": "bb",
            "family": point["family"],
            "n_kernels": point["n_kernels"],
            "inductor_us": point["inductor_us"],
            "cmd": [
                "{worktree}/benchmarks/cute/better_benchmark/autotune.py",
                point["repro"],
                "--backend",
                "cute",
                "--output",
                "{jobdir}/record.json",
            ],
        }
        for point in selection["kernels"]
    ]


def example_targets(worktree: Path, shapes: list[int]) -> list[dict[str, Any]]:
    """One target per example module and workload index: every Helion
    kernel its forward cases run (``run_example.py``)."""
    listing = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, json; sys.path.insert(0, sys.argv[1]);"
                "from benchmarks.cute import example_cases as e;"
                "print(json.dumps({m: e.shape_count(m) for m in e.MODULES}))"
            ),
            str(worktree),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    modules = json.loads(listing.stdout.strip().splitlines()[-1])
    targets = []
    for module, count in modules.items():
        for shape in shapes:
            if shape >= count:
                continue
            targets.append(
                {
                    "name": f"ex__{module}__s{shape}",
                    "kind": "example",
                    "family": module,
                    # This directory's script (run a planned study from a
                    # snapshot of the directory that nothing edits).
                    "cmd": [
                        str(HERE / "run_example.py"),
                        "--module",
                        module,
                        "--shape",
                        str(shape),
                        "--json",
                        "{jobdir}/record.json",
                    ],
                }
            )
    return targets


def matmul_targets(worktree: Path) -> list[dict[str, Any]]:
    """The matmul target sweep of ``cute_autotune_sweep.py`` (32 shapes,
    dtypes and epilogues), each through ``compare_matmul_backends.py``."""
    listing = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, json; sys.path.insert(0, sys.argv[1]);"
                "from benchmarks.cute import cute_autotune_sweep as s;"
                "print(json.dumps([[t.target_id, t.m, t.n, t.k, t.dtype, t.epilogue,"
                " t.require_tcgen05] for t in s.MATMUL_TARGETS]))"
            ),
            str(worktree),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    targets = []
    for ident, m, n, k, dtype, epilogue, tcgen05 in json.loads(
        listing.stdout.strip().splitlines()[-1]
    ):
        targets.append(
            {
                "name": f"mm__t{ident:02d}_{m}x{n}x{k}_{dtype}_{epilogue}",
                "kind": "matmul",
                "family": f"matmul_{dtype}",
                "cmd": [
                    "{worktree}/benchmarks/cute/compare_matmul_backends.py",
                    "--impl",
                    "helion-cute",
                    "--m",
                    str(m),
                    "--n",
                    str(n),
                    "--k",
                    str(k),
                    "--epilogue",
                    epilogue,
                    "--dtype",
                    dtype,
                    "--num-runs",
                    "1",
                    "--warmup-ms",
                    "100",
                    "--rep-ms",
                    "100",
                    "--helion-require-tcgen05",
                    "1" if tcgen05 else "0",
                    "--json",
                ],
            }
        )
    return targets


def _variant_targets(
    worktree: Path, module: str, script: str, prefix: str, kind: str
) -> list[dict[str, Any]]:
    """One target per variant of ``benchmarks/cute/<module>.py``'s
    ``VARIANTS``, each through ``benchmarks/cute/<script>``."""
    listing = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, json, importlib;"
                "sys.path.insert(0, sys.argv[1] + '/benchmarks/cute');"
                "print(json.dumps(list(importlib.import_module(sys.argv[2]).VARIANTS)))"
            ),
            str(worktree),
            module,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return [
        {
            "name": f"{prefix}__{variant}",
            "kind": kind,
            "family": kind,
            "cmd": [
                f"{{worktree}}/benchmarks/cute/{script}",
                "--variant",
                variant,
                "--impl",
                "helion-cute",
                "--force-autotune",
                "1",
                "--num-runs",
                "1",
                "--warmup-ms",
                "100",
                "--rep-ms",
                "100",
                "--json",
                "{jobdir}/result.jsonl",
                "--save-config",
                "{jobdir}/configs",
            ],
        }
        for variant in json.loads(listing.stdout.strip().splitlines()[-1])
    ]


def attngym_targets(worktree: Path) -> list[dict[str, Any]]:
    """The attention-gym variants (flash attention with score and mask
    mods), each through ``compare_attngym_backends.py``."""
    return _variant_targets(
        worktree, "attngym_variants", "compare_attngym_backends.py", "ag", "attngym"
    )


def attnbwd_targets(worktree: Path) -> list[dict[str, Any]]:
    """The attention backward variants, each through
    ``compare_attnbwd_backends.py``."""
    return _variant_targets(
        worktree, "attnbwd_variants", "compare_attnbwd_backends.py", "ab", "attnbwd"
    )


def verify_targets(
    worktree: Path, run_dir: Path, variants: dict[str, str]
) -> list[dict[str, Any]]:
    """One target per better-benchmark port that every variant's arm has a
    record of: ``verify_port.py`` times the port under each of them."""
    targets = []
    for target in bb_targets(worktree):
        records = {
            name: run_dir / "jobs" / arm / target["name"] / "record.json"
            for name, arm in variants.items()
        }
        if not all(
            finished_ok(run_dir, arm, target["name"]) and records[name].exists()
            for name, arm in variants.items()
        ):
            continue
        cmd = [
            str(HERE / "verify_port.py"),
            target["cmd"][1],
            "--worktree",
            "{worktree}",
            "--output",
            "{jobdir}/record.json",
        ]
        for name, path in records.items():
            cmd += ["--variant", f"{name}={path}"]
        targets.append({**target, "kind": "bbverify", "cmd": cmd})
    return targets


def failed_check(job: dict[str, Any], directory: Path) -> str | None:
    """What a job that exited cleanly says went wrong, if anything. The
    attention harnesses catch a failed tune and exit 0: their result line
    has the verdict (``accuracy``: ``PASS``, or ``FAIL``, ``ERROR``,
    ``SKIP``)."""
    if job.get("kind") not in ("attngym", "attnbwd"):
        return None
    path = directory / "result.jsonl"
    if not path.exists():
        return "no result line"
    verdicts = [
        json.loads(line).get("accuracy") for line in path.read_text().splitlines()
    ]
    if verdicts and all(verdict == "PASS" for verdict in verdicts):
        return None
    return f"accuracy {verdicts}"


def finished_ok(run_dir: Path, arm: str, name: str) -> bool:
    path = run_dir / "jobs" / arm / name / "status.json"
    if not path.exists():
        return False
    return json.loads(path.read_text()).get("returncode") == 0


def plan(args: argparse.Namespace) -> None:
    run_dir: Path = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.corpus == "bb":
        targets = bb_targets(args.worktree)
    elif args.corpus == "bbverify":
        variants = dict(item.split("=", 1) for item in args.variant)
        targets = verify_targets(args.worktree, run_dir, variants)
    elif args.corpus == "matmul":
        targets = matmul_targets(args.worktree)
    elif args.corpus == "attngym":
        targets = attngym_targets(args.worktree)
    elif args.corpus == "attnbwd":
        targets = attnbwd_targets(args.worktree)
    else:
        targets = example_targets(args.worktree, args.shapes)
    if args.only:
        targets = [t for t in targets if any(o in t["name"] for o in args.only)]
    if args.with_plan:
        # Only the targets a plan file was written for.
        targets = [
            t for t in targets if (args.with_plan / f"{t['name']}.json").exists()
        ]
    if args.after:
        # Only the targets another arm has finished (its results are inputs).
        targets = [t for t in targets if finished_ok(run_dir, args.after, t["name"])]
    if args.shuffle:
        # A fixed order that mixes the families, so a partial run is a sample.
        targets.sort(key=lambda t: hashlib.sha256(t["name"].encode()).hexdigest())
    if args.limit:
        targets = targets[: args.limit]
    preset = ARMS.get(args.arm, {"env": {}, "timeout_s": DEFAULT_TIMEOUT_S})
    arm_env = {**preset["env"], **dict(item.split("=", 1) for item in args.arm_env)}
    if "HELION_AUTOTUNER" not in arm_env:
        raise SystemExit(f"arm {args.arm} names no HELION_AUTOTUNER (--arm-env)")
    arm_env.setdefault("HELION_AUTOTUNE_EFFORT", "full")
    jobs_path = run_dir / "jobs.jsonl"
    known = set()
    if jobs_path.exists():
        for line in jobs_path.read_text().splitlines():
            job = json.loads(line)
            known.add((job["arm"], job["name"]))
    added = 0
    with jobs_path.open("a") as out:
        for target in targets:
            name = target["name"] + (f"__r{args.repeat}" if args.repeat else "")
            if (args.arm, name) in known:
                continue
            substitutions = {"run": str(run_dir), "target": target["name"]}
            job = {
                **target,
                "name": name,
                "target": target["name"],
                "arm": args.arm,
                # The checkout whose code the job runs: arms of one run can
                # compare two versions of Helion.
                "worktree": str(args.worktree.resolve()),
                "seed": job_seed(args.arm, target["name"], args.repeat),
                "env": {
                    key: value.format(**substitutions) for key, value in arm_env.items()
                },
                "timeout_s": args.timeout_s or preset["timeout_s"],
                "plugin": str(args.plugin.resolve()) if args.plugin else None,
            }
            out.write(json.dumps(job) + "\n")
            added += 1
    print(f"planned {added} jobs for arm {args.arm} ({len(targets)} targets)")


def load_jobs(run_dir: Path) -> list[dict[str, Any]]:
    jobs = []
    for line in (run_dir / "jobs.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        job = json.loads(line)
        if "env" not in job:
            # A job planned before jobs carried their arm's environment.
            preset = ARMS[job["arm"]]
            job["env"] = {**preset["env"], **job.get("extra_env", {})}
            job.setdefault("timeout_s", preset["timeout_s"])
        jobs.append(job)
    return jobs


def job_dir(run_dir: Path, job: dict[str, Any]) -> Path:
    return run_dir / "jobs" / job["arm"] / job["name"]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim(directory: Path) -> bool:
    """Take the job whose directory is ``directory``; False when it is done
    or another live runner holds it. Runners take and recover jobs one at a
    time (a lock beside the arm's job directories): two that found the same
    abandoned job would otherwise each set the other's claim aside."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    with (directory.parent / ".claims.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            directory.mkdir()
        except FileExistsError:
            if (directory / "status.json").exists():
                return False
            claim_file = directory / "claim.json"
            try:
                holder = json.loads(claim_file.read_text())
            except (OSError, ValueError):
                # No claim: a runner that died between making the directory
                # and claiming it (no runner is between the two now).
                holder = {"pid": -1}
            if holder["pid"] > 0 and _alive(holder["pid"]):
                return False
            # Abandoned: set it aside and start over.
            k = 1
            while directory.with_name(f"{directory.name}.stale{k}").exists():
                k += 1
            directory.rename(directory.with_name(f"{directory.name}.stale{k}"))
            directory.mkdir()
        # Written whole: a reader of a claim reads all of it.
        pending = directory / f"claim.{os.getpid()}.tmp"
        pending.write_text(json.dumps({"pid": os.getpid(), "time": time.time()}))
        pending.rename(directory / "claim.json")
        return True


def foreign_compute_apps(gpu: str) -> list[dict[str, Any]]:
    """Compute processes of other accounts on ``gpu`` right now."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
                "-i",
                gpu,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return [{"error": "nvidia-smi"}]
    foreign = []
    for line in out.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2 or not fields[0].isdigit():
            continue
        try:
            mine = os.stat(f"/proc/{fields[0]}").st_uid == os.getuid()
        except OSError:
            mine = False
        if not mine:
            foreign.append({"pid": int(fields[0]), "mib": fields[1]})
    return foreign


def job_env(
    job: dict[str, Any], directory: Path, gpu: str, worktree: Path
) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("HELION_")}
    cache = directory / "cache"
    env.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=gpu,
        HELION_BACKEND="cute",
        HELION_FORCE_AUTOTUNE="1",
        HELION_CACHE_DIR=str(cache / "helion"),
        TRITON_CACHE_DIR=str(cache / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
        CUTE_DSL_CACHE_DIR=str(cache / "cute"),
        CUDA_CACHE_PATH=str(cache / "cuda"),
        PYTHONPATH=os.pathsep.join(
            [str(worktree), *filter(None, [env.get("PYTHONPATH", "")])]
        ),
        HELION_AUTOTUNE_RANDOM_SEED=str(job["seed"]),
        HELION_AUTOTUNE_LOG=str(directory / "search"),
        HELION_AUTOTUNE_LOG_DETAILS="1",
        HELION_AUTOTUNE_LOG_SEARCH_SPACE="1",
        HELION_AUTOTUNE_LOG_SEARCH_SPACE_PATH=str(directory / "space-report.json"),
        HELION_AUTOTUNE_PROGRESS_BAR="0",
        PYTHONUNBUFFERED="1",
        AUTOTUNE_STUDY_OUT=str(directory),
    )
    env.update(job["env"])
    return env


class Runner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.process: subprocess.Popen[bytes] | None = None
        self.stopping = False
        # Whether the stop ended the current job (its result is then partial).
        self.killed_job = False

    def stop(self, signum: int, frame: object) -> None:
        self.stopping = True
        self.kill_job()

    def kill_job(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.killed_job = True
            os.killpg(self.process.pid, signal.SIGTERM)

    def control(self) -> dict[str, Any]:
        """This runner's entry of ``control.json`` (re-read before each job)."""
        path = self.args.run_dir / "control.json"
        try:
            control = json.loads(path.read_text())
        except (OSError, ValueError):
            return {}
        entry = dict(control.get("default", {}))
        entry.update(control.get("gpus", {}).get(self.args.gpu, {}))
        return entry

    def next_job(self, control: dict[str, Any]) -> tuple[dict[str, Any], Path] | None:
        jobs = load_jobs(self.args.run_dir)
        arms = control.get("arms") or self.args.arm
        if arms:
            rank = {arm: position for position, arm in enumerate(arms)}
            jobs = [job for job in jobs if job["arm"] in rank]
            jobs.sort(key=lambda job: rank[job["arm"]])
        # ``targets``: job-name prefixes (or ``*text`` for names that contain
        # the text) in the order this runner takes them (every arm of the
        # first before any job of the second), the jobs none names last.
        prefixes = control.get("targets") or []

        def corpus(job: dict[str, Any]) -> int:
            # ("*text" matches a name that contains the text)
            for position, prefix in enumerate(prefixes):
                if prefix.startswith("*"):
                    if prefix[1:] in job["name"]:
                        return position
                elif job["name"].startswith(prefix):
                    return position
            return len(prefixes)

        if prefixes:
            jobs.sort(key=corpus)
        # ``by_target``: every arm of a target before the next target (the
        # targets in the order they were first planned), so that the arms a
        # compare job needs finish together.
        if control.get("by_target"):
            first_planned: dict[str, int] = {}
            for position, job in enumerate(jobs):
                first_planned.setdefault(job["name"], position)
            arm_rank = {arm: position for position, arm in enumerate(arms or [])}
            prefix_rank = {job["name"]: 0 for job in jobs}
            if prefixes:
                prefix_rank = {job["name"]: corpus(job) for job in jobs}
            jobs.sort(
                key=lambda job: (
                    prefix_rank[job["name"]],
                    first_planned[job["name"]],
                    arm_rank.get(job["arm"], len(arm_rank)),
                )
            )
        for job in jobs:
            directory = job_dir(self.args.run_dir, job)
            if (directory / "status.json").exists() or not claim(directory):
                continue
            return job, directory
        return None

    def run_job(self, job: dict[str, Any], directory: Path) -> dict[str, Any]:
        args = self.args
        # (jobs planned before jobs named their checkout run the runner's)
        worktree = Path(job.get("worktree") or args.worktree)
        env = job_env(job, directory, args.gpu, worktree)
        substitutions = {
            "worktree": str(worktree),
            "jobdir": str(directory),
            "seed": str(job["seed"]),
            "effort": env["HELION_AUTOTUNE_EFFORT"],
        }
        cmd = [args.python, str(INSTRUMENT), "--out", str(directory)]
        if job.get("plugin"):
            cmd += ["--plugin", job["plugin"]]
        cmd += ["--", *[part.format(**substitutions) for part in job["cmd"]]]
        status: dict[str, Any] = {
            "job": job["name"],
            "arm": job["arm"],
            "gpu": args.gpu,
            "cmd": cmd,
            "env": job["env"],
            "started": time.time(),
            "foreign_before": foreign_compute_apps(args.gpu),
        }
        samples: list[dict[str, Any]] = []
        done = threading.Event()

        def watch() -> None:
            while not done.wait(20):
                foreign = foreign_compute_apps(args.gpu)
                if foreign:
                    samples.append({"time": time.time(), "foreign": foreign})

        watcher = threading.Thread(target=watch, daemon=True)
        with (directory / "job.log").open("wb") as log:
            self.process = subprocess.Popen(
                cmd,
                cwd=worktree,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            watcher.start()
            if self.stopping:
                # The stop arrived between the claim and the launch.
                self.kill_job()
            try:
                status["returncode"] = self.process.wait(timeout=job["timeout_s"])
            except subprocess.TimeoutExpired:
                status["timed_out"] = True
                os.killpg(self.process.pid, signal.SIGTERM)
                try:
                    self.process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait()
                status["returncode"] = self.process.returncode
            finally:
                done.set()
                # Benchmark workers of a job that was stopped or timed out.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.process.pid, signal.SIGKILL)
        if status["returncode"] == 0:
            failure = failed_check(job, directory)
            if failure is not None:
                # A job is judged by its return code everywhere else.
                status["returncode"] = 1
                status["failed_check"] = failure
        status["finished"] = time.time()
        status["elapsed_s"] = status["finished"] - status["started"]
        status["foreign_samples"] = samples
        status["stopped"] = self.killed_job
        shutil.rmtree(directory / "cache", ignore_errors=True)
        return status

    def main(self) -> None:
        args = self.args
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        while not self.stopping:
            control = self.control()
            if control.get("stop"):
                print(f"[gpu {args.gpu}] control.json stops this runner", flush=True)
                break
            taken = self.next_job(control)
            if taken is None:
                if not args.wait:
                    break
                time.sleep(20)
                continue
            job, directory = taken
            print(f"[gpu {args.gpu}] start {job['arm']}/{job['name']}", flush=True)
            status = self.run_job(job, directory)
            if status["stopped"]:
                # Leave the job for another runner.
                (directory / "claim.json").write_text(json.dumps({"pid": -1}))
                print(f"[gpu {args.gpu}] stopped in {job['name']}", flush=True)
                break
            (directory / "status.json").write_text(json.dumps(status, indent=1))
            print(
                f"[gpu {args.gpu}] done {job['arm']}/{job['name']} "
                f"rc={status['returncode']} {status['elapsed_s']:.0f}s",
                flush=True,
            )
        print(f"[gpu {args.gpu}] runner exits", flush=True)


def status(args: argparse.Namespace) -> None:
    jobs = load_jobs(args.run_dir)
    by_arm: dict[str, dict[str, Any]] = {}
    for job in jobs:
        arm = by_arm.setdefault(
            job["arm"],
            {"total": 0, "ok": 0, "failed": 0, "running": 0, "seconds": 0.0},
        )
        arm["total"] += 1
        directory = job_dir(args.run_dir, job)
        path = directory / "status.json"
        if path.exists():
            record = json.loads(path.read_text())
            arm["ok" if record.get("returncode") == 0 else "failed"] += 1
            arm["seconds"] += record.get("elapsed_s", 0.0)
            if args.verbose and record.get("returncode") != 0:
                print(
                    f"  failed {job['arm']}/{job['name']} "
                    f"rc={record.get('returncode')} "
                    f"{'timeout' if record.get('timed_out') else ''}"
                )
        elif directory.exists():
            arm["running"] += 1
            if args.verbose:
                print(f"  running {job['arm']}/{job['name']}")
    for name, arm in by_arm.items():
        finished = arm["ok"] + arm["failed"]
        mean = arm["seconds"] / finished if finished else 0.0
        left = arm["total"] - finished - arm["running"]
        print(
            f"{name}: {arm['ok']} ok, {arm['failed']} failed, {arm['running']} "
            f"running, {left} pending of {arm['total']}; {arm['seconds'] / 3600:.1f} "
            f"GPU-h so far, {mean:.0f}s per job, ~{left * mean / 3600:.1f} GPU-h left"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--worktree", type=Path, required=True)
    p.add_argument("--arm", required=True)
    p.add_argument(
        "--corpus",
        required=True,
        choices=("bb", "examples", "bbverify", "matmul", "attngym", "attnbwd"),
    )
    p.add_argument(
        "--variant",
        action="append",
        default=[],
        metavar="NAME=ARM",
        help="bbverify: an arm whose record the port is timed under",
    )
    p.add_argument("--shapes", type=int, nargs="*", default=[1])
    p.add_argument(
        "--with-plan",
        type=Path,
        default=None,
        help="only targets with a plan file DIR/<target>.json",
    )
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--after", default=None, help="only targets this arm finished")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument(
        "--arm-env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="environment of the arm's jobs; {run} and {target} are substituted",
    )
    p.add_argument("--timeout-s", type=float, default=0)
    p.add_argument("--plugin", type=Path, default=None)
    p.set_defaults(fn=plan)

    p = sub.add_parser("run")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--worktree", type=Path, required=True)
    p.add_argument("--gpu", required=True)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--arm", nargs="*", default=None)
    p.add_argument("--wait", action="store_true", help="wait for new jobs")
    p.set_defaults(fn=lambda a: Runner(a).main())

    p = sub.add_parser("status")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--verbose", "-v", action="store_true")
    p.set_defaults(fn=status)

    args = parser.parse_args()
    # Jobs run with their worktree as the working directory, and everything
    # a job is told about its run directory is a path under this one.
    args.run_dir = args.run_dir.resolve()
    args.fn(args)


if __name__ == "__main__":
    main()
