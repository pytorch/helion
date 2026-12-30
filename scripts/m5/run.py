"""Fetch Helion main and run the trusted M5 suite in an offline macOS sandbox."""

from __future__ import annotations

import argparse
from datetime import datetime
from datetime import timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
# Isolated Python omits the trusted scripts/ directory. Never import from main.
sys.path.insert(0, str(HERE.parent))
import process_supervisor as supervisor  # noqa: E402

sys.path.pop(0)
SUITE = HERE.parents[1] / "pretuned_kernels/m5"
REMOTE = "https://github.com/pytorch/helion.git"
SYSTEM_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"


def environment(home: Path, git: Path) -> dict[str, str]:
    return {
        "PATH": f"{git.parent}:{SYSTEM_PATH}",
        "HOME": str(home),
        "CFFIXED_USER_HOME": str(home),
        "TMPDIR": f"{home}/",
        "LC_ALL": "C",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ALLOW_PROTOCOL": "",
    }


def fetch(directory: Path, git: Path) -> tuple[Path, str]:
    """The sole online operation. No credential helpers, hooks or redirects."""
    src = directory / "helion"
    env = environment(directory, git)
    subprocess.run(
        [
            str(git),
            "-c",
            "http.followRedirects=false",
            "-c",
            "credential.helper=",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "protocol.allow=never",
            "-c",
            "protocol.https.allow=always",
            "clone",
            "--quiet",
            "--no-tags",
            "--single-branch",
            "--depth=1",
            "--branch=main",
            "--no-recurse-submodules",
            "--template=",
            REMOTE,
            str(src),
        ],
        cwd=directory,
        env={**env, "GIT_ALLOW_PROTOCOL": "https"},
        stdin=subprocess.DEVNULL,
        check=True,
        timeout=180,
    )
    sha = subprocess.check_output(
        [str(git), "rev-parse", "--verify", "HEAD"],
        cwd=src,
        env=env,
        text=True,
        timeout=15,
    ).strip()
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("Invalid main revision")
    return src, sha


def pin_suite(directory: Path) -> Path:
    """Expose only the trusted workload, not the user's checkout or Git metadata."""
    code = directory / "pinned"
    package = code / "pretuned_kernels"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    # Copy only the sources covered by the protocol. Do not inherit directory
    # permissions from a read-only trusted checkout: we must remove this tree.
    pinned = package / "m5"
    pinned.mkdir()
    for source in SUITE.glob("*.py"):
        shutil.copyfile(source, pinned / source.name)
    # Pin the timer and thermal reader, not the versions in the compiler under test.
    # Make both packages regular so main cannot supply a shadowing __init__.
    metal = code / "benchmarks/metal"
    metal.mkdir(parents=True)
    (metal.parent / "__init__.py").touch()
    (metal / "__init__.py").touch()
    for name in ("timing.py", "thermal.py"):
        shutil.copyfile(HERE.parents[1] / "benchmarks/metal" / name, metal / name)
    return code


def offline(
    directory: Path,
    git: Path,
    src: Path,
    out: Path | None,
    baseline: Path | None,
    *,
    tests: bool = False,
) -> int:
    python = Path(sys.executable)
    venv = python.parents[1]
    if not (venv / "pyvenv.cfg").is_file():
        raise RuntimeError("Use the Python executable in a dedicated venv")
    work = directory / "scratch"
    work.mkdir()
    # Test main against its own tests and modules. Only measurements use the
    # separately pinned suite. Each phase gets a new sandbox and cache tree.
    code = src if tests else pin_suite(directory)
    profile = HERE / "offline.sb"
    boot = HERE / "worker.py"
    paths = {
        "PYTHON": python.resolve(),
        "GIT": git,
        "PYHOME": Path(sys.base_prefix).resolve(),
        "VENV": venv.resolve(),
        "TOOLCHAIN": git.parents[2],
        "SRC": src,
        "CODE": code,
        "ASSETS": baseline or code,
        "WORK": work,
        "BOOT": boot,
    }
    mode = "check" if out is None else "tests" if tests else "bench"
    command = ["/usr/bin/sandbox-exec", "-D", f"MODE={mode}"]
    for key, value in paths.items():
        command.extend(["-D", f"{key}={value}"])
    command.extend(
        [
            "-f",
            str(profile),
            str(python),
            "-I",
            "-B",
            "-S",
            "-u",
            str(boot),
            mode,
            str(src),
            str(code),
        ]
    )
    if out is not None and not tests:
        command.extend(["--out", str(work / "results")])
    if baseline is not None:
        command.extend(["--baseline", str(baseline)])
    env = {
        **environment(work, git),
        "HELION_BACKEND": "metal",
        "PYTORCH_ENABLE_MPS_FALLBACK": "0",
        "TORCHINDUCTOR_CACHE_DIR": str(work / "inductor"),
        "XDG_CACHE_HOME": str(work / "cache"),
    }
    if out is None:
        log = work / "check.log"
    elif tests:
        log = out / "unit-tests.log"
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        env["HYPOTHESIS_STORAGE_DIRECTORY"] = str(work / "hypothesis")
    else:
        log = out / "worker.log"
    return run_worker(command, work, env, log)


def confirm_drained(pgid: int) -> None:
    """macOS has no Linux subreaper. Confirm group disappearance after cleanup."""
    deadline = time.monotonic() + 30
    while True:
        try:
            # Only probe after the leader was reaped. Never signal a reused ID.
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        except PermissionError:
            # The group may be down to zombies. Don't assume that it is.
            pass
        if time.monotonic() >= deadline:
            raise supervisor.CleanupError(f"M5 worker group {pgid} did not drain")
        time.sleep(0.05)


def run_worker(command: list[str], work: Path, env: dict[str, str], log: Path) -> int:
    """Keep worker cleanup inside the caller's GPU lock."""
    supervisor.require_default_sigchld()
    interrupted = 0

    def stop(signum: int, frame: object) -> None:
        nonlocal interrupted
        interrupted = signum

    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    handlers = {sig: signal.signal(sig, stop) for sig in signals}
    try:
        with (
            supervisor.supervised_command(command) as (launch, fds, status, control),
            log.open("xb") as handle,
        ):
            assert control is not None  # macOS
            # The trusted supervisor must also ignore site packages and cwd.
            proc = subprocess.Popen(
                [launch[0], "-I", "-S", "-B", *launch[1:]],
                cwd=work,
                env=env,
                close_fds=True,
                pass_fds=fds,
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            completed = False
            try:
                control.close_parent_writer()
                control.close_parent_reader()
                deadline = time.monotonic() + 5400
                while not interrupted:
                    try:
                        supervisor.wait_proc(proc, 0.2, control)
                    except subprocess.TimeoutExpired:
                        if time.monotonic() >= deadline:
                            raise subprocess.TimeoutExpired(command, 5400) from None
                    else:
                        completed = True
                        break
            finally:
                supervisor.finish_proc(proc, "M5", control)
                confirm_drained(proc.pid)
                rc = supervisor.read_result(
                    proc, status, "M5", command, stopped_ok=not completed
                )
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    if interrupted:
        raise SystemExit(128 + interrupted)
    return rc


def read_result(directory: Path, name: str) -> bytes:
    """Read a bounded regular file, never a worker-supplied path or link."""
    if name not in ("report.json", "measurements.jsonl", "test-count"):
        raise ValueError("Unexpected result file")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    folder = os.open(directory, flags | os.O_DIRECTORY)
    try:
        info = os.stat(name, dir_fd=folder, follow_symlinks=False)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_size > 4_000_000
            or info.st_nlink != 1
        ):
            raise ValueError("Invalid worker output")
        with os.fdopen(os.open(name, flags, dir_fd=folder), "rb") as handle:
            if not os.path.samestat(info, os.fstat(handle.fileno())):
                raise ValueError("Worker output changed")
            data = handle.read(info.st_size + 1)
            if len(data) != info.st_size:
                raise ValueError("Unexpected result size")
            return data
    finally:
        os.close(folder)


def unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    # Reserializing the worker report must not hide duplicate keys from the
    # publisher, which would otherwise reject them (including in nested rows).
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate worker report field")
    return obj


def run_tests(directory: Path, git: Path, src: Path, out: Path) -> int:
    """Return the all-passed count, or zero if the test gate did not complete."""
    root = directory / "tests"
    root.mkdir()
    if offline(root, git, src, out, None, tests=True) != 0:
        return 0
    try:
        count = read_result(root / "scratch", "test-count")
    except FileNotFoundError:
        return 0
    if not re.fullmatch(rb"[1-9][0-9]{0,6}\n", count):
        return 0
    print(f"M5 unit tests: {int(count)} passed", flush=True)
    return int(count)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="New private local run directory")
    group.add_argument(
        "--check",
        action="store_true",
        help="Test sandbox only, without a fetch or GPU work",
    )
    parser.add_argument("--baseline", type=Path, help="Explicit known-good report.json")
    args = parser.parse_args()
    if sys.platform != "darwin" or not (
        sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
    ):
        parser.error("Run on macOS with a dedicated venv's python -I -S -B")
    os.umask(0o077)
    git = Path(
        subprocess.check_output(
            ["/usr/bin/xcrun", "--find", "git"], text=True, env={"PATH": SYSTEM_PATH}
        ).strip()
    ).resolve(strict=True)
    if git.parents[2].name not in ("Developer", "CommandLineTools"):
        parser.error("Expected Xcode or Command Line Tools Git")
    baseline = args.baseline.resolve(strict=True) if args.baseline else None
    if baseline is not None and (args.check or not baseline.is_file()):
        parser.error("--baseline requires a regular file and --out")
    directory = Path(tempfile.mkdtemp(prefix="m5-")).resolve()
    retain = False
    try:
        if args.check:
            rc = offline(directory, git, directory, None, None)
            # The probe runs only the trusted bootstrap. Preserve its diagnostics
            # before removing the temporary directory, including on failure.
            sys.stderr.buffer.write((directory / "scratch/check.log").read_bytes())
            return rc
        out = args.out.resolve()
        out.mkdir(parents=True)
        src, sha = fetch(directory, git)
        print(f"Helion main: {sha}", flush=True)
        passed = run_tests(directory, git, src, out)
        if not passed:
            print("M5 tests failed or incomplete; see unit-tests.log", file=sys.stderr)
            return 1
        started = datetime.now(timezone.utc).replace(microsecond=0)
        rc = offline(directory, git, src, out, baseline)
        folder = directory / "scratch/results"
        try:
            raw = read_result(folder, "report.json")
        except FileNotFoundError:
            raise RuntimeError("Worker incomplete; see worker.log") from None
        report = json.loads(raw, object_pairs_hook=unique_fields)
        date = datetime.strptime(report["date"], "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
        status = report["status"]
        expected = {"pass": 0, "baseline": 0, "regression": 2, "error": 1}
        rows = report["rows"]
        early_error = status == "error" and not rows and bool(report["errors"])
        # revision() can fail before the worker can attribute any measurement.
        unattributed = early_error and "helion_sha" not in report
        if (
            not started <= date <= datetime.now(timezone.utc)
            or (not unattributed and report.get("helion_sha") != sha)
            or expected.get(status) != rc
            or (rc == 0 and (status == "baseline") != (baseline is None))
        ):
            raise ValueError("Inconsistent worker report")
        try:
            measurements = read_result(folder, "measurements.jsonl")
        except FileNotFoundError:
            if not early_error:
                raise RuntimeError("Missing worker measurements") from None
        else:
            if unattributed:
                raise ValueError("Measurements without a Helion revision")
            (out / "measurements.jsonl").write_bytes(measurements)
        # Only the launcher's successful test phase supplies this count, never
        # the benchmark worker, which has no access to the test scratch tree.
        report["unit_tests_passed"] = passed
        (out / "report.json").write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n"
        )
        flags = sum(row["verdict"] == "regression" for row in rows)
        uncertain = sum(row["verdict"] == "inconclusive" for row in rows)
        print(
            f"{status}: {len(rows)} measured, {len(report['errors'])} errors, {flags} timing flags, {uncertain} inconclusive"
        )
        return rc
    except supervisor.CleanupError as error:
        # The group could still be writing here. Removal could race it and
        # mask the exit code the host uses to decide whether to retain the GPU.
        retain = True
        print(
            f"{error}; retain the GPU lock for inspection; kept {directory}",
            file=sys.stderr,
        )
        return 3
    finally:
        if not retain:
            try:
                shutil.rmtree(directory)
            except OSError:
                # Don't chmod worker-controlled paths or mask the result.
                print(f"Warning: could not remove {directory}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
