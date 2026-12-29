"""Offline orchestration tests. No actual GitHub requests or GPU work."""

from __future__ import annotations

from importlib.util import module_from_spec
from importlib.util import spec_from_file_location
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytestmark = [pytest.mark.cpu_only, pytest.mark.m5]

_spec = spec_from_file_location(
    "m5_runner", Path(__file__).resolve().parents[1] / "scripts/m5/run.py"
)
assert _spec and _spec.loader
run = module_from_spec(_spec)
_spec.loader.exec_module(run)
_worker_spec = spec_from_file_location("m5_worker", run.HERE / "worker.py")
assert _worker_spec and _worker_spec.loader
worker = module_from_spec(_worker_spec)
_worker_spec.loader.exec_module(worker)


def test_macos_requirement() -> None:
    with (
        patch.object(worker.platform, "mac_ver", return_value=("26.5", (), "")),
        pytest.raises(RuntimeError, match="macOS 27"),
    ):
        worker.check_macos()
    with patch.object(worker.platform, "mac_ver", return_value=("27.0", (), "")):
        worker.check_macos()


def test_m5_discovery(tmp_path: Path) -> None:
    suite = tmp_path / "test"
    suite.mkdir()
    (suite / "test_module.py").write_text("pytestmark = pytest.mark.m5")
    (suite / "test_alias.py").write_text(
        "from pytest import mark\n@mark.m5\ndef test_it(): pass"
    )
    (suite / "test_shared.py").write_text(
        "from helpers import m5\n@m5\ndef test_it(): pass"
    )
    (suite / "test_other.py").write_text("def test_m512(): pass")
    assert [Path(p).name for p in worker.test_modules(tmp_path)] == [
        "test_alias.py",
        "test_module.py",
        "test_shared.py",
    ]


def test_all_selected_calls_must_pass() -> None:
    gate = worker.TestGate()
    native = SimpleNamespace(nodeid="native", get_closest_marker=lambda mark: None)
    cpu = SimpleNamespace(nodeid="cpu", get_closest_marker=lambda mark: True)
    assert not gate.complete()
    gate.pytest_collection_finish(SimpleNamespace(items=[cpu]))
    gate.pytest_runtest_logreport(
        SimpleNamespace(nodeid="cpu", passed=True, when="call")
    )
    assert not gate.complete()
    gate.pytest_collection_finish(SimpleNamespace(items=[cpu, native]))
    assert not gate.complete()
    gate.pytest_runtest_logreport(
        SimpleNamespace(nodeid="native", passed=True, when="call")
    )
    assert gate.complete()
    gate.pytest_runtest_logreport(SimpleNamespace(passed=False, when="teardown"))
    assert not gate.complete()


@pytest.mark.parametrize("outcome", ["skipped", "xpass", "collection_error"])
def test_non_passing_outcomes_are_rejected(outcome: str) -> None:
    gate = worker.TestGate()
    item = SimpleNamespace(nodeid="native", get_closest_marker=lambda mark: None)
    gate.pytest_collection_finish(SimpleNamespace(items=[item]))
    gate.pytest_runtest_logreport(
        SimpleNamespace(nodeid="native", passed=True, when="call")
    )
    if outcome == "collection_error":
        gate.pytest_collectreport(SimpleNamespace(passed=False))
    elif outcome == "xpass":
        gate.pytest_runtest_logreport(
            SimpleNamespace(
                nodeid="native", passed=True, when="call", wasxfail="expected"
            )
        )
    else:
        gate.pytest_runtest_logreport(SimpleNamespace(passed=False, when="setup"))
    assert not gate.complete()


@pytest.mark.parametrize(
    "code,receipt", [(1, b"4\n"), (0, None), (0, b"0\n"), (0, b"2\n")]
)
def test_nightly_requires_positive_test_receipt(
    tmp_path: Path, code: int, receipt: bytes | None
) -> None:
    git = tmp_path / "Developer/usr/bin/git"
    git.parent.mkdir(parents=True)
    git.touch()
    out = tmp_path / "run"
    src = tmp_path / "main"
    stages = []

    def stage(directory, git_path, checkout, output, baseline, *, tests=False):
        assert checkout == src and output == out and baseline is None
        stages.append("tests" if tests else "bench")
        if not tests:
            results = directory / "scratch/results"
            results.mkdir(parents=True)
            report = {
                "date": run.datetime.now(run.timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "helion_sha": "a" * 40,
                "status": "baseline",
                "rows": [{"verdict": "baseline"}],
                "errors": [],
                "unit_tests_passed": 999,  # Not authoritative: this is the bench worker.
            }
            (results / "report.json").write_text(json.dumps(report))
            (results / "measurements.jsonl").write_text("{}\n")
            return 0
        scratch = directory / "scratch"
        scratch.mkdir()
        if receipt is not None:
            (scratch / "test-count").write_bytes(receipt)
        return code

    with (
        patch.object(sys, "argv", ["run.py", "--out", str(out)]),
        patch.object(run, "sys", platform="darwin"),
        patch.object(os, "umask"),
        patch.object(subprocess, "check_output", return_value=str(git)),
        patch.object(run, "fetch", return_value=(src, "a" * 40)),
        patch.object(run, "offline", side_effect=stage),
    ):
        if receipt == b"2\n":
            assert run.main() == 0
            assert stages == ["tests", "bench"]
            assert (
                json.loads((out / "report.json").read_bytes())["unit_tests_passed"] == 2
            )
        else:
            assert run.main() == 1
            assert stages == ["tests"]
            assert not (out / "report.json").exists()


def test_rewriting_report_preserves_duplicate_key_rejection() -> None:
    with pytest.raises(ValueError, match="Duplicate worker report field"):
        json.loads(
            '{"rows":[{"checks":0,"checks":3}]}', object_pairs_hook=run.unique_fields
        )


def test_worker_rejects_access_to_supervisor() -> None:
    with (
        patch.object(sys, "argv", ["worker.py", "tests", "src", "src"]),
        patch.object(worker, "check_denials"),
        patch.object(os, "kill") as probe,
        patch.object(worker, "unit_tests") as tests,
        pytest.raises(RuntimeError, match="signal the host supervisor"),
    ):
        worker.main()
    probe.assert_called_once_with(os.getppid(), 0)
    tests.assert_not_called()


def test_fixed_fetch(tmp_path: Path) -> None:
    git = Path("/opt/Developer/usr/bin/git")
    with (
        patch.dict(
            os.environ,
            {
                "GIT_CONFIG_COUNT": "7",
                "HTTP_PROXY": "unused",
                "M5_DASHBOARD_TOKEN": "unused",
            },
        ),
        patch.object(subprocess, "run") as clone,
        patch.object(subprocess, "check_output", return_value="a" * 40),
    ):
        src, sha = run.fetch(tmp_path, git)
    assert src == tmp_path / "helion" and sha == "a" * 40
    clone.assert_called_once()
    args = clone.call_args.args[0]
    assert [a for a in args if "://" in a] == ["https://github.com/pytorch/helion.git"]
    assert {
        "--branch=main",
        "--no-recurse-submodules",
        "http.followRedirects=false",
        "core.hooksPath=/dev/null",
        "credential.helper=",
    } <= set(args)
    env = clone.call_args.kwargs["env"]
    assert not {"HTTP_PROXY", "M5_DASHBOARD_TOKEN", "GIT_CONFIG_COUNT"} & env.keys()
    assert env["GIT_ALLOW_PROTOCOL"] == "https"
    assert run.environment(tmp_path, git)["GIT_ALLOW_PROTOCOL"] == ""


def test_no_fallback_when_sandbox_unavailable(tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    venv.mkdir()
    (venv / "pyvenv.cfg").touch()
    suite = tmp_path / "trusted"
    suite.mkdir()
    (suite / "__init__.py").touch()
    (suite / "ignore.txt").touch()
    suite.chmod(0o500)
    with (
        patch.object(run, "SUITE", suite),
        patch.object(run.sys, "executable", str(venv / "bin/python")),
        patch.object(subprocess, "Popen", side_effect=FileNotFoundError) as spawn,
        pytest.raises(FileNotFoundError),
    ):
        run.offline(tmp_path, Path("/opt/Developer/usr/bin/git"), tmp_path, None, None)
    suite.chmod(0o700)
    copied = tmp_path / "pinned/pretuned_kernels/m5"
    assert {p.name for p in copied.iterdir()} == {"__init__.py"}
    assert copied.stat().st_mode & 0o200
    spawn.assert_called_once()
    launch = spawn.call_args.args[0]
    assert launch[1:4] == ["-I", "-S", "-B"]
    assert launch[launch.index("--supervise-command") + 4] == "/usr/bin/sandbox-exec"
    assert spawn.call_args.kwargs["close_fds"]
    assert spawn.call_args.kwargs["stdin"] == subprocess.DEVNULL
    shared = tmp_path / "pinned/benchmarks"
    assert (shared / "__init__.py").is_file()
    assert (shared / "metal/__init__.py").is_file()
    for name in ("timing.py", "thermal.py"):
        helper = Path(__file__).resolve().parents[1] / "benchmarks/metal" / name
        assert (shared / "metal" / name).read_bytes() == helper.read_bytes()


@pytest.mark.parametrize(
    "failure", ["Baseline mismatch", "Revision unavailable", "Unattributed log"]
)
def test_failure_before_first_measurement(
    tmp_path: Path, monkeypatch, failure: str
) -> None:
    git = tmp_path / "Developer/usr/bin/git"
    git.parent.mkdir(parents=True)
    git.touch()
    out = tmp_path / "run"
    sha = "a" * 40

    def fail_early(directory, *args):
        folder = directory / "scratch/results"
        folder.mkdir(parents=True)
        report = {
            "date": run.datetime.now(run.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "rows": [],
            "errors": [{"kind": "infrastructure", "detail": failure}],
            "status": "error",
        }
        if failure == "Baseline mismatch":
            report["helion_sha"] = sha
        if failure == "Unattributed log":
            (folder / "measurements.jsonl").write_text("{}\n")
        (folder / "report.json").write_text(json.dumps(report))
        return 1

    monkeypatch.setattr(run.sys, "argv", ["run.py", "--out", str(out)])
    with (
        patch.object(run, "sys", platform="darwin", dont_write_bytecode=True),
        patch.object(os, "umask"),
        patch.object(subprocess, "check_output", return_value=str(git)),
        patch.object(run, "fetch", return_value=(tmp_path, sha)),
        patch.object(run, "run_tests", return_value=2),
        patch.object(run, "offline", side_effect=fail_early),
    ):
        if failure == "Unattributed log":
            with pytest.raises(ValueError, match="without a Helion revision"):
                run.main()
            assert not (out / "measurements.jsonl").exists()
            return
        assert run.main() == 1
    data = json.loads((out / "report.json").read_bytes())
    assert data["errors"][0]["detail"] == failure
    assert ("helion_sha" in data) == (failure == "Baseline mismatch")
    assert not (out / "measurements.jsonl").exists()


def test_removal_failure_keeps_worker_status(tmp_path: Path, capsys) -> None:
    git = tmp_path / "Developer/usr/bin/git"
    git.parent.mkdir(parents=True)
    git.touch()
    scratch = tmp_path / "m5-test"
    (scratch / "scratch").mkdir(parents=True)
    (scratch / "scratch/check.log").write_text("probe ok\n")
    with (
        patch.object(sys, "argv", ["run.py", "--check"]),
        patch.object(run, "sys", platform="darwin", stderr=sys.stderr),
        patch.object(os, "umask"),
        patch.object(subprocess, "check_output", return_value=str(git)),
        patch.object(run.tempfile, "mkdtemp", return_value=str(scratch)),
        patch.object(run, "offline", return_value=0),
        patch.object(run.shutil, "rmtree", side_effect=PermissionError) as remove,
    ):
        assert run.main() == 0
    remove.assert_called_once_with(scratch.resolve())
    assert f"could not remove {scratch.resolve()}" in capsys.readouterr().err


def test_undrained_worker_retains_scratch_and_exit_code(tmp_path: Path) -> None:
    git = tmp_path / "Developer/usr/bin/git"
    git.parent.mkdir(parents=True)
    git.touch()
    scratch = tmp_path / "m5-test"
    scratch.mkdir()
    with (
        patch.object(sys, "argv", ["run.py", "--check"]),
        patch.object(run, "sys", platform="darwin", stderr=sys.stderr),
        patch.object(os, "umask"),
        patch.object(subprocess, "check_output", return_value=str(git)),
        patch.object(run.tempfile, "mkdtemp", return_value=str(scratch)),
        patch.object(run, "offline", side_effect=run.supervisor.CleanupError("busy")),
        patch.object(run.shutil, "rmtree", side_effect=OSError("busy")) as remove,
    ):
        assert run.main() == 3
    remove.assert_not_called()
    assert scratch.is_dir()


@pytest.mark.parametrize("outcome", ["exit", "timeout", "terminate"])
def test_cleanup_before_releasing_gpu(tmp_path: Path, outcome: str) -> None:
    previous = signal.getsignal(signal.SIGTERM)

    def wait(proc, timeout, control):
        if outcome == "terminate":
            handler = signal.getsignal(signal.SIGTERM)
            assert callable(handler)
            handler(signal.SIGTERM, None)
        if outcome != "exit":
            raise subprocess.TimeoutExpired("worker", timeout)

    with (
        patch.object(subprocess, "Popen") as spawn,
        patch.object(run, "time") as clock,
        patch.object(run.supervisor, "wait_proc", side_effect=wait),
        patch.object(run.supervisor, "finish_proc") as finish,
        patch.object(run.supervisor, "read_result", return_value=0) as result,
        patch.object(run, "confirm_drained") as drained,
    ):
        clock.monotonic.side_effect = [0, 5401 if outcome == "timeout" else 1]
        args = (["worker"], tmp_path, {}, tmp_path / "log")
        if outcome == "exit":
            assert run.run_worker(*args) == 0
        else:
            with pytest.raises(
                SystemExit if outcome == "terminate" else subprocess.TimeoutExpired
            ):
                run.run_worker(*args)
        assert spawn.call_args.kwargs["start_new_session"] is True
        finish.assert_called_once()
        drained.assert_called_once_with(spawn.return_value.pid)
        result.assert_called_once()
        assert result.call_args.kwargs["stopped_ok"] == (outcome != "exit")
    assert signal.getsignal(signal.SIGTERM) == previous


def test_unconfirmed_cleanup_is_an_error() -> None:
    with (
        patch.object(run, "time") as clock,
        patch.object(os, "killpg", side_effect=[None, PermissionError]) as probe,
        pytest.raises(run.supervisor.CleanupError),
    ):
        clock.monotonic.side_effect = [0, 1, 31]
        run.confirm_drained(123)
    assert [c.args for c in probe.call_args_list] == [(123, 0), (123, 0)]


@pytest.mark.slow
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS process group cleanup")
def test_worker_leaves_running_child(tmp_path: Path) -> None:
    # The child inherits ignored TERM; group cleanup must reach the KILL step.
    script = """
import signal, subprocess, sys
signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, '-I', '-S', '-c',
                          'import signal; signal.alarm(60); signal.pause()'])
print(child.pid)
"""
    log = tmp_path / "log"
    cmd = [sys.executable, "-I", "-S", "-c", script]
    assert run.run_worker(cmd, tmp_path, {}, log) == 0
    with pytest.raises(ProcessLookupError):
        os.kill(int(log.read_text().strip()), 0)


def test_only_regular_results(tmp_path: Path) -> None:
    f = tmp_path / "report.json"
    f.write_bytes(b"valid")
    assert run.read_result(tmp_path, f.name) == b"valid"
    sibling = tmp_path / "measurements.jsonl"
    sibling.symlink_to(f)
    with pytest.raises(ValueError):
        run.read_result(tmp_path, sibling.name)
    sibling.unlink()
    os.link(f, sibling)
    with pytest.raises(ValueError):
        run.read_result(tmp_path, f.name)
    with pytest.raises(ValueError):
        run.read_result(tmp_path, "../report.json")
