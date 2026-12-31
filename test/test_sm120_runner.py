"""Offline launch policy for the single-device RTX 5090 lanes."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest
from scripts.sm120 import run

pytestmark = pytest.mark.cpu_only


def test_only_sm120_jobs_run_on_the_local_gpu() -> None:
    jobs = run.commands("all", True)
    assert list(jobs) == ["bench", "cute", "triton"]
    assert jobs["bench"][-2:] == ["--baseline", "/baseline.json"]
    assert "--quick" not in jobs["bench"]
    assert "--baseline" not in run.commands("bench", False)["bench"]
    for backend, argv in run.commands("ci", False).items():
        assert argv == jobs[backend]
        assert argv[2 : argv.index("--")] == [
            "scripts/run_tests.py",
            "--backend",
            backend,
            "--lane",
            "gpu",
            "--slow",
        ]
        options = argv[argv.index("--") + 1 :]
        assert options.count("-m") == 1
        assert options[options.index("-m") + 1] == "sm120"
    assert set(run.commands("check", False)) == {"check"}


def test_idle_single_gpu_only() -> None:
    row = "NVIDIA GeForce RTX 5090, 12.0, 621.47, 31000, 2"
    with patch.object(subprocess, "check_output", side_effect=[row, ""]):
        assert run.idle_gpu() == row
    for device, pids in [
        (row.replace("5090", "5080"), ""),
        (row + "\n" + row, ""),
        (row.replace("31000", "13000"), ""),
        (row, "4101"),
    ]:
        with (
            patch.object(subprocess, "check_output", side_effect=[device, pids]),
            pytest.raises(RuntimeError),
        ):
            run.idle_gpu()


def test_fetch_is_fixed_and_credential_free(tmp_path: Path) -> None:
    with (
        patch.object(subprocess, "run") as clone,
        patch.object(subprocess, "check_output", return_value="a" * 40),
    ):
        src, sha = run.fetch(tmp_path)
    assert sha == "a" * 40
    args = clone.call_args.args[0]
    assert args[-2:] == ["https://github.com/pytorch/helion.git", str(src)]
    assert "--branch=main" in args and "--no-recurse-submodules" in args
    assert "http.followRedirects=false" in args
    env = clone.call_args.kwargs["env"]
    assert env["HOME"] == str(tmp_path)
    assert env["GIT_CONFIG_GLOBAL"] == "/dev/null"
    assert "GH_TOKEN" not in env


def test_worker_mounts_only_tools_and_per_job_outputs(tmp_path: Path) -> None:
    venv, cuda, src, out = [tmp_path / name for name in ("venv", "cuda", "src", "out")]
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    (venv / f"lib/{version}/site-packages/torch").mkdir(parents=True)
    (venv / "bin").mkdir()
    (venv / "bin/python").touch()
    (venv / "pyvenv.cfg").touch()
    (cuda / "bin").mkdir(parents=True)
    (cuda / "bin/nvcc").touch()
    cmd = run.sandbox(venv, cuda, src, out)
    assert "--unshare-all" in cmd and "--clearenv" in cmd
    assert "--tmp-overlay" in cmd and "--disable-userns" in cmd
    assert [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--bind"] == [
        str(out / "logs"),
        str(out / "results"),
    ]
    assert "/mnt/c" not in cmd and "/" not in cmd and str(Path.home()) not in cmd
