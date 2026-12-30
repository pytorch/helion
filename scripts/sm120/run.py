"""Launch Helion main's GPU lanes and prefill suite offline on a WSL2 RTX 5090."""

from __future__ import annotations

import argparse
from datetime import datetime
from datetime import timezone
import errno
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile

REMOTE = "https://github.com/pytorch/helion.git"
SUITE = Path(__file__).resolve().parents[2] / "pretuned_kernels/sm120"
SYSTEM = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}


def fetch(directory: Path) -> tuple[Path, str]:
    """The sole online operation. No hooks, credentials, user config or submodules."""
    src = directory / "main"
    env = {
        **SYSTEM,
        "HOME": str(directory),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ALLOW_PROTOCOL": "https",
    }
    subprocess.run(
        [
            "/usr/bin/git",
            "-c",
            "credential.helper=",
            "-c",
            "http.followRedirects=false",
            "-c",
            "core.hooksPath=/dev/null",
            "clone",
            "--quiet",
            "--no-tags",
            "--depth=1",
            "--single-branch",
            "--branch=main",
            "--no-recurse-submodules",
            "--template=",
            REMOTE,
            str(src),
        ],
        cwd=directory,
        env=env,
        check=True,
        stdin=subprocess.DEVNULL,
        timeout=180,
    )
    sha = subprocess.check_output(
        ["/usr/bin/git", "rev-parse", "--verify", "HEAD"],
        cwd=src,
        env=env,
        text=True,
        timeout=15,
    ).strip()
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("invalid main revision")
    return src, sha


def idle_gpu() -> str:
    def query(fields: str) -> str:
        return subprocess.check_output(
            ["/usr/lib/wsl/lib/nvidia-smi", fields, "--format=csv,noheader,nounits"],
            text=True,
            timeout=15,
            env={**SYSTEM, "LD_LIBRARY_PATH": "/usr/lib/wsl/lib"},
        ).strip()

    info = query(
        "--query-gpu=name,compute_cap,driver_version,memory.free,utilization.gpu"
    )
    if len(info.splitlines()) != 1:
        raise RuntimeError("expected a single GPU")
    name, capability, _, free, util = info.split(", ")
    if name != "NVIDIA GeForce RTX 5090" or capability != "12.0":
        raise RuntimeError(f"expected an RTX 5090, found {info}")
    if int(free) < 26000 or int(util) >= 15 or query("--query-compute-apps=pid"):
        raise RuntimeError(f"GPU busy: {info}")
    return info


def commands(stage: str, baseline: bool) -> dict[str, list[str]]:
    if stage == "check":
        return {"check": ["python", "-I", "-B", "/probe.py"]}
    jobs = {}
    if stage in ("all", "bench"):
        jobs["bench"] = [
            "python",
            "-u",
            "-m",
            "pretuned_kernels.sm120",
            "--output",
            "/results/report.json",
            "--dashboard",
            "/results/pretuned-results-rtx5090/pretuned-bench.json",
        ]
        if baseline:
            jobs["bench"].extend(["--baseline", "/baseline.json"])
    if stage in ("all", "ci"):
        for backend in ("cute", "triton"):
            jobs[backend] = [
                "python",
                "-u",
                "scripts/run_tests.py",
                "--backend",
                backend,
                "--lane",
                "gpu",
                "--slow",
                "--",
                "-m",
                "sm120",
                "-n",
                "3",
                "-rs",
                "--durations=20",
            ]
    return jobs


def sandbox(venv: Path, cuda: Path, src: Path, out: Path) -> list[str]:
    """Build a fresh mount namespace. Neither the host home nor /mnt/c is bound."""
    base = (venv / "bin/python").resolve(strict=True).parents[1]
    lib = (
        venv
        / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    )
    if not (lib / "torch").is_dir() or not (venv / "pyvenv.cfg").is_file():
        raise ValueError(
            "use a dedicated venv with a matching Python version and torch"
        )
    if not (cuda / "bin/nvcc").is_file():
        raise ValueError("missing CUDA toolkit")
    cmd = [
        "/usr/bin/bwrap",
        "--new-session",
        "--die-with-parent",
        "--unshare-all",
        "--unshare-user",
        "--disable-userns",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--dev",
        "/dev",
        "--dev-bind",
        "/dev/dxg",
        "/dev/dxg",
        "--tmpfs",
        "/dev/shm",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/tmp/home",
        "--overlay-src",
        str(src),
        "--tmp-overlay",
        "/src",
        "--chdir",
        "/src",
        "--bind",
        str(out / "logs"),
        "/src/.logs",
        "--bind",
        str(out / "results"),
        "/results",
    ]
    for name in ("bin", "sbin", "lib", "lib64"):
        cmd.extend(["--symlink", f"usr/{name}", f"/{name}"])
    for path in (
        "/etc/ld.so.cache",
        "/etc/passwd",
        "/etc/group",
        "/etc/os-release",
        "/etc/hosts",
        "/sys/devices/system/cpu",
        str(base),
        str(venv),
        str(cuda),
    ):
        if not Path(path).is_relative_to("/usr"):
            cmd.extend(["--ro-bind", path, path])
    env = {
        "PATH": f"{venv}/bin:/compiler:{base}/bin:{cuda}/bin:/usr/lib/wsl/lib:/usr/bin:/bin:/sbin",
        "VIRTUAL_ENV": str(venv),
        "HOME": "/tmp/home",
        "USER": "ci",
        "LANG": "C.UTF-8",
        "PYTHONPATH": "/src",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "CUDA_HOME": str(cuda),
        "CUDA_VISIBLE_DEVICES": "0",
        "TRITON_LIBCUDA_PATH": "/usr/lib/wsl/lib",
        "LD_LIBRARY_PATH": f"/usr/lib/wsl/lib:{lib}/nvidia/cu13/lib:{cuda}/lib64:{lib}/torch/lib:{base}/lib",
        "LIBRARY_PATH": f"/usr/lib/wsl/lib:{cuda}/lib64:{cuda}/lib64/stubs:{base}/lib",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "MAX_JOBS": "4",
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
        "HELION_BACKEND": "cute",
    }
    # Conda's compilers are target-prefixed; some build helpers invoke cc or g++.
    prefix = base / "bin/x86_64-conda-linux-gnu-gcc"
    if prefix.is_file():
        for name in ("cc", "gcc", "c++", "g++"):
            compiler = (
                prefix.with_name("x86_64-conda-linux-gnu-g++")
                if "+" in name
                else prefix
            )
            cmd.extend(["--symlink", str(compiler), f"/compiler/{name}"])
        env.update(CC="/compiler/gcc", CXX="/compiler/g++", CUDAHOSTCXX="/compiler/g++")
    for key, value in env.items():
        cmd.extend(["--setenv", key, value])
    return cmd


def run(cmd: list[str], log: Path, timeout: int) -> int:
    import pyseccomp as seccomp

    # AF_VSOCK can reach the VM host even without an IP interface. Do not
    # allow async socket creation to bypass the syscall filter either.
    policy = seccomp.SyscallFilter(defaction=seccomp.ALLOW)
    policy.add_rule(
        seccomp.ERRNO(errno.EPERM),
        "socket",
        seccomp.Arg(0, seccomp.MASKED_EQ, 0xFFFFFFFF, socket.AF_VSOCK),
    )
    policy.add_rule(seccomp.ERRNO(errno.EPERM), "io_uring_setup")
    with tempfile.TemporaryFile() as rules, log.open("xb") as output:
        policy.export_bpf(rules)
        rules.seek(0)
        fd = rules.fileno()
        try:
            return subprocess.run(
                [cmd[0], "--seccomp", str(fd), *cmd[1:]],
                pass_fds=(fd,),
                cwd="/",
                env=SYSTEM,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            ).returncode
        except subprocess.TimeoutExpired:
            return 124


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("all", "bench", "ci", "check"), default="all"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New local run directory"
    )
    parser.add_argument("--venv", type=Path, required=True)
    parser.add_argument("--cuda-home", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if (
        sys.platform != "linux"
        or not sys.flags.isolated
        or not Path("/dev/dxg").exists()
    ):
        parser.error("use python -I on WSL2 with GPU support")
    if args.baseline and args.stage not in ("all", "bench"):
        parser.error("--baseline requires a benchmark")
    if args.baseline and not args.baseline.is_file():
        parser.error("--baseline must name a regular report.json file")
    os.umask(0o077)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])
    out = args.out.resolve()
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="helion-5090-", dir="/tmp") as tmp:
        directory = Path(tmp)
        if args.stage == "check":
            src = directory / "empty"
            src.mkdir()
            sha = None
        else:
            src, sha = fetch(directory)
        status: dict[str, int] = {}
        metadata = {
            "sha": sha,
            "date": datetime.now(timezone.utc).isoformat(),
            "baseline_supplied": args.baseline is not None,
            "jobs": status,
        }
        (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"main: {sha}", flush=True)
        for name, argv in commands(args.stage, bool(args.baseline)).items():
            job = out / name
            (job / "logs").mkdir(parents=True)
            (job / "results").mkdir()
            cmd = sandbox(args.venv.resolve(), args.cuda_home.resolve(), src, job)
            if name == "check":
                cmd.extend(
                    [
                        "--ro-bind",
                        str(Path(__file__).with_name("probe.py").resolve()),
                        "/probe.py",
                    ]
                )
            if name == "bench":
                (job / "results/pretuned-results-rtx5090").mkdir()
                # The suite includes its attention sources. Use main's compiler and timer.
                cmd.extend(["--ro-bind", str(SUITE), "/src/pretuned_kernels/sm120"])
                if args.baseline:
                    cmd.extend(
                        [
                            "--ro-bind",
                            str(args.baseline.resolve(strict=True)),
                            "/baseline.json",
                        ]
                    )
            print(f"{name}: {idle_gpu()}", flush=True)
            status[name] = run(
                [*cmd, "--", *argv],
                job / "run.log",
                10800 if name in ("cute", "triton") else 1800,
            )
            print(f"{name}: exit {status[name]}", flush=True)
            (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
            if status[name] in (4, 124) or status[name] < 0:
                break
    return int(any(status.values()))


if __name__ == "__main__":
    raise SystemExit(main())
