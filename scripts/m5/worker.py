"""Trusted, pre-import worker. Run inside offline.sb, with Python -I -B -S."""

from __future__ import annotations

import errno
import os
from pathlib import Path
import platform
import re
import runpy
import socket
import subprocess
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest


class TestGate:
    """Pytest normally treats skipped tests and expected failures as success."""

    def __init__(self) -> None:
        self.selected: set[str] = set()
        self.passed: set[str] = set()
        self.native = False
        self.incomplete = False

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.selected = {item.nodeid for item in session.items}
        self.native = any(
            item.get_closest_marker("cpu_only") is None for item in session.items
        )

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if not report.passed:
            self.incomplete = True

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if not report.passed or hasattr(report, "wasxfail"):
            self.incomplete = True
        elif report.when == "call":
            self.passed.add(report.nodeid)

    def complete(self) -> bool:
        return self.native and not self.incomplete and self.selected == self.passed


def check_macos() -> None:
    version = platform.mac_ver()[0]
    if not version or int(version.split(".")[0]) < 27:
        raise RuntimeError(
            "M5 nightly requires macOS 27 or newer for MPP 4-bit formats"
        )


def test_modules(src: Path) -> list[str]:
    # Match the marker name, not a particular import or decorator spelling.
    # Pytest -m decides which tests to run; a mention in a comment or fixture
    # can cause extra collection, never execution of an unmarked test.
    return sorted(
        str(path)
        for path in (src / "test").rglob("test_*.py")
        if re.search(rb"\bm5\b", path.read_bytes())
    )


def unit_tests(src: Path) -> None:
    """Run main's M5 tests serially without importing unrelated backend suites."""
    import pytest
    import torch

    if (
        not torch.backends.mps.is_available()
        or torch.backends.mps.get_name() != "Apple M5 Max"
    ):
        raise RuntimeError("M5 tests require an Apple M5 Max")
    receipt = Path.cwd() / "test-count"
    modules = test_modules(src)
    if not modules:
        raise RuntimeError("No pytest.mark.m5 tests found in Helion main")
    gate = TestGate()
    # The checkout is read-only. Keep pytest's temporary files and all caches
    # in this test process's private scratch, not in the measurement process.
    result = pytest.main(
        [
            "-m",
            "m5",
            "-ra",
            "-v",
            "-p",
            "no:cacheprovider",
            "--import-mode=importlib",
            *modules,
        ],
        plugins=[gate],
    )
    if result != 0 or not gate.complete():
        raise RuntimeError(
            f"M5 tests did not all pass ({len(gate.passed)}/{len(gate.selected)} calls passed; pytest exit {result})"
        )
    receipt.write_text(f"{len(gate.passed)}\n")


def check_denials() -> None:
    # Numeric loopback only: no DNS, no public probe, no application data.
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
            try:
                with socket.socket(family, kind) as client:
                    client.settimeout(1)
                    client.connect((host, 9))
            except OSError as exc:
                if exc.errno in (errno.EPERM, errno.EACCES):
                    continue
                raise RuntimeError(
                    f"network policy not enforced: {family}/{kind}: {exc}"
                ) from None
            raise RuntimeError(f"network unexpectedly available: {family}/{kind}")
    try:
        with open(__file__, "rb+"):
            raise RuntimeError("worker can write trusted code")
    except PermissionError:
        pass


def main() -> None:
    check_denials()
    mode, src, code, *args = sys.argv[1:]
    if mode == "child":
        return
    # This worker's parent is the trusted supervisor outside the sandbox.
    # Signal zero checks the boundary without delivering an actual signal.
    try:
        os.kill(os.getppid(), 0)
    except PermissionError:
        pass
    else:
        raise RuntimeError("worker can signal the host supervisor")
    subprocess.run(
        [sys.executable, "-I", "-B", "-S", __file__, "child", src, code], check=True
    )
    print("Offline worker: TCP/UDP IPv4/IPv6 denied in process and child", flush=True)
    check_macos()
    if mode != "tests":
        sys.path.append(code)
        from benchmarks.metal import thermal

        print(f"macOS thermal state: {thermal.state()}", flush=True)
        if mode == "check":
            return
    site = (
        Path(sys.executable).parents[1]
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    # The suite is from the trusted working copy; the compiler is from main,
    # never an old editable or installed Helion. Keep stdlib ahead of both.
    sys.path.extend([src, str(site)])
    if mode == "tests":
        unit_tests(Path(src))
        return
    if mode != "bench":
        raise ValueError("unknown offline task")
    sys.argv = ["pretuned_kernels.m5", "--helion", src, *args]
    runpy.run_module("pretuned_kernels.m5", run_name="__main__")


if __name__ == "__main__":
    main()
