"""The command-buffer timer: ``cbtrace.m``, built on first use and loaded.

``cbtrace.m`` hooks Metal's command buffers and encoders, which torch's MPS
backend and MLX both go through, and records every command buffer's GPU
start and end time (on the host clock) plus dispatch counts.  ``load()``
compiles it with clang, from the Xcode Command Line Tools, into a dylib
named by the source's hash under the benchmark's machine-state directory
(``$HELION_METAL_BENCH_HOME``, default ``~/.cache/helion-metal-bench``, the
directory of ``benchmarks.metal.harness.bench_home``), then loads it.

This module imports nothing but the standard library, so a process can load
the timer before torch or MLX first touch Metal: ``worker.py`` calls
``load()`` first thing.  ``Trace`` is the ctypes view of the dylib.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

SOURCE = Path(__file__).with_name("cbtrace.m")
THERMAL = ("nominal", "fair", "serious", "critical")
_LONG_RESULTS = (
    "bt_cb_take",
    "bt_cb_pending",
    "bt_cb_dropped",
    "bt_dispatches",
    "bt_blits",
    "bt_names_take",
    "bt_names_dropped",
    "bt_psos_created",
)


def cache_dir() -> Path:
    # benchmarks.metal.harness.bench_home() names the same directory; it is
    # not imported here because importing the harness imports torch.
    home = os.environ.get(
        "HELION_METAL_BENCH_HOME", Path.home() / ".cache" / "helion-metal-bench"
    )
    return Path(home) / "cbtrace"


def build() -> Path:
    """The dylib for the current ``cbtrace.m``, compiled if not cached.

    The compile writes a temporary file and renames it into place, so
    processes that build at the same time each end with a complete dylib.
    """
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]
    target = cache_dir() / f"libcbtrace-{digest}.dylib"
    if target.exists():
        return target
    clang = shutil.which("clang")
    if clang is None:
        raise RuntimeError(
            "building the command-buffer timer needs clang from the Xcode "
            "Command Line Tools (xcode-select --install)"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".dylib")
    os.close(fd)
    try:
        result = subprocess.run(
            [
                clang,
                "-dynamiclib",
                "-fobjc-arc",
                "-O2",
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
                "-framework",
                "QuartzCore",
                str(SOURCE),
                "-o",
                tmp,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(
                f"clang could not build {SOURCE.name}:\n{result.stderr[-4000:]}"
            )
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return target


_LIB: ctypes.CDLL | None = None


def load() -> ctypes.CDLL:
    """Build (once per source) and load the timer; its constructor hooks Metal."""
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(build()))
        lib.bt_now.restype = ctypes.c_double
        for name in _LONG_RESULTS:
            getattr(lib, name).restype = ctypes.c_long
        lib.bt_thermal.restype = ctypes.c_int
        _LIB = lib
    return _LIB


class Trace:
    """ctypes view of the timer; each call loads it if it is not loaded yet."""

    CAP = 1 << 16

    def __init__(self) -> None:
        self._s = (ctypes.c_double * self.CAP)()
        self._e = (ctypes.c_double * self.CAP)()
        self._c = (ctypes.c_double * self.CAP)()
        self._names = ctypes.create_string_buffer(1 << 22)

    @staticmethod
    def now() -> float:
        return (_LIB or load()).bt_now()

    @staticmethod
    def thermal() -> str:
        return THERMAL[min((_LIB or load()).bt_thermal(), 3)]

    @staticmethod
    def set_counting(on: bool) -> None:
        (_LIB or load()).bt_set_counting(int(on))

    @staticmethod
    def set_cb(on: bool) -> None:
        (_LIB or load()).bt_set_cb(int(on))

    @staticmethod
    def psos() -> int:
        return (_LIB or load()).bt_psos_created()

    def take_cbs(self) -> list[tuple[float, float, float]]:
        """Completed command buffers as (GPU start, GPU end, host commit)."""
        out: list[tuple[float, float, float]] = []
        while True:
            n = (_LIB or load()).bt_cb_take(self._s, self._e, self._c, self.CAP)
            out.extend((self._s[i], self._e[i], self._c[i]) for i in range(n))
            if n < self.CAP:
                return out

    def drain_cbs(self, settle_s: float) -> list[tuple[float, float, float]]:
        """Completed command buffers, once their completion handlers settle."""
        last = -1
        deadline = time.perf_counter() + 0.25
        while time.perf_counter() < deadline:
            pending = (_LIB or load()).bt_cb_pending()
            if pending == last:
                break
            last = pending
            time.sleep(settle_s)
        return self.take_cbs()

    def reset_counts(self) -> None:
        (_LIB or load()).bt_counts_reset()

    def counts(self) -> tuple[int, int, list[str]]:
        lib = _LIB or load()
        n = lib.bt_names_take(self._names, len(self._names))
        names = [
            x for x in self._names.value[:n].decode(errors="replace").split(";") if x
        ]
        return lib.bt_dispatches(), lib.bt_blits(), names

    @staticmethod
    def dropped() -> tuple[int, int]:
        lib = _LIB or load()
        return lib.bt_cb_dropped(), lib.bt_names_dropped()


TRACE = Trace()
