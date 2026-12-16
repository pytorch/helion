"""What the machine did while a Track 4 unit ran: foreign CPU, memory and the GPU's state.

``Monitor`` runs in the driver around a unit's engine process.  Every ``PERIOD_S`` it takes the
GPU's time in each performance state and under a thermal-management cap and the energy it used
since the last sample (``gpustate.c``: IOReport's "GPU Stats" and "Energy Model" channels, which
need no root), and every
``FOREIGN_EVERY``-th sample the virtual memory counters (``vm_counters``: page-ins, page-outs,
swaps, compressions, free pages, as ``vm_stat`` prints them) and the CPU use of every process
outside the run (``protocol.foreign_cpu``, the campaign gate's reading of ``ps``'s %CPU, the
kernel's decaying average over the last seconds, of every process but the driver's own and the
engine's process group, so llama-bench and llama-perplexity count as the run's own).  A reading
is flagged when a foreign process is above ``protocol.PROTOCOL["foreign_proc_pct"]`` or all of
them together above ``["foreign_total_pct"]``, or when it failed.

``window`` summarizes the samples over one measurement's timed spans (each timed repetition's
wall-clock span): the GPU's active time, its mean performance state over that time (an index:
P1..P15, P15 the fastest, as the GPU's performance controller numbers them), its time under a
thermal cap, its mean power, the largest foreign CPU use, and whether a reading in a span, or
the first one after it, was flagged (the driver's gate).  ``vm_change`` gives the memory counters' change over
a span.  This module imports nothing but the standard library and the campaign's protocol.
"""

from __future__ import annotations

import ctypes
import hashlib
import operator
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any

SOURCE = Path(__file__).with_name("gpustate.c")
PERIOD_S = 0.5
FOREIGN_EVERY = 4
GS_LEN = 22
MAX_P = 15
# A GPU sample counts as idle when at most this share of its time was in a performance state.
IDLE_SHARE = 0.05
# vm_stat's counters a reading keeps (its label -> the reading's key).
VM_COUNTERS = {
    "Pages free": "free",
    "Pageins": "pageins",
    "Pageouts": "pageouts",
    "Swapins": "swapins",
    "Swapouts": "swapouts",
    "Compressions": "compressions",
    "Decompressions": "decompressions",
}


def cache_dir() -> Path:
    home = os.environ.get(
        "HELION_METAL_BENCH_HOME", Path.home() / ".cache" / "helion-metal-bench"
    )
    return Path(home) / "gpustate"


def build() -> Path:
    """The dylib for the current ``gpustate.c``, compiled once per source (a temporary file
    renamed into place, so concurrent builds each end with a complete one)."""
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]
    target = cache_dir() / f"libgpustate-{digest}.dylib"
    if target.exists():
        return target
    clang = shutil.which("clang")
    if clang is None:
        raise RuntimeError("building gpustate.c needs clang (xcode-select --install)")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".dylib")
    os.close(fd)
    try:
        cmd = [clang, "-dynamiclib", "-O2", "-framework", "CoreFoundation"]
        cmd += ["-lIOReport", str(SOURCE), "-o", tmp]
        result = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(
                f"clang could not build gpustate.c:\n{result.stderr[-4000:]}"
            )
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return target


class GpuState:
    """ctypes view of ``gpustate.c``: ``take()`` gives the GPU's time per state and energy
    since the previous call (``gpustate.c``'s layout) and the wall-clock seconds since then, or
    None when IOReport has no such channels (the baseline of both then stays the previous
    take).  ``at_unit_end``: its last take was a unit's final sample, so the next take covers
    the time since that unit."""

    def __init__(self) -> None:
        self.lib = ctypes.CDLL(str(build()))
        self.ok = self.lib.gs_open() == 0
        self.buf = (ctypes.c_double * GS_LEN)()
        self.last = time.monotonic()
        self.at_unit_end = False

    def take(self) -> tuple[list[float], float] | None:
        if not self.ok or self.lib.gs_take(self.buf, GS_LEN) != GS_LEN:
            return None
        now = time.monotonic()
        elapsed, self.last = now - self.last, now
        return list(self.buf), elapsed


def wait_gpu_idle(gpu: GpuState | None, need_s: float, cap_s: float) -> dict[str, Any]:
    """Wait until the GPU has been idle (at most ``IDLE_SHARE`` of a sample's GPUPH time in a
    performance state) for ``need_s`` seconds in a row, reading it every second from a fresh
    baseline (a take at the start, so no time from before the wait counts), up to ``cap_s``:
    ``cooled`` when it was.  Without a GPU reader, or when a sample lacks the GPUPH channel, a
    plain wait of ``need_s`` (``idle_s`` None)."""
    t0 = time.monotonic()
    baseline = gpu.take() if gpu is not None and gpu.ok else None
    if baseline is None or not baseline[0][18]:
        time.sleep(need_s)
        return {"need_s": need_s, "waited_s": need_s, "idle_s": None, "cooled": True}
    streak = 0.0
    while True:
        time.sleep(1.0)
        taken = gpu.take() if gpu is not None else None
        if taken is not None:
            v, elapsed = taken
            if not v[18]:
                time.sleep(need_s)
                waited = time.monotonic() - t0
                return {
                    "need_s": need_s,
                    "waited_s": waited,
                    "idle_s": None,
                    "cooled": True,
                }
            idle = sum(v[2 : 2 + MAX_P]) <= IDLE_SHARE * v[0]
            streak = streak + elapsed if idle else 0.0
        waited = time.monotonic() - t0
        if streak >= need_s or waited >= cap_s:
            return {
                "need_s": need_s,
                "waited_s": waited,
                "idle_s": streak,
                "cooled": streak >= need_s,
            }


def gpu_sample(t: float, taken: tuple[list[float], float] | None) -> list[float] | None:
    """A ``take()`` -> [end time, wall-clock seconds since the previous take, OFF seconds,
    active seconds (P1..P15), mean performance state over the active time (0 without any),
    seconds under a thermal cap (-1 without the GPU_CLTM channel), joules used (-1 without the
    GPU Energy channel)]; None without a take or the GPUPH channel."""
    if taken is None or not taken[0][18]:
        return None
    v, elapsed = taken
    active = sum(v[2 : 2 + MAX_P])
    mean = sum(k * v[1 + k] for k in range(1, MAX_P + 1)) / active if active else 0.0
    return [
        t,
        elapsed,
        v[1],
        active,
        mean,
        v[17] if v[19] else -1.0,
        v[20] if v[21] else -1.0,
    ]


def vm_counters() -> dict[str, int] | None:
    """``vm_stat``'s counters (``VM_COUNTERS``, in pages), or None when it fails."""
    try:
        proc = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode:
        return None
    got = {}
    for line in proc.stdout.splitlines():
        label, _, value = line.partition(":")
        key = VM_COUNTERS.get(label.strip().strip('"'))
        number = value.strip().rstrip(".")
        if key is not None and number.isdigit():
            got[key] = int(number)
    return got or None


def limits() -> dict[str, float]:
    """The foreign-CPU gate's limits in force (``protocol.PROTOCOL``)."""
    from .. import protocol

    return {
        "proc_pct": protocol.PROTOCOL["foreign_proc_pct"],
        "total_pct": protocol.PROTOCOL["foreign_total_pct"],
    }


class Monitor:
    """Samples the GPU's state, memory and foreign CPU in a thread while a unit's engine runs
    (the engine's process group, ``pgid``, is the run's own); ``record()`` after the block."""

    def __init__(self, gpu: GpuState | None) -> None:
        self.gpu = gpu
        self.pgid: int | None = None
        self.before: list[float] | None = None
        self.samples: list[list[float]] = []
        self.foreign: list[dict[str, Any]] = []
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.took = False

    def start(self, pgid: int) -> None:
        """From now on (the engine was just started in process group ``pgid``): ``before`` is
        the GPU's state since the previous unit's final sample, None when the GPU reader's last
        take was not one (the first unit of a driver process, whose first sample covers only
        the driver's own start, or a final sample that failed)."""
        self.pgid = pgid
        self.before = None
        if self.gpu is not None:
            since_unit = self.gpu.at_unit_end
            taken = self.gpu.take()
            self.gpu.at_unit_end = False
            if since_unit:
                self.before = gpu_sample(time.time(), taken)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _sample(self, n: int) -> None:
        """One sample (with a foreign reading every ``FOREIGN_EVERY``-th); ``took``: whether
        its GPU take succeeded."""
        from .. import protocol

        taken = self.gpu.take() if self.gpu else None
        self.took = taken is not None
        if s := gpu_sample(time.time(), taken):
            self.samples.append(s)
        if n % FOREIGN_EVERY == 0:
            reading = protocol.foreign_cpu({self.pgid or -1})
            # Timed when ps has returned: its snapshot was taken just before.
            self.foreign.append({"t": time.time(), **reading})
            self.foreign[-1]["vm"] = vm_counters()

    def _guarded(self, n: int) -> None:
        try:
            self._sample(n)
        except Exception as error:
            # A reading that cannot be taken counts as flagged; the sampling goes on.
            self.foreign.append({"t": time.time(), "error": repr(error)})

    def _loop(self) -> None:
        n = 0
        while not self.stop.wait(PERIOD_S):
            n += 1
            self._guarded(n)

    def finish(self) -> None:
        """After the engine exited: the last samples."""
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        self.took = False
        self._guarded(0)
        if self.gpu is not None:
            self.gpu.at_unit_end = self.took

    def record(self) -> dict[str, Any]:
        """The samples, the gate's limits, the largest foreign readings, and ``flag``: a
        foreign-CPU reading passed the limits or failed, or none was taken."""
        readings = [f for f in self.foreign if "error" not in f]
        top = max(
            (f["top"][0] for f in readings if f["top"]),
            default=None,
            key=operator.itemgetter(0),
        )
        return {
            "period_s": PERIOD_S,
            "limits": limits(),
            "gpu_ok": bool(self.gpu and self.gpu.ok),
            "gpu_before": self.before,
            "gpu": self.samples,
            "foreign": self.foreign,
            "foreign_max_proc": top,
            "foreign_max_total": max((f["total_pct"] for f in readings), default=None),
            "foreign_by_process": by_process(readings),
            "flag": any(f.get("flag", True) for f in self.foreign) or not self.foreign,
        }


def by_process(readings: list[dict[str, Any]]) -> dict[str, float]:
    """The largest CPU use of each foreign process name among the readings' top five (the
    name's last path component), largest first."""
    out: dict[str, float] = {}
    for f in readings:
        for pct, _pid, name in f.get("top") or []:
            short = name.rsplit("/", 1)[-1]
            out[short] = max(out.get(short, 0.0), pct)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def window(record: dict[str, Any], spans: list[list[float]]) -> dict[str, Any]:
    """The GPU's state and foreign CPU over a measurement's timed spans [t0, t1]: active
    seconds, the mean performance state over them, seconds under a thermal cap and the mean
    power over the spans (each GPU sample counted by the share of its interval inside a span;
    None without a sample, the cap or the power also without their channel), the largest
    foreign readings among those taken in a span or first after one (``ps`` averages the
    seconds before a reading), and ``foreign_flag``: one of them passed the gate's limits or
    failed, or there was none."""
    active = weighted = capped = energy = covered_s = 0.0
    covered, cltm, metered = False, True, True
    for end, span, _off, act, mean, cap, joules in record["gpu"]:
        start = end - span
        for t0, t1 in spans:
            overlap = max(0.0, min(end, t1) - max(start, t0))
            if span <= 0 or overlap <= 0:
                continue
            covered = True
            share = overlap / span
            covered_s += overlap
            active += act * share
            weighted += mean * act * share
            if cap < 0:
                cltm = False
            else:
                capped += cap * share
            if joules < 0:
                metered = False
            else:
                energy += joules * share
    taken: list[dict[str, Any]] = sorted(
        record["foreign"], key=operator.itemgetter("t")
    )
    chosen: dict[int, dict[str, Any]] = {}
    for t0, t1 in spans:
        chosen.update((i, f) for i, f in enumerate(taken) if t0 <= f["t"] < t1)
        after = next((i for i, f in enumerate(taken) if f["t"] >= t1), None)
        if after is not None:
            chosen[after] = taken[after]
    readings = [f for f in chosen.values() if "error" not in f]
    top = max(
        (f["top"][0] for f in readings if f["top"]),
        default=None,
        key=operator.itemgetter(0),
    )
    return {
        "seconds": sum(t1 - t0 for t0, t1 in spans),
        "gpu_active_s": active if covered else None,
        "gpu_mean_pstate": weighted / active if covered and active else None,
        "gpu_capped_s": capped if covered and cltm else None,
        "gpu_power_w": energy / covered_s if covered and metered else None,
        "foreign_max_proc": top,
        "foreign_max_total": max((f["total_pct"] for f in readings), default=None),
        "foreign_flag": not chosen or any(f.get("flag", True) for f in chosen.values()),
    }


def vm_change(
    readings: list[dict[str, Any]], t0: float, t1: float
) -> dict[str, int] | None:
    """The memory counters' change from the last reading at or before ``t0`` (else the first
    after it) to the first reading at or after ``t1`` (else the last), and the fewest free
    pages read in between; None without two such readings."""
    vm = [(f["t"], f["vm"]) for f in readings if f.get("vm")]
    before = [x for x in vm if x[0] <= t0]
    after = [x for x in vm if x[0] >= t1]
    start = before[-1] if before else (vm[0] if vm else None)
    end = after[0] if after else (vm[-1] if vm else None)
    if start is None or end is None or end[0] <= start[0]:
        return None
    change = {
        k: end[1][k] - start[1][k]
        for k in VM_COUNTERS.values()
        if k != "free" and k in start[1] and k in end[1]
    }
    change["free_min"] = min(v.get("free", 0) for t, v in vm if start[0] <= t <= end[0])
    return change
