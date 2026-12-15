"""The campaign's measurement protocol: two-sentinel output checks, a load
streak, paired palindromic blocks in two GPU-clock regimes, GPU time per call
from Metal command-buffer timestamps, and thermal and foreign-CPU gates.

A worker process loads the command-buffer timer (``trace.load()``) before
torch or MLX first touch Metal; ``worker.py`` does that before it imports a
track's module.

Protocol of one cell (``track1.time_cell``), in order:
  1. every provider is checked (``check_provider``): two calls, each on
     allocator pools poisoned with a different sentinel (0xFF bytes = NaN;
     0x5A bytes = a large finite value), each compared strictly against the
     reference; an unwritten output element fails one of the two;
  2. an untimed dispatch-count pass (``count_dispatches``): compute
     dispatches, blits and kernel names per call, from the encoder hooks;
  3. a load streak: back-to-back calls of every provider for >= 5 s (host
     gaps < 1 s), so no timed block starts on a rested GPU;
  4. paired blocks: block b runs the providers in a rotated order and then
     in the reverse order (ABBA for two providers), each slot an untimed
     same-provider primer followed by timed calls; a provider's block value
     is the geometric mean of its two slot medians, a block's ratio
     baseline / helion;
  5. after each block (never before a timed call): thermal state and
     foreign CPU; a block counts only when the thermal state was nominal
     before and after it and no foreign process passed the CPU gates.
     A block that does not count is kept, flagged, and retried after a
     cool-down, up to ``max_extra_blocks`` times.

GPU-clock regimes (``METAL_CAMPAIGN_SPINNER_MODE``): the GPU lowers its clock
when it idles, so a small kernel timed call by call swings with the power
state.  A spinner process (``spinner.py``) keeps it clocked: under "hold" it
runs through the timed calls, under "handoff" it pauses around each one.
"dual" (the default) alternates blocks between the two until each has
``blocks_per_regime`` clean blocks, and reports each provider in its faster
regime, per metric (``combine_regimes``).

Three times per timed call (``run_slot``): synchronized wall time (host call
to the return of the runtime's wait), GPU time (the span of the call's
command buffers on the GPU clock) and call-to-completion latency (host call
to the GPU end of the call's last command buffer; the host and GPU times
share one clock).  ``wake_ms`` keeps the rest of the wall time: how late the
runtime's wait returned after the GPU finished.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import hashlib
import json
import math
import mmap
import operator
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing_extensions import Self

import torch
from torch.utils._pytree import tree_flatten

from .system import memory_free_pct as memory_free_pct
from .trace import TRACE
from .trace import Trace as Trace  # re-exported for the workers

if TYPE_CHECKING:
    from collections.abc import Collection

SPINNER = Path(__file__).with_name("spinner.py")

PROTOCOL: dict[str, Any] = {
    "blocks": 5,
    "max_extra_blocks": 8,
    # After a block that a foreign process spoiled, wait (polling ps every
    # foreign_poll_s) up to this long for it to drop below the gate before
    # the next streak and block.
    "foreign_wait_cap_s": 90.0,
    "foreign_poll_s": 5.0,
    "streak_s": 5.0,
    "primer_min_calls": 2,
    "primer_min_s": 0.05,
    "slot_target_s": 0.2,
    "slot_min_calls": 5,
    "slot_max_calls": 400,
    "cool_cap_s": 240.0,
    "cool_step_s": 10.0,
    # The foreign-CPU gate: a block does not count when, after it, one process
    # outside the run shows more than foreign_proc_pct %CPU or all of them
    # together more than foreign_total_pct.  A machine whose own background
    # services pass these all the time can raise them (the record keeps the
    # values used).
    "foreign_proc_pct": float(os.environ.get("METAL_CAMPAIGN_FOREIGN_PROC_PCT", "80")),
    "foreign_total_pct": float(
        os.environ.get("METAL_CAMPAIGN_FOREIGN_TOTAL_PCT", "300")
    ),
    "poison_cap_bytes": 6 << 30,
    "cb_drain_s": 0.005,
    # A background process keeps one SIMD group of one GPU core spinning
    # while a cell is timed (spinner.py), so the GPU stays in its active
    # performance state between synchronized calls; without it, small
    # kernels ran 1x-4x slower depending on the GPU's idle power state.
    "spinner": os.environ.get("METAL_CAMPAIGN_SPINNER", "1") == "1",
    "spinner_iters": 200000,
    # "hold": the spinner runs through the timed calls; "handoff": it pauses
    # around each timed call (spinner.py says why); "dual": blocks alternate
    # between the two and each provider is reported in its faster regime
    # (each regime can only slow a kernel down: hold costs one-wave grids a
    # second wave, handoff lets the clock drop before the smallest kernels).
    "spinner_mode": os.environ.get("METAL_CAMPAIGN_SPINNER_MODE", "dual"),
    "spinner_handoff_iters": 500,
    # Clean blocks each regime needs in dual mode.
    "blocks_per_regime": int(os.environ.get("METAL_CAMPAIGN_BLOCKS_PER_REGIME", "3")),
}


@dataclass
class Provider:
    """One timed arm of a cell: ``call`` launches, ``complete`` waits."""

    name: str
    runtime: str  # "torch" or "mlx"
    call: Callable[[], object]
    complete: Callable[[object], None]
    to_host: Callable[[object], object] | None = None
    # An A/A arm reuses another provider's callable under its own name.
    alias_of: str | None = None


# --- foreign CPU ---------------------------------------------------------------


def own_pids() -> set[int]:
    me = os.getpid()
    pids = {me, os.getppid()}
    try:
        out = subprocess.run(
            ["pgrep", "-P", str(me)], capture_output=True, text=True, timeout=5
        ).stdout
        pids |= {int(x) for x in out.split()}
    except Exception:
        pass
    return pids


def foreign_cpu(exclude_pgids: Collection[int] = ()) -> dict[str, Any]:
    """Summed ``ps`` %CPU of every process outside this run, and the top five.

    ``ps``'s %CPU is the kernel's decaying average, so it reports the last
    seconds of activity, the block that just ran included.  The processes of
    ``exclude_pgids`` (a child's process group, its own children included)
    count as this run's.  A ``ps`` that fails or lists nothing is an error,
    which callers count as flagged."""
    own = own_pids()
    try:
        proc = subprocess.run(
            ["ps", "-A", "-o", "pid=,pgid=,pcpu=,comm="],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception as error:
        return {"error": str(error)}
    if proc.returncode:
        return {"error": f"ps exited {proc.returncode}: {proc.stderr[-200:]}"}
    rows = []
    for line in proc.stdout.splitlines():
        parts = line.strip().split(None, 3)
        if len(parts) != 4:
            continue
        try:
            pid, pgid, pct = int(parts[0]), int(parts[1]), float(parts[2])
        except ValueError:
            continue
        if pid in own or pgid in exclude_pgids or parts[3].endswith("/ps"):
            continue
        rows.append((pct, pid, parts[3][-60:]))
    if not rows:
        return {"error": "ps listed no process"}
    rows.sort(reverse=True)
    total = round(sum(r[0] for r in rows), 1)
    top = [[r[0], r[1], r[2]] for r in rows[:5]]
    return {
        "total_pct": total,
        "top": top,
        "flag": bool(
            total > PROTOCOL["foreign_total_pct"]
            or (rows and rows[0][0] > PROTOCOL["foreign_proc_pct"])
        ),
    }


class Spinner:
    """Context manager running spinner.py in a child process.  With a shared
    control file (handoff and dual modes) ``set_regime`` picks hold or
    handoff, and in handoff ``pause()`` / ``resume()`` bracket each timed
    call."""

    active: Spinner | None = None

    def __enter__(self) -> Self:
        self.proc = None
        self.shared = None
        self.regime = None
        self.first = None
        Spinner.active = None
        if not PROTOCOL["spinner"]:
            return self
        args = [sys.executable, str(SPINNER), "7200", str(PROTOCOL["spinner_iters"])]
        mode = PROTOCOL["spinner_mode"]
        if mode in ("handoff", "dual"):
            fd, path = tempfile.mkstemp(prefix="metal-campaign-spinner-")
            first = 1 if mode == "handoff" else 0
            os.write(fd, bytes([0, 0, first, first]))
            self.shared = mmap.mmap(fd, 4)
            os.close(fd)
            self.path = path
            args += [path, str(PROTOCOL["spinner_handoff_iters"])]
            self.regime = "handoff" if mode == "handoff" else "hold"
        else:
            self.regime = "hold"
        self.proc = subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        assert self.proc.stdout is not None
        # It reports its first dispatch once its shaders compiled and ran;
        # anything printed before that (warnings) is kept for the error.
        lines = []
        while not (line := self.proc.stdout.readline()).startswith("spinner dispatch"):
            if not line:
                self.__exit__()
                raise RuntimeError(
                    "the spinner did not start: " + "".join(lines)[-2000:]
                )
            lines.append(line)
        self.first = line.strip()
        Spinner.active = self
        return self

    def check(self) -> None:
        """Raise if the spinner process has exited."""
        if self.proc is not None and self.proc.poll() is not None:
            raise RuntimeError(f"the spinner exited (status {self.proc.returncode})")

    def set_regime(self, regime: str) -> None:
        """Switch the spinner between hold and handoff and wait until it runs
        the new regime (a hold dispatch pair takes ~40 ms)."""
        if regime == self.regime:
            return
        assert self.shared is not None, "the spinner was started without a control file"
        value = {"hold": 0, "handoff": 1}[regime]
        self.shared[2] = value
        deadline = time.perf_counter() + 2.0
        while self.shared[3] != value:
            if time.perf_counter() > deadline:
                raise RuntimeError(f"spinner did not switch to {regime} within 2 s")
            time.sleep(0.0005)
        self.regime = regime

    def pause(self) -> None:
        """Ask the spinner to drain and wait until it has."""
        assert self.shared is not None
        self.shared[0] = 1
        deadline = time.perf_counter() + 1.0
        while not self.shared[1]:
            if time.perf_counter() > deadline:
                raise RuntimeError("spinner did not pause within 1 s")

    def resume(self) -> None:
        """Let the spinner go on, and wait until it has seen that (so that
        the next ``pause`` cannot read the previous acknowledgement)."""
        assert self.shared is not None
        self.shared[0] = 0
        deadline = time.perf_counter() + 1.0
        while self.shared[1]:
            if time.perf_counter() > deadline:
                raise RuntimeError("spinner did not resume within 1 s")

    def __exit__(self, *exc: object) -> None:
        Spinner.active = None
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.shared is not None:
            self.shared.close()
            os.unlink(self.path)


# --- calls, poisoning, checks -----------------------------------------------------


def run_once(p: Provider) -> object:
    out = p.call()
    p.complete(out)
    return out


def poison(runtime: str, sizes: list[int], byte: int) -> None:
    """Leave freed buffers of ``sizes`` bytes, filled with ``byte``, in the
    runtime's allocator pool, for the next call's outputs to land on."""
    total = 0
    if runtime == "torch":
        held = []
        for size in sizes:
            for _ in range(2):
                if total + size > PROTOCOL["poison_cap_bytes"]:
                    break
                t = torch.empty(size, dtype=torch.uint8, device="mps")
                t.fill_(byte)
                held.append(t)
                total += size
        torch.mps.synchronize()
        del held
    else:
        import mlx.core as mx

        held = []
        for size in sizes:
            for _ in range(2):
                if total + size > PROTOCOL["poison_cap_bytes"]:
                    break
                a = mx.full((size,), byte, dtype=mx.uint8)
                mx.eval(a)
                held.append(a)
                total += size
        mx.synchronize()
        del held


def leaf_sizes(host_out: object) -> list[int]:
    leaves, _ = tree_flatten(host_out)
    return [int(t.numel() * t.element_size()) for t in leaves if hasattr(t, "numel")]


def check_provider(
    p: Provider,
    compare: Callable[[object], dict[str, Any]],
    sizes: list[int] | None = None,
) -> dict[str, Any]:
    """Two sentinel-poisoned calls, each checked by ``compare(host_out)``.

    The first call (unpoisoned) also compiles; its output sizes size the
    pools.  ``compare`` returns a dict with ``passed`` and details."""
    t0 = time.perf_counter()
    out = run_once(p)
    first_s = time.perf_counter() - t0
    assert p.to_host is not None
    host = p.to_host(out)
    del out
    sizes = sizes or leaf_sizes(host)
    first = compare(host)
    del host
    record: dict[str, Any] = {"first_call_s": first_s, "unpoisoned": first}
    passed = bool(first.get("passed"))
    for label, byte in (("nan", 0xFF), ("finite", 0x5A)):
        gc.collect()
        poison(p.runtime, sizes, byte)
        out = run_once(p)
        host = p.to_host(out)
        del out
        check = compare(host)
        del host
        record[f"poison_{label}"] = check
        passed = passed and bool(check.get("passed"))
    record["passed"] = passed
    return record


def count_dispatches(p: Provider, calls: int = 3) -> dict[str, Any]:
    """Untimed: compute dispatches, blits and kernel names per call."""
    run_once(p)
    TRACE.set_counting(True)
    TRACE.reset_counts()
    for _ in range(calls):
        run_once(p)
    dispatches, blits, names = TRACE.counts()
    per: dict[str, int] = {}
    for name in names:
        per[name] = per.get(name, 0) + 1
    TRACE.set_counting(False)
    return {
        "calls": calls,
        "compute_per_call": dispatches / calls,
        "blits_per_call": blits / calls,
        "names_per_call": {k: v / calls for k, v in sorted(per.items())},
    }


# --- timing -----------------------------------------------------------------------------


def load_streak(provs: list[Provider], seconds: float) -> dict[str, Any]:
    """Back-to-back calls of every provider for ``seconds``; per-call wall
    times estimate each provider's slot size."""
    t_start = time.perf_counter()
    walls: dict[str, list[float]] = {p.name: [] for p in provs}
    max_gap = 0.0
    last_end = time.perf_counter()
    while True:
        for p in provs:
            t0 = time.perf_counter()
            max_gap = max(max_gap, t0 - last_end)
            out = p.call()
            p.complete(out)
            del out
            last_end = time.perf_counter()
            walls[p.name].append(last_end - t0)
        if last_end - t_start >= seconds:
            break
    TRACE.take_cbs()
    return {
        "seconds": last_end - t_start,
        "max_host_gap_s": max_gap,
        "calls": {k: len(v) for k, v in walls.items()},
        "median_wall_ms": {
            k: 1e3 * statistics.median(v) for k, v in walls.items() if v
        },
    }


def slot_calls(est_s: float) -> int:
    n = math.ceil(PROTOCOL["slot_target_s"] / max(est_s, 1e-6))
    return int(min(PROTOCOL["slot_max_calls"], max(PROTOCOL["slot_min_calls"], n)))


def primer_calls(est_s: float) -> int:
    n = math.ceil(PROTOCOL["primer_min_s"] / max(est_s, 1e-6))
    return int(max(PROTOCOL["primer_min_calls"], min(n, 200)))


def run_slot(p: Provider, n_primer: int, n_timed: int) -> dict[str, Any]:
    for _ in range(n_primer):
        out = p.call()
        p.complete(out)
        del out
    TRACE.drain_cbs(PROTOCOL["cb_drain_s"])
    psos0 = TRACE.psos()
    brackets: list[tuple[float, float]] = []
    now = TRACE.now
    sp = (
        Spinner.active
        if Spinner.active is not None and Spinner.active.regime == "handoff"
        else None
    )
    for _ in range(n_timed):
        if sp is not None:
            sp.pause()
        t0 = now()
        out = p.call()
        p.complete(out)
        t1 = now()
        if sp is not None:
            sp.resume()
        del out
        brackets.append((t0, t1))
    new_psos = TRACE.psos() - psos0
    cbs = TRACE.drain_cbs(PROTOCOL["cb_drain_s"])
    # Each call's command buffers: those committed inside its bracket.
    per_call: list[list[tuple[float, float]]] = [[] for _ in brackets]
    j = 0
    cbs.sort(key=operator.itemgetter(2))
    for s, e, c in cbs:
        while j < len(brackets) and c > brackets[j][1]:
            j += 1
        if j < len(brackets) and brackets[j][0] <= c <= brackets[j][1]:
            per_call[j].append((s, e))
    span = []
    busy = []
    ncb = []
    # Call-to-completion latency: from the host call to the GPU's end of the
    # call's last command buffer (GPU times share the host clock). It leaves
    # out how soon each runtime's synchronize notices the GPU has finished
    # (torch.mps.synchronize wakes later than MLX's eval), which a pipelined
    # workload never pays per call; ``wake_ms`` keeps that part.
    issue_end = []
    wake = []
    for (t0_call, t1_call), intervals in zip(brackets, per_call, strict=True):
        ncb.append(len(intervals))
        valid = [(s, e) for s, e in intervals if e > s > 0]
        if not valid:
            span.append(None)
            busy.append(None)
            issue_end.append(None)
            wake.append(None)
            continue
        last_end = max(e for _, e in valid)
        issue_end.append(1e3 * (last_end - t0_call))
        wake.append(1e3 * (t1_call - last_end))
        span.append(1e3 * (last_end - min(s for s, _ in valid)))
        valid.sort()
        total = 0.0
        cs, ce = valid[0]
        for s, e in valid[1:]:
            if s > ce:
                total += ce - cs
                cs, ce = s, e
            else:
                ce = max(ce, e)
        total += ce - cs
        busy.append(1e3 * total)
    walls = [1e3 * (t1 - t0) for t0, t1 in brackets]
    return {
        "provider": p.name,
        "n_primer": n_primer,
        "n_timed": n_timed,
        "t_start": brackets[0][0],
        "t_end": brackets[-1][1],
        "wall_ms": walls,
        "gpu_span_ms": span,
        "gpu_busy_ms": busy,
        "issue_end_ms": issue_end,
        "wake_ms": wake,
        "cbs_per_call": ncb,
        "new_pipelines": new_psos,
        "median_wall_ms": statistics.median(walls),
    }


def geomean(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def deadline() -> float | None:
    """The worker's wall-clock deadline (epoch seconds), set by supervisor.py
    a little before it would kill the worker, so a cell that keeps cooling
    down ends with the blocks it has instead of being killed."""
    value = os.environ.get("METAL_CAMPAIGN_DEADLINE")
    return float(value) if value else None


def cool_down(cap_s: float) -> dict[str, Any]:
    """Idle until the thermal state is nominal, up to ``cap_s``."""
    t0 = time.perf_counter()
    while TRACE.thermal() != "nominal" and time.perf_counter() - t0 < cap_s:
        time.sleep(PROTOCOL["cool_step_s"])
    return {
        "waited_s": time.perf_counter() - t0,
        "nominal": TRACE.thermal() == "nominal",
    }


def time_providers(
    provs: list[Provider], baseline_order_seed: str, helion: str = "helion"
) -> dict[str, Any]:
    """Load streak, then paired blocks until ``blocks`` count or retries end."""
    with Spinner() as spinner:
        result = _time_providers(provs, baseline_order_seed, helion)
    result["spinner"] = spinner.first
    return result


def regimes() -> list[str]:
    """The GPU-clock regimes a cell is timed under."""
    if not PROTOCOL["spinner"]:
        return ["off"]
    mode = PROTOCOL["spinner_mode"]
    if mode not in ("hold", "handoff", "dual"):
        raise ValueError(f"METAL_CAMPAIGN_SPINNER_MODE={mode!r}: hold, handoff or dual")
    return ["hold", "handoff"] if mode == "dual" else [mode]


def blocks_needed(n_regimes: int) -> int:
    """Clean blocks each regime needs."""
    need = PROTOCOL["blocks_per_regime"] if n_regimes > 1 else PROTOCOL["blocks"]
    if need < 1:
        raise ValueError(f"at least one clean block per regime is needed, not {need}")
    return need


def _time_providers(
    provs: list[Provider], baseline_order_seed: str, helion: str
) -> dict[str, Any]:
    TRACE.set_counting(False)
    TRACE.set_cb(True)
    streak = load_streak(provs, PROTOCOL["streak_s"])
    est = {p.name: streak["median_wall_ms"][p.name] / 1e3 for p in provs}
    plan = {p.name: (primer_calls(est[p.name]), slot_calls(est[p.name])) for p in provs}
    rng = random.Random(baseline_order_seed)
    base = [p.name for p in provs]
    rng.shuffle(base)
    by_name = {p.name: p for p in provs}
    regs = regimes()
    need = blocks_needed(len(regs))
    clean_by = dict.fromkeys(regs, 0)
    tries_by = dict.fromkeys(regs, 0)
    blocks: list[dict[str, Any]] = []
    attempts = 0
    thermal_before = TRACE.thermal()
    streaks = [streak]
    limit = need * len(regs) + PROTOCOL["max_extra_blocks"]
    # One block's expected wall time: every slot's primer and timed calls.
    block_s = 2 * sum((n_p + n_t) * est[name] for name, (n_p, n_t) in plan.items())
    end = deadline()
    stopped = None
    spinner = Spinner.active

    def short() -> list[str]:
        return [r for r in regs if clean_by[r] < need]

    spare = math.inf
    while short() and attempts < limit:
        cooled = None
        if end is not None:
            spare = end - time.time() - 1.5 * block_s - PROTOCOL["streak_s"] - 10
            if spare < 0 or (
                thermal_before != "nominal" and spare < PROTOCOL["cool_step_s"]
            ):
                stopped = "deadline"
                break
        if thermal_before != "nominal":
            cap = (
                PROTOCOL["cool_cap_s"]
                if end is None
                else min(PROTOCOL["cool_cap_s"], spare)
            )
            cooled = cool_down(cap)
            streaks.append(load_streak(provs, PROTOCOL["streak_s"]))
            thermal_before = TRACE.thermal()
        # The short regime with the fewest clean blocks, then the fewest tries:
        # the regimes alternate.
        regime = min(short(), key=lambda r: (clean_by[r], tries_by[r]))
        if spinner is not None and regime in ("hold", "handoff"):
            spinner.set_regime(regime)
        k = tries_by[regime] % len(base)
        order = base[k:] + base[:k]
        seq = order + order[::-1]
        slots = []
        for name in seq:
            n_primer, n_timed = plan[name]
            slots.append(run_slot(by_name[name], n_primer, n_timed))
        thermal_after = TRACE.thermal()
        foreign = foreign_cpu()
        if spinner is not None:
            spinner.check()
        ok = (
            thermal_before == "nominal"
            and thermal_after == "nominal"
            and not foreign.get("flag", True)
            and all(s["new_pipelines"] == 0 for s in slots)
            and not any(untimed(s) for s in slots)
        )
        blocks.append(
            {
                "attempt": attempts,
                "regime": regime,
                "order": seq,
                "thermal_before": thermal_before,
                "thermal_after": thermal_after,
                "foreign": foreign,
                "cooled": cooled,
                "clean": ok,
                "slots": slots,
            }
        )
        clean_by[regime] += ok
        tries_by[regime] += 1
        attempts += 1
        thermal_before = thermal_after
        if foreign.get("flag", True) and short() and attempts < limit:
            # Wait for the foreign process to quiet down (bounded, and within
            # the deadline); the GPU then needs a fresh streak before the
            # next timed block.
            cap = PROTOCOL["foreign_wait_cap_s"]
            if end is not None:
                cap = min(
                    cap,
                    max(
                        0.0,
                        end - time.time() - 1.5 * block_s - PROTOCOL["streak_s"] - 10,
                    ),
                )
            blocks[-1]["foreign_wait"] = wait_foreign_quiet(cap)
            streaks.append(load_streak(provs, PROTOCOL["streak_s"]))
    names = [p.name for p in provs]
    by_regime = {
        r: summarize([b for b in blocks if b["regime"] == r], names, helion)
        for r in regs
    }
    return {
        "plan": plan,
        "block_s_estimate": block_s,
        "stopped": stopped,
        "base_order": base,
        "streaks": streaks,
        "blocks": blocks,
        "regimes": regs,
        "blocks_per_regime": need,
        "clean_by_regime": clean_by,
        "clean_blocks": sum(clean_by.values()),
        "summary_by_regime": by_regime,
        "summary": combine_regimes(by_regime, names, helion)
        if len(regs) > 1
        else by_regime[regs[0]],
    }


def combine_regimes(
    by_regime: dict[str, dict[str, Any]], names: list[str], helion: str
) -> dict[str, Any]:
    """Each provider in its faster regime (wall and GPU time separately); a
    baseline's ratio divides its best by Helion's best."""
    out: dict[str, Any] = {"providers": {}, "ratios": {}}
    for name in names:
        rows = {r: s["providers"][name] for r, s in by_regime.items()}
        wall = {r: v for r, v in rows.items() if v["median_ms"] is not None}
        gpu = {r: v for r, v in rows.items() if v["gpu_median_ms"] is not None}
        iss = {r: v for r, v in rows.items() if v.get("issue_median_ms") is not None}
        wr = min(wall, key=lambda r: wall[r]["median_ms"]) if wall else None
        gr = min(gpu, key=lambda r: gpu[r]["gpu_median_ms"]) if gpu else None
        ir = min(iss, key=lambda r: iss[r]["issue_median_ms"]) if iss else None
        out["providers"][name] = {
            "block_ms": wall[wr]["block_ms"] if wr else [],
            "median_ms": wall[wr]["median_ms"] if wr else None,
            "gpu_block_ms": gpu[gr]["gpu_block_ms"] if gr else [],
            "gpu_median_ms": gpu[gr]["gpu_median_ms"] if gr else None,
            "issue_block_ms": iss[ir]["issue_block_ms"] if ir else [],
            "issue_median_ms": iss[ir]["issue_median_ms"] if ir else None,
            "wake_median_ms": iss[ir]["wake_median_ms"] if ir else None,
            "wall_regime": wr,
            "gpu_regime": gr,
            "issue_regime": ir,
        }
    h = out["providers"].get(helion)
    for name in names:
        if name == helion or not h or h["median_ms"] is None:
            continue
        b = out["providers"][name]
        iqrs = [
            s["ratios"][name]["iqr_over_median"]
            for s in by_regime.values()
            if name in s["ratios"] and s["ratios"][name]["iqr_over_median"] is not None
        ]
        out["ratios"][name] = {
            "block_ratios": [],
            "median": b["median_ms"] / h["median_ms"] if b["median_ms"] else None,
            # Not paired across regimes: the widest within-regime spread.
            "iqr_over_median": max(iqrs) if iqrs else None,
            "gpu_block_ratios": [],
            "gpu_median": (
                b["gpu_median_ms"] / h["gpu_median_ms"]
                if b["gpu_median_ms"] and h["gpu_median_ms"]
                else None
            ),
            "issue_median": (
                b["issue_median_ms"] / h["issue_median_ms"]
                if b.get("issue_median_ms") and h.get("issue_median_ms")
                else None
            ),
            "by_regime": {
                r: {
                    "median": s["ratios"][name]["median"],
                    "gpu_median": s["ratios"][name]["gpu_median"],
                    "issue_median": s["ratios"][name].get("issue_median"),
                }
                for r, s in by_regime.items()
                if name in s["ratios"]
            },
        }
    return out


def untimed(slot: dict[str, Any]) -> int:
    """Timed calls of a slot without command-buffer timestamps (a provider
    whose GPU work the timer did not see)."""
    return sum(1 for x in slot.get("gpu_span_ms", []) if x is None)


def timing_status(timing: dict[str, Any], blocks_needed_: int | None = None) -> str:
    """A cell's status from its timing record.  Pipelines created while
    timing, or calls without command-buffer timestamps, fail the whole cell,
    whatever the block counts.  Then ok with enough clean blocks in every
    regime it was timed under; else the constraint that kept a regime short,
    the first of: the thermal state (blocks not nominal before and after)
    when it flagged blocks and the rest are too few, foreign CPU likewise
    among the nominal blocks, over every short regime; else the worker's
    deadline (or "incomplete": the block limit).  A regime that ran fewer
    blocks than it needs, none of them flagged, is short for lack of time,
    not because of a gate."""
    blocks = timing["blocks"]
    if any(s["new_pipelines"] for b in blocks for s in b["slots"]):
        return "compiled_during_timing"
    if any(untimed(s) for b in blocks for s in b["slots"]):
        return "missing_gpu_time"
    if "clean_by_regime" in timing:
        need = timing["blocks_per_regime"] if blocks_needed_ is None else blocks_needed_
        groups = {
            r: [b for b in blocks if b.get("regime") == r]
            for r in timing["clean_by_regime"]
        }
    else:
        need = PROTOCOL["blocks"] if blocks_needed_ is None else blocks_needed_
        groups = {"all": blocks}
    labels = set()
    for group in groups.values():
        if sum(b["clean"] for b in group) >= need:
            continue
        nominal = [
            b for b in group if b["thermal_before"] == b["thermal_after"] == "nominal"
        ]
        quiet = [b for b in nominal if not (b.get("foreign") or {}).get("flag", True)]
        if len(nominal) < min(need, len(group)):
            labels.add("unavailable_thermal")
        elif len(quiet) < min(need, len(nominal)):
            labels.add("foreign_cpu")
        else:
            labels.add("short")
    for label in ("unavailable_thermal", "foreign_cpu"):
        if label in labels:
            return label
    if labels:
        return "deadline" if timing.get("stopped") == "deadline" else "incomplete"
    return "ok"


def wait_foreign_quiet(cap_s: float) -> dict[str, Any]:
    """Poll foreign CPU until no process passes the gate, up to ``cap_s``."""
    t0 = time.perf_counter()
    polls = 0
    last = foreign_cpu()
    while last.get("flag", True) and time.perf_counter() - t0 < cap_s:
        time.sleep(PROTOCOL["foreign_poll_s"])
        polls += 1
        last = foreign_cpu()
    return {
        "waited_s": time.perf_counter() - t0,
        "polls": polls,
        "quiet": not last.get("flag", True),
        "last_total_pct": last.get("total_pct"),
    }


def wall_value(block: dict[str, Any], name: str) -> float:
    """A provider's synchronized wall time in one block: the geometric mean
    of its two slot medians."""
    return geomean(
        [s["median_wall_ms"] for s in block["slots"] if s["provider"] == name]
    )


def block_value(block: dict[str, Any], name: str, key: str) -> float | None:
    """A provider's value in one block: the geometric mean of its two slot
    medians of ``key`` (``median_wall_ms``, or a per-call list such as
    ``gpu_span_ms``), None when a slot has no value."""
    if key == "median_wall_ms":
        return wall_value(block, name)
    kmeds = []
    for s in block["slots"]:
        if s["provider"] != name:
            continue
        g = [x for x in s.get(key, []) if x is not None]
        if g:
            kmeds.append(statistics.median(g))
    if len(kmeds) != 2:
        return None
    return geomean(kmeds) if all(k > 0 for k in kmeds) else statistics.mean(kmeds)


def summarize(
    blocks: list[dict[str, Any]], names: list[str], helion: str
) -> dict[str, Any]:
    """Per provider: block values (``block_value``) over clean blocks; per
    baseline: block ratios baseline / helion, each from one block (a block
    missing either side's GPU or latency figure gives no ratio for that
    metric)."""
    clean = [b for b in blocks if b["clean"]]
    values = {n: [wall_value(b, n) for b in clean] for n in names}
    # Per clean block, None where the provider's slots lack the metric.
    gpu = {n: [block_value(b, n, "gpu_span_ms") for b in clean] for n in names}
    issue = {n: [block_value(b, n, "issue_end_ms") for b in clean] for n in names}
    wake = {n: [block_value(b, n, "wake_ms") for b in clean] for n in names}

    def present(xs: list[float | None]) -> list[float]:
        return [x for x in xs if x is not None]

    def paired(xs: list[float | None], hs: list[float | None]) -> list[float]:
        return [b / h for b, h in zip(xs, hs, strict=True) if b is not None and h]

    out: dict[str, Any] = {"providers": {}, "ratios": {}}
    for name in names:
        v = values[name]
        g, i, w = present(gpu[name]), present(issue[name]), present(wake[name])
        out["providers"][name] = {
            "block_ms": v,
            "median_ms": statistics.median(v) if v else None,
            "gpu_block_ms": g,
            "gpu_median_ms": statistics.median(g) if g else None,
            "issue_block_ms": i,
            "issue_median_ms": statistics.median(i) if i else None,
            "wake_median_ms": statistics.median(w) if w else None,
        }
    hv = values.get(helion, [])
    for name in names:
        if name == helion or not hv:
            continue
        r = [b / h for b, h in zip(values[name], hv, strict=True)]
        rg = paired(gpu[name], gpu[helion])
        ri = paired(issue[name], issue[helion])
        out["ratios"][name] = {
            "block_ratios": r,
            "median": statistics.median(r) if r else None,
            "iqr_over_median": iqr_over_median(r),
            "gpu_block_ratios": rg,
            "gpu_median": statistics.median(rg) if rg else None,
            "issue_block_ratios": ri,
            "issue_median": statistics.median(ri) if ri else None,
        }
    return out


def iqr_over_median(xs: list[float]) -> float | None:
    if len(xs) < 4:
        return None
    q = statistics.quantiles(xs, n=4, method="inclusive")
    return (q[2] - q[0]) / statistics.median(xs)


# --- records ------------------------------------------------------------------------------


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def lowering_of(msl: str) -> str:
    """The matmul lowering a rendered MSL kernel compiled to."""
    if "matmul2d" in msl or "mpp::tensor_ops" in msl:
        return "mpp"
    if "simdgroup_multiply_accumulate" in msl or "simdgroup_matrix" in msl:
        return "fragment"
    return "scalar"
