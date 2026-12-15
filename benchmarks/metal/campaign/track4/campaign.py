"""Track 4's driver: every checkpoint's units, each engine run in a process of its own,
resumable and within a wall budget.

Per checkpoint, in order:

1. ``tune``: Transformers + Helion runs every measurement once with the hub's runtime autotune
   (``HELION_HUB_AUTOTUNE_EFFORT=quick``; ``HELION_HUB_SHIPPED_CONFIGS=0``: no table shipped for
   some Mac takes the place of tuning), which writes the configs it picks to the run's own
   cache (``OUT/t4/hub-cache``);
2. ``reference``, ``dense`` and ``check``: the reference engine's log probabilities over the
   check's windows on both paths (``engines.PATHS``), the dense fp32 reference's over the same
   tokens, then Transformers + Helion's on both paths against both (the check deletes the
   files of log probabilities once it has compared them);
3. ``time``, ``rounds`` rounds: each engine twice per round in ABBA order (Helion first in odd
   rounds, the reference engine in even ones), so that a drift within a round weighs on both
   engines alike.  Helion's runs keep the autotune on, so a shape the tune phase missed would
   be tuned and written to the cache: the unit records the keys it added, and such a cell
   fails.

Before each unit the driver waits for a nominal thermal state and for the foreign-CPU gate
(``protocol.cool_down``, ``protocol.wait_foreign_quiet``).  While the engine runs, a monitor
(``monitor.Monitor``) reads foreign CPU every two seconds and the GPU's performance state every
half second.  A timing unit is spoiled when it started before both gates cleared, when a reading
during one of its timed repetitions or the first one after it (the spans the engine records for
each measurement; every reading of the unit when a measurement has none), or the reading right
after the unit, showed a foreign process above the gate's per-process limit or all of them above
its total (or could not tell), or when the thermal state was not nominal at its end; a spoiled
unit runs again (up to ``EXTRA_ATTEMPTS`` times) and never counts.  What the engine does outside
its timed repetitions (loading the model, compiling, warming up, filling a cache) is not timed:
a reading taken then counts only when it is the first after a timed span, whose end ``ps``'s
decaying average still covers, unless a measurement has no spans, when every reading during the
unit counts.  Each timing unit's record keeps the monitor's readings, and every unit's record
its diagnostics: its place in the round, the thermal state at its start and end, the GPU's state
before it, the paging over its prefill repetitions, and per measurement the GPU's mean
performance state, its time under a thermal cap and the largest foreign CPU use.
``settings.json`` records the request (commit, tree, checkpoints, rounds, repetitions, the
foreign-CPU limits, Python, torch, the Mac, the pins); a resumption must ask for the same.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import time
import traceback
from typing import IO
from typing import Any
import zipfile

from ..track3.campaign import repair_journal
from . import monitor
from . import pins

DONE_MARKER = ".track4_done"
# Held by the driver and inherited by its engine processes, under the name
# run_metal_campaign.py looks for: while it is held, a second driver and the report refuse.
LOCK = "supervisor.lock"
EXTRA_ATTEMPTS = 4
TUNE_TIMEOUT_S = 4 * 3600
UNIT_TIMEOUT_S = 1800
GATE_CAP_S = 240.0


class RequestMismatch(RuntimeError):
    """``out`` holds a campaign of another request."""


def machine_id() -> str | None:
    """The Mac's hardware UUID, hashed as run_metal_campaign.py's environment.json records it."""
    try:
        hw = subprocess.run(
            ["system_profiler", "SPHardwareDataType"], capture_output=True, text=True
        ).stdout
    except OSError:
        return None
    match = re.search(r"Hardware UUID:\s*(\S+)", hw)
    return hashlib.sha256(match[1].encode()).hexdigest()[:12] if match else None


def request(
    head: str, tree: Path, checkpoints: list[str], rounds: int, reps: int
) -> dict[str, Any]:
    """What a Track 4 directory measures; a resumption must ask for the same."""
    return {
        "helion_head": head,
        "helion_tree": str(tree),
        "checkpoints": checkpoints,
        "rounds": rounds,
        "reps": reps,
        "python": platform.python_version(),
        "torch": importlib.metadata.version("torch"),
        "machine_id": machine_id(),
        "hub": pins.HUB["commit"],
        "llama_cpp": pins.LLAMA_CPP["commit"],
        # The foreign-CPU gate's limits (METAL_CAMPAIGN_FOREIGN_PROC_PCT / _TOTAL_PCT): every
        # unit of a run is gated at the same.
        "foreign_limits": monitor.limits(),
    }


def check_request(out: Path, wanted: dict[str, Any]) -> None:
    have = json.loads((out / "settings.json").read_text()).get("request")
    if wanted.get("machine_id") is None:
        raise RequestMismatch(f"no machine id to resume {out} by")
    if have != wanted:
        raise RequestMismatch(
            f"{out} holds a Track 4 run of {have}, not {wanted}; move it away to measure again"
        )


def plan(checkpoints: list[str], rounds: int) -> list[dict[str, Any]]:
    """Every unit of the run, in order."""
    units = []
    for name in checkpoints:
        ref = pins.CHECKPOINTS[name].reference
        units += [
            {"checkpoint": name, "phase": "tune", "engine": "helion", "round": 0},
            {"checkpoint": name, "phase": "reference", "engine": ref, "round": 0},
            {"checkpoint": name, "phase": "dense", "engine": "dense", "round": 0},
            {"checkpoint": name, "phase": "check", "engine": "helion", "round": 0},
        ]
        for r in range(1, rounds + 1):
            a, b = ("helion", ref) if r % 2 else (ref, "helion")
            units += [
                {
                    "checkpoint": name,
                    "phase": "time",
                    "engine": e,
                    "round": r,
                    "slot": i,
                }
                for i, e in enumerate((a, b, b, a))
            ]
    return units


SLOTS = "abcd"


def unit_name(u: dict[str, Any]) -> str:
    tag = f"-r{u['round']}{SLOTS[u['slot']]}" if u["phase"] == "time" else ""
    return f"{u['phase']}{tag}-{u['engine']}"


def unit_path(out: Path, u: dict[str, Any]) -> Path:
    return out / u["checkpoint"] / f"{unit_name(u)}.json"


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def take_lock(out: Path) -> IO[str] | None:
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / LOCK).open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    if os.fstat(lock.fileno()).st_ino != os.stat(out / LOCK).st_ino:
        lock.close()
        return None
    return lock


def text_file(out: Path) -> Path:
    """The check's text, extracted from the pinned archive into ``out``."""
    from huggingface_hub import hf_hub_download  # pyrefly: ignore[missing-import]

    t = pins.TEXT
    dest = out / "text" / Path(t["member"]).name
    if dest.exists():
        return dest
    archive = Path(
        hf_hub_download(
            t["repo"], t["file"], repo_type=t["repo_type"], revision=t["revision"]
        )
    )
    got = pins.sha256_file(archive)
    assert got == t["sha256"], f"{archive}: SHA-256 {got}, not {t['sha256']}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        dest.write_bytes(z.read(t["member"]))
    return dest


def problems(out: Path, checkpoints: list[str]) -> list[str]:
    """What keeps the run from measuring what it pins: ``quick_problems``, then every
    checkpoint file's SHA-256 (kept in ``out/sha256.json`` by size and mtime)."""
    found = quick_problems(checkpoints)
    if found:
        return found
    cache_path = out / "sha256.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for name in checkpoints:
        if p := pins.checkpoint_problem(pins.CHECKPOINTS[name], cache):
            found.append(p)
    write_json(cache_path, cache)
    return found


def engine_env(out: Path) -> dict[str, str]:
    """The engines' environment: the driver's, without ggml's, llama.cpp's and the hub's
    variables (``GGML_*``: ``GGML_METAL_TENSOR_DISABLE``/``_ENABLE`` choose llama.cpp's matrix
    kernels; ``LLAMA_ARG_*``: every option's default, among them the KV cache type and the
    device; ``HELION_HUB_*``: among them the GGUF linears' precision), so that llama.cpp runs its
    defaults for the chip with the flags Track 4 passes and the hub its pinned defaults, plus
    Track 4's own settings."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GGML_", "LLAMA_ARG_", "HELION_HUB_"))
    }
    env.update(
        PYTHONPATH=str(Path(__file__).resolve().parents[4]),
        HF_HUB_OFFLINE="1",
        HELION_HUB_CACHE=str(out / "hub-cache"),
        HELION_CACHE_DIR=str(out / "helion-cache"),
        HELION_HUB_AUTOTUNE_EFFORT="quick",
        HELION_HUB_SHIPPED_CONFIGS="0",
        HELION_HUB_LOG="1",
        LLAMA_CPP_BIN=str(pins.llama_cpp_dir()),
    )
    return env


def record_of(out: Path, checkpoint: str, phase: str) -> Path:
    """The engine record of a checkpoint's ``reference`` or ``dense`` unit."""
    engine = pins.CHECKPOINTS[checkpoint].reference if phase == "reference" else "dense"
    u = {"checkpoint": checkpoint, "phase": phase, "engine": engine, "round": 0}
    return unit_path(out, u).with_suffix(".engine.json")


def logprob_files(out: Path, checkpoint: str, phase: str) -> list[Path]:
    """The files of log probabilities a checkpoint's ``reference`` or ``dense`` unit wrote:
    every ``logprobs`` path in its record (one per path, per decode part)."""
    found: list[Path] = []

    def walk(value: object) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                if k == "logprobs" and isinstance(v, str):
                    found.append(Path(v))
                else:
                    walk(v)

    walk(json.loads(record_of(out, checkpoint, phase).read_text()))
    return found


def drop_logprobs(out: Path, checkpoint: str) -> None:
    """The files of log probabilities the check compared (the reference engine's and the dense
    reference's): large, and summarized in the check's record."""
    for phase in ("reference", "dense"):
        for path in logprob_files(out, checkpoint, phase):
            path.unlink(missing_ok=True)


# The engine process the driver waits for, which a signal to the driver stops too.
_CURRENT: dict[str, subprocess.Popen[bytes] | None] = {"proc": None}


def _stop_engine_and_exit(signum: int, frame: object) -> None:
    proc = _CURRENT["proc"]
    if proc is not None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
    raise SystemExit(128 + signum)


_GPU: dict[str, monitor.GpuState | None] = {}


def gpu_state() -> monitor.GpuState | None:
    """The driver's ``monitor.GpuState`` (built and opened once), or None when it cannot be
    built (the monitor then reads foreign CPU alone; the record says so)."""
    if "state" not in _GPU:
        try:
            _GPU["state"] = monitor.GpuState()
        except (OSError, RuntimeError) as error:
            print(f"track4: no GPU state readings: {error}", flush=True)
            _GPU["state"] = None
    return _GPU["state"]


def append_event(out: Path, event: dict[str, Any]) -> None:
    """Append ``event`` to ``events.jsonl`` as a line of its own (a last line a stop cut short
    is dropped first)."""
    events = out / "events.jsonl"
    repair_journal(events)
    with events.open("a") as f:
        f.write(json.dumps(event) + "\n")


def previous_unit(out: Path) -> dict[str, Any] | None:
    """The unit whose engine ran before the one starting now (the last ``start`` in
    ``events.jsonl``): among the events before that start, the last ``finished`` or
    ``launched`` (written once a unit's engine has started) names it, with ``end`` (its
    ``finished`` time) and ``interrupted`` (launched and never finished: the driver stopped
    while its engine ran, or before writing its end).  A unit stopped before its engine
    launched (at the gates) is passed over.  None when no engine ran before."""
    events = out / "events.jsonl"
    if not events.exists():
        return None
    parsed = []
    for line in events.read_text().splitlines():
        with contextlib.suppress(ValueError):
            parsed.append(json.loads(line))
    starts = [i for i, e in enumerate(parsed) if e.get("action") == "start"]
    if not starts:
        return None
    ran = [
        e for e in parsed[: starts[-1]] if e.get("action") in ("finished", "launched")
    ]
    if not ran:
        return None
    e = ran[-1]
    keys = ("checkpoint", "phase", "engine", "round", "slot")
    finished = e["action"] == "finished"
    return {
        **{k: e[k] for k in keys if k in e},
        "end": e.get("t") if finished else None,
        "interrupted": not finished,
    }


def diagnostics(
    u: dict[str, Any],
    result: dict[str, Any] | None,
    mon: dict[str, Any],
    thermal: tuple[str, str],
    previous: dict[str, Any] | None = None,
    started: float | None = None,
) -> dict[str, Any]:
    """A unit's diagnostics from its monitor's readings: its place in the round, the unit before
    it (``previous_unit``) and the seconds from that unit's end to this one's start
    (``started``, just before the engine; the gates' wait included; None when that unit was
    interrupted), the thermal state at its start and end, the GPU's state between the previous
    unit and its start (None for the first unit of a driver process), the largest foreign CPU
    use during it, per measurement (the timed spans the engine recorded) the GPU's and foreign
    CPU's state (``monitor.window``), and the memory counters' change from the first prefill
    span's start to the last one's end (``monitor.vm_change``)."""
    before = mon["gpu_before"]
    spans = {
        label: m["spans"]
        for label, m in ((result or {}).get("measurements") or {}).items()
        if m.get("spans")
    }
    prefill = [s for label, ss in spans.items() if label.startswith("pp") for s in ss]
    measured = ((result or {}).get("measurements") or {}).keys()
    return {
        "slot": u.get("slot"),
        "previous_unit": previous,
        "gap_s": None
        if previous is None or previous["end"] is None or started is None
        else started - previous["end"],
        "thermal_start": thermal[0],
        "thermal_end": thermal[1],
        "gpu_before": None
        if before is None
        else {
            "seconds": before[1],
            "off_s": before[2],
            "active_s": before[3],
            "mean_pstate": before[4] or None,
            "power_w": before[6] / before[1] if before[6] >= 0 and before[1] else None,
        },
        "foreign_max_proc": mon["foreign_max_proc"],
        "foreign_max_total": mon["foreign_max_total"],
        "measurements": {label: monitor.window(mon, ss) for label, ss in spans.items()},
        # Measurements the engine recorded no spans for: the unit is then judged whole.
        "unspanned": sorted(set(measured) - set(spans)),
        "prefill_vm": monitor.vm_change(
            mon["foreign"], min(s[0] for s in prefill), max(s[1] for s in prefill)
        )
        if prefill
        else None,
    }


def run_unit(
    out: Path, u: dict[str, Any], text: Path, reps: int, pass_fds: tuple[int, ...]
) -> dict[str, Any]:
    """One unit in a fresh process, between the gates and under the monitor; returns its
    record."""
    from .. import protocol

    path = unit_path(out, u)
    log = path.with_suffix(".log")
    cmd = [
        sys.executable,
        "-m",
        "benchmarks.metal.campaign.track4.engines",
        u["engine"],
        u["phase"],
        u["checkpoint"],
        str(path.with_suffix(".engine.json")),
        "--text",
        str(text),
        "--reps",
        str(reps),
    ]
    if u["phase"] in ("dense", "check"):
        cmd += ["--reference", str(record_of(out, u["checkpoint"], "reference"))]
    if u["phase"] == "check":
        cmd += ["--dense", str(record_of(out, u["checkpoint"], "dense"))]
    gates = {
        "thermal": protocol.cool_down(GATE_CAP_S),
        "foreign": protocol.wait_foreign_quiet(GATE_CAP_S),
    }
    env = engine_env(out)
    if u["phase"] == "check":
        # The check compares predictions; it tunes nothing (shapes the timing does not
        # reach, such as the LM head over every position, take the kernels' defaults).
        env["HELION_HUB_AUTOTUNE_EFFORT"] = "none"
    t0 = time.time()
    path.parent.mkdir(parents=True, exist_ok=True)
    watch = monitor.Monitor(gpu_state())
    thermal_start = protocol.TRACE.thermal()
    previous = previous_unit(out)
    with log.open("w") as f:
        started = time.time()
        # A session of its own, so that a timeout stops the engine and what it started
        # (llama-bench, llama-perplexity) together.
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            pass_fds=pass_fds,
            start_new_session=True,
        )
        _CURRENT["proc"] = proc
        try:
            watch.start(proc.pid)
            # Once the engine runs (Popen returns after its exec), not before: a spawn that
            # fails leaves no launch behind.
            append_event(out, {**u, "action": "launched", "t": started})
            rc: int | str = proc.wait(
                timeout=TUNE_TIMEOUT_S if u["phase"] == "tune" else UNIT_TIMEOUT_S
            )
        except subprocess.TimeoutExpired:
            rc = "timed-out"
        finally:
            # Whatever the engine left in its session goes with it: after a timeout, the
            # driver stopped (a signal, an exception), or an engine that died before its
            # llama-bench or llama-perplexity did.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            if proc.returncode is None:
                proc.wait()
            _CURRENT["proc"] = None
    # The campaign's reading right after the block, then the monitor's last samples.
    try:
        after = {"foreign": protocol.foreign_cpu(), "thermal": protocol.TRACE.thermal()}
    finally:
        watch.finish()
    mon = watch.record()
    engine_json = path.with_suffix(".engine.json")
    result = (
        json.loads(engine_json.read_text())
        if rc == 0 and engine_json.exists()
        else None
    )
    diag = diagnostics(
        u, result, mon, (thermal_start, after["thermal"]), previous, started
    )
    if u["phase"] != "time":
        # Only timing units keep every sample (a tune unit can run for hours).
        mon = {k: v for k, v in mon.items() if k not in ("gpu", "foreign")}
    rec = {
        **u,
        "command": cmd,
        "rc": rc,
        "elapsed_s": time.time() - t0,
        "gates_before": gates,
        "after": after,
        "monitor": mon,
        "diagnostics": diag,
        "result": result,
    }
    rec["spoiled"] = u["phase"] == "time" and spoiled(gates, after, mon, diag)
    return rec


def spoiled(
    gates: dict[str, Any],
    after: dict[str, Any],
    mon: dict[str, Any],
    diag: dict[str, Any],
) -> bool:
    """Whether a timing unit ran outside the gates: started before the thermal state was
    nominal or the CPU quiet (the gates give up after ``GATE_CAP_S``), had a reading with a
    foreign process flagged (a failed reading counts as flagged) during one of its timed
    repetitions or first after one (during the whole unit when a measurement has no spans) or
    right after the unit, or ended with the thermal state not nominal."""
    windows = diag["measurements"]
    during = (
        any(w["foreign_flag"] for w in windows.values())
        if windows and not diag.get("unspanned")
        else mon["flag"]
    )
    return bool(
        not gates["thermal"].get("nominal")
        or not gates["foreign"].get("quiet")
        or during
        or after["foreign"].get("flag", True)
        or after["thermal"] != "nominal"
    )


def attempt_summary(rec: dict[str, Any]) -> dict[str, Any]:
    """A unit's attempt in brief: whether it was spoiled, its tokens per second per
    measurement, and its diagnostics."""
    measurements = (rec.get("result") or {}).get("measurements") or {}
    return {
        "slot": rec.get("slot"),
        "attempt": rec.get("attempt"),
        "rc": rec.get("rc"),
        "spoiled": rec.get("spoiled"),
        "tps": {k: m.get("tps_median") for k, m in measurements.items()},
        "diagnostics": rec.get("diagnostics"),
    }


def left_over(out: Path, units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The units a later run still has to run: no record yet, a spoiled timing unit that has
    attempts left, or a reference or dense unit whose log probabilities a check still to run
    needs and a passed check deleted."""
    left = []
    for u in units:
        path = unit_path(out, u)
        if not path.exists():
            left.append(u)
            continue
        rec = json.loads(path.read_text())
        if rec.get("spoiled") and rec.get("attempt", 0) < EXTRA_ATTEMPTS:
            left.append(u)
        elif u["phase"] in ("reference", "dense") and rec.get("rc") == 0:
            check = {**u, "phase": "check", "engine": "helion"}
            files = logprob_files(out, u["checkpoint"], u["phase"])
            if not unit_path(out, check).exists() and not all(
                p.exists() for p in files
            ):
                left.append(u)
    return left


def campaign(
    out: Path,
    *,
    checkpoints: list[str],
    rounds: int,
    reps: int,
    budget_s: float,
    pass_fds: tuple[int, ...],
) -> None:
    text = text_file(out)
    deadline = time.time() + budget_s
    units = plan(checkpoints, rounds)
    # Units in plan order; a spoiled timing unit is the next one again (up to its attempts).
    while todo := left_over(out, units):
        if time.time() >= deadline:
            print(f"track4: wall budget spent; {len(todo)} units left", flush=True)
            return
        u = todo[0]
        path = unit_path(out, u)
        previous = json.loads(path.read_text()) if path.exists() else None
        append_event(out, {**u, "action": "start", "t": time.time()})
        print(f"track4: {u['checkpoint']} {unit_name(u)}", flush=True)
        rec = run_unit(out, u, text, reps, pass_fds)
        rec["attempt"] = (previous or {}).get("attempt", -1) + 1
        if previous is not None:
            # Every earlier attempt in brief (a spoiled unit never counts, but its values and
            # diagnostics show what spoiled it).
            rec["history"] = [
                *(previous.get("history") or []),
                attempt_summary(previous),
            ]
            rec["previous"] = {k: previous.get(k) for k in ("after", "attempt", "rc")}
            # What an earlier attempt tuned, which this attempt then found cached.
            rec["previous"]["tuned"] = {
                **((previous.get("previous") or {}).get("tuned") or {}),
                **((previous.get("result") or {}).get("tuned") or {}),
            }
        write_json(path, rec)
        if u["phase"] == "check" and rec["rc"] == 0:
            drop_logprobs(out, u["checkpoint"])
        append_event(
            out,
            {
                **u,
                "action": "finished",
                "rc": rec["rc"],
                "spoiled": rec["spoiled"],
                "t": time.time(),
            },
        )


def run(
    out: Path,
    *,
    expected_head: str,
    checkpoints: list[str] | None = None,
    rounds: int = 5,
    reps: int = 3,
    budget_s: float = 12 * 3600,
) -> int:
    """Track 4 in ``out``, resumable: refused (2) when a pin is not met, when another
    request's run is there, or while another driver writes it; 0 when every unit has run
    (the done marker), 3 when the wall budget left units for a later run."""
    names = checkpoints or list(pins.CHECKPOINTS)
    unknown = sorted(set(names) - set(pins.CHECKPOINTS))
    if unknown:
        print(
            f"track4: REFUSED: no checkpoints {unknown} ({sorted(pins.CHECKPOINTS)})",
            flush=True,
        )
        return 2
    tree = Path.cwd().resolve()
    head = subprocess.run(
        ["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(tree), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != expected_head or dirty:
        print(
            f"track4: REFUSED: the checkout is at {head}{' with local changes' if dirty else ''}, "
            f"not a clean {expected_head}",
            flush=True,
        )
        return 2
    lock = take_lock(out)
    if lock is None:
        print(f"track4: REFUSED: another driver is still writing {out}", flush=True)
        return 2
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, _stop_engine_and_exit)
    try:
        wanted = request(head, tree, names, rounds, reps)
        if (out / "settings.json").exists():
            try:
                check_request(out, wanted)
            except RequestMismatch as exc:
                print(f"track4: REFUSED: {exc}", flush=True)
                return 2
        if (out / DONE_MARKER).exists():
            if not left_over(out, plan(names, rounds)):
                print(
                    f"track4 finished in an earlier run ({out / DONE_MARKER})",
                    flush=True,
                )
                return 0
            # A unit's record was removed to run it again.
            (out / DONE_MARKER).unlink()
        found = problems(out, names)
        if found:
            for p in found:
                print(f"track4: REFUSED: {p}", flush=True)
            return 2
        if not (out / "settings.json").exists():
            write_json(
                out / "settings.json",
                {
                    "request": wanted,
                    "checkpoints": {n: pins.CHECKPOINTS[n].__dict__ for n in names},
                    "measurements": pins.MEASUREMENTS,
                    "modes": pins.MODES,
                    "env": {
                        k: v
                        for k, v in engine_env(out).items()
                        if k.startswith("HELION_HUB_")
                    },
                    "llama_cpp": pins.LLAMA_CPP,
                    "hub": pins.HUB,
                    "text": pins.TEXT,
                    "versions": pins.VERSIONS,
                    "top1_gate": pins.TOP1_GATE,
                    "chip": subprocess.run(
                        ["sysctl", "-n", "machdep.cpu.brand_string"],
                        capture_output=True,
                        text=True,
                    ).stdout.strip(),
                },
            )
        try:
            campaign(
                out,
                checkpoints=names,
                rounds=rounds,
                reps=reps,
                budget_s=budget_s,
                pass_fds=(lock.fileno(),),
            )
        except Exception:
            traceback.print_exc()
            return 1
        if left_over(out, plan(names, rounds)):
            return 3
        (out / DONE_MARKER).write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        return 0
    finally:
        lock.close()


def quick_problems(checkpoints: list[str]) -> list[str]:
    """``problems`` without hashing the checkpoints (the campaign command's preflight: the
    driver checks every file's SHA-256 before it measures)."""
    from ..supervisor import t2_mlx_lm_problem

    found = [p for p in (pins.versions_problem(), pins.hub_problem()) if p]
    if any(pins.CHECKPOINTS[c].panel == "gguf" for c in checkpoints):
        if p := pins.llama_cpp_problem():
            found.append(p)
    if any(pins.CHECKPOINTS[c].panel == "mlx4" for c in checkpoints):
        if p := t2_mlx_lm_problem():
            found.append(p)
    for name in checkpoints:
        c = pins.CHECKPOINTS[name]
        if pins.checkpoint_dir(c) is None:
            found.append(
                f"{c.repo}@{c.revision[:9]} is not downloaded (benchmarks/metal/README.md)"
            )
    return found


def provenance_problem(out: Path, environment: dict[str, Any]) -> str | None:
    """Why the Track 4 run in ``out`` was not measured where ``environment``
    (run_metal_campaign.py's environment.json) says: another commit, Python, torch, chip or
    Mac (or a Mac without an id); None when it was."""
    settings = json.loads((out / "settings.json").read_text())
    have = settings.get("request") or {}
    versions = environment.get("runtime_versions") or {}
    machine = environment.get("machine") or {}
    pairs = {
        "commit": (have.get("helion_head"), environment.get("helion_commit")),
        "python": (have.get("python"), versions.get("python")),
        "torch": (have.get("torch"), versions.get("torch")),
        "chip": (settings.get("chip"), machine.get("chip")),
        "machine": (have.get("machine_id"), machine.get("id")),
    }
    differ = [
        f"{k} {a} (run: {b})"
        for k, (a, b) in pairs.items()
        if a != b or (k == "machine" and a is None)
    ]
    return f"{out} was measured with another " + ", ".join(differ) if differ else None
