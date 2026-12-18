"""Track 4's driver: every checkpoint's units, each engine run in a process of its own,
resumable and within a wall budget.

In order (``plan``):

1. ``tune``, every checkpoint: Transformers + Helion runs every measurement once with the hub's
   runtime autotune (``HELION_HUB_AUTOTUNE_EFFORT=quick``; ``HELION_HUB_SHIPPED_CONFIGS=0``: no
   table shipped for some Mac takes the place of tuning), which writes the configs it picks to
   the run's own cache (``OUT/t4/hub-cache``; ``hub-cache-seed.json`` names where a cache
   seeded from an earlier run came from);
2. ``time``, ``rounds`` rounds over every checkpoint: each checkpoint's three engines (stock
   Transformers, Transformers + Helion and its reference engine) once per round, in an order
   that rotates by one place each round, so that a drift within a round weighs on every engine
   alike.  Helion's runs keep the autotune on, so a shape the tune phase missed would be tuned
   and written to the cache: the unit records the keys it added, and such a cell fails;
3. ``reference``, ``dense`` and ``check``, every checkpoint: the reference engine's log
   probabilities over the check's windows on both paths (``engines.PATHS``), the dense fp32
   reference's over the same tokens, then Transformers + Helion's on both paths against both
   (the check deletes the files of log probabilities once it has compared them); a
   checkpoint's rows count once its check has passed.

Before each unit the driver waits for a nominal thermal state and for the foreign-CPU gate
(``protocol.cool_down``, ``protocol.wait_foreign_quiet``).  In a timing unit every engine waits,
before each decode mode, before the verify sizes together and before prefill
(``engines.blocks``), until the GPU has been idle for ``COOL_S`` (``engines.Cooldown``), so that
every engine's measurements start on a cool GPU; the run's probe (``probe.py``, once
per run, before the gates) gives the P-state a fixed load reaches on a cooled GPU.  While the
engine runs, a monitor (``monitor.Monitor``) reads foreign CPU every two seconds and the GPU's
performance state every half second. Within prefill and verify a timed forward after a forward
longer than ``pins.LONG_FORWARD_S`` waits for the cooldown again (``engines.Pacing``). A timing
unit is spoiled when it started before both gates cleared; when a measurement's cooldown (a
block's or a long-forward one) gave up after ``COOL_CAP_S`` (the engine then stops), or a prefill
measurement's first second of timed repetitions, or of a repetition a long-forward cooldown
preceded, averaged more than ``PROBE_MARGIN`` P-states below the run's probe (a prefill-only
run's clock-up, instead, ended more than ``FULL_CLOCK_MARGIN`` below its full-clock level);
when a reading
during one of its timed repetitions or the first one after it (the spans the engine records for
each measurement; every reading of the unit when a measurement has none), or the reading right
after the unit, showed a foreign process above the gate's per-process limit or all of them above
its total (or could not tell); or when the thermal state was not nominal at its end, unless every
timed prefill repetition started within ``PROBE_MARGIN`` of the probe (a prefill-only run's:
its clock-up ended at full clocks; ``post_checked``). A
spoiled unit runs again (up to ``EXTRA_ATTEMPTS`` times) and never counts. What the engine does
outside its timed repetitions (loading the model, compiling, warming up, filling a cache) is not
timed: a reading taken then counts only when it is the first after a timed span, whose end
``ps``'s decaying average still covers, unless a measurement has no spans, when every reading
during the unit counts. Each timing unit's record keeps the monitor's readings, and every unit's
record its diagnostics: its place in the round, the thermal state at its start and end, the GPU's
state before it, the paging over its prefill repetitions, and per measurement its cooldown, the
GPU's P-state and power over its first second, its mean performance state, power and time under a
thermal cap, and the largest foreign CPU use. ``settings.json`` records the request (commit, tree,
checkpoints, rounds, repetitions, the foreign-CPU limits, Python, torch, the Mac, the pins); a
resumption must ask for the same."""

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
from .engines import cache_keys

DONE_MARKER = ".track4_done"
# Every key of the run's hub cache after its latest attempt (``campaign``).
CACHE_INVENTORY = "hub-cache-keys.json"
# Held by the driver and inherited by its engine processes, under the name
# run_metal_campaign.py looks for: while it is held, a second driver and the report refuse.
LOCK = "supervisor.lock"
EXTRA_ATTEMPTS = 4
TUNE_TIMEOUT_S = 4 * 3600
# A timing unit runs up to four block cooldowns of up to COOL_CAP_S before its work, and the
# long-forward rule more (``unit_timeout``); the other phases (but tune) run none.
UNIT_TIMEOUT_S = 3600
GATE_CAP_S = 240.0
# Before each timed measurement the GPU must have been idle this long (engines.Cooldown), waiting
# at most COOL_CAP_S: the thermal state reads nominal long before a hot GPU is back to its
# clocks, and an engine that measures seconds after it starts (llama-bench, mlx-lm) would
# otherwise measure on the heat the previous unit or measurement left, where one that loads for
# half a minute first (Transformers + Helion) does not.  On the M5 Max a float16 matmul probe
# (probe.py) was within 0.15 of its cool P-state (12.63) 30 s after a 30 s load and back to it
# 60 s after, 90 s after sustained loads, and 1.1 P-states short of it 10 s after the 30 s
# load; a measurement heats the GPU for seconds, and the post-check (PROBE_MARGIN) redoes one
# that still starts hot.
COOL_S = 45.0
COOL_CAP_S = 300.0
# A prefill measurement whose first second of timed repetitions averages more than this many
# P-states below the run's probe (probe_level) did not start on a cool GPU: its unit is spoiled
# (a prefill-only run's are judged by their clock-up instead, ``FULL_CLOCK_MARGIN``).
PROBE_MARGIN = 1.0
# A prefill-only run's clock-up that ends more than this many P-states below the probe's
# full-clock level (its burst's last half second) did not bring the GPU's clock up: its unit is
# spoiled (on the M5 Max the clock-up ends at P12.95-13.0; a GPU whose clock is still rising,
# as a prefill timed from idle shows over its first second, reads P12.3-12.8).
FULL_CLOCK_MARGIN = 0.15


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
    head: str,
    tree: Path,
    checkpoints: list[str],
    rounds: int,
    reps: int,
    verify_only: bool = False,
    head_note: str | None = None,
    prefill_cool_s: int | None = None,
    prefill_depth: int = 0,
) -> dict[str, Any]:
    """What a Track 4 directory measures; a resumption must ask for the same.  A verify-only
    run (``verify_only``) times the verify sizes alone, cooled after its fill
    (``engines.verify_block``), and runs no checks: a report takes its verify rows over
    another run's of the same checkpoints (``reduction.reduce``'s ``verify_runs``).  A
    prefill-only run (``prefill_cool_s`` set) times the prefill alone on a cooled GPU with
    its clock up: a 2048-token prompt after a context of ``prefill_depth`` tokens, after its
    own cooldown of ``prefill_cool_s`` seconds and a clock-up of ``pins.CLOCK_UP_S`` seconds
    of matmuls (``engines.measure_prefill_cooled``, whose ``Cooldown`` waits for that long a
    GPU idle; llama-bench's sleep of as long and its own fill,
    ``engines.llama_bench_prefill_cooled``), and runs no checks either.  Its directory holds
    prefill rows alone and is no run directory of a reduction (``reduction.load_runs``
    refuses it): its rows are for a report that replaces another run's prefill rows of the
    same checkpoints with them, judged by that run's checks.  ``head_note`` says how the
    Helion head was built when it is no branch's commit."""
    extra: dict[str, Any] = {}
    if verify_only:
        extra["verify_only"] = True
    if prefill_cool_s is not None:
        extra["prefill_only"] = True
        extra["prefill_cool_s"] = prefill_cool_s
        extra["prefill_depth"] = prefill_depth
        extra["prefill_clock_up_s"] = pins.CLOCK_UP_S
    if head_note:
        extra["head_note"] = head_note
    return {
        **extra,
        "helion_head": head,
        "helion_tree": str(tree),
        "checkpoints": checkpoints,
        "rounds": rounds,
        "reps": reps,
        # Decode's untimed repetitions before its timed ones; verify timed warm (the same
        # forward once untimed, the cache rolled back).  The report's method text follows them.
        "decode_warm": pins.DECODE_WARM,
        "verify_warm": True,
        # The long-forward rule: a timed prefill or verify forward after a forward longer than
        # this waits for the cooldown again (``engines.Pacing``).
        "long_forward_s": pins.LONG_FORWARD_S,
        # A timing unit that ends with the thermal state not nominal is not spoiled when every
        # timed prefill repetition passed the post-check (``post_checked``).
        "end_state_by_post_check": True,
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


def engines_of(checkpoint: str) -> tuple[str, str, str]:
    """A checkpoint's timed engines, in round 1's order: Transformers + Helion, stock
    Transformers, and the engine whose format it is."""
    return ("helion", "stock", pins.CHECKPOINTS[checkpoint].reference)


def units_of(
    checkpoints: list[str], rounds: int, verify_only: bool, prefill_only: bool = False
) -> list[dict[str, Any]]:
    """The units a run's driver runs: ``plan``'s, but a verify-only or prefill-only run's
    checks (it runs none)."""
    units = plan(checkpoints, rounds)
    timing_only = verify_only or prefill_only
    return [u for u in units if not timing_only or u["phase"] in ("tune", "time")]


def plan(checkpoints: list[str], rounds: int) -> list[dict[str, Any]]:
    """Every unit of the run, in order: every checkpoint's tune phase, then the timing rounds
    (round by round, each checkpoint's three engines in an order that rotates by one place
    each round, so that every engine takes every place equally often in 3 rounds and drift
    cancels), then the correctness checks (the reference engine's log probabilities, the dense
    reference's, and Transformers + Helion's check)."""
    units: list[dict[str, Any]] = [
        {"checkpoint": name, "phase": "tune", "engine": "helion", "round": 0}
        for name in checkpoints
    ]
    for r in range(1, rounds + 1):
        for name in checkpoints:
            order = engines_of(name)
            shift = (r - 1) % len(order)
            order = order[shift:] + order[:shift]
            units += [
                {
                    "checkpoint": name,
                    "phase": "time",
                    "engine": e,
                    "round": r,
                    "slot": i,
                }
                for i, e in enumerate(order)
            ]
    for name in checkpoints:
        ref = pins.CHECKPOINTS[name].reference
        units += [
            {"checkpoint": name, "phase": "reference", "engine": ref, "round": 0},
            {"checkpoint": name, "phase": "dense", "engine": "dense", "round": 0},
            {"checkpoint": name, "phase": "check", "engine": "helion", "round": 0},
        ]
    return units


SLOTS = "abc"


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
    """The engines' environment: the driver's, without ggml's, llama.cpp's, Helion's and the
    hub's, MLX's and PyTorch's variables (``GGML_*``: ``GGML_METAL_TENSOR_DISABLE``/``_ENABLE``
    choose llama.cpp's matrix kernels; ``LLAMA_ARG_*``: every option's default, among them the
    KV cache type and the device; ``HELION_*``: among them ``HELION_AUTOTUNE_EFFORT`` and the
    hub's ``HELION_HUB_*``, the GGUF linears' precision; ``MLX_*``, ``PYTORCH_MPS_*``,
    ``TORCHINDUCTOR_*``, ``TORCHDYNAMO_*``, as the campaign's ``clean_env`` drops them for its
    other tracks; ``HELION_METAL_BENCH_HOME``, where the cooldowns' GPU reader is built, stays,
    as it does there), so that llama.cpp runs its defaults for the chip with the flags Track 4
    passes and the hub its pinned defaults, plus Track 4's own settings, whether the campaign
    or ``python -m benchmarks.metal.campaign.track4 run`` starts the driver."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k == "HELION_METAL_BENCH_HOME"
        or not k.startswith(
            (
                "GGML_",
                "LLAMA_ARG_",
                "HELION_",
                "LOCAL_KERNELS",
                "MLX_",
                "PYTORCH_MPS_",
                "TORCHINDUCTOR_",
                "TORCHDYNAMO_",
            )
        )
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
    # The Hub kernels transformers loads, from their pinned snapshots whatever version it asks
    # for (pins.STOCK_KERNELS); unset when none is downloaded (an empty value would refuse
    # every lookup).
    if local := pins.local_kernels():
        env["LOCAL_KERNELS"] = local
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
        with contextlib.suppress(ProcessLookupError, PermissionError):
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


def start_of(mon: dict[str, Any], spans: list[list[float]]) -> dict[str, Any]:
    """The GPU's mean P-state and power over a measurement's first second of timed
    repetitions (its spans cut to their first second together)."""
    first, left = [], 1.0
    for t0, t1 in spans:
        if left <= 0:
            break
        first.append([t0, min(t1, t0 + left)])
        left -= first[-1][1] - t0
    w = monitor.window(mon, first)
    return {"start_pstate": w["gpu_mean_pstate"], "start_power_w": w["gpu_power_w"]}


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
    measurements = (result or {}).get("measurements") or {}
    measured = measurements.keys()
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
        # Each foreign process name's peak CPU use among the readings' top five.
        "foreign_by_process": mon["foreign_by_process"],
        "measurements": {
            label: {
                **monitor.window(mon, ss),
                "cooldown": measurements[label].get("cooldown"),
                **start_of(mon, ss),
                # A prefill's timed repetitions, each its own first second's P-state (a
                # non-nominal end state is judged by them, ``post_checked``, but for a
                # prefill-only run's, judged by their clock-up's end).
                "rep_starts": [start_of(mon, [s])["start_pstate"] for s in ss]
                if label.startswith("pp")
                else [],
                # A verify or prefill measurement's timed forwards, each its GPU's mean P-state
                # and seconds under a thermal cap over its own span (prorated GPU samples:
                # estimates for forwards shorter than a sample).
                "rep_states": [
                    {
                        "seconds": s[1] - s[0],
                        "pstate": w["gpu_mean_pstate"],
                        "capped_s": w["gpu_capped_s"],
                    }
                    for s in ss
                    for w in [monitor.window(mon, [s])]
                ]
                if label.startswith(("verify", "pp"))
                else [],
                # A prefill-only run's timed prefill, clocked up right before it: ``spoiled``
                # judges its clock-up's end against the probe's full-clock level.
                "clock_up": bool(measurements[label].get("prefill_cooled")),
                # Its clock-up bursts (Transformers and mlx-lm; none for llama.cpp, whose
                # clock-up is its own fill): each one's end P-state, read by the engine around
                # the burst's last part alone (``engines.BURST_END_S``), and the seconds from
                # its end to its prompt's start.
                "burst": bool(measurements[label].get("clock_ups")),
                "clock_up_ends": [
                    c.get("end_pstate")
                    for c in measurements[label].get("clock_ups") or []
                ],
                "clock_up_gaps": [
                    s[0] - c["span"][1]
                    for c, s in zip(
                        measurements[label].get("clock_ups") or [], ss, strict=False
                    )
                    if c.get("span")
                ],
                # Each timed repetition a cooldown of its own preceded (the long-forward rule's,
                # or every one of a prefill-only run's): its own first second's P-state.  The
                # prefill post-check judges the long-forward rule's; a prefill-only run's
                # llama.cpp prompt's is its clock-up's end, and the burst engines' are recorded
                # (the workload's, which a report compares with their warm ones).
                "paced_starts": [
                    start_of(mon, [ss[i]])["start_pstate"]
                    for i in (
                        range(len(ss))
                        if measurements[label].get("prefill_cooled")
                        else (measurements[label].get("long_forward") or {}).get(
                            "paced"
                        )
                        or []
                    )
                ],
            }
            for label, ss in spans.items()
        },
        # A prefill-only run's timed prefills without a span (``spoiled`` runs them again).
        "clock_up_unspanned": [
            label
            for label, m in measurements.items()
            if m.get("prefill_cooled") and not m.get("spans")
        ],
        # The measurements the long-forward rule acted on: cooldowns it ran, or (llama-bench)
        # a long forward it could not follow with one.
        "long_forward": {
            label: {
                "longest_s": lf["longest_s"],
                "cooldowns": len(lf["cooldowns"]),
                "paced": lf["paced"],
                "uncooled": bool(lf.get("uncooled")),
            }
            for label, m in measurements.items()
            if (lf := m.get("long_forward")) and (lf["cooldowns"] or lf.get("uncooled"))
        },
        # Measurements whose cooldown gave up (the engine then stops): the unit is spoiled.
        "cooldowns_gave_up": sorted(
            label
            for label, m in measurements.items()
            if m.get("cooldown") is not None and not m["cooldown"]["cooled"]
        ),
        # Measurements the engine recorded no spans for: the unit is then judged whole.
        "unspanned": sorted(set(measured) - set(spans)),
        "prefill_vm": monitor.vm_change(
            mon["foreign"], min(s[0] for s in prefill), max(s[1] for s in prefill)
        )
        if prefill
        else None,
    }


def run_unit(
    out: Path,
    u: dict[str, Any],
    text: Path,
    reps: int,
    pass_fds: tuple[int, ...],
    verify_only: bool = False,
    prefill_cool_s: int | None = None,
    prefill_depth: int = 0,
) -> dict[str, Any]:
    """One unit in a fresh process, between the gates and under the monitor; returns its
    record.  ``prefill_cool_s`` and ``prefill_depth``: a prefill-only run's (``request``)."""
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
    probe = None
    if prefill_cool_s is not None and u["phase"] in ("tune", "time"):
        # The tune unit reaches the prompt after its context too (no shape is first tuned
        # in a timing unit).
        cmd += ["--prefill-only", "--depth", str(prefill_depth)]
    if u["phase"] == "time":
        # A prefill-only run's cooldowns are its own length, for every engine alike
        # (llama.cpp: llama-bench's sleep).
        cool_s = COOL_S if prefill_cool_s is None else prefill_cool_s
        cmd += ["--cool-s", str(cool_s), "--cool-cap-s", str(COOL_CAP_S)]
        if verify_only:
            cmd += ["--verify-only"]
        # Before the gates, so their verdicts are fresh when the engine starts.
        probe = probe_level(out, cool_s, full_clock=prefill_cool_s is not None)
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
                timeout=TUNE_TIMEOUT_S
                if u["phase"] == "tune"
                else unit_timeout(reps)
                if u["phase"] == "time"
                else UNIT_TIMEOUT_S
            )
        except subprocess.TimeoutExpired:
            rc = "timed-out"
        finally:
            # Whatever the engine left in its session goes with it: after a timeout, the
            # driver stopped (a signal, an exception), or an engine that died before its
            # llama-bench or llama-perplexity did.
            with contextlib.suppress(ProcessLookupError, PermissionError):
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
        "probe": probe,
    }
    rec["spoiled"] = u["phase"] == "time" and spoiled(gates, after, mon, diag, probe)
    # A timing unit that ended with the thermal state not nominal and is not spoiled for it:
    # every timed prefill repetition passed the post-check (``post_checked``).
    rec["end_state_waived"] = (
        u["phase"] == "time"
        and after["thermal"] != "nominal"
        and post_checked(diag, probe_pstate(probe), full_clock_level(probe))
    )
    return rec


def probe_level(
    out: Path, cool_s: float = COOL_S, full_clock: bool = False
) -> dict[str, Any]:
    """The run's probe (``probe.py``: the P-state a fixed float16 matmul burst reaches on a GPU
    cooled for ``cool_s``, the run's cooldown), taken before the run's first timing unit, ahead
    of its gates, and kept in ``gpu_probe.json``.  A probe that failed, whose cooldown gave up,
    that ran under a thermal cap or that ended with the thermal state not nominal is not kept
    (its record says why, in ``error``): the unit is judged without the post-check (a
    prefill-only run's unit is spoiled instead: ``spoiled`` needs the probe's full-clock
    level) and the next timing unit takes the probe again.  ``full_clock`` (a prefill-only
    run, whose post-check judges its clock-ups against the burst's last half second) also
    refuses a probe whose last half second ran under a cap or has no P-state."""
    from .. import protocol

    path = out / "gpu_probe.json"
    if path.exists():
        return json.loads(path.read_text())
    cmd = [sys.executable, "-m", "benchmarks.metal.campaign.track4.probe"]
    cmd += ["--cool-s", str(cool_s), "--cool-cap-s", str(COOL_CAP_S)]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=engine_env(out),
            check=False,
            timeout=COOL_CAP_S + 120,
        )
    except subprocess.TimeoutExpired:
        return {"error": "the probe timed out"}
    try:
        probe = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return {"error": f"rc {proc.returncode}: {proc.stderr[-2000:]}"}
    thermal = protocol.TRACE.thermal()
    problem = (
        probe.get("error")
        or ("its cooldown gave up" if not probe["cooldown"]["cooled"] else None)
        or ("a thermal cap" if probe.get("capped_s_first_s") else None)
        or (f"the thermal state {thermal}" if thermal != "nominal" else None)
        or ("no P-state" if probe.get("pstate_first_s") is None else None)
        or (
            "a thermal cap at its end"
            if full_clock and probe.get("capped_s_last_half_s")
            else None
        )
        or (
            "no full-clock P-state"
            if full_clock and probe.get("pstate_last_half_s") is None
            else None
        )
    )
    if problem:
        return {**probe, "error": problem}
    write_json(path, probe)
    return probe


def spoiled(
    gates: dict[str, Any],
    after: dict[str, Any],
    mon: dict[str, Any],
    diag: dict[str, Any],
    probe: dict[str, Any] | None = None,
) -> bool:
    """Whether a timing unit ran outside the gates: a measurement started before the GPU had
    been idle for ``COOL_S`` (the cooldown gives up after ``COOL_CAP_S``), a prefill
    measurement's first second of timed repetitions, or the first second of a timed repetition
    a long-forward cooldown preceded, averaged more than ``PROBE_MARGIN`` P-states below the
    run's kept probe, the unit started before the thermal state was
    nominal or the CPU quiet (those give up after ``GATE_CAP_S``), had a reading with a
    foreign process flagged (a failed reading counts as flagged) during one of its timed
    repetitions or first after one (during the whole unit when a measurement has no spans) or
    right after the unit, or ended with the thermal state not nominal, unless every timed
    prefill repetition passed the post-check (``post_checked``).  A prefill-only run's timed
    prefills (``clock_up``) are judged by their clock-up instead: each burst's end
    (``clock_up_ends``; llama.cpp: the prompt's first second, ``paced_starts``) no more than
    ``FULL_CLOCK_MARGIN`` below the probe's full-clock level, with a span, a reading and a kept
    probe."""
    windows = diag["measurements"]
    level = probe_pstate(probe)
    during = (
        any(w["foreign_flag"] for w in windows.values())
        if windows and not diag.get("unspanned")
        else mon["flag"]
    )
    # The post-check judges prefill measurements alone: like the probe they keep the GPU
    # busy, where a decode's P-state also follows its load (a host sync every step).
    hot = bool(diag.get("cooldowns_gave_up")) or any(
        level is not None
        and label.startswith("pp")
        and not w.get("clock_up")
        and p is not None
        and p < level - PROBE_MARGIN
        for label, w in windows.items()
        for p in (w.get("start_pstate"), *(w.get("paced_starts") or []))
    )
    # A prefill-only run's timed prefill starts with the GPU's clock up: its clock-up ends no
    # more than ``FULL_CLOCK_MARGIN`` below the probe's full-clock level (``probe.py``'s
    # ``pstate_last_half_s``), or the unit is spoiled, for every engine alike.  Its end is the
    # engine's own reading over the burst's last ``engines.BURST_END_S`` for Transformers and
    # mlx-lm, and the prompt's first second for llama.cpp, whose clock-up is its own fill
    # right before it.  The prompt's own P-state after it is the workload's (a
    # mixture-of-experts prefill runs its first second below the top P-state even warm), so it
    # is recorded, not judged.
    full = full_clock_level(probe)
    # A prefill-only run's unit is judged only with readings: a timed prefill without a span or
    # a reading of its clock-up's end, or one judged before a probe with its full-clock level
    # was kept, is run again.
    hot = (
        hot
        or bool(diag.get("clock_up_unspanned"))
        or any(
            full is None
            or not ends
            or any(p is None or p < full - FULL_CLOCK_MARGIN for p in ends)
            for w in windows.values()
            if w.get("clock_up")
            for ends in [
                w.get("clock_up_ends") if w.get("burst") else w.get("paced_starts")
            ]
        )
    )
    return bool(
        hot
        or not gates["thermal"].get("nominal")
        or not gates["foreign"].get("quiet")
        or during
        or after["foreign"].get("flag", True)
        or (after["thermal"] != "nominal" and not post_checked(diag, level, full))
    )


def unit_timeout(reps: int) -> float:
    """A timing unit's bound: ``UNIT_TIMEOUT_S`` and, for the long-forward rule's cooldowns
    (``engines.Pacing``), up to ``COOL_CAP_S`` each for two per timed verify repetition (before
    its untimed forward and before its timed one) and one per timed prefill repetition."""
    verify = sum(m["phase"] == "verify" for m in pins.MEASUREMENTS)
    prefill = sum(m["phase"] == "prefill" for m in pins.MEASUREMENTS)
    return UNIT_TIMEOUT_S + reps * (2 * verify + prefill) * COOL_CAP_S


def probe_pstate(probe: dict[str, Any] | None) -> float | None:
    """The P-state of the run's kept probe (``probe_level``), or None (no probe, or one in
    error): the post-check then judges nothing."""
    return None if not probe or probe.get("error") else probe.get("pstate_first_s")


def full_clock_level(probe: dict[str, Any] | None) -> float | None:
    """A kept probe's full-clock level (``probe.py``'s ``pstate_last_half_s``): None for no
    kept probe, or for one whose last half second ran under a cap."""
    if not probe or probe.get("error") or probe.get("capped_s_last_half_s"):
        return None
    return probe.get("pstate_last_half_s")


def post_checked(
    diag: dict[str, Any], level: float | None, full: float | None = None
) -> bool:
    """Whether every timed prefill repetition of a unit passed the post-check: with a kept
    probe (``level``), each repetition's own first second (``rep_starts``) averaged no more than
    ``PROBE_MARGIN`` P-states below it, and every prefill measurement recorded its spans; a
    prefill-only run's (``clock_up``) instead each clock-up's end (``spoiled``'s reading) no
    more than ``FULL_CLOCK_MARGIN`` below the probe's full-clock level (``full``).  Such a
    unit's every timed prefill repetition started at full clocks, so a non-nominal end state
    after them (a slow engine's own load, which a user's single cold prompt also produces) does
    not spoil it."""
    if level is None or any(
        label.startswith("pp") for label in diag.get("unspanned") or []
    ):
        return False
    starts, ends = [], []
    for label, w in diag["measurements"].items():
        if not label.startswith("pp"):
            continue
        if w.get("clock_up"):
            ends += (
                w.get("clock_up_ends") if w.get("burst") else w.get("paced_starts")
            ) or [None]
        else:
            starts += w.get("rep_starts") or []
    return (
        bool(starts or ends)
        and all(p is not None and p >= level - PROBE_MARGIN for p in starts)
        and all(
            full is not None and p is not None and p >= full - FULL_CLOCK_MARGIN
            for p in ends
        )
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


def merge_keys(*maps: dict[str, list[str]]) -> dict[str, list[str]]:
    """Hub-cache keys by file, the union of ``maps``, files without keys left out."""
    merged: dict[str, set[str]] = {}
    for keys in maps:
        for f, ks in keys.items():
            merged.setdefault(f, set()).update(ks)
    return {f: sorted(ks) for f, ks in sorted(merged.items()) if ks}


def campaign(
    out: Path,
    *,
    checkpoints: list[str],
    rounds: int,
    reps: int,
    budget_s: float,
    pass_fds: tuple[int, ...],
    verify_only: bool = False,
    prefill_cool_s: int | None = None,
    prefill_depth: int = 0,
) -> None:
    text = text_file(out)
    deadline = time.time() + budget_s
    units = units_of(checkpoints, rounds, verify_only, prefill_cool_s is not None)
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
        # The hub cache before the attempt, kept on disk until its record is written: an
        # attempt that a stop of the driver interrupted leaves it, and the next attempt's
        # reading keeps that one's keys too.
        snapshot = path.with_suffix(".cache-before.json")
        if snapshot.exists():
            before = json.loads(snapshot.read_text())
        else:
            before = cache_keys(out / "hub-cache")
            write_json(snapshot, before)
        rec = run_unit(
            out, u, text, reps, pass_fds, verify_only, prefill_cool_s, prefill_depth
        )
        after = cache_keys(out / "hub-cache")
        # The keys this attempt (and any attempt interrupted before it) added to the hub
        # cache, read by the driver, so that an attempt killed before it wrote its record
        # keeps them too.
        rec["cache_added"] = merge_keys(
            {f: sorted(set(keys) - set(before.get(f, []))) for f, keys in after.items()}
        )
        # The cache's every key, which a copy of the directory is checked against
        # (``reduction.kernel_configs``).
        write_json(out / CACHE_INVENTORY, merge_keys(after))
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
            rec["previous"]["tuned"] = merge_keys(
                (previous.get("previous") or {}).get("tuned") or {},
                (previous.get("result") or {}).get("tuned") or {},
                previous.get("cache_added") or {},
            )
        write_json(path, rec)
        snapshot.unlink()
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
    rounds: int = 3,
    reps: int = 3,
    budget_s: float = 24 * 3600,
    verify_only: bool = False,
    head_note: str | None = None,
    prefill_cool_s: int | None = None,
    prefill_depth: int = 0,
) -> int:
    """Track 4 in ``out``, resumable: refused (2) when a pin is not met, when another
    request's run is there, or while another driver writes it; 0 when every unit has run
    (the done marker), 3 when the wall budget left units for a later run.  ``verify_only``,
    ``head_note``, ``prefill_cool_s`` and ``prefill_depth`` (a prefill-only run):
    ``request``'s."""
    if verify_only and prefill_cool_s is not None:
        print(
            "track4: REFUSED: a run is verify-only or prefill-only, not both",
            flush=True,
        )
        return 2
    if prefill_cool_s is not None and reps != 1:
        print(
            "track4: REFUSED: a prefill-only run times one repetition per unit (--reps 1)",
            flush=True,
        )
        return 2
    if prefill_cool_s is not None and (
        not COOL_S <= prefill_cool_s < COOL_CAP_S or prefill_depth <= 0
    ):
        # llama-bench's sleep is llama.cpp's only cooldown before its timed prompt, and the
        # context is every engine's clock-up.
        print(
            f"track4: REFUSED: a prefill-only run needs a cooldown of {COOL_S:g} s or more, "
            f"short of the {COOL_CAP_S:g} s cap (--prefill-cool-s), and a context of at least "
            "one token (--prefill-depth)",
            flush=True,
        )
        return 2
    prefill_only = prefill_cool_s is not None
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
        wanted = request(
            head,
            tree,
            names,
            rounds,
            reps,
            verify_only,
            head_note,
            prefill_cool_s,
            prefill_depth,
        )
        if (out / "settings.json").exists():
            try:
                check_request(out, wanted)
            except RequestMismatch as exc:
                print(f"track4: REFUSED: {exc}", flush=True)
                return 2
        if (out / DONE_MARKER).exists():
            if not left_over(out, units_of(names, rounds, verify_only, prefill_only)):
                print(
                    f"track4 finished in an earlier run ({out / DONE_MARKER})",
                    flush=True,
                )
                return 0
            # A unit's record was removed to run it again.
            (out / DONE_MARKER).unlink()
        found = problems(out, names)
        seed, why = hub_cache_seed(out, tree)
        if why:
            found.append(why)
        elif (out / "settings.json").exists():
            # A resumption keeps the seed its settings (and so its report) name.
            recorded = json.loads((out / "settings.json").read_text()).get(
                "hub_cache_seed"
            )
            if recorded != seed:
                found.append(
                    f"{out / 'hub-cache-seed.json'} is not the seed {out / 'settings.json'} "
                    f"records ({recorded})"
                )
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
                    "stock_kernels": pins.STOCK_KERNELS,
                    "hub_cache_seed": seed,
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
                verify_only=verify_only,
                prefill_cool_s=prefill_cool_s,
                prefill_depth=prefill_depth,
            )
        except Exception:
            traceback.print_exc()
            return 1
        if left_over(out, units_of(names, rounds, verify_only, prefill_only)):
            return 3
        (out / DONE_MARKER).write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        return 0
    finally:
        lock.close()


# What hub-cache-seed.json says of a hub cache seeded from an earlier Track 4 run (strings).
SEED_KEYS = ("source", "helion_tree", "hub_commit", "torch")


def hub_cache_seed(out: Path, tree: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Where a seeded hub cache came from (``hub-cache-seed.json``, written by whoever seeded
    ``out/hub-cache`` from an earlier Track 4 run on the same Mac: ``SEED_KEYS``, and a
    ``hub_note`` when ``hub_commit`` is not the pinned hub, saying why its configs hold for it),
    and why it cannot seed this run: not an object of those strings, configs tuned with another
    Helion compiler tree or another torch, or at another hub commit without a note.  None, None
    without the file (a cache tuned from empty)."""
    path = out / "hub-cache-seed.json"
    if not path.exists():
        return None, None
    try:
        seed = json.loads(path.read_text())
    except ValueError as exc:
        return None, f"{path} is not JSON ({exc})"
    if not isinstance(seed, dict):
        return None, f"{path} is not a JSON object"
    missing = [k for k in SEED_KEYS if not isinstance(seed.get(k), str) or not seed[k]]
    if missing:
        return seed, f"{path} names no {', '.join(missing)} (strings)"
    note = seed.get("hub_note")
    if seed["hub_commit"] != pins.HUB["commit"] and not (
        isinstance(note, str) and note.strip()
    ):
        return seed, (
            f"{path}: tuned at hub {seed['hub_commit']}, not {pins.HUB['commit']}, and no "
            "hub_note says why its configs hold"
        )
    helion_tree = subprocess.run(
        ["git", "-C", str(tree), "rev-parse", "HEAD:helion"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    if seed["helion_tree"] != helion_tree:
        return (
            seed,
            f"{path}: tuned with Helion tree {seed['helion_tree']}, not {helion_tree}",
        )
    torch_version = importlib.metadata.version("torch")
    if seed["torch"] != torch_version:
        return seed, f"{path}: tuned with torch {seed['torch']}, not {torch_version}"
    return seed, None


def quick_problems(checkpoints: list[str]) -> list[str]:
    """``problems`` without hashing the checkpoints (the campaign command's preflight: the
    driver checks every file's SHA-256 before it measures)."""
    from ..supervisor import t2_mlx_lm_problem

    found = [
        p
        for p in (
            pins.versions_problem(),
            pins.hub_problem(),
            pins.stock_kernels_problem(
                {pins.CHECKPOINTS[c].panel for c in checkpoints}
            ),
        )
        if p
    ]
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


def provenance_problem(
    out: Path, environment: dict[str, Any], commit: bool = True
) -> str | None:
    """Why the Track 4 run in ``out`` was not measured where ``environment``
    (run_metal_campaign.py's environment.json) says: another commit (unless ``commit`` is
    False: a run the report takes from elsewhere names its own), Python, torch, chip or Mac
    (or a Mac without an id); None when it was."""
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
        if (a != b and (commit or k != "commit")) or (k == "machine" and a is None)
    ]
    return f"{out} was measured with another " + ", ".join(differ) if differ else None
