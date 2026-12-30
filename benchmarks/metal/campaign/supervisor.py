"""Supervisor of a campaign track: one worker process per (phase, cell).

Each worker gets a wall-clock cap and a memory watchdog (system free memory
below ``--mem-floor`` percent kills it); a cell waits to start until free
memory is at least ``--mem-start`` percent.  Results land as one JSON per
cell under OUT/<phase>/, worker logs under OUT/logs/, and the run's events
in OUT/events.jsonl.  A rerun skips cells already finished under the same
fingerprint (the Helion commit and local changes, the campaign's worker
files, torch and MLX versions, autotune settings, providers and A/A arms),
so a disconnected or killed run resumes where it stopped.

Workers run ``python -m benchmarks.metal.campaign.worker TRACK PHASE CELL
OUT`` in their own session, from the checkout this file is in.  On TERM, INT
or HUP the supervisor kills the running worker's tree before it exits, so no
GPU work outlives, e.g., a ``timeout`` around a GPU-lock hold.

usage:
  python -m benchmarks.metal.campaign.supervisor --track t1 --phase tune|time
      --out DIR [--cells K:I,...] [--kernels K,...] [--extra-cells K:@P=V,...;...]
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
from dataclasses import field
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import time
from typing import IO
from typing import Callable
from typing import Mapping

from .. import manifest  # standard library only: no torch before the timer
from .system import memory_free_pct

CAMPAIGN = Path(__file__).resolve().parent
REPO_ROOT = CAMPAIGN.parents[2]
# Files every worker runs, in every track's fingerprint.
PROTOCOL_SOURCES = (
    "../thermal.py",
    "protocol.py",
    "trace.py",
    "cbtrace.m",
    "spinner.py",
    "system.py",
    "worker.py",
)


@dataclass(frozen=True)
class Track:
    """A suite of cells timed by one worker module.

    ``module`` has ``run(phase, cell, out)``; ``default_cells`` gives the
    cells a run without ``--cells`` covers (its argument is ``--kernels``,
    None for all); ``sources`` are the track's files, relative to this
    directory (globs allowed), in its fingerprint, and so are the versions
    of ``packages``.
    """

    name: str
    module: str
    default_cells: Callable[[str | None], list[str]]
    skip_memory: Mapping[str, str] = field(default_factory=dict)
    guard_aa: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    # Distributions beyond torch and MLX whose versions the track's records
    # depend on (in its fingerprint).
    packages: tuple[str, ...] = ()


def _t1_cells(kernels: str | None) -> list[str]:
    """Every manifest case, in the manifest's order (or of ``kernels``)."""
    names = kernels.split(",") if kernels else [k.name for k in manifest.KERNELS]
    return [f"{k}:{c.index}" for k in names for c in manifest.kernel(k).cases]


# The published Track 2's 24 cells, CASE:SHAPE (``track2.py``): plain data,
# since importing the worker would load MLX and torch.
_T2_CELLS = (
    "gptoss:2048x2048",
    "gptoss:2048x2175",
    "gptoss:8192x8192",
    "gemma3:2048x2048",
    "gemma3:2048x3071",
    "gemma3:8192x8192",
    "gemma2:1024x1024",
    "gemma2:2048x2048",
    "gemma2:4096x4096",
    "conv:1",
    "conv:512",
    "conv:2048",
    "conv:8192",
    "gnq:1",
    "gnq:2048",
    "gnq:8192",
    "gnn:1",
    "gnn:2048",
    "gnn:8192",
    "rope_fast:8192x1024",
    "rope_fast:8192x4096",
    "rope_fast:8192x16384",
    "rope_fast:512x2048",
    "rope_fast:8192x2048",
)


def _t2_cells(kernels: str | None) -> list[str]:
    """Track 2's cells, or those of the cases ``kernels`` names (gptoss,
    gemma3, gemma2, conv, gnq, gnn, rope_fast)."""
    if not kernels:
        return list(_T2_CELLS)
    names = kernels.split(",")
    cases = {c.partition(":")[0] for c in _T2_CELLS}
    unknown = [n for n in names if n not in cases]
    if unknown:
        raise ValueError(f"no Track 2 case {unknown} (cases: {sorted(cases)})")
    return [c for c in _T2_CELLS if c.partition(":")[0] in names]


# The mlx-lm commit Track 2's published cells ran, the code its mlx-lm arm
# imports (pins.json).
T2_MLX_LM_COMMIT = "2d4df8d94a80c0f9f8794e54fafee08728b04fc6"


def t2_mlx_lm_problem() -> str | None:
    """Why the installed mlx-lm is not a clean build of ``T2_MLX_LM_COMMIT``
    (its version ends with "+g" and a prefix of the commit; a dirty tree's
    adds a date), or None."""
    try:
        version = importlib.metadata.version("mlx-lm")
    except importlib.metadata.PackageNotFoundError:
        return f"mlx-lm is not installed (Track 2 needs {T2_MLX_LM_COMMIT})"
    match = re.search(r"\+g([0-9a-f]{7,40})$", version)
    if match is None or not T2_MLX_LM_COMMIT.startswith(match[1]):
        return f"mlx-lm {version} is not a clean build of {T2_MLX_LM_COMMIT}"
    return None


TRACKS: dict[str, Track] = {
    "t1": Track(
        name="t1",
        module="benchmarks.metal.campaign.track1",
        default_cells=_t1_cells,
        # Cells left out because their tensors would not fit the campaign's
        # 64 GB Mac (--no-skip runs them), with causes.
        skip_memory={
            "cross_entropy:4": "V=65536: 4 GiB fp32 logits + float64 reference and copies (skipped on the 128 GB M4 Max too)",
            "cross_entropy:5": "V=131072: 8 GiB fp32 logits + float64 reference and copies (skipped on the 128 GB M4 Max too)",
            "jsd:3": "V=32768 x 8192 rows: two fp32 inputs + float64 reference (skipped on the 128 GB M4 Max too)",
            "jsd:4": "V=65536: as jsd:3, doubled",
            "jsd:5": "V=131072: as jsd:3, quadrupled",
            "int4_gemm:28": "B=64,L=4096 (262144 rows): bf16 activations/outputs + float64 reference (M4 Max list)",
            "int4_gemm:31": "B=64,L=4096 (262144 rows), K=3584,N=8192 (M4 Max list)",
            "mamba2_chunk_state:3": "B=64,L=1024: eager einsum needs a 64 GiB intermediate",
            "mamba2_chunk_state:4": "B=64,L=2048: eager einsum needs a 128 GiB intermediate",
            "mamba2_chunk_state:5": "B=64,L=8192: larger still (M4 Max list)",
            "mamba2_chunk_scan:3": "B=64,L=1024 (M4 Max list: reference intermediates)",
            "mamba2_chunk_scan:4": "B=64,L=2048 (M4 Max list)",
            "mamba2_chunk_scan:5": "B=64,L=8192 (M4 Max list)",
            "welford:9": "4 GiB bf16 input with fp32 reference, eager output and copies (28-40 GiB live)",
        },
        # Cells timed with A/A arms (helion_aa, mlx_aa) under --aa-cells
        # guard: the manifest's guard set plus small LLM cells, spread over
        # sizes, for the run's noise floor.
        guard_aa=(
            "softmax:0",
            "softmax:97",
            "rms_norm:0",
            "rms_norm:5",
            "layer_norm:14",
            "cross_entropy:2",
            "kl_div:1",
            "rope:5",
            "gemm:2",
            "flash_attention:2",
            "decode_attention:0",
            "decode_attention:8",
            "qmv_affine4:0",
            "rms_norm_add_rms_norm:0",
            "q6k_matmul:0",
            "qmm_affine4:0",
        ),
        sources=("track1.py",),
    ),
    "t2": Track(
        name="t2",
        module="benchmarks.metal.campaign.track2",
        default_cells=_t2_cells,
        # A/A arms on four of them.
        guard_aa=("gptoss:2048x2048", "conv:512", "gnq:2048", "rope_fast:8192x4096"),
        sources=("track2.py", "t2src/*.py"),
        packages=("mlx-lm",),
    ),
}


def source_files(track: Track) -> list[Path]:
    """The files a track's workers run, in a fixed order."""
    paths = [CAMPAIGN / name for name in PROTOCOL_SOURCES]
    for pattern in track.sources:
        paths += sorted(CAMPAIGN.glob(pattern))
    return paths


# Environment settings the workers' protocol reads (protocol.PROTOCOL).
PROTOCOL_ENV = (
    "METAL_CAMPAIGN_SPINNER",
    "METAL_CAMPAIGN_SPINNER_MODE",
    "METAL_CAMPAIGN_BLOCKS_PER_REGIME",
    "METAL_CAMPAIGN_FOREIGN_PROC_PCT",
    "METAL_CAMPAIGN_FOREIGN_TOTAL_PCT",
)


def source_state() -> str:
    """The checkout's code: the commit and the content of local changes to
    tracked files, hashed."""
    git = ["git", "-C", str(REPO_ROOT)]
    head = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        [*git, "diff", "HEAD", "--binary"], capture_output=True
    ).stdout
    return hashlib.sha256(head.encode() + dirty).hexdigest()[:16]


def fingerprint(args: argparse.Namespace, track: Track, source: str) -> str:
    """What a finished cell's record depends on: the checkout's code
    (source_state), the track's worker files, torch and MLX versions (and
    the track's ``packages``), the
    autotune settings, providers and A/A arms, and the protocol's
    environment settings."""
    h = hashlib.sha256()
    h.update(source.encode())
    # Only the files this track's workers run: a change to another track's
    # worker does not void finished cells.
    for path in source_files(track):
        if path.exists():
            h.update(path.read_bytes())
    names = ("torch", "mlx", "mlx-metal", *track.packages)
    probe = (
        "import importlib.metadata as m\n"
        f"for name in {names!r}:\n"
        "    try:\n"
        "        print(name, m.version(name))\n"
        "    except m.PackageNotFoundError:\n"
        "        print(name, None)"
    )
    versions = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True
    ).stdout
    h.update(versions.encode())
    h.update(
        json.dumps(
            [
                args.effort,
                args.seed,
                args.providers,
                args.aa,
                args.aa_cells,
                [os.environ.get(k) for k in PROTOCOL_ENV],
            ]
        ).encode()
    )
    return h.hexdigest()[:16]


def event(out: Path, **kw: object) -> None:
    kw["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(out / "events.jsonl", "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw), flush=True)


# The worker running now: it runs in its own session (so that a cap or the
# memory watchdog can kill its whole tree), which also shields it from a
# signal sent to this supervisor's process group -- e.g. by `timeout` around
# a GPU-lock hold. On such a signal, kill the worker's tree before exiting,
# so no GPU work outlives the hold.
_CURRENT: dict[str, subprocess.Popen[bytes] | None] = {"proc": None}
_LOCK: list[IO[str]] = []


def _kill_worker_and_exit(signum: int, frame: object) -> None:
    proc = _CURRENT["proc"]
    if proc is not None:
        # Also after the worker itself exited: its session (the spinner) is
        # killed until run_worker has cleaned it up and cleared _CURRENT.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        # Reap with os.waitpid, not proc.wait(): the main thread may be inside
        # proc.wait() holding Popen's (non-reentrant) waitpid lock.
        end = time.time() + 5
        while proc.returncode is None and time.time() < end:
            try:
                if os.waitpid(proc.pid, os.WNOHANG)[0]:
                    break
            except ChildProcessError:
                break
            time.sleep(0.01)
    raise SystemExit(128 + signum)


def run_worker(
    cmd: list[str], env: dict[str, str], log: Path, cap_s: float, floor: float
) -> tuple[int | None, str | None, float, float]:
    # The worker shares the track directory's lock (an flock belongs to the
    # open file, so it holds while either process lives): a worker that
    # outlives a killed supervisor still keeps a new one out.
    lock_fds = tuple(lock.fileno() for lock in _LOCK)
    for fd in lock_fds:
        os.set_inheritable(fd, True)
    with open(log, "ab") as f:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            cwd=REPO_ROOT,
            start_new_session=True,
            pass_fds=lock_fds,
        )
        _CURRENT["proc"] = proc
        t0 = time.time()
        min_free = 100.0
        reason = None
        while proc.poll() is None:
            time.sleep(3)
            free = memory_free_pct()
            if free is not None:
                min_free = min(min_free, free)
                if free < floor:
                    reason = "killed_memory"
            if time.time() - t0 > cap_s:
                reason = "timeout"
            if reason:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                break
        # Whatever the worker left in its session goes with it: a crashed
        # worker skips its spinner's cleanup, and an orphaned spinner would
        # keep the GPU busy through the next cells.  (While a member is
        # alive, the session's group id cannot be reused.)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        _CURRENT["proc"] = None
        return proc.returncode, reason, time.time() - t0, min_free


def last_line(log: Path, start: int = 0) -> str | None:
    """The last non-empty line a worker wrote to its log after byte
    ``start`` (the log is appended to by every attempt)."""
    try:
        with open(log, "rb") as f:
            f.seek(max(start, f.seek(0, os.SEEK_END) - 4096))
            lines = f.read().decode(errors="replace").splitlines()
    except OSError:
        return None
    return next((x.strip() for x in reversed(lines) if x.strip()), None)


def previous_record(dest: Path) -> dict[str, object]:
    try:
        return json.loads(dest.read_text()) if dest.exists() else {}
    except json.JSONDecodeError:
        return {}


def plan_cell(
    prev: dict[str, object],
    fp: str,
    retry: set[str],
    only_retry: bool,
    first_attempt_kept: bool,
) -> tuple[str, str | None]:
    """What to do with a cell given its existing record ``prev``.

    Returns ``("skip", None)``, ``("run", None)`` (no usable record), or
    ``("retry", previous_status)``: run once more, moving the record aside.
    A cell retries at most once (``first_attempt_kept``: an earlier retry
    already moved its first record aside).  ``only_retry`` (a retry pass,
    possibly after harness edits) recognizes finished cells by status alone
    and skips every other cell; otherwise a record counts as finished only
    under the same fingerprint.
    """
    status = prev.get("status")
    if only_retry:
        if status not in retry or first_attempt_kept:
            return "skip", None
        return "retry", str(status)
    # A record that is only ``checked`` (``METAL_CAMPAIGN_CHECK_ONLY``) was
    # never timed: the cell runs again.
    if (
        not prev
        or prev.get("fingerprint") != fp
        or status in (None, "running", "checked")
    ):
        return "run", None
    if status not in retry or first_attempt_kept:
        return "skip", None
    return "retry", str(status)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run one phase of one campaign track, a worker process per cell."
    )
    ap.add_argument("--track", choices=sorted(TRACKS), default="t1")
    ap.add_argument("--phase", choices=("tune", "time"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cells")
    ap.add_argument("--kernels")
    ap.add_argument(
        "--cache", type=Path, help="Helion autotune cache (default OUT/helion_cache)"
    )
    ap.add_argument("--effort", default="quick")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--providers", default="helion,mlx,mlx_compile,torch_eager,torch_compile"
    )
    ap.add_argument("--aa", default="")
    ap.add_argument(
        "--aa-cells",
        default="",
        help="cells that get the --aa arms ('guard': the track's guard_aa); default: all",
    )
    ap.add_argument(
        "--shuffle-seed", type=int, help="run the cells in a seeded random order"
    )
    ap.add_argument(
        "--extra-cells",
        default="",
        help="supplementary cells appended to the suite's (t1 KERNEL:@P=V,...), ';'-separated",
    )
    ap.add_argument(
        "--no-suite-cells", action="store_true", help="run only --extra-cells"
    )
    ap.add_argument("--cap-s", type=float, default=1800)
    ap.add_argument("--mem-floor", type=float, default=12.0)
    ap.add_argument("--mem-start", type=float, default=55.0)
    ap.add_argument("--mem-wait-s", type=float, default=600)
    ap.add_argument(
        "--no-skip", action="store_true", help="run the track's skip_memory cells too"
    )
    ap.add_argument(
        "--only-retry",
        action="store_true",
        help="run only cells whose record has a --retry status (any fingerprint); skip the rest",
    )
    ap.add_argument(
        "--retry",
        default="",
        help="statuses whose finished cells run once more (the first record moves to PHASE/attempts/)",
    )
    return ap.parse_args(argv)


def cell_list(args: argparse.Namespace, track: Track) -> list[str]:
    if args.no_suite_cells:
        cells = []
    elif args.cells:
        cells = args.cells.split(",")
    else:
        cells = track.default_cells(args.kernels)
    cells += [c for c in args.extra_cells.split(";") if c]
    if args.shuffle_seed is not None:
        random.Random(args.shuffle_seed).shuffle(cells)
    return cells


def main(argv: list[str] | None = None) -> None:
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, _kill_worker_and_exit)
    args = parse_args(argv)
    mode = os.environ.get("METAL_CAMPAIGN_SPINNER_MODE", "dual")
    if mode not in ("hold", "handoff", "dual"):
        raise SystemExit(f"METAL_CAMPAIGN_SPINNER_MODE={mode!r}: hold, handoff or dual")
    track = TRACKS[args.track]
    out = args.out.resolve()
    cache = (args.cache or out / "helion_cache").resolve()
    (out / args.phase).mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    # One supervisor per track directory, held until this process exits
    # (also when whatever started it was killed).
    _LOCK.append(open(out / "supervisor.lock", "a"))
    try:
        fcntl.flock(_LOCK[0], fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"REFUSED: another supervisor is writing {out}") from None
    source = source_state()
    fp = fingerprint(args, track, source)
    cells = cell_list(args, track)
    aa_cells = None
    if args.aa_cells == "guard":
        aa_cells = set(track.guard_aa)
    elif args.aa_cells:
        aa_cells = set(args.aa_cells.split(","))
    env = dict(os.environ)
    # The time phase replays the tune phase's configs: settings that skip or
    # force the cache would let it search instead.
    for name in ("HELION_BACKEND", "HELION_SKIP_CACHE", "HELION_FORCE_AUTOTUNE"):
        env.pop(name, None)
    env.update(
        HELION_CACHE_DIR=str(cache),
        HELION_AUTOTUNE_EFFORT=args.effort,
        HELION_AUTOTUNE_RANDOM_SEED=str(args.seed),
        PYTORCH_ENABLE_MPS_FALLBACK="0",
        PYTHONPATH=str(REPO_ROOT),
        METAL_CAMPAIGN_PROVIDERS=args.providers,
        METAL_CAMPAIGN_AA=args.aa,
        METAL_CAMPAIGN_SOURCE=source,
        PYTHONUNBUFFERED="1",
    )
    event(
        out,
        kind="start",
        suite=track.name,
        phase=args.phase,
        cells=len(cells),
        fingerprint=fp,
    )
    retry = {x for x in args.retry.split(",") if x}
    attempts = out / args.phase / "attempts"
    for cell in cells:
        name = cell.replace(":", "__").replace("/", "_")
        dest = out / args.phase / f"{name}.json"
        first = attempts / f"{name}.1.json"
        action, previous = plan_cell(
            previous_record(dest), fp, retry, args.only_retry, first.exists()
        )
        if action == "skip":
            continue
        if action == "retry":
            attempts.mkdir(parents=True, exist_ok=True)
            os.replace(dest, first)
            event(out, kind="retry", cell=cell, phase=args.phase, previous=previous)
        if cell in track.skip_memory and not args.no_skip:
            dest.write_text(
                json.dumps(
                    {
                        "cell": cell,
                        "phase": args.phase,
                        "status": "skipped_memory",
                        "reason": track.skip_memory[cell],
                        "fingerprint": fp,
                    },
                    indent=1,
                )
            )
            event(out, kind="skip", cell=cell, reason="skipped_memory")
            continue
        waited = 0.0
        while (free := memory_free_pct()) is not None and free < args.mem_start:
            if waited >= args.mem_wait_s:
                break
            time.sleep(10)
            waited += 10
        free = memory_free_pct()
        event(
            out,
            kind="cell_start",
            cell=cell,
            phase=args.phase,
            free_pct=free,
            mem_wait_s=waited,
        )
        if free is not None and free < args.mem_start:
            dest.write_text(
                json.dumps(
                    {
                        "cell": cell,
                        "phase": args.phase,
                        "status": "skipped_memory",
                        "reason": f"free memory {free}% < {args.mem_start}% at start",
                        "fingerprint": fp,
                    },
                    indent=1,
                )
            )
            continue
        env["METAL_CAMPAIGN_AA"] = (
            args.aa if aa_cells is None or cell in aa_cells else ""
        )
        env["METAL_CAMPAIGN_DEADLINE"] = str(time.time() + args.cap_s - 120)
        cmd = [
            sys.executable,
            "-m",
            "benchmarks.metal.campaign.worker",
            track.name,
            args.phase,
            cell,
            str(dest),
        ]
        log_path = out / "logs" / f"{args.phase}_{name}.log"
        log_start = log_path.stat().st_size if log_path.exists() else 0
        # The previous record (another fingerprint, or left `running`) is
        # obsolete; a worker that dies before writing must not inherit it.
        dest.unlink(missing_ok=True)
        rc, reason, wall, min_free = run_worker(
            cmd, env, log_path, args.cap_s, args.mem_floor
        )
        try:
            rec = json.loads(dest.read_text())
        except Exception:
            rec = {"cell": cell, "phase": args.phase}
        # A worker that died early may have left a record without its cell.
        rec.setdefault("cell", cell)
        rec.setdefault("phase", args.phase)
        if reason or rc != 0 or rec.get("status") in (None, "running"):
            rec["status"] = reason or (
                "crash" if rc != 0 else rec.get("status", "crash")
            )
            rec["returncode"] = rc
            # Why, for the report: the worker's last words (a traceback's
            # last line), unless the worker recorded an error itself.
            if not rec.get("error"):
                rec["error"] = last_line(log_path, log_start)
        rec.update(fingerprint=fp, worker_wall_s=wall, min_free_pct=min_free)
        if previous is not None:
            rec.update(attempt=2, previous_status=previous)
        tmp = dest.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, indent=1, default=str))
        os.replace(tmp, dest)
        event(
            out,
            kind="cell_end",
            cell=cell,
            phase=args.phase,
            status=rec["status"],
            wall_s=round(wall, 1),
            min_free_pct=min_free,
        )
    event(out, kind="end", suite=track.name, phase=args.phase)


if __name__ == "__main__":
    main()
