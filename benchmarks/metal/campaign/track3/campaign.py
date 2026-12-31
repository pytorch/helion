"""Track 3's driver: every pinned point in a fresh process, under memory and
disk guards, then the matched-options reruns of the graphs stock cannot
compile correctly at its defaults.

Run from the root of a clean Helion checkout at ``expected_head`` (the tree
is measured as it is committed); ``out`` holds ``manifest.json``,
``settings.json``, ``events.jsonl`` (one line per point and attempt) and
``cases/<id>.<primary|rescue>/`` (``raw.jsonl``, logs, generated code).
Every Helion kernel of the "tuned" arm is autotuned for ``tune_budget_s``
seconds, two generations, seed 73, accuracy check on, in the process's own
cache (``HELION_FORCE_AUTOTUNE``); graphs that stream 3 GiB or more time
the untuned default only.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from typing import IO
from typing import Any
from typing import Callable

from . import common
from .summary import journal
from .summary import write_summary

GIB = 2**30
# The 51 points (id, shape, streamed bytes, eager OOM): another selection
# would not measure what the published numbers measured.
MANIFEST_SHA256 = "099d5bf589402a73475f5de4df939bf647f77a300f5bab69344d9375fa5e8aa9"

DISCOVER = """
import json
from benchmarks.metal.campaign.track3.common import cuda_stream_sizes, points
from benchmarks.metal.campaign.track3.oracle import CASES
p = list(points()); s = cuda_stream_sizes()
print(json.dumps([dict(id=i, shape=h, stream_bytes=s[i, h], eager_oom=i in CASES)
                  for i, h in sorted(p, key=s.__getitem__)]))
"""
DIRECT_STOCK = {"sum_81b4fd73f8d1", "sum_6119d597d188", "sum_49dda4f7b564"}
# Stock miscompiles the fused BatchNorm running-stat update (57-87% of the
# updated running mean wrong at caps 4-64, the same on every run) above this cap.
MUTATION = {"max_fusion_size": 2}
RESCUES: dict[str, dict[str, Any]] = {
    "pointwise_238e96847398": {"max_fusion_size": 16, "epilogue_fusion": False},
    "var_mean_var_mean_mean_0efb69a14422": MUTATION,
    "var_mean_var_mean_5cc92f5d49c1": MUTATION,
}
FLOOR = 30  # % of RAM left free after a large case's own footprint
# Known large allocations not covered by CUDA's traffic estimate: input,
# output(s), retained stock output where relevant, and stock scratch. The
# floor plus the entire projected resident footprint must be free.
LARGE_PREFLIGHTS = {
    "sum_49dda4f7b564": (FLOOR, 8 * GIB + 128 * 2**20),
    "sum_6119d597d188": (FLOOR, 11 * GIB),
    "amax_sum_7079889cfc04": (FLOOR, 8 * GIB + 128 * 2**20),
    "sum_4fd6e4019857": (FLOOR, 8 * GIB + 128 * 2**20),
    "sum_b2873b4c9052": (FLOOR, 8 * GIB + 128 * 2**20),
}
DONE_MARKER = ".track3_done"
# Held by the driver and inherited by its points' processes, under the name
# run_metal_campaign.py looks for: while it is held, a second driver and the
# report refuse the directory.
LOCK = "supervisor.lock"
# A point's last events that leave it to the next run: interrupted, not run
# for the wall budget or the disk reserve, or stopped by the wall budget.
RERUN = ("start", "not-run", "disk-stopped", "budget-stopped")


def write_json(path: Path, obj: object) -> None:
    """Replace ``path`` whole, so a stop never leaves half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def repair_journal(path: Path) -> None:
    """End ``path`` with a whole line before more is appended: a last line a
    stop cut short is dropped, a complete one missing its newline gets it."""
    text = path.read_text() if path.exists() else ""
    if not text or text.endswith("\n"):
        return
    head, _, tail = text.rpartition("\n")
    try:
        json.loads(tail)
        text += "\n"
    except json.JSONDecodeError:
        text = head + "\n" if head else ""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def provenance_problem(out: Path, environment: dict[str, Any]) -> str | None:
    """Why the campaign in ``out`` was not measured where ``environment``
    (run_metal_campaign.py's environment.json) says: another commit,
    Python, torch, chip or Mac (or a Mac without an id); None when it was."""
    settings = json.loads((out / "settings.json").read_text())
    have = settings.get("request") or {}
    versions = environment.get("runtime_versions") or {}
    pairs = {
        "commit": (have.get("helion_head"), environment.get("helion_commit")),
        "python": (have.get("python"), versions.get("python")),
        "torch": (have.get("torch"), versions.get("torch")),
        "chip": (settings.get("chip"), (environment.get("machine") or {}).get("chip")),
        "machine": (
            have.get("machine_id"),
            (environment.get("machine") or {}).get("id"),
        ),
    }
    # A Mac without an id is unknown, not the same Mac.
    differ = [
        f"{k} {a} (run: {b})"
        for k, (a, b) in pairs.items()
        if a != b or (k == "machine" and a is None)
    ]
    return f"{out} was measured with another " + ", ".join(differ) if differ else None


def qualified_pair(row: dict[str, Any]) -> bool:
    return (
        row.get("stock", {}).get("status") == "ok"
        and bool(row["stock"].get("us"))
        and any(
            row.get(a, {}).get("status") == "ok" and row[a].get("us")
            for a in ("tuned", "helion")
        )
    )


def manifest_digest(manifest: list[dict[str, Any]]) -> str:
    key = json.dumps(
        [[x["id"], x["shape"], x["stream_bytes"], x["eager_oom"]] for x in manifest],
        separators=(",", ":"),
    )
    return hashlib.sha256(key.encode()).hexdigest()


def git(tree: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(tree), *args], text=True).strip()


def better_benchmark_problem() -> str | None:
    """Why Track 3 cannot run here (no better-benchmark checkout, or one at
    another commit than the graphs were pinned at), or None."""
    root = common.bb_common.BB_ROOT
    if not (root / "repro_harness.py").exists():
        return f"no better-benchmark checkout at {root} (set BETTER_BENCHMARK_ROOT)"
    try:
        head = git(root, "rev-parse", "HEAD")
    except subprocess.CalledProcessError:
        return f"{root} is not a git checkout of better-benchmark"
    if head != common.BETTER_BENCHMARK_COMMIT:
        return (
            f"the better-benchmark checkout {root} is at {head}, "
            f"not {common.BETTER_BENCHMARK_COMMIT}"
        )
    if git(root, "status", "--porcelain", "--untracked-files=no"):
        return f"the better-benchmark checkout {root} has local changes"
    return None


class RequestMismatch(RuntimeError):
    """``out`` holds a campaign of another request."""


def machine_id() -> str | None:
    """The Mac's hardware UUID, hashed as run_metal_campaign.py's
    environment.json records it (``machine.id``), or None."""
    try:
        hw = subprocess.run(
            ["system_profiler", "SPHardwareDataType"], capture_output=True, text=True
        ).stdout
    except OSError:  # not a Mac
        return None
    match = re.search(r"Hardware UUID:\s*(\S+)", hw)
    return hashlib.sha256(match[1].encode()).hexdigest()[:12] if match else None


def request(
    head: str, tree: Path, ids: list[str] | None, tune_budget_s: int, warmup_s: float
) -> dict[str, Any]:
    """What a campaign directory measures: the commit and tree, the points,
    the settings that change how a point is measured, the Python and torch
    that run it and the Mac (``machine_id``).  A resumption or a rerun of a
    finished directory must ask for the same."""
    return {
        "helion_head": head,
        "helion_tree": str(tree),
        "ids": sorted(ids) if ids is not None else None,
        "tune_budget_s": tune_budget_s,
        "warmup_s": warmup_s,
        "python": platform.python_version(),
        "torch": importlib.metadata.version("torch"),
        "machine_id": machine_id(),
    }


def check_request(out: Path, wanted: dict[str, Any]) -> None:
    """Raise ``RequestMismatch`` unless ``out``'s campaign asked for ``wanted``
    on a Mac known by its id."""
    have = json.loads((out / "settings.json").read_text()).get("request")
    if wanted.get("machine_id") is None:
        raise RequestMismatch(f"no machine id to resume {out} by")
    if have != wanted:
        raise RequestMismatch(
            f"{out} holds a campaign of {have}, not {wanted}; move it away to measure again"
        )


def campaign(
    out: Path,
    *,
    expected_head: str,
    resume: bool = False,
    budget_s: int = 9000,
    tune_budget_s: int = 6,
    disk_reserve_gib: int = 3,
    warmup_s: float = 1.0,
    ids: list[str] | None = None,
    pass_fds: tuple[int, ...] = (),
) -> int:
    """One campaign (or its resumption) in ``out``; returns the number of
    primary result rows.  ``ids`` limits it to those points (smoke runs)."""
    assert 0 < budget_s <= 10800 and disk_reserve_gib >= 0 and 0 < tune_budget_s <= 10
    tree = Path.cwd().resolve()
    head = git(tree, "rev-parse", "HEAD")
    assert head == expected_head, f"{tree} is at {head}, not {expected_head}"
    assert not git(tree, "status", "--porcelain"), f"{tree} has local changes"
    problem = better_benchmark_problem()
    assert problem is None, problem
    bb_root = common.bb_common.bb_path(common.BETTER_BENCHMARK_COMMIT)
    bb_head = git(bb_root, "rev-parse", "HEAD")
    ram = common.ram_bytes()
    deadline = time.monotonic() + budget_s
    base = dict(
        os.environ,
        PYTHONPATH=str(tree),
        HELION_BACKEND="metal",
        PYTORCH_ENABLE_MPS_FALLBACK="0",
        TORCHINDUCTOR_COMPILE_THREADS="1",
        METAL_CAMPAIGN_T3_RECORD_FAILED_TIMINGS="1",
        METAL_CAMPAIGN_T3_SHARED_OPTIONS="{}",
        METAL_CAMPAIGN_T3_WARMUP_S=str(warmup_s),
        HELION_FORCE_AUTOTUNE="1",
        HELION_AUTOTUNE_ACCURACY_CHECK="1",
        HELION_AUTOTUNE_BUDGET_SECONDS=str(tune_budget_s),
        HELION_AUTOTUNE_MAX_GENERATIONS="2",
        HELION_AUTOTUNE_RANDOM_SEED="73",
        HELION_AUTOTUNE_PROGRESS_BAR="0",
    )
    for k in (
        "PYTORCH_MPS_FAST_MATH",
        "HELION_METAL_FAST_MATH",
        "HELION_AUTOTUNE_EFFORT",
    ):
        base.pop(k, None)
    out = out.resolve()
    wanted = request(head, tree, ids, tune_budget_s, warmup_s)
    finished: set[tuple[str, str]] = set()
    if resume:
        # The same request; a point whose last event is its start was
        # interrupted: set its partial output aside, rerun it.
        check_request(out, wanted)
        settings = json.loads((out / "settings.json").read_text())
        manifest = json.loads((out / "manifest.json").read_text())
        events = out / "events.jsonl"
        repair_journal(events)
        last = {(e["id"], e["tag"]): e for e in journal(events)}
        finished = {key for key, e in last.items() if e["action"] not in RERUN}
        for (i, tag), e in last.items():
            d = out / "cases" / f"{i}.{tag}"
            if e["action"] == "start" and d.exists():
                d.rename(d.with_name(f"{d.name}.interrupted-{int(time.time())}"))
        settings.setdefault("resumed", []).append(
            {
                "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "finished_primaries": sum(tag == "primary" for _, tag in finished),
                "max_seconds": budget_s,
                "disk_reserve_gib": disk_reserve_gib,
            }
        )
        write_json(out / "settings.json", settings)
    else:
        manifest = json.loads(
            subprocess.check_output(
                [sys.executable, "-B", "-c", DISCOVER],
                cwd=tree,
                env=base,
                text=True,
                timeout=300,
            )
        )
        assert len(manifest) == len({x["id"] for x in manifest}) == 51
        assert manifest_digest(manifest) == MANIFEST_SHA256, (
            "the 51 pinned points (benchmarks/cute/better_benchmark/"
            "inductor_pretuned, selection.json) differ from the published ones"
        )
        unknown = set(ids or ()) - {x["id"] for x in manifest}
        assert not unknown, f"not pinned points: {sorted(unknown)}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "cases").mkdir()
        write_json(out / "manifest.json", manifest)
        settings = {
            "request": wanted,
            "helion_head": head,
            "helion_tree": str(tree),
            "chip": subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip(),
            "better_benchmark_head": bb_head,
            "max_seconds": budget_s,
            "tuner": {
                "budget_s": tune_budget_s,
                "generations": 2,
                "seed": 73,
                "accuracy_check": True,
            },
            "warmup_s": warmup_s,
            "stock_precision_emulation": True,
            "memory": {
                "small": [0.35, 0.30, 40],
                "medium": [0.50, 0.42, 45],
                "large": [0.50, 0.42, FLOOR],
                "eager_oom": [0.50, 0.42, FLOOR],
                "extra_case_preflight": LARGE_PREFLIGHTS,
            },
            "disk_reserve_gib": disk_reserve_gib,
            "fresh_process_per_point": True,
            "stock_environment": "unmodified installed wheel",
            "ids": ids,
        }
        write_json(out / "settings.json", settings)
    selected = [x for x in manifest if ids is None or x["id"] in ids]
    done = {}
    for i, tag in finished:
        rows = journal(out / "cases" / f"{i}.{tag}" / "raw.jsonl")
        if rows and tag == "primary":
            done[i] = rows[0]

    def run_point(
        point: dict[str, Any], emit: Callable[..., None], *, rescue: bool = False
    ) -> None:
        i = point["id"]
        size = point["stream_bytes"] / GIB
        tag = "rescue" if rescue else "primary"
        d = out / "cases" / f"{i}.{tag}"
        if d.exists():
            # Left by a run stopped before it logged the point's start.
            d.rename(d.with_name(f"{d.name}.orphan-{int(time.time())}"))
        d.mkdir()
        env = dict(
            base,
            TORCHINDUCTOR_CACHE_DIR=str(out / "inductor-cache"),
            HELION_CACHE_DIR=str(out / "helion-cache"),
        )
        if rescue:
            env["METAL_CAMPAIGN_T3_SHARED_OPTIONS"] = json.dumps(
                RESCUES[i], sort_keys=True
            )
        # Start guards leave at least ~30% of RAM free after a case's own footprint.
        high, low, guard = (0.35, 0.30, 40) if size < 1 else (0.50, 0.42, 45)
        env.update(
            PYTORCH_MPS_HIGH_WATERMARK_RATIO=str(high),
            PYTORCH_MPS_LOW_WATERMARK_RATIO=str(low),
        )
        if point["eager_oom"] or i in DIRECT_STOCK:
            protocol = "stock-no-eager-guarded"
            module = "large"
            args = ["--id", i, "--out", str(d), "--min-free", str(FLOOR)]
            reason = "skip quick: known unsafe clone footprint at this size"
        else:
            protocol = "eager"
            module = "bench"
            impls = ["stock", "helion", "tuned"] if size < 3 else ["stock", "helion"]
            reason = (
                None if size < 3 else "skip quick: protect large eager-reference path"
            )
            if i in LARGE_PREFLIGHTS:
                guard = FLOOR  # the whole-case preflight reserved the footprint
            args = [
                "--match",
                f"^{i}$",
                "--results",
                str(d),
                "--min-memory-free",
                str(guard),
                "--repeats",
                "6",
                "--impls",
                *impls,
            ]
        cmd = [
            sys.executable,
            "-B",
            "-m",
            f"benchmarks.metal.campaign.track3.{module}",
            *args,
        ]
        cap = 300
        free_disk = shutil.disk_usage(out).free
        if free_disk < disk_reserve_gib * GIB:
            emit(
                point,
                tag=tag,
                action="disk-stopped",
                reason="below scratch reserve",
                free_disk_bytes=free_disk,
                protocol=protocol,
            )
            return
        if i in LARGE_PREFLIGHTS:
            floor, resident = LARGE_PREFLIGHTS[i]
            need = floor + math.ceil(100 * resident / ram)
            free = common.memory_free_percent()
            if free < need:
                emit(
                    point,
                    tag=tag,
                    action="memory-stopped",
                    reason=f"whole-case preflight: {free}% free; {need}% required",
                    protocol=protocol,
                )
                print(
                    f"{tag} {i} {point['shape']}: guard stopped at {free}% free (need {need}%)",
                    flush=True,
                )
                return
        now = time.monotonic()
        remaining = deadline - now
        if remaining < 10:
            emit(
                point,
                tag=tag,
                action="not-run",
                reason="wall budget",
                protocol=protocol,
            )
            return
        emit(point, tag=tag, action="start", protocol=protocol, quick_note=reason)
        print(f"{tag} {i} {point['shape']} {size:.3f} GiB {protocol}", flush=True)
        status, rc = "finished", None
        limit = 900 if rescue else cap
        with (
            (d / "stdout.log").open("w") as stdout,
            (d / "stderr.log").open("w") as stderr,
        ):
            try:
                rc = subprocess.run(
                    cmd,
                    cwd=tree,
                    env=env,
                    stdout=stdout,
                    stderr=stderr,
                    timeout=min(remaining - 3, limit),
                    check=False,
                    pass_fds=pass_fds,
                ).returncode
                if rc:
                    status = "process-error"
            except subprocess.TimeoutExpired:
                # Cut off by the campaign's wall budget, not its own cap: the
                # next run measures it again.
                status = "timed-out" if remaining - 3 >= limit else "budget-stopped"
        rows = journal(d / "raw.jsonl")
        assert len(rows) <= 1 and all(
            x["id"] == i and x["shape"] == point["shape"] for x in rows
        )
        rec = rows[0] if rows else None
        if rec is None and status == "process-error":
            txt = (d / "stdout.log").read_text() + (d / "stderr.log").read_text()
            if "system-wide memory free" in txt or "unified-memory guard" in txt:
                status = "memory-stopped"
        if rec is not None and not rescue:
            done[i] = rec
        elapsed = round(time.monotonic() - now, 2)
        emit(
            point,
            tag=tag,
            action=status,
            protocol=protocol,
            returncode=rc,
            elapsed_s=elapsed,
            raw_path=str((d / "raw.jsonl").relative_to(out))
            if rec is not None
            else None,
            quick_note=reason,
        )
        if rec is not None:
            print(
                " ",
                *[
                    f"{n}={rec[n].get('status')}:{rec[n].get('us', '-')}"
                    for n in ("stock", "helion", "tuned")
                    if n in rec
                ],
                flush=True,
            )
        else:
            print(" ", status, flush=True)

    with (out / "events.jsonl").open("a", buffering=1) as log:

        def emit(point: dict[str, Any], **kw: object) -> None:
            log.write(json.dumps({**point, **kw}, sort_keys=True) + "\n")

        for point in selected:
            if (point["id"], "primary") not in finished:
                run_point(point, emit)
        for point in selected:
            i = point["id"]
            if (
                i in RESCUES
                and (i, "rescue") not in finished
                and (i not in done or not qualified_pair(done[i]))
            ):
                run_point(point, emit, rescue=True)
    print(
        f"Primary result rows: {len(done)}/{len(selected)} | results: {out}", flush=True
    )
    return len(done)


def left_over(out: Path, ids: list[str] | None) -> list[str]:
    """The points (of ``ids``) a later run still has to measure: a primary
    with no event yet or a last event in ``RERUN``, or a rescue that is
    still due (its primary did not qualify) and has no final event."""
    manifest = json.loads((out / "manifest.json").read_text())
    last: dict[tuple[str, str], str] = {}
    for e in journal(out / "events.jsonl"):
        last[e["id"], e["tag"]] = e["action"]
    left = []
    for x in manifest:
        i = x["id"]
        if ids is not None and i not in ids:
            continue
        if last.get((i, "primary"), "start") in RERUN:
            left.append(i)
        elif i in RESCUES and last.get((i, "rescue"), "start") in RERUN:
            rows = journal(out / "cases" / f"{i}.primary" / "raw.jsonl")
            if not (rows and qualified_pair(rows[0])):
                left.append(i)
    return left


def take_lock(out: Path) -> IO[str] | None:
    """``out``'s driver lock (``LOCK``, creating ``out``), or None when
    another driver holds it."""
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / LOCK).open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    if os.fstat(lock.fileno()).st_ino != os.stat(out / LOCK).st_ino:
        lock.close()  # the file was replaced between open and flock
        return None
    return lock


def run(
    out: Path,
    *,
    expected_head: str,
    budget_s: int = 9000,
    tune_budget_s: int = 6,
    disk_reserve_gib: int = 3,
    warmup_s: float = 1.0,
    ids: list[str] | None = None,
) -> int:
    """The campaign in ``out``, resumable, then its summary: a finished
    campaign (its done marker) of the same request is left as it is, an
    interrupted one (``settings.json``) resumes, any other existing ``out``
    is moved aside; a directory of another request, or one another driver
    still writes, is refused (2).
    Returns 0 once the campaign and its summary are complete."""
    unknown = sorted(set(ids or ()) - {i for i, _ in common.points()})
    if unknown:
        print(f"track3: REFUSED: not pinned points: {unknown}", flush=True)
        return 2
    lock = take_lock(out)
    if lock is None:
        print(f"track3: REFUSED: another driver is still writing {out}", flush=True)
        return 2
    try:
        resume = (out / "settings.json").exists()
        if resume:
            wanted = request(
                expected_head, Path.cwd().resolve(), ids, tune_budget_s, warmup_s
            )
            try:
                check_request(out, wanted)
            except RequestMismatch as exc:
                print(f"track3: REFUSED: {exc}", flush=True)
                return 2
        if (out / DONE_MARKER).exists():
            print(
                f"track3 finished in an earlier run ({out / DONE_MARKER})", flush=True
            )
            return 0
        rest = [p for p in out.iterdir() if p.name != LOCK]
        if not resume and rest:
            # Its contents, not the directory: the lock file stays in place.
            aside = out.with_name(
                f"{out.name}.incomplete-{time.strftime('%Y%m%d-%H%M%S')}"
            )
            aside.mkdir()
            for p in rest:
                p.rename(aside / p.name)
        try:
            campaign(
                out,
                expected_head=expected_head,
                resume=resume,
                budget_s=budget_s,
                tune_budget_s=tune_budget_s,
                disk_reserve_gib=disk_reserve_gib,
                warmup_s=warmup_s,
                ids=ids,
                pass_fds=(lock.fileno(),),
            )
            rc = 0
        except Exception:
            traceback.print_exc()
            rc = 1
        if (out / "settings.json").exists():
            write_summary(out)
            if rc == 0 and not left_over(out, ids):
                (out / DONE_MARKER).write_text(
                    time.strftime("%Y-%m-%d %H:%M:%S") + "\n"
                )
        return rc
    finally:
        lock.close()
