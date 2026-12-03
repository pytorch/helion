"""Megakernel timelines (the ``megakernel_timeline`` setting, or
``HELION_LOGS=timeline``): the buffers the launcher hands megakernels, written
out as text at exit (or on ``write()``), read back and drawn.

    python -m helion.runtime.timeline plot <timeline.txt> [-o out.png] [--launch N]
        [--view both|overlap|sm|parts] [--workers W,W,...]

A timeline file has a header, a per-root summary over the kept launches and
then each launch's records, in microseconds from the launch's first worker
entry on its rank (%globaltimer is per GPU, so ranks are not aligned)::

    launch <epoch> <first entry, ns>
    worker <worker> <sm> <entry> <exit>
    task <root> <task> <worker> <start> <ready> <end>

``ready`` is when the task's last task-level wait ended (its start when it
had none): ``end - ready`` is work, and ``ready - start`` (the summary's
``wait``) is the waiting plus any of the task's work placed ahead of that
wait (a scoped wait sits right before the first statement that needs it, an
in-band poll right before its read).
What a root waits for ahead of its task loop (root barriers, hoisted waits, a
dry pass) is in no task's window; the summary's ``idle``, the time since the
worker's previous task ended (or it entered) when a task starts, shows it.
Tasks are numbered as their root schedules them.  Under a ring kernel the
stamps are the compute partition's.  Stamps cost time themselves and quantize
to the GPU's global-timer step (in the header), so compare times within one
timeline rather than against unstamped runs.

With ``megakernel_timeline_steps`` (``HELION_TIMELINE_STEPS=K``) a ring
kernel's partitions stamp too, and each launch adds (``-`` for a word not
stamped; root -1 is a worker's record before its first task, numbered by
worker)::

    part <root> <task> <taken> <posted> <gwait0> <gwait1> <commit> <acc>
        <drained> <released> <waited>
    step <root> <task> <channel> <k> <ready0> <issue0> <ready1> <issue1>
        <full> <ascale> <bscale> <mma>

``taken`` / ``posted``: the body's ``task_take`` and the claimer's
``task_put`` of the task's ticket returned (the put once the next ticket's
slot was free too); ``gwait<g>``: producer g's last kept readiness wait before
the task's steps ended; ``commit``: the MMA partition's ``acc_commit`` issued;
``acc``: the body's ``acc_take`` returned; ``drained`` / ``released`` /
``waited``: after the task (until the worker's next one starts, so the gap
before it), the body's last release sync (TMA-store drain, publication sync)
done, release atomic issued and wait spin ended.  Step k of a task's channel
(0: the MMA partition's steps, 1: the body's; its first K): producer g
reached it (``ready<g>``) and its first put returned, the slot free and the
TMA issued (``issue<g>``); the consumer's full wait ended; a scaled dot put
its A and B block scales; the dot issued.  The header names K and the ring
depth, and a partition summary follows the root summary.

A launch's records go to the section of its epoch, which the kernel's launch
state counts.  A single-process kernel keeps that state per stream: a CUDA
graph whose capture first allocated it (no launch on the capturing stream
before) zeroes it on every replay, so only its last replay is kept; launch
once on that stream before capturing to keep the last 16 replays.  A kernel
in a process group keeps one state per process, which must exist before
capture, so its graph replays are always kept.
"""

from __future__ import annotations

import argparse
import atexit
import collections
import dataclasses
import functools
import itertools
import logging
import math
import os
import pathlib
import statistics
from typing import TYPE_CHECKING

import torch

from .._compiler.cross_loop_timeline import CHANNELS
from .._compiler.cross_loop_timeline import EPOCHS
from .._compiler.cross_loop_timeline import PART_NAMES
from .._compiler.cross_loop_timeline import STEP_NAMES
from .._compiler.cross_loop_timeline import STEP_WORDS
from .._compiler.cross_loop_timeline import TASK_WORDS
from .._compiler.cross_loop_timeline import WORKER_WORDS
from .._compiler.cross_loop_timeline import TimelineMeta
from .._compiler.cross_loop_timeline import record_words

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from matplotlib.axes import Axes  # pyrefly: ignore [missing-import]

# data_ptr -> (buffer, metadata from the compiler, rank, file name part)
_buffers: dict[int, tuple[torch.Tensor, TimelineMeta, int, str]] = {}


@dataclasses.dataclass
class Task:
    root: int
    task: int
    worker: int
    start: float
    ready: float
    end: float


@dataclasses.dataclass
class Part:
    """A task's partition record (root -1: a worker's, before its first task;
    ``task`` the worker): ``PART_NAMES`` words, None where not stamped."""

    root: int
    task: int
    words: tuple[float | None, ...]

    def __getitem__(self, name: str) -> float | None:
        return self.words[PART_NAMES.index(name)]


@dataclasses.dataclass
class Step:
    """Step ``step`` of a task's ``channel``: ``STEP_NAMES`` words."""

    root: int
    task: int
    channel: int
    step: int
    words: tuple[float | None, ...]

    def __getitem__(self, name: str) -> float | None:
        return self.words[STEP_NAMES.index(name)]


@dataclasses.dataclass
class Launch:
    epoch: int
    origin_ns: int
    # worker -> (sm, entry, exit)
    workers: dict[int, tuple[int, float, float]]
    tasks: list[Task]
    parts: list[Part] = dataclasses.field(default_factory=list)
    steps: list[Step] = dataclasses.field(default_factory=list)

    @property
    def span(self) -> float:
        return max(end for _sm, _start, end in self.workers.values())


@dataclasses.dataclass
class Timeline:
    kernel: str
    rank: int
    workers: int
    dispatch: str
    launches_total: int
    timer_step_ns: int
    # root -> (task count, name)
    roots: dict[int, tuple[int, str]]
    launches: list[Launch]
    # Partition records: the steps a channel keeps (0: none) and the ring depth.
    steps: int = 0
    depth: int = 0


@functools.cache
def _write_at_exit() -> None:
    atexit.register(write)


def register(buffer: torch.Tensor, meta: TimelineMeta) -> None:
    """Keep a megakernel's timeline buffer to write out, named by this process's
    rank (read now: the process group may be gone at exit), or outside a
    process group by its device and pid (processes that each see one GPU all
    see it as device 0).  Buffers stay for the process's life, so a kernel
    dropped before the exit is written too."""
    _write_at_exit()
    if buffer.data_ptr() not in _buffers:
        distributed = (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        )
        rank = torch.distributed.get_rank() if distributed else 0
        where = (
            f"rank{rank}"
            if distributed
            else f"{buffer.device.type}{buffer.device.index}.pid{os.getpid()}"
        )
        _buffers[buffer.data_ptr()] = (buffer, meta, rank, where)


def write() -> list[str]:
    """Write every megakernel timeline of this process; returns the paths."""
    seen: collections.Counter[str] = collections.Counter()
    paths = []
    for buffer, meta, rank, where in _buffers.values():
        stem = f"{meta['prefix']}.{meta['kernel']}"
        path = f"{stem}.{seen[stem]}.{where}.txt"
        seen[stem] += 1
        torch.cuda.synchronize(buffer.device)
        timeline = decode(buffer.cpu(), meta, rank)
        if timeline.launches:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            pathlib.Path(path).write_text(format_timeline(timeline))
            paths.append(path)
    if paths:
        log.info("megakernel timelines: %s", " ".join(paths))
    return paths


def decode(words: torch.Tensor, meta: TimelineMeta, rank: int = 0) -> Timeline:
    """The complete launches a timeline buffer holds, oldest first."""
    workers, section = meta["workers"], meta["section"]
    roots = {root: (first, count, name) for root, first, count, name in meta["roots"]}
    launches = []
    total = 0
    for index in range(EPOCHS):
        part = words[index * section : (index + 1) * section]
        header = part[: workers * WORKER_WORDS].view(workers, WORKER_WORDS)
        epochs = header[:, 0] >> 32
        epoch = int(epochs.max())
        total = max(total, epoch)
        # A launch some worker has not entered or not exited (its exit still
        # an older launch's, or none) is torn.
        if (
            epoch == 0
            or bool((epochs != epoch).any())
            or bool((header[:, 2] < header[:, 1]).any())
        ):
            continue
        origin = int(header[:, 1].min())

        def us(ns: int, origin: int = origin) -> float:
            return (ns - origin) / 1000

        launch_workers = {
            worker: (int(word) & 0xFFFFFFFF, us(int(entry)), us(int(leave)))
            for worker, (word, entry, leave) in enumerate(header.tolist())
        }
        tasks = []
        for root, (first, count, _name) in roots.items():
            records = part[first : first + TASK_WORDS * count].view(count, TASK_WORDS)
            for task, (word, start, ready, end) in enumerate(records.tolist()):
                if word >> 32 != epoch:
                    continue
                tasks.append(
                    Task(
                        root,
                        task,
                        (word & 0xFFFFFFFF) - 1,
                        us(start),
                        us(max(ready, start)),
                        us(end),
                    )
                )
        launch = Launch(epoch, origin, launch_workers, tasks)
        if "parts" in meta:
            _decode_parts(launch, part, meta, workers)
        launches.append(launch)
    launches.sort(key=lambda launch: launch.epoch)
    tasks_end = sum(count for _first, count, _name in roots.values()) * TASK_WORDS
    stamps = words.view(EPOCHS, section)[:, workers * WORKER_WORDS :][:, :tasks_end]
    stamps = torch.unique(stamps.reshape(-1, TASK_WORDS)[:, 1:])
    steps = torch.diff(stamps[stamps > 0])
    parts = meta.get("parts")
    return Timeline(
        kernel=meta["kernel"],
        rank=rank,
        workers=workers,
        dispatch=meta["dispatch"],
        launches_total=total,
        timer_step_ns=int(steps.min()) if steps.numel() else 0,
        roots={root: (count, name) for root, (_f, count, name) in roots.items()},
        launches=launches,
        steps=parts["steps"] if parts else 0,
        depth=parts["depth"] if parts else 0,
    )


# Partition words this much older than a launch's first entry are an earlier
# epoch's (a partition reads the clock after its own grid wait, near the body).
_STALE_NS = 1000


def _decode_parts(
    launch: Launch, section: torch.Tensor, meta: TimelineMeta, workers: int
) -> None:
    """``launch``'s partition records (``Launch.parts`` / ``steps``) of its
    tasks and workers, from its ``section``."""
    parts = meta["parts"]
    steps, size = parts["steps"], record_words(parts["steps"])
    owners: list[tuple[int, int]] = []
    present = {(t.root, t.task) for t in launch.tasks}
    for root, _first, count, _name in meta["roots"]:
        owners += [(root, task) for task in range(count)]
    owners += [(-1, worker) for worker in range(workers)]
    records = section[parts["first"] : parts["first"] + len(owners) * size]
    records = records.view(len(owners), size)
    kept = [
        index for index, owner in enumerate(owners) if owner[0] < 0 or owner in present
    ]
    origin = launch.origin_ns
    stale = origin - _STALE_NS
    end = origin + round(launch.span * 1000) + _STALE_NS

    def time(ns: int) -> float | None:
        return (ns - origin) / 1000 if stale <= ns <= end else None

    tail = len(STEP_WORDS)
    for index, row in zip(kept, records[kept].tolist(), strict=True):
        root, task = owners[index]
        head = tuple(map(time, row[: len(PART_NAMES)]))
        if any(v is not None for v in head):
            launch.parts.append(Part(root, task, head))
        for channel in range(CHANNELS):
            for step in range(steps):
                at = len(PART_NAMES) + (channel * steps + step) * tail
                put0, put1, full, dot = row[at : at + tail]
                times = (
                    *_put_times(put0, origin, time),
                    *_put_times(put1, origin, time),
                    *(_dot_times(dot, origin, time) or (time(full), None, None, None)),
                )
                if any(v is not None for v in times):
                    launch.steps.append(Step(root, task, channel, step, times))


def _issued(word: int, origin: int) -> int:
    """A step word's clock (``gluon_ops.stamp_dot``): its low 33 bits, nearest
    ``origin``."""
    span = 1 << 33
    issued = origin - (origin - (word >> 30)) % span
    return issued + span if origin - issued > span // 2 else issued


def _put_times(
    word: int, origin: int, time: Callable[[int], float | None]
) -> tuple[float | None, float | None]:
    """A producer's word (``gluon_ops.stamp_put``) as its ready and issue times
    (None if not this launch's)."""
    issued = _issued(word, origin)
    if word <= 0 or time(issued) is None:
        return None, None
    return time(issued - (word & 0x3FFFFFFF)), time(issued)


def _dot_times(
    word: int, origin: int, time: Callable[[int], float | None]
) -> tuple[float | None, ...] | None:
    """A dot's word (``gluon_ops.stamp_dot``) as its full, A and B scales and
    issue times (None if not this launch's): 8 ns units back from the issue."""
    issued = _issued(word, origin)
    if word <= 0 or time(issued) is None:
        return None
    backs = [(word >> shift) & 1023 for shift in (20, 10, 0)]
    return (
        *(None if back == 1023 else time(issued - 8 * back) for back in backs),
        time(issued),
    )


def _idle(launch: Launch) -> dict[tuple[int, int], float]:
    """Per (root, task): how long its worker had run no task when it started
    (since its previous task ended, or since it entered)."""
    by_worker: dict[int, list[Task]] = collections.defaultdict(list)
    for task in launch.tasks:
        by_worker[task.worker].append(task)
    idle = {}
    for worker, tasks in by_worker.items():
        last = launch.workers[worker][1]
        for task in sorted(tasks, key=lambda t: t.start):
            # A continuation task nests in another: no idle time.
            idle[task.root, task.task] = max(0.0, task.start - last)
            last = max(last, task.end)
    return idle


def _median_max(values: Sequence[float]) -> str:
    if not values:
        return "-"
    return f"{statistics.median(values):.2f}/{max(values):.2f}"


def format_timeline(timeline: Timeline) -> str:
    launches = timeline.launches
    spans = [launch.span for launch in launches]
    lines = [
        "helion megakernel timeline",
        (
            f"kernel {timeline.kernel}  rank {timeline.rank}  workers "
            f"{timeline.workers}  dispatch {timeline.dispatch}"
        ),
        (
            f"launches {len(launches)} kept of {timeline.launches_total}  "
            f"globaltimer step {timeline.timer_step_ns} ns"
            + (
                f"  steps {timeline.steps} depth {timeline.depth}"
                if timeline.steps
                else ""
            )
        ),
        (
            "times in us from each launch's first worker entry; stamping adds "
            "work, so compare times within this timeline"
        ),
        "",
        (
            f"summary: span median {statistics.median(spans):.2f} "
            f"(min {min(spans):.2f}, max {max(spans):.2f})"
        ),
        (
            "  root  tasks  start  end  (medians over launches)  idle med/max  "
            "wait med/max  work med/max  name"
        ),
    ]
    idle = [_idle(launch) for launch in launches]
    for root, (count, name) in timeline.roots.items():
        mine = [[t for t in launch.tasks if t.root == root] for launch in launches]
        starts = [min(t.start for t in tasks) for tasks in mine if tasks]
        ends = [max(t.end for t in tasks) for tasks in mine if tasks]
        idles = [
            gaps[t.root, t.task]
            for tasks, gaps in zip(mine, idle, strict=True)
            for t in tasks
        ]
        waits = [t.ready - t.start for tasks in mine for t in tasks]
        works = [t.end - t.ready for tasks in mine for t in tasks]
        lines.append(
            f"  {root:<4}  {count:<5}  "
            + (
                f"{statistics.median(starts):.2f}  {statistics.median(ends):.2f}"
                if starts
                else "-  -"
            )
            + f"  {_median_max(idles)}  {_median_max(waits)}  {_median_max(works)}"
            f"  {name}"
        )
    lines.append("")
    if timeline.steps:
        lines += [*_parts_summary(timeline), ""]
    for launch in launches:
        lines.append(f"launch {launch.epoch} {launch.origin_ns}")
        lines += [
            f"worker {worker} {sm} {entry:.3f} {leave:.3f}"
            for worker, (sm, entry, leave) in launch.workers.items()
        ]
        lines += [
            f"task {t.root} {t.task} {t.worker} {t.start:.3f} {t.ready:.3f} {t.end:.3f}"
            for t in launch.tasks
        ]
        lines += [f"part {p.root} {p.task} {_words(p.words)}" for p in launch.parts]
        lines += [
            f"step {s.root} {s.task} {s.channel} {s.step} {_words(s.words)}"
            for s in launch.steps
        ]
    return "\n".join(lines) + "\n"


def _words(words: Sequence[float | None]) -> str:
    return " ".join("-" if v is None else f"{v:.3f}" for v in words)


def _times(fields: Sequence[str]) -> tuple[float | None, ...]:
    return tuple(None if f == "-" else float(f) for f in fields)


def _after(launch: Launch) -> dict[tuple[int, int], tuple[float, Part | None]]:
    """Per task: when the task before it on its worker ended (or the worker
    entered) and that task's partition record (or the worker's): the gap its
    after-task words split."""
    records = {(p.root, p.task): p for p in launch.parts}
    by_worker: dict[int, list[Task]] = collections.defaultdict(list)
    for task in launch.tasks:
        by_worker[task.worker].append(task)
    before: dict[tuple[int, int], tuple[float, Part | None]] = {}
    for worker, tasks in by_worker.items():
        last: tuple[float, Part | None] = (
            launch.workers[worker][1],
            records.get((-1, worker)),
        )
        for task in sorted(tasks, key=lambda t: t.start):
            before[task.root, task.task] = last
            if task.end >= last[0]:
                last = (task.end, records.get((task.root, task.task)))
    return before


# The body's gap before a task, split where its stamps fall in it: the previous
# task's last release sync, release atomic and wait spin, then its own take.
_GAP = ("drain", "release", "acquire", "take", "head")


def _gap(start: float, end: float, last: Part | None, task: Part | None) -> list[float]:
    """``_GAP``'s parts of the gap from ``end`` to ``start``."""
    marks = [
        None if last is None else last["drained"],
        None if last is None else last["released"],
        None if last is None else last["waited"],
        None if task is None else task["taken"],
    ]
    points = [end]
    for mark in marks:
        inside = mark is not None and end <= mark <= start
        points.append(max(points[-1], mark) if inside else points[-1])  # pyrefly: ignore [no-matching-overload]
    points.append(start)
    return [b - a for a, b in itertools.pairwise(points)]


def _median_mean(values: Sequence[float]) -> str:
    if not values:
        return "-"
    return f"{statistics.median(values):.2f}/{statistics.fmean(values):.2f}"


def _parts_summary(timeline: Timeline) -> list[str]:
    """Per root: the ring steps' phases (issue -> full seen, full -> block
    scales A and B put -> dot issued, the dot issued -> the producer's put
    ``depth`` steps later where it waited for that slot, the weight producer's
    slot wait), its tasks' claim (put -> take) and accumulator wait, and the
    body's gap before them split at its stamps."""
    phases: dict[int, dict[str, list[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for launch in timeline.launches:
        steps = {(s.root, s.task, s.channel, s.step): s for s in launch.steps}
        for s in launch.steps:
            mine = phases[s.root]
            mine["steps"].append(1)
            issues = [v for v in (s["issue0"], s["issue1"]) if v is not None]
            full, mma = s["full"], s["mma"]
            if issues and full is not None:
                mine["tma"].append(full - max(issues))
            if full is not None and mma is not None:
                mine["cost"].append(mma - full)
                ascale, bscale = s["ascale"], s["bscale"]
                if ascale is not None and bscale is not None:
                    mine["ascale"].append(ascale - full)
                    mine["bscale"].append(bscale - ascale)
                    mine["dot"].append(mma - bscale)
            if s["ready0"] is not None and s["issue0"] is not None:
                mine["slot"].append(s["issue0"] - s["ready0"])
            later = steps.get((s.root, s.task, s.channel, s.step + timeline.depth))
            for g in (0, 1):
                if (
                    later is not None
                    and mma is not None
                    and (ready := later[f"ready{g}"]) is not None
                    and (issue := later[f"issue{g}"]) is not None
                    and ready < mma
                ):
                    mine["free"].append(issue - mma)
                    break
        records = {(p.root, p.task): p for p in launch.parts}
        after = _after(launch)
        for t in launch.tasks:
            mine = phases[t.root]
            record = records.get((t.root, t.task))
            end, last = after[t.root, t.task]
            mine["tasks"].append(1)
            for name, value in zip(_GAP, _gap(t.start, end, last, record), strict=True):
                mine[name].append(value)
            mine["gap"].append(t.start - end)
            if record is not None:
                if record["acc"] is not None:
                    mine["acc"].append(record["acc"] - t.start)
                if record["posted"] is not None and record["taken"] is not None:
                    mine["claim"].append(record["taken"] - record["posted"])
    lines = [
        (
            "partition steps: median/mean us over steps (issue>full: the later "
            "producer's put to the full wait's end; full>mma: the consumer's step "
            "= a-scale + b-scale + dot for a scaled dot; mma>free: the dot to the "
            f"put {timeline.depth} steps later where its producer waited)"
        ),
        (
            "  root  steps  issue>full  full>mma  a-scale  b-scale  dot  mma>free  "
            "slot-wait  name"
        ),
    ]
    for root, (_count, name) in timeline.roots.items():
        mine = phases.get(root)
        if not mine or not mine["steps"]:
            continue
        lines.append(
            f"  {root:<4}  {len(mine['steps']):<5}  "
            + "  ".join(
                _median_mean(mine[key])
                for key in ("tma", "cost", "ascale", "bscale", "dot", "free", "slot")
            )
            + f"  {name}"
        )
    lines += [
        "",
        (
            "partition tasks: median/mean us over tasks (claim: put>take; acc: "
            "start to the accumulator taken; gap: the body's time from its previous "
            "task's end (or entry) to the start = drain + release + acquire + take "
            "+ head)"
        ),
        "  root  tasks  claim  acc  gap  " + "  ".join(_GAP) + "  name",
    ]
    for root, (_count, name) in timeline.roots.items():
        mine = phases.get(root)
        if not mine or not mine["tasks"]:
            continue
        lines.append(
            f"  {root:<4}  {len(mine['tasks']):<5}  "
            + "  ".join(
                _median_mean(mine[key]) for key in ("claim", "acc", "gap", *_GAP)
            )
            + f"  {name}"
        )
    return lines


def load(path: str) -> Timeline:
    """Read a timeline file back."""
    lines = pathlib.Path(path).read_text().splitlines()
    head = lines[1].split()
    counts = lines[2].split()
    timeline = Timeline(
        kernel=head[1],
        rank=int(head[3]),
        workers=int(head[5]),
        dispatch=head[7],
        launches_total=int(counts[4]),
        timer_step_ns=int(counts[7]),
        roots={},
        launches=[],
        steps=int(counts[10]) if len(counts) > 10 else 0,
        depth=int(counts[12]) if len(counts) > 12 else 0,
    )
    summary = lines.index("") + 3
    for line in lines[summary:]:
        if not line:
            break
        root, count, *_columns, name = line.split(maxsplit=7)
        timeline.roots[int(root)] = (int(count), name)
    for line in lines[summary:]:
        kind, *fields = line.split() or [""]
        if kind == "launch":
            timeline.launches.append(Launch(int(fields[0]), int(fields[1]), {}, []))
        elif kind == "worker":
            worker, sm = int(fields[0]), int(fields[1])
            timeline.launches[-1].workers[worker] = (
                sm,
                float(fields[2]),
                float(fields[3]),
            )
        elif kind == "task":
            root, task, worker = (int(x) for x in fields[:3])
            start, ready, end = (float(x) for x in fields[3:])
            timeline.launches[-1].tasks.append(
                Task(root, task, worker, start, ready, end)
            )
        elif kind == "part":
            root, task = int(fields[0]), int(fields[1])
            timeline.launches[-1].parts.append(Part(root, task, _times(fields[2:])))
        elif kind == "step":
            root, task, channel, step = (int(x) for x in fields[:4])
            timeline.launches[-1].steps.append(
                Step(root, task, channel, step, _times(fields[4:]))
            )
    return timeline


# Tableau 20, in the order roots take it; roots past it repeat it hatched.
_COLORS = (
    "#4e79a7",
    "#a0cbe8",
    "#f28e2b",
    "#ffbe7d",
    "#e15759",
    "#ff9d9a",
    "#b07aa1",
    "#d4a6c8",
    "#9d7660",
    "#d7b5a6",
    "#bab0ac",
    "#59a14f",
    "#86bcb6",
    "#f1ce63",
    "#79706e",
    "#8cd17d",
    "#499894",
    "#d37295",
    "#fabfd2",
    "#b6992d",
)
_HATCHES = ("", "//", "\\\\", "xx")
VIEWS = ("both", "overlap", "sm", "parts")


def _style(root: int) -> tuple[str, str]:
    return (
        _COLORS[root % len(_COLORS)],
        _HATCHES[root // len(_COLORS) % len(_HATCHES)],
    )


def _sm_lanes(chosen: Launch) -> tuple[dict[int, int], list[int]]:
    """Each worker's row, and each row's SM: workers resident on an SM together
    take its lanes, one after another one lane."""
    lanes: dict[int, list[float]] = {}  # SM -> each lane's last exit
    lane_of: dict[int, tuple[int, int]] = {}
    for worker, (sm, entry, leave) in sorted(
        chosen.workers.items(), key=lambda item: (item[1][0], item[1][1])
    ):
        ends = lanes.setdefault(sm, [])
        lane = next((i for i, end in enumerate(ends) if end <= entry), len(ends))
        ends[lane : lane + 1] = [leave]
        lane_of[worker] = (sm, lane)
    ordered = sorted(set(lane_of.values()))
    rows = {lane: index for index, lane in enumerate(ordered)}
    return {worker: rows[lane] for worker, lane in lane_of.items()}, [
        sm for sm, _lane in ordered
    ]


def _plot_overlap(ax: Axes, timeline: Timeline, chosen: Launch) -> None:
    """A bar per root: thin from its first task's start to its first task's
    ready time, thick from there to its last task's end."""
    roots = sorted({task.root for task in chosen.tasks})
    for y, root in enumerate(roots):
        tasks = [task for task in chosen.tasks if task.root == root]
        start = min(task.start for task in tasks)
        ready = min(task.ready for task in tasks)
        color, hatch = _style(root)
        ax.broken_barh(
            [(start, ready - start)],
            (y - 0.06, 0.12),
            facecolors=color,
            alpha=0.6,
            linewidth=0,
        )
        ax.broken_barh(
            [(ready, max(task.end for task in tasks) - ready)],
            (y - 0.2, 0.4),
            facecolors=color,
            edgecolor="#fcfcfb",
            linewidth=0.3,
            hatch=hatch,
        )
    ax.set_yticks(range(len(roots)))
    ax.set_yticklabels([timeline.roots[root][1] for root in roots], fontsize=7)
    ax.set_ylim(len(roots) - 0.5, -0.5)
    ax.set_title("Root windows · thin: waiting, thick: working", loc="left", fontsize=9)


def _sm_ticks(row_sm: list[int]) -> list[int]:
    """The rows to label, about 20: each SM's first lane, for the first SM and
    every SM a multiple of a power-of-two step, and the last SM unless it would
    crowd the label before it."""
    step = 1 << max(0, round(math.log2(max(1, len(set(row_sm))) / 20)))
    firsts = [
        index
        for index, sm in enumerate(row_sm)
        if index == 0 or row_sm[index - 1] != sm
    ]
    ticks = [firsts[0]]
    ticks += [index for index in firsts[1:] if row_sm[index] % step == 0]
    # The last SM too, unless it would crowd the label before it.
    if row_sm[firsts[-1]] - row_sm[ticks[-1]] >= step / 2:
        ticks.append(firsts[-1])
    return ticks


def _plot_sm(ax: Axes, chosen: Launch) -> None:
    """A row per SM lane, a bar per task: pale while it waits, solid while it
    works."""
    row, row_sm = _sm_lanes(chosen)
    for task in chosen.tasks:
        color, hatch = _style(task.root)
        y = row[task.worker]
        ax.broken_barh(
            [(task.start, task.ready - task.start)],
            (y - 0.08, 0.16),
            facecolors=color,
            alpha=0.6,
            linewidth=0,
        )
        ax.broken_barh(
            [(task.ready, task.end - task.ready)],
            (y - 0.35, 0.7),
            facecolors=color,
            edgecolor="#fcfcfb",
            linewidth=0.2,
            hatch=hatch,
        )
    ticks = _sm_ticks(row_sm)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"SM {row_sm[index]}" for index in ticks], fontsize=7)
    ax.set_ylim(len(row_sm) - 0.5, -0.5)
    ax.set_title(
        "Physical SM lanes · concurrent tasks on one SM are stacked · "
        "thin: waiting, thick: working",
        loc="left",
        fontsize=9,
    )


# The partition lanes of a worker (``plot``'s parts view), top to bottom.
_LANES = ("body", "mma", "producer0", "producer1")
# The derived step times the parts view plots, with their markers.
_DERIVED = (
    ("issue>full", "#4e79a7", "o"),
    ("full>mma", "#f28e2b", "s"),
    ("mma>free", "#59a14f", "^"),
)


def _step_workers(chosen: Launch) -> dict[tuple[int, int], int]:
    return {(t.root, t.task): t.worker for t in chosen.tasks}


def _parts_workers(chosen: Launch, workers: Sequence[int] | None) -> list[int]:
    """``workers``, else up to eight workers with ring steps, evenly spread."""
    if workers:
        return list(workers)
    owner = _step_workers(chosen)
    stepped = sorted({owner[s.root, s.task] for s in chosen.steps if s.root >= 0})
    stepped = stepped or sorted(chosen.workers)
    pick = max(1, len(stepped) // 8)
    return stepped[::pick][:8]


def _plot_parts(ax: Axes, chosen: Launch, workers: list[int]) -> None:
    """Per worker, a lane per partition: the body's tasks (pale waiting, solid
    working; ticks where it took the ticket, took the accumulator and, after a
    task, drained, released and passed a wait), the MMA partition's steps (full
    wait ended -> dot issued) and each producer's (reached the step -> its put
    returned)."""
    owner = _step_workers(chosen)
    rows = {
        (worker, lane): index * (len(_LANES) + 1) + offset
        for index, worker in enumerate(workers)
        for offset, lane in enumerate(_LANES)
    }
    for task in chosen.tasks:
        if (row := rows.get((task.worker, "body"))) is None:
            continue
        color, hatch = _style(task.root)
        ax.broken_barh(
            [(task.start, task.ready - task.start)],
            (row - 0.08, 0.16),
            facecolors=color,
            alpha=0.6,
            linewidth=0,
        )
        ax.broken_barh(
            [(task.ready, task.end - task.ready)],
            (row - 0.35, 0.7),
            facecolors=color,
            edgecolor="#fcfcfb",
            linewidth=0.2,
            hatch=hatch,
        )
    worker_of = {(t.root, t.task): t.worker for t in chosen.tasks}
    for part in chosen.parts:
        worker = part.task if part.root < 0 else worker_of.get((part.root, part.task))
        if (row := rows.get((worker, "body"))) is None:  # pyrefly: ignore [bad-argument-type]
            continue
        marks = [part[n] for n in ("taken", "acc", "drained", "released", "waited")]
        ax.vlines(
            [m for m in marks if m is not None],
            row - 0.45,
            row + 0.45,
            colors="#3a3936",
            linewidth=0.6,
        )
    for step in chosen.steps:
        worker = step.task if step.root < 0 else owner.get((step.root, step.task))
        color, _hatch = _style(step.root)
        spans = [
            ("mma", step["full"], step["mma"]),
            ("producer0", step["ready0"], step["issue0"]),
            ("producer1", step["ready1"], step["issue1"]),
        ]
        for lane, begin, end in spans:
            row = rows.get((worker, lane))  # pyrefly: ignore [bad-argument-type]
            if row is None or begin is None or end is None:
                continue
            ax.broken_barh(
                [(begin, max(end - begin, 0.01))],
                (row - 0.3, 0.6),
                facecolors=color,
                edgecolor="#fcfcfb",
                linewidth=0.2,
            )
    ticks = sorted(rows.values())
    ax.set_yticks(ticks)
    ax.set_yticklabels(
        [f"w{worker} {lane}" for (worker, lane) in sorted(rows, key=rows.get)],  # pyrefly: ignore [bad-argument-type]
        fontsize=6,
    )
    ax.set_ylim(max(ticks) + 0.7, -0.7)
    ax.set_title(
        "Partition lanes · body: tasks (ticks: take, accumulator, after-task "
        "drain / release / wait) · mma: full -> dot issued · producers: reached "
        "-> put returned",
        loc="left",
        fontsize=9,
    )


def _plot_derived(ax: Axes, timeline: Timeline, chosen: Launch) -> None:
    """Each step's issue -> full seen, full -> dot issued and dot -> the put
    ``depth`` steps later (where its producer waited), at the step's issue."""
    steps = {(s.root, s.task, s.channel, s.step): s for s in chosen.steps}
    points: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    for s in chosen.steps:
        issues = [v for v in (s["issue0"], s["issue1"]) if v is not None]
        full, mma = s["full"], s["mma"]
        if issues and full is not None:
            points["issue>full"].append((max(issues), full - max(issues)))
        if full is not None and mma is not None:
            points["full>mma"].append((full, mma - full))
        later = steps.get((s.root, s.task, s.channel, s.step + timeline.depth))
        if later is not None and mma is not None:
            ready, issue = later["ready0"], later["issue0"]
            if ready is not None and issue is not None and ready < mma:
                points["mma>free"].append((mma, issue - mma))
    for name, color, marker in _DERIVED:
        if points[name]:
            xs, ys = zip(*points[name], strict=True)
            ax.scatter(
                xs, ys, s=8, color=color, marker=marker, linewidths=0, label=name
            )
    ax.set_ylabel("us", fontsize=8)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7, frameon=False)
    ax.set_title(
        "Per-step times (us) at the step's issue / full / dot", loc="left", fontsize=9
    )


def plot(
    timeline: Timeline,
    output: str,
    launch: int = -1,
    view: str = "both",
    workers: Sequence[int] | None = None,
) -> None:
    """Draw one launch: ``view`` "overlap" gives each root's window (waiting
    until its first task is ready, then working until its last task ends), "sm"
    a row per SM lane with a bar per task, "both" the two panels on one time
    axis, and "parts" (partition records) a lane per partition of ``workers``
    (default: up to eight with ring steps) above the steps' derived times."""
    # A bare Figure draws without pyplot, leaving the process's backend alone.
    import matplotlib.figure  # pyrefly: ignore [missing-import]
    import matplotlib.patches  # pyrefly: ignore [missing-import]

    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, not {view!r}")
    chosen = timeline.launches[launch]
    roots = len({task.root for task in chosen.tasks})
    window_height = max(1.2, 0.18 * roots)
    lanes = _parts_workers(chosen, workers) if view == "parts" else []
    heights = {
        "overlap": [window_height],
        "sm": [8.0],
        "both": [window_height, max(4.0, 10.4 - window_height)],
        "parts": [max(4.0, 0.5 * len(lanes) * len(_LANES)), 3.0],
    }[view]
    fig = matplotlib.figure.Figure(figsize=(24, sum(heights) + 1.6))
    axes = fig.subplots(
        len(heights), 1, sharex=True, gridspec_kw={"height_ratios": heights}
    )
    axes = list(axes) if len(heights) > 1 else [axes]
    names = {"both": ("overlap", "sm"), "parts": ("parts", "derived")}.get(
        view, (view,)
    )
    panels = dict(zip(names, axes, strict=True))
    if "overlap" in panels:
        _plot_overlap(panels["overlap"], timeline, chosen)
    if "sm" in panels:
        _plot_sm(panels["sm"], chosen)
    if "parts" in panels:
        _plot_parts(panels["parts"], chosen, lanes)
        _plot_derived(panels["derived"], timeline, chosen)
    for ax in axes:
        ax.set_xlim(0, chosen.span)
        ax.grid(axis="x", color="#e6e5e0", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=2, labelsize=7)
        for spine in ax.spines.values():
            spine.set_color("#bdbcb8")
    axes[-1].set_xlabel("Time since the launch's first worker entry (us)", fontsize=8)
    if "overlap" not in panels:
        # (Above the parts view's derived panel and its own legend.)
        axes[0].legend(
            handles=[
                matplotlib.patches.Patch(
                    facecolor=_style(root)[0], hatch=_style(root)[1], label=name
                )
                for root, (_count, name) in timeline.roots.items()
            ],
            loc="upper left",
            bbox_to_anchor=(1.0, 1.0),
            fontsize=7,
            frameon=False,
        )
    # Room left of the panels for the longest label (7 pt, about 0.055 in a
    # character), and the header lines a fixed distance from the top.
    labels = [name for _count, name in timeline.roots.values()]
    longest = (
        max(map(len, labels))
        if "overlap" in panels
        else len("w000 producer0" if "parts" in panels else "SM 000")
    )
    left = min(0.4, (0.055 * longest + 0.3) / fig.get_figwidth())
    height = fig.get_figheight()
    fig.suptitle(
        f"{timeline.kernel} · "
        + {
            "both": "megakernel timeline",
            "overlap": "root windows",
            "sm": "SM-level Gantt",
            "parts": "partition lanes",
        }[view],
        x=left,
        y=1 - 0.15 / height,
        ha="left",
        va="top",
        fontsize=14,
    )
    fig.text(
        left,
        1 - 0.5 / height,
        f"rank {timeline.rank} · {timeline.dispatch} dispatch · "
        f"{timeline.workers} workers · {len(chosen.tasks)} tasks in {roots} "
        f"roots · launch {chosen.epoch} · {chosen.span:.3f} us span",
        fontsize=9,
        color="#3a3936",
    )
    fig.subplots_adjust(
        left=left,
        right=0.86 if "overlap" not in panels else 0.98,
        top=1 - 0.85 / height,
        bottom=0.5 / height,
        hspace=0.12,
    )
    fig.savefig(output, dpi=150, facecolor="white")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m helion.runtime.timeline")
    commands = parser.add_subparsers(dest="command", required=True)
    plot_parser = commands.add_parser("plot", help="draw one launch as a Gantt chart")
    plot_parser.add_argument("timeline")
    plot_parser.add_argument("-o", "--output", help="image path (default: .png)")
    plot_parser.add_argument(
        "--launch", type=int, default=-1, help="launch index (default: the last)"
    )
    plot_parser.add_argument(
        "--view",
        choices=VIEWS,
        default="both",
        help="overlap: each root's window; sm: a row per SM lane; both "
        "(default): the two panels on one time axis; parts: partition lanes "
        "and per-step times (megakernel_timeline_steps)",
    )
    plot_parser.add_argument(
        "--workers",
        help="parts view: comma-separated workers (default: up to eight with steps)",
    )
    args = parser.parse_args(argv)
    output = args.output or os.path.splitext(args.timeline)[0] + ".png"
    workers = [int(w) for w in args.workers.split(",")] if args.workers else None
    plot(load(args.timeline), output, args.launch, args.view, workers)
    print(output)


if __name__ == "__main__":
    main()
