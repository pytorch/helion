"""Global-timer stamps of a megakernel's launches (the ``megakernel_timeline``
setting), which ``helion.runtime.timeline`` writes out.

Each launch writes one section of a launcher-owned buffer, picked by its epoch,
so the last ``EPOCHS`` launches stay and CUDA graph replays need no host work.
A section holds, per worker, ``(epoch << 32 | smid, entry, exit)`` (entry: when
its grid wait released, before it reads the launch state) and, per
task of every root, ``(epoch << 32 | worker + 1, start, ready, end)``: ``ready``
is when the task's last task-level scheduler wait ended. A continuation task
runs inside the task whose arrival completed it, so its window nests there.
A word has one writer, which stamps it in program order, so a plain store
keeps the latest time and replaces a word an older launch left (one this
launch does not write stays earlier than its first entry).  An atomic issued
on the task path would wait behind the memory operations in flight ahead of
it.  A word several partitions stamp (``shared``: the gated group's pollers'
readiness wait) keeps a relaxed atomic max.

With ``megakernel_timeline_steps`` (K > 0) a ring kernel's partitions stamp too
(``gluon_ring``): each task's words and each worker's (for its time before its
first task) are followed by a partition record, ``PART_NAMES`` and, per ring
channel, its first K steps' ``STEP_NAMES``.  A word older than the launch (an
earlier epoch's) is earlier than its first entry.
"""

from __future__ import annotations

import ast
import dataclasses
import os
from typing import TYPE_CHECKING
from typing import TypedDict
from typing import cast
from typing_extensions import NotRequired

from ..autotuner.config_spec import ring_depth
from .ast_extension import statement_from_string
from .compile_environment import CompileEnvironment
from .cross_loop_report import log_once
from .device_function import SyncRole
from .host_function import HostFunction

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from .device_function import DeviceFunction


# The buffer layout, which ``helion.runtime.timeline`` reads: launches kept,
# words per worker and words per task of a launch's section.
EPOCHS = 16
WORKER_WORDS = 3
TASK_WORDS = 4
# A partition record's task words: the body's ``task_take`` and the claimer's
# ``task_put`` of its ticket returned, the producers' last kept readiness wait
# before its steps ended, the MMA's ``acc_commit`` issued, the body's
# ``acc_take`` returned; then, after the task until the worker's next one, the
# body's last release sync (TMA-store drain, publication sync) done, release
# atomic issued and wait spin ended.
PART_NAMES = (
    "taken",
    "posted",
    "gwait0",
    "gwait1",
    "commit",
    "acc",
    "drained",
    "released",
    "waited",
)
# A step's words: each producer's put (``gluon_ops.stamp_put``: it reached the
# step, then its first put returned, the slot free and the TMA issued), a
# register read's full wait ended, and its dot's word (``gluon_ops.stamp_dot``:
# its full wait ended, a scaled dot's block scales A and B put, the dot issued),
# which the runtime reads as ``STEP_NAMES``.
STEP_WORDS = ("put0", "put1", "full", "dot")
STEP_NAMES = ("ready0", "issue0", "ready1", "issue1", "full", "ascale", "bscale", "mma")
# A ring's channels: the steps of the MMA partition and of the body.
CHANNELS = 2


def record_words(steps: int) -> int:
    """The words of a partition record keeping ``steps`` steps a channel."""
    return len(PART_NAMES) + CHANNELS * steps * len(STEP_WORDS)


class PartsMeta(TypedDict):
    # The steps a channel each keeps and the ring's configured depth
    # (``num_stages``).
    steps: int
    depth: int


class TimelineMeta(TypedDict):
    """What the runtime writes a timeline buffer with."""

    prefix: str
    kernel: str
    workers: int
    dispatch: str
    # Words of one launch's section.
    section: int
    # (root, its first task's word in a section, its task count, its name)
    roots: list[tuple[int, int, int, str]]
    # Partition records (``megakernel_timeline_steps``).
    parts: NotRequired[PartsMeta]


_NOW = (
    "tl.inline_asm_elementwise(asm='mov.u64 $0, %globaltimer;', constraints='=l', "
    "args=[], dtype=tl.int64, is_pure=False, pack=1)"
)
_SMID = (
    "tl.cast(tl.inline_asm_elementwise(asm='mov.u32 $0, %smid;', constraints='=r', "
    "args=[], dtype=tl.int32, is_pure=False, pack=1), tl.int64)"
)


@dataclasses.dataclass
class Timeline:
    device_function: DeviceFunction
    # The launcher-owned buffer argument, its persistent-state slot, and the
    # name of this launch's section.
    buffer: str
    slot: int
    base: str
    # The clock read as the grid wait releases.
    released: str
    # root -> (its first task's word in a section, its task count)
    tasks: dict[int, tuple[int, int]]
    meta: TimelineMeta
    # Partition records (``steps`` > 0, each after its task's or worker's
    # words), and the name holding the record word of the task running.
    steps: int = 0
    mark: str = ""
    # The worker expression ``setup`` stamped with.
    worker: str = ""
    # Channel -> the name holding its step count at the running task's start;
    # ``held`` names.
    firsts: dict[int, str] = dataclasses.field(default_factory=dict)
    holds: dict[str, str] = dataclasses.field(default_factory=dict)
    # Channel -> its place in a record: a task's channels are its region's,
    # numbered from 0 there (``gluon_ring``); one past CHANNELS stamps no steps.
    slots: dict[int, int] = dataclasses.field(default_factory=dict)

    @staticmethod
    def create(
        device_function: DeviceFunction,
        *,
        prefix: str | os.PathLike[str],
        workers: int,
        dispatch: str,
        roots: dict[int, tuple[int, str]],
        register: Callable[[str], tuple[str, int]],
        steps: int = 0,
    ) -> Timeline:
        """Lay out the buffer of ``workers`` and ``roots`` (root -> task count,
        name), with partition records keeping ``steps`` steps a channel if
        nonzero, and register it (``register(numel)`` returns its argument and
        persistent-state slot)."""
        record = record_words(steps) if steps else 0
        tasks: dict[int, tuple[int, int]] = {}
        word = workers * (WORKER_WORDS + record)
        for root, (count, _name) in roots.items():
            tasks[root] = (word, count)
            word += count * (TASK_WORDS + record)
        buffer, slot = register(str(EPOCHS * word))
        log_once(
            f"megakernel timeline: {workers} workers, "
            f"{sum(count for count, _name in roots.values())} tasks, "
            f"{-(-word * 8 // 1024)} KiB a launch"
        )
        meta: TimelineMeta = {
            # Absolute now: the files are written at exit.
            "prefix": os.path.abspath(prefix),
            "kernel": HostFunction.current().name,
            "workers": workers,
            "dispatch": dispatch,
            "section": word,
            "roots": [
                (root, tasks[root][0], count, name)
                for root, (count, name) in roots.items()
            ],
        }
        if steps:
            depth = ring_depth(
                device_function.config.config, CompileEnvironment.current().backend.name
            )
            meta["parts"] = {"steps": steps, "depth": depth}
        return Timeline(
            device_function,
            buffer=buffer,
            slot=slot,
            base=device_function.new_var("tile_dependency_timeline_base", dce=False),
            released=device_function.new_var(
                "tile_dependency_timeline_released", dce=False
            ),
            tasks=tasks,
            meta=meta,
            steps=steps,
            # (Kept: the ring's stamps read it after the body's dead-code pass.)
            mark=device_function.new_var("tile_dependency_timeline_task", dce=False)
            if steps
            else "",
        )

    def clock(self) -> ast.stmt:
        """Read the clock right after the grid wait, ahead of the launch state."""
        self.device_function.sync_roles[self.released] = SyncRole("stamp")
        return statement_from_string(f"{self.released} = {_NOW}")

    def setup(self, epoch: str, worker: str) -> list[ast.stmt]:
        """This launch's section and the worker's entry stamps (after
        ``clock``)."""
        index = f"tl.cast({epoch}, tl.int64)"
        word = f"{worker} * {WORKER_WORDS + self._record}"
        self.worker = worker
        return [
            statement_from_string(
                f"{self.base} = {self.buffer} + {index} % {EPOCHS} * {self.meta['section']}"
            ),
            self._write(word, f"({index} << 32) | {_SMID}"),
            self._write(f"{word} + 1", self.released),
            *([self.own_record()] if self.steps else []),
        ]

    def own_record(self) -> ast.stmt:
        """Mark the worker's own partition record: until its first task, at
        entry (``setup``) and in each later phase region (``gluon_ring``)."""
        return self._mark(
            f"{self.worker} * {WORKER_WORDS + self._record} + {WORKER_WORDS}"
        )

    def exit(self, worker: str) -> list[ast.stmt]:
        return [self._write(f"{worker} * {WORKER_WORDS + self._record} + 2", _NOW)]

    def task(
        self, root: int, task: str, epoch: str, worker: str, body: list[ast.stmt]
    ) -> list[ast.stmt]:
        """``body`` (one task of ``root``, ``task`` its index among the root's
        tasks) between its start and end stamps."""
        word = self._task_word(root, task)
        index = f"tl.cast({epoch}, tl.int64)"
        return [
            *([self._mark(f"{word} + {TASK_WORDS}")] if self.steps else []),
            self._write(word, f"({index} << 32) | (tl.cast({worker}, tl.int64) + 1)"),
            self._write(f"{word} + 1", _NOW),
            *body,
            self._write(f"{word} + 3", _NOW),
        ]

    def ready(self, root: int, task: str, body: list[ast.stmt]) -> None:
        """Stamp the end of each run of scheduler spins in ``body`` and in its
        conditionals (``DeviceFunction.spin_ends``; spins in loops run per
        iteration and are left out): the latest stamp is when the task's last
        wait ended."""
        ends = self.device_function.spin_ends
        waits = self.device_function.sync_names("wait")
        for block in _blocks(body):
            # A spin's end is the last statement of the block assigning its
            # names: a poll's first loads, or a token's constant pre-assignment,
            # assign them before its spin does.
            last = {
                name: index
                for index, statement in enumerate(block)
                for name in _assigns(statement) & ends
            }
            # After a spin's end and the wait statements right after it (its
            # fence, the next spin's first poll), once something else follows.
            stamps: list[int] = []
            pending: int | None = None
            for index, statement in enumerate(block):
                names = _assigns(statement)
                if index in last.values() and isinstance(
                    cast("ast.Assign", statement).value, ast.Call
                ):
                    pending = index
                elif pending is not None and names and names <= waits:
                    if index == pending + 1:
                        pending = index
                elif pending is not None and not isinstance(statement, ast.While):
                    stamps.append(pending)
                    pending = None
            if pending is not None:
                stamps.append(pending)
            for index in reversed(stamps):
                block.insert(
                    index + 1, self._write(f"{self._task_word(root, task)} + 2", _NOW)
                )

    def _task_word(self, root: int, task: str) -> str:
        first, _count = self.tasks[root]
        return f"{first} + ({task}) * {TASK_WORDS + self._record}"

    @property
    def _record(self) -> int:
        """The words of a partition record (0: none)."""
        return record_words(self.steps) if self.steps else 0

    def _stamp_name(self, key: str = "") -> str:
        """A fresh name a stamp assigns (kept by the dead-code pass)."""
        name = self.device_function.new_var(f"tile_dependency_timeline{key}", dce=False)
        self.device_function.sync_roles[name] = SyncRole("stamp")
        return name

    # -- partition records (``gluon_ring``'s stamps; ``steps`` > 0)

    def _mark(self, word: str) -> ast.stmt:
        return statement_from_string(f"{self.mark} = tl.cast({word}, tl.int32)")

    def is_mark(self, statement: ast.stmt) -> bool:
        """Whether ``statement`` is a task's (or worker's) record mark."""
        return bool(self.mark) and _assigns(statement) == {self.mark}

    def first(self, channel: int) -> str:
        """The name of ``channel``'s step count at the running task's start."""
        if channel not in self.firsts:
            self.firsts[channel] = self.device_function.new_var(
                "tile_dependency_timeline_first", dce=True
            )
        return self.firsts[channel]

    def part(self, name: str, value: str = _NOW, *, shared: bool = False) -> ast.stmt:
        """Stamp the running task's word ``name`` (``PART_NAMES``), ``shared``
        by several partitions."""
        return self._write(
            f"{self.mark} + {PART_NAMES.index(name)}", value, shared=shared
        )

    def step(self, channel: int, step: str, name: str, value: str = _NOW) -> ast.stmt:
        """Stamp word ``name`` (``STEP_WORDS``) of ``channel``'s step ``step`` of
        the running task, unless past its first ``steps``."""
        return self._write(
            self.step_word(channel, step, name), value, self.capped(channel, step)
        )

    def step_word(self, channel: int, step: str, name: str) -> str:
        index = f"({step} - {self.first(channel)})"
        slot = min(self.slots.get(channel, channel), CHANNELS - 1)
        offset = len(PART_NAMES) + slot * self.steps * len(STEP_WORDS)
        return (
            f"{self.mark} + {offset + STEP_WORDS.index(name)} + "
            f"{index} * {len(STEP_WORDS)}"
        )

    def stamped(self, value: str) -> ast.stmt:
        """``value`` (a call stamping) assigned to a fresh stamp name."""
        return statement_from_string(f"{self._stamp_name()} = {value}")

    def capped(self, channel: int, step: str) -> str:
        if self.slots.get(channel, channel) >= CHANNELS:
            return "False"
        return f"{step} - {self.first(channel)} < {self.steps}"

    def held(self, key: str) -> str:
        """The name holding clock read ``key`` until a task's head writes it."""
        if key not in self.holds:
            self.holds[key] = self._stamp_name(f"_{key}")
        return self.holds[key]

    def hold(self, key: str) -> ast.stmt:
        """Read the clock into ``held(key)``."""
        return statement_from_string(f"{self.held(key)} = {_NOW}")

    def _write(
        self, offset: str, value: str, mask: str | None = None, *, shared: bool = False
    ) -> ast.stmt:
        """Write ``value`` at ``offset`` (the module docstring): stored, or the
        relaxed atomic max of a word ``shared`` by several writers."""
        masked = "" if mask is None else f", mask={mask}"
        word = f"{self.base} + ({offset})"
        call = (
            f"tl.atomic_max({word}, {value}{masked}, sem='relaxed', scope='gpu')"
            if shared
            else f"tl.store({word}, {value}{masked})"
        )
        return statement_from_string(f"{self._stamp_name()} = {call}")


def _blocks(body: list[ast.stmt]) -> Iterator[list[ast.stmt]]:
    yield body
    for statement in body:
        if isinstance(statement, ast.If):
            yield from _blocks(statement.body)
            yield from _blocks(statement.orelse)


def _assigns(statement: ast.stmt) -> set[str]:
    """The names ``statement`` assigns (a tuple target's too)."""
    if not isinstance(statement, ast.Assign):
        return set()
    return {
        name.id
        for target in statement.targets
        for name in (target.elts if isinstance(target, ast.Tuple) else [target])
        if isinstance(name, ast.Name)
    }
