from __future__ import annotations

import importlib.util
import os
import pathlib
import tempfile
from unittest import mock

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cross_loop_timeline import EPOCHS
from helion._compiler.cross_loop_timeline import PART_NAMES
from helion._compiler.cross_loop_timeline import STEP_WORDS
from helion._compiler.cross_loop_timeline import TASK_WORDS
from helion._compiler.cross_loop_timeline import WORKER_WORDS
from helion._compiler.cross_loop_timeline import TimelineMeta
from helion._compiler.cross_loop_timeline import record_words
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.finite_search import FiniteSearch
import helion.language as hl
from helion.runtime import timeline
from helion.runtime.settings import Settings

pytestmark = pytest.mark.cpu_only

_SECTION = 2 * WORKER_WORDS + 3 * TASK_WORDS
_META: TimelineMeta = {
    "prefix": "unused",
    "kernel": "k",
    "workers": 2,
    "dispatch": "static",
    "section": _SECTION,
    "roots": [
        (0, 6, 2, "root 0 · up  projection [lines:3-5]"),
        (1, 14, 1, "root 1 [lines:7-9]"),
    ],
}


def _add_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


class _Stop(Exception):
    pass


# A cross_loop_pipeline fragment, and whether it offers a megakernel: none (no
# cross-loop dependencies), root barriers only (CuTe), and a pipeline.
_PIPELINES = (
    (None, False),
    (EnumFragment(("barrier",)), False),
    (EnumFragment(("barrier", "static")), True),
)


def _buffer() -> torch.Tensor:
    """Launch 1, overwritten by launch 17 (complete, but root 1's task record is
    an older launch's); launch 2, overwritten by launch 18, which worker 1 has
    not finished (its exit word still launch 2's); launch 19, which worker 1
    has not finished (no exit word)."""
    words = torch.zeros(EPOCHS * _SECTION, dtype=torch.int64)

    def launch(epoch: int, t0: int, done: bool) -> torch.Tensor:
        section = words[epoch % EPOCHS * _SECTION :][:_SECTION]
        for worker, sm in enumerate((5, 9)):
            section[worker * 3 : worker * 3 + 2] = torch.tensor(
                [(epoch << 32) | sm, t0 + worker * 64]
            )
            if done or worker == 0:
                section[worker * 3 + 2] = t0 + 9000
        # Root 0's task 0 waits 1 us; its task 1 has no waits.
        tasks = [(0, 1000, 2000, 4000), (1, 1000, 0, 3000), (0, 5000, 5000, 8000)]
        for index, (worker, start, ready, end) in enumerate(tasks):
            offset = 6 + index * TASK_WORDS
            section[offset : offset + TASK_WORDS] = torch.tensor(
                [
                    (epoch << 32) | (worker + 1),
                    t0 + start,
                    t0 + ready if ready else 0,
                    t0 + end,
                ]
            )
        return section

    launch(1, 10**12, True)
    launch(2, 10**12, True)
    launch(17, 2 * 10**12, True)[14] = (1 << 32) | 1
    launch(18, 3 * 10**12, False)
    launch(19, 3 * 10**12, False)
    return words


# _META with partition records keeping two steps a channel (a ring of depth 1):
# after the task records, one per task, then one per worker.
_RECORD = record_words(2)
_PARTS_SECTION = _SECTION + 5 * _RECORD
_PARTS_META: TimelineMeta = {
    **_META,
    "section": _PARTS_SECTION,
    "parts": {"first": _SECTION, "steps": 2, "depth": 1},
}


def _parts_buffer() -> torch.Tensor:
    """Launch 3 of ``_buffer``'s tasks, with partition stamps: root 0's task 0
    (worker 0) its MMA commit, accumulator take, after-task drain, release and
    wait and two steps; root 1's task 0 (worker 0, next) its take; worker 1
    a wait before its first task; root 0's task 1 a word an older launch
    left."""
    words = torch.zeros(EPOCHS * _PARTS_SECTION, dtype=torch.int64)
    t0 = 10**12
    section = words[3 * _PARTS_SECTION :][:_PARTS_SECTION]
    for worker, sm in enumerate((5, 9)):
        section[worker * 3 : worker * 3 + 3] = torch.tensor(
            [(3 << 32) | sm, t0 + worker * 64, t0 + 9000]
        )
    tasks = [(0, 1000, 2000, 4000), (1, 1000, 0, 3000), (0, 5000, 5000, 8000)]
    for index, (worker, start, ready, end) in enumerate(tasks):
        offset = 6 + index * TASK_WORDS
        section[offset : offset + TASK_WORDS] = torch.tensor(
            [(3 << 32) | (worker + 1), t0 + start, t0 + ready if ready else 0, t0 + end]
        )

    def stamp(record: int, name: str, ns: int, step: int | None = None) -> None:
        word = _SECTION + record * _RECORD
        if step is None:
            word += PART_NAMES.index(name)
        else:
            word += len(PART_NAMES) + step * len(STEP_WORDS) + STEP_WORDS.index(name)
        section[word] = ns

    def dot(issued: int, *clocks: int | None) -> int:
        """``gluon_ops.stamp_dot``'s word."""
        backs = [1023 if c is None else (issued - c) // 8 for c in clocks]
        return (issued % 2**33) << 30 | backs[0] << 20 | backs[1] << 10 | backs[2]

    def put(ready: int, issued: int) -> int:
        """``gluon_ops.stamp_put``'s word."""
        return (issued % 2**33) << 30 | (issued - ready)

    for name, ns in (
        ("commit", 3500),
        ("acc", 3600),
        ("drained", 4100),
        ("released", 4200),
        ("waited", 4600),
    ):
        stamp(0, name, t0 + ns)
    stamp(0, "put0", put(t0 + 1100, t0 + 1200), 0)
    stamp(0, "put0", put(t0 + 1250, t0 + 2550), 1)
    # A scaled dot's step, then a dot's without block scales.
    stamp(0, "dot", dot(t0 + 2500, t0 + 2300, t0 + 2348, t0 + 2404), 0)
    stamp(0, "dot", dot(t0 + 2800, t0 + 2608, None, None), 1)
    stamp(1, "drained", t0 - 10**9)
    stamp(2, "taken", t0 + 4900)
    stamp(4, "waited", t0 + 500)
    return words


class TestMegakernelTimeline(TestCase):
    def test_decode_keeps_complete_launches_of_this_epoch(self) -> None:
        decoded = timeline.decode(_buffer(), _META)
        # 18 and 19 are torn (a worker has not exited).
        self.assertEqual([launch.epoch for launch in decoded.launches], [17])
        self.assertEqual(decoded.launches_total, 19)
        (launch,) = decoded.launches
        self.assertEqual(launch.workers, {0: (5, 0.0, 9.0), 1: (9, 0.064, 9.0)})
        self.assertEqual(
            [(t.root, t.task, t.worker, t.start, t.ready, t.end) for t in launch.tasks],
            # No wait stamp: ready is the start.
            [(0, 0, 0, 1.0, 2.0, 4.0), (0, 1, 1, 1.0, 1.0, 3.0)],
        )

    def test_text_round_trips(self) -> None:
        decoded = timeline.decode(_buffer(), _META)
        text = timeline.format_timeline(decoded)
        self.assertIn("summary: span median 9.00", text)
        # Per root: tasks, first start, last end, idle (since the worker's
        # entry: 1 and 0.936 us), wait and work median/max.
        self.assertIn(
            "0     2      1.00  4.00  0.97/1.00  0.50/1.00  2.00/2.00  root 0", text
        )
        self.assertIn("1     1      -  -  -  -  -  root 1", text)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "k.txt")
            pathlib.Path(path).write_text(text)
            self.assertEqual(timeline.load(path), decoded)

    def test_plot_writes_an_image(self) -> None:
        pytest.importorskip("matplotlib")
        decoded = timeline.decode(_buffer(), _META)
        with tempfile.TemporaryDirectory() as directory:
            for view in timeline.VIEWS:
                path = os.path.join(directory, f"k.{view}.png")
                timeline.plot(decoded, path, view=view)
                self.assertGreater(os.path.getsize(path), 0)
            with self.assertRaises(ValueError):
                timeline.plot(decoded, os.path.join(directory, "k.png"), view="x")

    def test_partition_records(self) -> None:
        """Partition records decode to the launch's words (an older launch's
        dropped), write out with a summary of the steps and of the gaps before
        tasks, read back and draw."""
        decoded = timeline.decode(_parts_buffer(), _PARTS_META)
        (launch,) = decoded.launches
        self.assertEqual((decoded.steps, decoded.depth), (2, 1))
        parts = {(p.root, p.task): p for p in launch.parts}
        self.assertEqual(sorted(parts), [(-1, 1), (0, 0), (1, 0)])
        self.assertEqual(parts[0, 0].words, (None,) * 4 + (3.5, 3.6, 4.1, 4.2, 4.6))
        self.assertEqual(parts[1, 0]["taken"], 4.9)
        self.assertEqual(parts[-1, 1]["waited"], 0.5)
        self.assertEqual(
            [s.words[4:] for s in launch.steps],
            [(2.3, 2.348, 2.404, 2.5), (2.608, None, None, 2.8)],
        )
        text = timeline.format_timeline(decoded)
        self.assertIn("globaltimer step 1000 ns  steps 2 depth 1", text)
        self.assertIn("part 0 0 - - - - 3.500 3.600 4.100 4.200 4.600", text)
        self.assertIn("step 0 0 0 1 1.250 2.550 - - 2.608 - - 2.800", text)
        # issue>full 1.10 / 0.058, full>mma 0.20 = 0.048 + 0.056 + 0.096 for
        # the scaled step and 0.192, the slot freed 0.05 after the dot, the
        # producer's waits 0.10 and 1.30.
        self.assertIn(
            "0     2      0.58/0.58  0.20/0.20  0.05/0.05  0.06/0.06  0.10/0.10  "
            "0.05/0.05  0.70/0.70  root 0",
            text,
        )
        # Root 1's task: from root 0's end 1.00 us, drain 0.10 + release 0.10
        # + acquire 0.40 + take 0.30 + head 0.10.
        self.assertIn(
            "1     1      -  -  1.00/1.00  0.10/0.10  0.10/0.10  0.40/0.40  "
            "0.30/0.30  0.10/0.10  root 1",
            text,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "k.txt")
            pathlib.Path(path).write_text(text)
            self.assertEqual(timeline.load(path), decoded)
            if importlib.util.find_spec("matplotlib") is not None:
                image = os.path.join(directory, "k.png")
                timeline.plot(decoded, image, view="parts")
                self.assertGreater(os.path.getsize(image), 0)

    def test_sm_lanes(self) -> None:
        # Workers resident on one SM together take its lanes; a worker that
        # starts after another left reuses its lane.
        launch = timeline.Launch(
            1,
            0,
            {0: (3, 0.0, 5.0), 1: (3, 1.0, 4.0), 2: (3, 6.0, 9.0), 3: (0, 0.0, 9.0)},
            [],
        )
        self.assertEqual(
            timeline._sm_lanes(launch), ({3: 0, 0: 1, 2: 1, 1: 2}, [0, 3, 3])
        )

    def test_sm_labels(self) -> None:
        # Every eighth SM, and the last unless it crowds the label before it.
        for count, last in ((148, []), (152, [151])):
            rows = [sm for sm in range(count) for _lane in range(2)]
            labels = [rows[row] for row in timeline._sm_ticks(rows)]
            self.assertEqual(labels, [*range(0, count, 8), *last])
        # Only odd SMs in use: the first still gets a label.
        odd = list(range(1, 80, 2))
        self.assertEqual(timeline._sm_ticks(odd)[0], 0)

    def test_helion_logs_turns_it_on(self) -> None:
        with mock.patch.dict(os.environ, {"HELION_LOGS": "megakernel"}):
            self.assertIsNone(Settings().megakernel_timeline)
        with mock.patch.dict(os.environ, {"HELION_LOGS": "megakernel, timeline"}):
            self.assertEqual(
                Settings().megakernel_timeline,
                os.path.abspath(os.path.join("helion_timeline", "timeline")),
            )

    def test_autotuning_a_megakernel_raises(self) -> None:
        """Stamps change a megakernel's timings, so autotuning a kernel that
        some config compiles as a megakernel raises under the setting. A
        kernel without cross-loop dependencies, or whose backend lowers only
        root barriers, autotunes as usual."""
        kernel = helion.kernel(_add_one, megakernel_timeline="unused")
        args = (torch.empty(8),)
        with cpu_render_target():
            bound = cpu_bind(kernel, args)
        configs = [helion.Config(block_sizes=[8]), helion.Config(block_sizes=[4])]
        for pipeline, megakernel in _PIPELINES:
            search = FiniteSearch(bound, args, configs)
            # (No candidate runs: the search stops where it would set them up.)
            search._benchmark_provider_cls = mock.Mock(side_effect=_Stop)
            error = exc.AutotuningDisallowedInEnvironment if megakernel else _Stop
            with mock.patch.object(search.config_spec, "cross_loop_pipeline", pipeline):
                # Raising leaves the search unprepared: a retry raises again.
                for _attempt in range(2 if megakernel else 1):
                    with self.assertRaises(error):
                        search.autotune()
