from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import itertools
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks.metal import manifest
from benchmarks.metal.campaign import protocol
from benchmarks.metal.campaign import reduce
from benchmarks.metal.campaign import supervisor
from benchmarks.metal.campaign import trace
from benchmarks.metal.campaign import track1
from benchmarks.metal.campaign import track4
import pytest

import helion

# The campaign measures Metal; CI's Linux jobs skip the whole file.  Nothing
# here touches the GPU or builds the command-buffer timer.
pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
]


def _round(xs: list[float]) -> list[float]:
    return [round(x, 9) for x in xs]


def _slot(name: str, wall: float, gpu: float, issue: float, wake: float) -> dict:
    """A slot of three timed calls whose medians are the given values."""
    return {
        "provider": name,
        "median_wall_ms": wall,
        "gpu_span_ms": [gpu * 0.9, gpu, gpu * 1.1],
        "issue_end_ms": [issue, issue, issue * 2],
        "wake_ms": [wake, wake, wake],
        "new_pipelines": 0,
    }


def _block(
    regime: str,
    times: dict[str, tuple[float, float]],
    clean: bool = True,
    thermal: str = "nominal",
    foreign: bool = False,
) -> dict:
    """A palindromic block: each provider's two slots, (first, second) wall
    time; GPU time 0.8x and latency 0.9x of wall, wake-up 0.05 ms."""
    names = list(times)
    order = names + names[::-1]
    slots = []
    for i, name in enumerate(order):
        wall = times[name][0 if i < len(names) else 1]
        slots.append(_slot(name, wall, 0.8 * wall, 0.9 * wall, 0.05))
    return {
        "regime": regime,
        "order": order,
        "thermal_before": "nominal",
        "thermal_after": thermal,
        "foreign": {"flag": foreign, "total_pct": 10.0},
        "clean": clean,
        "slots": slots,
    }


class TestSummaries(unittest.TestCase):
    def test_block_value_is_geomean_of_slots_and_ratio_is_paired(self) -> None:
        blocks = [
            _block("hold", {"helion": (1.0, 4.0), "mlx": (3.0, 3.0)}),
            _block("hold", {"helion": (2.0, 2.0), "mlx": (5.0, 5.0)}),
            # Not clean: left out of every summary.
            _block("hold", {"helion": (9.0, 9.0), "mlx": (1.0, 1.0)}, clean=False),
        ]
        s = protocol.summarize(blocks, ["helion", "mlx"], "helion")
        helion, mlx = s["providers"]["helion"], s["providers"]["mlx"]
        self.assertEqual(_round(helion["block_ms"]), [2.0, 2.0])
        self.assertEqual(_round(mlx["block_ms"]), [3.0, 5.0])
        self.assertEqual(_round(s["ratios"]["mlx"]["block_ratios"]), [1.5, 2.5])
        self.assertAlmostEqual(s["ratios"]["mlx"]["median"], 2.0)
        # GPU and latency come from each slot's per-call median.
        self.assertAlmostEqual(helion["gpu_median_ms"], 0.8 * 2.0)
        self.assertAlmostEqual(helion["issue_median_ms"], 0.9 * 2.0)
        self.assertAlmostEqual(helion["wake_median_ms"], 0.05)
        self.assertAlmostEqual(s["ratios"]["mlx"]["gpu_median"], 2.0)
        self.assertAlmostEqual(s["ratios"]["mlx"]["issue_median"], 2.0)
        # Fewer than four blocks: no spread.
        self.assertIsNone(s["ratios"]["mlx"]["iqr_over_median"])

    def test_ratios_pair_blocks_and_skip_a_block_missing_a_figure(self) -> None:
        blocks = [_block("hold", {"helion": (1.0, 1.0), "mlx": (2.0, 2.0)})] * 3
        blocks = json.loads(json.dumps(blocks))

        def drop(block: dict, provider: str) -> None:
            for slot in block["slots"]:
                if slot["provider"] == provider:
                    slot["gpu_span_ms"] = [None]

        drop(blocks[1], "mlx")
        drop(blocks[2], "helion")
        s = protocol.summarize(blocks, ["helion", "mlx"], "helion")
        self.assertEqual(len(s["providers"]["mlx"]["gpu_block_ms"]), 2)
        self.assertEqual(len(s["providers"]["helion"]["gpu_block_ms"]), 2)
        # Only block 0 has both GPU figures; blocks 1 and 2 are not paired.
        self.assertEqual(_round(s["ratios"]["mlx"]["gpu_block_ratios"]), [2.0])
        self.assertEqual(_round(s["ratios"]["mlx"]["block_ratios"]), [2.0] * 3)

    def test_each_provider_takes_its_faster_regime_per_metric(self) -> None:
        # Helion is faster under hold, MLX under handoff.
        hold = [_block("hold", {"helion": (1.0, 1.0), "mlx": (4.0, 4.0)})] * 3
        handoff = [_block("handoff", {"helion": (2.0, 2.0), "mlx": (3.0, 3.0)})] * 3
        names = ["helion", "mlx"]
        by_regime = {
            "hold": protocol.summarize(hold, names, "helion"),
            "handoff": protocol.summarize(handoff, names, "helion"),
        }
        s = protocol.combine_regimes(by_regime, names, "helion")
        self.assertEqual(s["providers"]["helion"]["wall_regime"], "hold")
        self.assertEqual(s["providers"]["mlx"]["wall_regime"], "handoff")
        self.assertEqual(s["providers"]["mlx"]["issue_regime"], "handoff")
        ratio = s["ratios"]["mlx"]
        # Best against best, not one regime's pairing.
        self.assertAlmostEqual(ratio["median"], 3.0)
        self.assertAlmostEqual(ratio["issue_median"], 3.0)
        self.assertAlmostEqual(ratio["by_regime"]["hold"]["median"], 4.0)
        self.assertAlmostEqual(ratio["by_regime"]["handoff"]["median"], 1.5)
        self.assertEqual(ratio["block_ratios"], [])


class TestTimingStatus(unittest.TestCase):
    def _timing(self, hold: list[dict], handoff: list[dict], **kw: object) -> dict:
        return {
            "blocks": hold + handoff,
            "clean_by_regime": {
                "hold": sum(b["clean"] for b in hold),
                "handoff": sum(b["clean"] for b in handoff),
            },
            "blocks_per_regime": 3,
            **kw,
        }

    def test_statuses_name_the_constraint_that_kept_a_regime_short(self) -> None:
        good = {"helion": (1.0, 1.0), "mlx": (1.0, 1.0)}
        ok3 = [_block("hold", good)] * 3
        hand3 = [_block("handoff", good)] * 3
        self.assertEqual(protocol.timing_status(self._timing(ok3, hand3)), "ok")
        hot = [_block("handoff", good, clean=False, thermal="fair")]
        self.assertEqual(
            protocol.timing_status(self._timing(ok3, hand3[:2] + hot)),
            "unavailable_thermal",
        )
        busy = [_block("handoff", good, clean=False, foreign=True)]
        self.assertEqual(
            protocol.timing_status(self._timing(ok3, hand3[:2] + busy)), "foreign_cpu"
        )
        # Too few blocks ran, none flagged: the deadline, not a gate.
        self.assertEqual(
            protocol.timing_status(self._timing(ok3, hand3[:2], stopped="deadline")),
            "deadline",
        )
        self.assertEqual(
            protocol.timing_status(self._timing(ok3, hand3[:2])), "incomplete"
        )
        # Too few blocks ran, the ones that did were spoiled by foreign CPU.
        self.assertEqual(
            protocol.timing_status(self._timing(ok3, busy * 2, stopped="deadline")),
            "foreign_cpu",
        )
        # A gate in one short regime is named even when another regime is
        # short for lack of time.
        self.assertEqual(
            protocol.timing_status(
                self._timing(ok3[:2], hand3[:2] + hot, stopped="deadline")
            ),
            "unavailable_thermal",
        )
        compiled = json.loads(json.dumps(ok3))
        compiled[0]["slots"][0]["new_pipelines"] = 1
        self.assertEqual(
            protocol.timing_status(self._timing(compiled, hand3)),
            "compiled_during_timing",
        )
        unseen = json.loads(json.dumps(ok3))
        unseen[1]["slots"][2]["gpu_span_ms"] = [None, 1.0, 1.0]
        self.assertEqual(
            protocol.timing_status(self._timing(unseen, hand3)), "missing_gpu_time"
        )


class _FakeTrace:
    """Host clock and command-buffer drains for ``run_slot``, without Metal."""

    def __init__(self, times: list[float], drains: list[list[tuple]]) -> None:
        self.times = iter(times)
        self.drains = iter(drains)

    def now(self) -> float:
        return next(self.times)

    def psos(self) -> int:
        return 0

    def drain_cbs(self, settle_s: float) -> list[tuple]:
        return next(self.drains)


class TestRunSlot(unittest.TestCase):
    def test_command_buffers_belong_to_the_call_that_committed_them(self) -> None:
        # Two calls bracketed at [10, 11] and [20, 21] (seconds, host clock).
        # Call 0 commits two overlapping buffers; call 1 one buffer, plus one
        # committed between the calls (another process's: dropped) and one
        # without GPU times (dropped from the GPU figures).
        cbs = [
            (10.6, 10.8, 10.5),  # start, end, commit
            (10.1, 10.4, 10.05),
            (15.0, 15.5, 15.0),
            (20.2, 20.9, 20.1),
            (0.0, 0.0, 20.15),
        ]
        # The drain after the primer finds nothing; the one after the timed
        # calls finds their buffers.
        fake = _FakeTrace([10.0, 11.0, 20.0, 21.0], [[], cbs])
        provider = protocol.Provider("helion", "torch", lambda: None, lambda out: None)
        with patch.object(protocol, "TRACE", fake):
            slot = protocol.run_slot(provider, 0, 2)
        self.assertEqual(slot["cbs_per_call"], [2, 2])
        ms = 1e3
        self.assertAlmostEqual(slot["gpu_span_ms"][0], (10.8 - 10.1) * ms)
        # Busy time merges overlaps: 10.1-10.4 and 10.6-10.8.
        self.assertAlmostEqual(slot["gpu_busy_ms"][0], 0.5 * ms)
        self.assertAlmostEqual(slot["issue_end_ms"][0], (10.8 - 10.0) * ms)
        self.assertAlmostEqual(slot["wake_ms"][0], (11.0 - 10.8) * ms)
        self.assertAlmostEqual(slot["gpu_span_ms"][1], (20.9 - 20.2) * ms)
        self.assertAlmostEqual(slot["wall_ms"][1], 1.0 * ms)
        self.assertEqual(slot["median_wall_ms"], 1.0 * ms)


class TestPlan(unittest.TestCase):
    def test_slot_and_primer_sizes_follow_the_estimate(self) -> None:
        self.assertEqual(protocol.slot_calls(1.0), protocol.PROTOCOL["slot_min_calls"])
        self.assertEqual(protocol.slot_calls(1e-6), protocol.PROTOCOL["slot_max_calls"])
        self.assertEqual(protocol.slot_calls(2**-9), 103)  # ceil(0.2 / 2**-9)
        self.assertEqual(
            protocol.primer_calls(1.0), protocol.PROTOCOL["primer_min_calls"]
        )
        self.assertEqual(protocol.primer_calls(1e-6), 200)

    def test_regimes(self) -> None:
        with patch.dict(protocol.PROTOCOL, spinner=True, spinner_mode="dual"):
            self.assertEqual(protocol.regimes(), ["hold", "handoff"])
            self.assertEqual(protocol.blocks_needed(2), 3)
        with patch.dict(protocol.PROTOCOL, spinner=True, spinner_mode="hold"):
            self.assertEqual(protocol.regimes(), ["hold"])
            self.assertEqual(protocol.blocks_needed(1), protocol.PROTOCOL["blocks"])
        with patch.dict(protocol.PROTOCOL, spinner=False):
            self.assertEqual(protocol.regimes(), ["off"])

    def test_a_regime_needs_a_block(self) -> None:
        with (
            patch.dict(protocol.PROTOCOL, {"blocks_per_regime": 0}),
            self.assertRaises(ValueError),
        ):
            protocol.blocks_needed(2)


class TestSupervisor(unittest.TestCase):
    def test_resume_decisions(self) -> None:
        plan = supervisor.plan_cell
        retry = {"foreign_cpu"}
        done = {"status": "ok", "fingerprint": "f"}
        self.assertEqual(plan({}, "f", retry, False, False), ("run", None))
        self.assertEqual(plan(done, "f", retry, False, False), ("skip", None))
        # Another fingerprint (code or versions changed): time it again.
        self.assertEqual(plan(done, "g", retry, False, False), ("run", None))
        running = {"status": "running", "fingerprint": "f"}
        self.assertEqual(plan(running, "f", retry, False, False), ("run", None))
        short = {"status": "foreign_cpu", "fingerprint": "f"}
        self.assertEqual(
            plan(short, "f", retry, False, False), ("retry", "foreign_cpu")
        )
        # A cell retries once.
        self.assertEqual(plan(short, "f", retry, False, True), ("skip", None))
        # A retry pass recognizes finished cells by status alone.
        self.assertEqual(plan(short, "g", retry, True, False), ("retry", "foreign_cpu"))
        self.assertEqual(plan(done, "g", retry, True, False), ("skip", None))
        self.assertEqual(plan({}, "g", retry, True, False), ("skip", None))

    def test_cells_extra_cells_and_shuffle(self) -> None:
        args = supervisor.parse_args(
            [
                "--phase",
                "time",
                "--out",
                "unused",
                "--cells",
                "softmax:0,gemm:5",
                "--extra-cells",
                "int4_gemm:@B=1,L=1,K=8192,N=7168;",
            ]
        )
        track = supervisor.TRACKS["t1"]
        self.assertEqual(
            supervisor.cell_list(args, track),
            ["softmax:0", "gemm:5", "int4_gemm:@B=1,L=1,K=8192,N=7168"],
        )
        unshuffled = supervisor.cell_list(args, track)
        args.shuffle_seed = 2026
        once = supervisor.cell_list(args, track)
        self.assertEqual(once, supervisor.cell_list(args, track))
        self.assertEqual(sorted(once), sorted(unshuffled))

    def test_track1_cells_and_lists_name_manifest_cases(self) -> None:
        track = supervisor.TRACKS["t1"]
        cells = track.default_cells(None)
        self.assertEqual(len(cells), sum(len(k.cases) for k in manifest.KERNELS))
        self.assertTrue(set(track.skip_memory) <= set(cells))
        self.assertTrue(set(track.guard_aa) <= set(cells))
        self.assertEqual(
            track.default_cells("rope"), [c for c in cells if c.startswith("rope:")]
        )

    def test_fingerprint_covers_the_workers_files(self) -> None:
        names = {p.name for p in supervisor.source_files(supervisor.TRACKS["t1"])}
        self.assertEqual(
            names,
            {
                "protocol.py",
                "trace.py",
                "cbtrace.m",
                "spinner.py",
                "system.py",
                "worker.py",
                "track1.py",
            },
        )


class TestWorkerLog(unittest.TestCase):
    def test_a_crash_is_explained_by_the_logs_last_line(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        log = tmp / "time_softmax__0.log"
        log.write_text("x" * 5000 + "\nTraceback ...\nModuleNotFoundError: pytest\n\n")
        self.assertEqual(supervisor.last_line(log), "ModuleNotFoundError: pytest")
        self.assertIsNone(supervisor.last_line(tmp / "missing.log"))
        # Only what this attempt appended counts.
        size = log.stat().st_size
        self.assertIsNone(supervisor.last_line(log, size))
        with open(log, "a") as f:
            f.write("cbtrace: hooked ...\n")
        self.assertEqual(supervisor.last_line(log, size), "cbtrace: hooked ...")


class TestTuneRecord(unittest.TestCase):
    def test_configs_are_parsed_not_evaluated(self) -> None:
        config = helion.Config(block_sizes=[4, 256], num_warps=2, pid_type="flat")
        self.assertEqual(track1.config_from_repr(repr(config)), config)
        for text in (
            "__import__('os').system('true')",
            "helion.Config(block_sizes=open('x'))",
            "helion.Config(**{'a': 1})",
        ):
            with self.assertRaises(ValueError):
                track1.config_from_repr(text)

    def test_only_a_finished_tune_of_this_code_is_pinned(self) -> None:
        def kernel_fn(x: object, epilogue: object = lambda y: y) -> object:
            return x

        op = SimpleNamespace(HELION_KERNELS=[SimpleNamespace(name="k", fn=kernel_fn)])
        config = helion.Config(block_sizes=[16, 16], num_warps=4)
        good = {
            "status": "tuned",
            "input_hash": "h",
            "source": "s1",
            "effort": "quick",
            "seed": "0",
            "kernels": [{"kernel": "k", "config": repr(config)}],
        }
        env = {
            "METAL_CAMPAIGN_SOURCE": "s1",
            "HELION_AUTOTUNE_EFFORT": "quick",
            "HELION_AUTOTUNE_RANDOM_SEED": "0",
        }
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = tmp / "tune.json"
        with patch.dict("os.environ", env):
            path.write_text(json.dumps(good))
            self.assertEqual(track1.tune_record_configs(op, path, "h"), {"k": config})
            self.assertEqual(track1.tune_record_configs(op, path, "other inputs"), {})
            for key, value in (("status", "error"), ("source", "s0"), ("seed", "1")):
                path.write_text(json.dumps({**good, key: value}))
                self.assertEqual(track1.tune_record_configs(op, path, "h"), {}, key)


class TestTimerBuild(unittest.TestCase):
    def test_cache_directory_follows_the_bench_home(self) -> None:
        with patch.dict("os.environ", {"HELION_METAL_BENCH_HOME": "/x/y"}):
            self.assertEqual(trace.cache_dir(), Path("/x/y/cbtrace"))


def _record(
    cell: str,
    label: str,
    params: dict,
    ratio: float,
    status: str = "ok",
    eager: float | None = None,
) -> dict:
    """A dual-regime time record: Helion 1 ms, MLX ``ratio`` ms (and torch
    eager ``eager`` ms when given), every metric."""
    times = {"helion": (1.0, 1.0), "mlx": (ratio, ratio)}
    if eager is not None:
        times["torch_eager"] = (eager, eager)
    names = list(times)
    blocks = [_block(r, times) for r in ("hold", "handoff") for _ in range(3)]
    by_regime = {
        r: protocol.summarize([b for b in blocks if b["regime"] == r], names, "helion")
        for r in ("hold", "handoff")
    }
    return {
        "cell": cell,
        "label": label,
        "params": params,
        "status": status,
        "providers": {n: {"status": "ok"} for n in names},
        "protocol": {"foreign_proc_pct": 80.0, "foreign_total_pct": 300.0},
        "timing": {
            "blocks": blocks,
            "regimes": ["hold", "handoff"],
            "blocks_per_regime": 3,
            "clean_by_regime": {"hold": 3, "handoff": 3},
            "clean_blocks": 6,
            "summary_by_regime": by_regime,
            "summary": protocol.combine_regimes(by_regime, names, "helion"),
        },
    }


def _synthetic_run(test: unittest.TestCase, eager: bool = False) -> Path:
    """A run directory with four Track 1 records (one supplementary); with
    ``eager``, torch eager is timed too (Helion 4x, 0.5x and 8x faster)."""
    tmp = Path(tempfile.mkdtemp())
    test.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    time_dir = tmp / "t1" / "time"
    time_dir.mkdir(parents=True)
    cells = {
        "softmax:0": ("(2, 4)", {"M": 2, "N": 4}, 2.0, 4.0),
        "softmax:5": ("(2, 8)", {"M": 2, "N": 8}, 0.5, 0.5),
        "gemm:5": ("(4, 4, 4)", {}, 4.0, 8.0),
        # Supplementary shapes never enter the operator or suite figures.
        "int4_gemm:@B=1,L=1,K=8,N=8": (
            "@",
            {"B": 1, "L": 1, "K": 8, "N": 8},
            9.0,
            18.0,
        ),
    }
    for cell, (label, params, ratio, eager_ms) in cells.items():
        path = time_dir / (cell.replace(":", "__") + ".json")
        record = _record(cell, label, params, ratio, eager=eager_ms if eager else None)
        path.write_text(json.dumps(record))
    return tmp


class TestReduce(unittest.TestCase):
    def test_operator_and_suite_geomeans(self) -> None:
        tmp = _synthetic_run(self)
        reduce.main(["--t1", str(tmp / "t1"), "--out", str(tmp / "out")])
        red = json.loads((tmp / "out" / "reduced.json").read_text())
        table = {r["kernel"]: r for r in red["tables"]["legacy_issue"]}
        self.assertAlmostEqual(table["softmax"]["geomean"], 1.0)
        self.assertEqual(table["softmax"]["at_or_above_1"], 1)
        self.assertEqual((table["softmax"]["min"], table["softmax"]["max"]), (0.5, 2.0))
        suite = red["suite"]["legacy_issue"]
        self.assertEqual(suite["shapes"], 3)
        self.assertAlmostEqual(suite["geomean"], math.exp(math.log(4.0) / 3))
        self.assertIsNone(suite["rope_baseline"])  # no RoPE cell here
        for metric in ("gpu", "wall"):
            self.assertAlmostEqual(
                red["suite"][f"legacy_{metric}"]["geomean"], suite["geomean"]
            )
        self.assertEqual(red["t1_statuses"], {"ok": 4})
        self.assertEqual(red["gates"], [[80.0, 300.0]])
        self.assertEqual(len(red["fig3"]["int4_sweep"]), 1)
        self.assertAlmostEqual(red["wake"]["t1:helion"]["median"], 0.05)
        rows = (tmp / "out" / "t1_cells.csv").read_text().splitlines()
        self.assertEqual(len(rows), 1 + 4)

    def test_a_later_run_replaces_the_cells_it_retimed(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        for run, cell, label, ratio in (
            ("main", "softmax:0", "(2, 8)", 2.0),
            ("main", "rope:0", "(8192, 1024)", 2.0),
            ("rerun", "rope:0", "(8192, 1024)", 3.0),
        ):
            (tmp / run / "t1" / "time").mkdir(parents=True, exist_ok=True)
            record = _record(cell, label, {}, ratio)
            if run == "rerun":
                record["manifest_version"] = "nightly-17-v4+mlx-compile+llm-5"
            name = cell.replace(":", "__") + ".json"
            (tmp / run / "t1" / "time" / name).write_text(json.dumps(record))
        out = tmp / "out"
        reduce.main(
            [
                "--t1",
                str(tmp / "main" / "t1"),
                "--t1-rerun",
                str(tmp / "rerun" / "t1"),
                "--out",
                str(out),
            ]
        )
        with open(out / "t1_cells.csv") as f:
            rows = {r["cell"]: r for r in csv.DictReader(f)}
        self.assertEqual(sorted(rows), ["rope:0", "softmax:0"])
        self.assertEqual(rows["rope:0"]["run_dir"], str(tmp / "rerun" / "t1"))
        self.assertEqual(float(rows["rope:0"]["mlx_issue"]), 3.0)
        self.assertEqual(rows["softmax:0"]["run_dir"], "")
        red = json.loads((out / "reduced.json").read_text())
        self.assertEqual(
            red["t1_reruns"],
            [
                {
                    "dir": str(tmp / "rerun" / "t1"),
                    "cells": ["rope:0"],
                    "held": ["rope:0"],
                }
            ],
        )
        # The blocks counted are those of the records the tables take: the
        # re-timed cell's, not the one it replaced.
        self.assertEqual(red["blocks"]["blocks"], 12)
        with self.assertRaises(SystemExit):
            reduce.main(
                [
                    "--t1",
                    str(tmp / "main" / "t1"),
                    "--t1-rerun",
                    str(tmp / "none"),
                    "--out",
                    str(out),
                ]
            )
        # A join that re-times some of an operator's cells on a later manifest
        # and leaves the rest is refused: its MLX bar would mix two arms.
        main2 = tmp / "main2" / "t1" / "time"
        main2.mkdir(parents=True)
        for cell, label in (("rope:0", "(8192, 1024)"), ("rope:1", "(8192, 2048)")):
            name = cell.replace(":", "__") + ".json"
            main2.joinpath(name).write_text(json.dumps(_record(cell, label, {}, 2.0)))
        with self.assertRaisesRegex(SystemExit, "rope would time two MLX arms"):
            reduce.main(
                [
                    "--t1",
                    str(main2.parent),
                    "--t1-rerun",
                    str(tmp / "rerun" / "t1"),
                    "--out",
                    str(out),
                ]
            )
        # So is a re-timed cell that failed, in place of one that finished.
        failed = tmp / "failed" / "t1" / "time"
        failed.mkdir(parents=True)
        record = _record("softmax:0", "(2, 8)", {}, 2.0, status="failed_correctness")
        failed.joinpath("softmax__0.json").write_text(json.dumps(record))
        with self.assertRaisesRegex(SystemExit, "softmax:0 .* in place of an ok"):
            reduce.main(
                [
                    "--t1",
                    str(tmp / "main" / "t1"),
                    "--t1-rerun",
                    str(failed.parent),
                    "--out",
                    str(out),
                ]
            )

        def write(name: str, *records: dict) -> Path:
            d = tmp / name / "t1" / "time"
            d.mkdir(parents=True)
            for r in records:
                d.joinpath(r["cell"].replace(":", "__") + ".json").write_text(
                    json.dumps(r)
                )
            return d.parent

        def join(main: Path, *reruns: Path) -> tuple[list, list, list]:
            return reduce.join_reruns(reduce.load_rows(main), list(reruns))

        main = tmp / "main" / "t1"
        # A re-timed cell must be the same workload as the one it replaces,
        # and one the main run has; a directory counts once.
        moved = write("moved", _record("softmax:0", "(4, 8)", {}, 2.0))
        self.assertIn("another workload", join(main, moved)[2][0])
        extra = write("extra", _record("gemm:0", "(8, 8, 8)", {}, 2.0))
        self.assertIn("no cell of the main run", join(main, extra)[2][0])
        rerun = tmp / "rerun" / "t1"
        self.assertIn("given twice", join(main, rerun, rerun)[2][0])
        # The arm check takes only the operators re-timed, and their cells
        # that can give a timing: a softmax-only re-run joins onto a run whose
        # rope cells mix an ok llm-5 record and an early crash.
        new = _record("rope:0", "(8192, 1024)", {}, 3.0)
        new["manifest_version"] = "nightly-17-v4+mlx-compile+llm-5"
        crashed = _record("rope:1", "(8192, 2048)", {}, 2.0, status="running")
        main3 = write("main3", new, crashed, _record("softmax:0", "(2, 8)", {}, 2.0))
        softmax = write("softmax", _record("softmax:0", "(2, 8)", {}, 2.5))
        self.assertEqual(join(main3, softmax)[2], [])
        _, given, problems = join(main3, rerun)
        self.assertEqual(problems, [])
        self.assertEqual(
            given, [{"dir": str(rerun), "cells": ["rope:0"], "held": ["rope:0"]}]
        )
        # A later directory wins a cell; the provenance credits only it, and a
        # directory left with no cell is refused.
        again = write("again", dict(new))
        both = write("both", dict(new), _record("softmax:0", "(2, 8)", {}, 2.5))
        _, given, problems = join(main3, both, again)
        self.assertEqual(problems, [])
        self.assertEqual(
            given,
            [
                {
                    "dir": str(both),
                    "cells": ["softmax:0"],
                    "held": ["rope:0", "softmax:0"],
                },
                {"dir": str(again), "cells": ["rope:0"], "held": ["rope:0"]},
            ],
        )
        self.assertIn("left with no cell", join(main3, rerun, again)[2][0])
        # A directory without records gets that reason alone.
        self.assertEqual(len(join(main3, tmp / "none")[2]), 1)
        # A main record from a worker that died before building its workload
        # names none: any re-timing of it joins.
        bare = {"cell": "rope:1", "status": "crash", "error": "worker died"}
        main4 = write("main4", dict(new), bare)
        crash_rerun = write(
            "crash_rerun",
            {
                **_record("rope:1", "(8192, 2048)", {}, 3.0),
                "manifest_version": new["manifest_version"],
            },
        )
        self.assertEqual(join(main4, crash_rerun)[2], [])
        # dtype is part of the workload, except for the operators whose whole
        # change at a later manifest the arm check covers.
        f32 = {**_record("softmax:0", "(2, 8)", {}, 2.0), "dtype": "float32"}
        main5 = write("main5", f32)
        bf16 = write("bf16", {**f32, "dtype": "bfloat16"})
        self.assertIn("another workload", join(main5, bf16)[2][0])
        q6k = {
            **_record("q6k_matmul:0", "(1, 4096, 4096)", {}, 2.0),
            "dtype": "float16",
        }
        main6 = write("main6", q6k)
        q6k_new = {
            **q6k,
            "dtype": "float32",
            "manifest_version": new["manifest_version"],
        }
        self.assertEqual(join(main6, write("q6k_new", q6k_new))[2], [])
        # A supplementary cell stays out of the arm check, re-timed or not
        # (here on the port's arm beside suite cells on b13311's); a
        # directory holding only supplementary cells is refused (the
        # campaign's run re-times them beside suite cells).
        sweep = _record("q6k_matmul:@B=1", "(1, 4096, 4096)", {}, 2.0)
        softmax0 = _record("softmax:0", "(2, 8)", {}, 2.0)
        main7 = write(
            "main7", q6k_new, {**q6k_new, "cell": "q6k_matmul:1"}, sweep, softmax0
        )
        self.assertEqual(join(main7, write("sweep", dict(sweep), softmax0))[2], [])
        self.assertIn(
            "holds no suite cell", join(main7, write("sweep_only", dict(sweep)))[2][0]
        )
        # A re-timing whose worker died before building its workload is not
        # compared with the main record (over a failed one it changes nothing).
        bare_rerun = write(
            "bare_rerun", {"cell": "softmax:0", "status": "crash"}, dict(new)
        )
        failed_main3 = write(
            "failed_main3",
            {**softmax0, "status": "failed_correctness"},
            {**new, "manifest_version": None},
        )
        self.assertEqual(join(failed_main3, bare_rerun)[2], [])
        # A later re-run is compared with the cell's workload, not with the
        # unlabelled record an earlier re-run left.
        moved_ok = write("moved_ok", _record("softmax:0", "(4, 8)", {}, 2.5))
        self.assertIn(
            "another workload", join(failed_main3, bare_rerun, moved_ok)[2][0]
        )
        # So does a re-timing that failed again.
        failed_again = {**q6k_new, "cell": "q6k_matmul:2", "status": "crash"}
        main9 = write(
            "main9", q6k_new, {**q6k_new, "cell": "q6k_matmul:1"}, failed_again
        )
        self.assertEqual(join(main9, write("again2", dict(failed_again)))[2], [])
        # A dtype may differ only where the two records are on different arms.
        q6k_f32 = write("q6k_f32", {**q6k, "dtype": "float32"})
        self.assertIn("another workload", join(main6, q6k_f32)[2][0])
        # A later re-run is compared with the record it follows: float16 on
        # llama.cpp b13311 after a float32 re-run on it is another workload.
        q6k_b16 = write("q6k_b16", {**q6k_new, "dtype": "float16"})
        problems = join(main6, write("q6k_new2", q6k_new), q6k_b16)[2]
        self.assertIn("another workload", problems[0])
        # ... and with the cell's dtype on that arm, after a switch away from
        # it and back: float32 on b13311 in the main run, float16 on the
        # earlier arm in a re-run, then float16 on b13311 is refused.
        main10 = write("main10", q6k_new, _record("softmax:0", "(2, 8)", {}, 2.0))
        away = write("away", q6k, _record("softmax:0", "(2, 8)", {}, 2.5))
        self.assertEqual(join(main10, away)[2], [])
        self.assertIn("another workload", join(main10, away, q6k_b16)[2][0])
        # Re-runs of different cells may not leave an operator at two dtypes
        # on one arm either.
        q6k_1 = {**q6k, "cell": "q6k_matmul:1"}
        main11 = write("main11", q6k, q6k_1)
        b16_1 = write("b16_1", {**q6k_new, "cell": "q6k_matmul:1", "dtype": "float16"})
        problems = join(main11, write("b32_0", q6k_new), b16_1)[2]
        self.assertIn("q6k_matmul would time two dtypes", problems[0])
        # Nor may an operator with one arm, where a crashed main cell gave the
        # re-timing nothing to compare with.
        main12 = write(
            "main12",
            {**softmax0, "dtype": "float32"},
            {"cell": "softmax:1", "status": "crash"},
        )
        bf16_1 = write(
            "bf16_1", {**_record("softmax:1", "(2, 16)", {}, 2.0), "dtype": "bfloat16"}
        )
        self.assertIn("softmax would time two dtypes", join(main12, bf16_1)[2][0])
        # A failed re-timing over an ok record sets no workload reference: a
        # later ok re-timing of the cell is refused for nothing else.
        failed_b16 = {**q6k_new, "dtype": "float16", "status": "crash"}
        problems = join(
            main6, write("failed_b16", failed_b16), write("ok_b32", q6k_new)
        )[2]
        self.assertEqual(len(problems), 1)
        self.assertIn("in place of an ok record", problems[0])
        rope16 = write("rope16", {**new, "dtype": "float16"})
        self.assertIn("another workload", join(write("main8", new), rope16)[2][0])
        # The arms llm-6 changed: rms_norm's and the 4-bit operators' torch
        # arms, qk_norm_rope's MLX. Re-timing some of an operator's cells on
        # llm-6 is refused, all of them joins.
        llm6 = "nightly-17-v4+mlx-compile+llm-6"
        for kernel, system in (
            ("rms_norm", "torch"),
            ("qk_norm_rope", "MLX"),
            ("int4_gemm", "torch"),
            ("qmm_affine4", "torch"),
            ("qmv_affine4", "torch"),
        ):
            with self.subTest(kernel=kernel):
                cells = [
                    {
                        **_record(f"{kernel}:{i}", f"({i}, 8)", {}, 2.0),
                        "manifest_version": "nightly-17-v4+mlx-compile+llm-5",
                        "dtype": "float16",
                    }
                    for i in (0, 1)
                ]
                old_run = write(f"{kernel}_old", *cells)
                retimed = [{**c, "manifest_version": llm6} for c in cells]
                some = write(f"{kernel}_some", retimed[0])
                problems = join(old_run, some)[2]
                self.assertEqual(len(problems), 1)
                self.assertIn(f"{kernel} would time two {system} arms", problems[0])
                self.assertEqual(join(old_run, write(f"{kernel}_all", *retimed))[2], [])
                # Their dtype did not change at llm-6: re-timing them all at
                # another one is refused.
                bf16 = [{**c, "dtype": "bfloat16"} for c in retimed]
                problems = join(old_run, write(f"{kernel}_bf16", *bf16))[2]
                self.assertIn("another workload", problems[0])
                # A single run with both arms (a retry pass with later code)
                # is refused too.
                mixed = write(f"{kernel}_mixed", cells[0], retimed[1])
                problems = join(mixed)[2]
                self.assertEqual(len(problems), 1)
                self.assertIn(f"{kernel} would time two {system} arms", problems[0])
                self.assertIn("more than one suite definition", problems[0])
        # int4_gemm's torch eager changed again at llm-7: its cells at llm-6
        # and llm-7 are two arms, those at llm-5, llm-6 and llm-7 three, and
        # all of them at llm-7 one.

        def int4(cell: int, llm: int) -> dict:
            return {
                **_record(f"int4_gemm:{cell}", f"({cell}, 8)", {}, 2.0),
                "manifest_version": f"nightly-17-v4+mlx-compile+llm-{llm}",
                "dtype": "bfloat16",
            }

        llm6_run = write("int4_llm6", int4(0, 6), int4(1, 6), int4(2, 6))
        problems = join(llm6_run, write("int4_llm7_some", int4(0, 7)))[2]
        self.assertEqual(len(problems), 1)
        self.assertIn("int4_gemm would time two torch arms", problems[0])
        three = write("int4_three", int4(0, 5), int4(1, 6), int4(2, 7))
        problem = join(three)[2][0]
        self.assertIn("int4_gemm would time three torch arms", problem)
        self.assertIn("its 3 cells come from more than one suite definition", problem)
        llm7_all = write("int4_llm7_all", int4(0, 7), int4(1, 7), int4(2, 7))
        self.assertEqual(join(llm6_run, llm7_all)[2], [])
        # rope's MLX arm changed at llm-4 and q6k_matmul's at llm-5: a single
        # run with both arms of either is refused as well.
        for kernel, dtypes in (
            ("rope", ("float32", "float32")),
            ("q6k_matmul", ("float16", "float32")),
        ):
            with self.subTest(kernel=kernel):
                before, after = (
                    {
                        **_record(f"{kernel}:{i}", f"({i}, 8)", {}, 2.0),
                        "dtype": dtype,
                    }
                    for i, dtype in enumerate(dtypes)
                )
                after["manifest_version"] = "nightly-17-v4+mlx-compile+llm-7"
                problems = join(write(f"{kernel}_mixed", before, after))[2]
                self.assertEqual(len(problems), 1)
                self.assertIn(f"{kernel} would time two MLX arms", problems[0])

    def test_rope_comes_from_track1_once_it_times_mx_fast_rope(self) -> None:
        # Track 1's rope cell runs 2x MLX's arm, Track 2's rope_fast cell 1.25x
        # mx.fast.rope. Records before manifest llm-4 time composed ops in
        # Track 1, so Track 2's cell stands in for mx.fast.rope; later ones
        # (with manifest_version) time mx.fast.rope themselves.
        for version, figure, composed in ((None, 1.25, 2.0), ("llm-4", 2.0, None)):
            tmp = Path(tempfile.mkdtemp())
            self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
            for track, cell, label, ratio in (
                ("t1", "rope:0", "(8192, 1024)", 2.0),
                ("t2", "rope_fast:512x2048", "512x2048", 1.25),
            ):
                (tmp / track / "time").mkdir(parents=True)
                record = _record(cell, label, {}, ratio)
                if version and track == "t1":
                    record["manifest_version"] = version
                name = cell.replace(":", "__") + ".json"
                (tmp / track / "time" / name).write_text(json.dumps(record))
            out = tmp / "out"
            reduce.main(
                ["--t1", str(tmp / "t1"), "--t2", str(tmp / "t2"), "--out", str(out)]
            )
            red = json.loads((out / "reduced.json").read_text())
            suite = red["suite"]["legacy_issue"]
            self.assertEqual(suite["rope_baseline"], "mx.fast.rope", version)
            self.assertAlmostEqual(suite["geomean"], figure)
            (rope,) = red["tables"]["legacy_issue"]
            self.assertEqual(rope["baseline"], "mx.fast.rope")
            self.assertEqual(red["suite"]["rope_composed_issue"], composed)
        # Each further gate a provider passed has its own error column.
        record = _record("rope:4", "(8192, 16384)", {}, 2.0)
        record["manifest_version"] = "llm-4"
        record["providers"]["helion"]["check"] = {
            "passed": True,
            "unpoisoned": {"max_abs": 4e-3, "gates": {"tables": {"max_abs": 3e-7}}},
        }
        # A check that compared nothing (a wrong shape) reports no maximum.
        record["providers"]["mlx"]["check"] = {
            "passed": False,
            "unpoisoned": {"max_abs": 0.0, "numel": 0},
        }
        (tmp / "t1" / "time" / "rope__4.json").write_text(json.dumps(record))
        reduce.main(
            ["--t1", str(tmp / "t1"), "--t2", str(tmp / "t2"), "--out", str(out)]
        )
        with open(out / "t1_cells.csv") as f:
            (row,) = [r for r in csv.DictReader(f) if r["cell"] == "rope:4"]
        self.assertEqual(
            (row["helion_max_abs"], row["helion_max_abs_tables"]), ("0.004", "3e-07")
        )
        self.assertEqual(row["mlx_max_abs"], "")
        (tmp / "t1" / "time" / "rope__4.json").unlink()
        # Both kinds of record in one run (a retry pass with later code) are
        # refused, as joining them is: RoPE would come from some of its shapes.
        newer = _record("rope:2", "(8192, 4096)", {}, 3.0)
        newer["manifest_version"] = "llm-4"
        (tmp / "t1" / "time" / "rope__2.json").write_text(json.dumps(newer))
        older = _record("rope:0", "(8192, 1024)", {}, 2.0)
        (tmp / "t1" / "time" / "rope__0.json").write_text(json.dumps(older))
        with self.assertRaisesRegex(SystemExit, "rope would time two MLX arms"):
            reduce.main(
                ["--t1", str(tmp / "t1"), "--t2", str(tmp / "t2"), "--out", str(out)]
            )

    def test_a_record_without_its_cell_keeps_its_status(self) -> None:
        tmp = _synthetic_run(self)
        # Written by a worker that died before the supervisor filled it in.
        (tmp / "t1" / "time" / "softmax__9.json").write_text(
            json.dumps({"phase": "time", "status": "timeout"})
        )
        reduce.main(["--t1", str(tmp / "t1"), "--out", str(tmp / "out")])
        red = json.loads((tmp / "out" / "reduced.json").read_text())
        self.assertEqual(red["t1_statuses"], {"ok": 4, "timeout": 1})

    def test_aa_arm_is_paired_in_the_providers_regime(self) -> None:
        # The arm runs 10% slower than Helion under hold and 30% slower under
        # handoff; Helion's own figure comes from hold, so its A/A pairs do.
        names = ["helion", "helion_aa", "mlx"]
        times = {
            "hold": {"helion": (1.0, 1.0), "helion_aa": (1.1, 1.1), "mlx": (4.0, 4.0)},
            "handoff": {
                "helion": (2.0, 2.0),
                "helion_aa": (2.6, 2.6),
                "mlx": (3.0, 3.0),
            },
        }
        blocks = [_block(r, times[r]) for r in ("hold", "handoff") for _ in range(3)]
        by_regime = {
            r: protocol.summarize(
                [b for b in blocks if b["regime"] == r], names, "helion"
            )
            for r in ("hold", "handoff")
        }
        timing = {
            "blocks": blocks,
            "summary_by_regime": by_regime,
            "summary": protocol.combine_regimes(by_regime, names, "helion"),
        }
        self.assertEqual(
            timing["summary"]["providers"]["helion"]["issue_regime"], "hold"
        )
        ratios = reduce.aa_ratios(timing, "helion_aa", "helion", "issue")
        self.assertEqual(_round(ratios), [1.1, 1.1, 1.1])


@unittest.skipIf(importlib.util.find_spec("matplotlib") is None, "needs matplotlib")
class TestReport(unittest.TestCase):
    def test_report_renders_from_reduced_records(self) -> None:
        from benchmarks import run_metal_campaign
        from benchmarks.metal.campaign import report

        tmp = _synthetic_run(self, eager=True)
        out = tmp / "report"
        reduce.main(["--t1", str(tmp / "t1"), "--out", str(out)])
        # No environment.json: the machine and commit are reported unknown.
        pins = run_metal_campaign.pins_for_run(tmp)
        self.assertEqual(
            pins["pinned_versions"]["helion_ref"], "unknown (no environment.json)"
        )
        pins["helion_commit"] = "a" * 40
        (out / "pins.json").write_text(json.dumps(pins))
        t3 = out / "t3_summary.json"
        t3.write_text(
            json.dumps(
                {
                    "headline": "**1.50x** over stock torch.compile",
                    "markdown": "TRACK 3 DETAILS",
                    "numbers": {
                        "graphs": 51,
                        "qualified": 51,
                        "geomean": 1.5,
                        "wins": 40,
                        "gpu": {"n": 51, "geomean": 1.8, "wins": 50},
                        "families": {
                            "pointwise": {"n": 6, "geomean": 1.1, "wins": 5},
                            "norms": {"n": 45, "geomean": 1.6, "wins": 35},
                        },
                    },
                }
            )
        )
        findings = tmp / "findings.md"
        findings.write_text("## What changed since the draft\n\nFINDINGS\n")
        argv = [str(out), "--t3", str(t3), "--findings", str(findings)]
        with patch.object(report, "generator_commit", return_value=("f" * 40, False)):
            report.main([*argv, "--out", str(out)])
        text = (out / "report.md").read_text()
        # The four plots first, then the draft's numbers and the findings,
        # everything else in the appendix.
        self.assertEqual(
            [line for line in text.splitlines() if line.startswith("## ")],
            [
                "## TL;DR",
                "## Plot 1. Operators: torch eager, torch.compile, MLX and Helion",
                "## Plot 2. Model fragments: mlx-lm's code vs one Helion kernel",
                "## Plot 3. Helion as torch.compile's backend vs stock Inductor",
                "## Plot 4. Transformers on Metal: speedups by checkpoint format",
                "## Numbers to update in the draft",
                "## What changed since the draft",
                "## Appendix",
            ],
        )
        head = text.split("## TL;DR")[0]
        self.assertIn("at Helion commit aaaaaaaaa.", head)
        self.assertIn("above 1.00x is faster than the plot's baseline", head)
        tldr = text.split("## TL;DR")[1].split("\n## ")[0]
        bullets = [line for line in tldr.splitlines() if line.startswith("- ")]
        self.assertEqual(
            [b.split(" (Plot")[0] for b in bullets],
            [
                "- **Operators**",
                "- **Model fragments**",
                "- **Helion as torch.compile's backend**",
                "- **Transformers + Helion**",
            ],
        )
        # Track 1's three suite shapes: Helion 4x, 0.5x and 8x torch eager,
        # MLX 2x, 1x and 2x torch eager; Helion 2x, 0.5x and 4x MLX.
        # No fused chain in this run, so no mx.compile in its MLX mapping.
        self.assertIn(
            "against torch eager, Helion **2.52x** (2.52x), MLX 1.59x (1.59x); "
            "Helion against MLX **1.59x** (1.59x), faster on 2 of 3 shapes by "
            "latency (2 by GPU time).",
            tldr,
        )
        suite = {"geomean": 1.34, "gpu": 1.43, "wins": 146, "n": 165}
        chains = report.tldr_lines(
            {"helion": suite},
            {"helion": {**suite, "gpu_wins": 149, "gpu_n": 165}},
            [],
            None,
            None,
            compiled_chains=True,
        )[2]
        self.assertIn(
            "Helion against MLX (mx.compile for the fused chains) **1.34x** (1.43x), "
            "faster on 146 of 165 shapes by latency (149 by GPU time).",
            chains,
        )
        self.assertIn("Model fragments** (Plot 2): not measured in this run.", tldr)
        self.assertIn("**1.50x** in wall time per call (1.80x)", tldr)
        self.assertIn("Transformers + Helion** (Plot 4): measurement pending.", tldr)
        plots = text.split("## Plot 1.")[1].split("## Numbers to update")[0]
        self.assertIn("![Plot 1](plot1_operators.png)", plots)
        self.assertIn("| system | latency geomean vs torch eager |", plots)
        self.assertIn("| Helion | 2.52x | 2/3 | 2.52x |", plots)
        self.assertIn("| MLX | 1.59x | 2/3 | 1.59x |", plots)
        self.assertIn("Shapes: Helion 3 of 3;", plots)
        # Plot 1's Suite column, each operator counted once, beside the table's
        # per-shape figures.
        self.assertIn(
            "Each operator counted once instead of each shape (the geomean of the ",
            plots,
        )
        # The shape Helion trails eager on, its GPU time trailing too: no
        # host-side cause is named.
        self.assertIn(
            "Helion trails torch eager by latency on 1 of 3 shapes, latency (GPU "
            "time): softmax (2, 8) 0.50x (0.50x).\n",
            plots,
        )
        # The summary's own GPU figure; no t3_graphs.csv beside it, so no
        # family GPU and no per-graph chart.
        self.assertIn("| all | 51 | 1.50x (1.80x) | 40 |", plots)
        self.assertIn("| norms | 45 | 1.60x (–) | 35 |", plots)
        self.assertNotIn("plot3_inductor.png", plots)
        self.assertNotIn("TRACK 3 DETAILS", plots)
        self.assertIn("Measurement pending: this run has no Track 4 records", plots)
        appendix = text.split("## Appendix")[1]
        for sub in (
            "### How to read the numbers",
            "### How the numbers were taken",
            "### Machine and software",
            "### Operators against MLX\n",
            "### Operators against MLX, both mappings (the draft's Figure 4)",
            "### Helion against every baseline\n",
            "### Helion against every baseline, per operator",
            "### TorchInductor details",
            "### Method",
            "### Reproduction",
        ):
            self.assertIn(sub, appendix)
        self.assertIn("TRACK 3 DETAILS", appendix)
        self.assertNotIn("### Transformers + Helion details", appendix)
        # Its mx.compile row maps every operator to mx.compile, where Plot 1
        # and the TL;DR take it for the fused chains only.
        every = appendix.split("### Helion against every baseline\n")[1]
        self.assertIn("| mx.compile on every operator |", every.split("###")[0])
        # Plot 1 is latency only; by GPU time it is a table in the appendix.
        self.assertIn("### Plot 1 by GPU time", appendix)
        self.assertIn(
            "| operator | shapes | Helion | torch.compile | MLX (q6k_matmul: "
            "llama.cpp) |",
            appendix,
        )
        self.assertIn("By GPU time: the table above and Plot 1 by GPU time", plots)
        # The chart against MLX, with its own table.
        self.assertIn("| Helion | 1.59x | 2/3 | 1.59x |", appendix)
        self.assertIn("below 1.00x: none.", appendix)
        # The commit that generated the report is named beside the measured one.
        self.assertIn(
            f"measured at Helion commit {'a' * 40}; this report was generated from "
            f"those records by commit {'f' * 40},",
            appendix,
        )
        with self.assertRaises(SystemExit):
            report.main([str(out), "--out", str(out), "--findings", str(tmp / "no.md")])
        self.assertEqual(
            report.table(["cell", "reason"], [["x:0", "TypeError: | for str"]]),
            "| cell | reason |\n|---|---|\n| x:0 | TypeError: \\| for str |",
        )
        self.assertEqual(report.demote("## A\n### B\ntext"), "### A\n#### B\ntext")
        m5 = {
            "chassis": "MacBook Pro, Mac17,7",
            "chip": "Apple M5 Max",
            "soc": "Apple M5 Max (40-core GPU; 18 CPU cores)",
            "ram_gb": 64,
            "macos": "27.2.1 (26B131)",
        }
        self.assertEqual(
            report.machine_short(m5),
            "MacBook Pro, Apple M5 Max (40-core GPU), 64 GB, macOS 27.2.1",
        )
        gpu_only = {**m5, "soc": "Apple M5 Max (40-core GPU)"}
        self.assertIn("(40-core GPU), 64 GB", report.machine_short(gpu_only) or "")
        self.assertIsNone(report.machine_short({"chassis": "unknown machine"}))
        cpu_only = {**m5, "soc": "Apple M1; 8 CPU cores)"}
        self.assertIn("Apple M1, 64 GB", report.machine_short(cpu_only) or "")


@unittest.skipIf(importlib.util.find_spec("matplotlib") is None, "needs matplotlib")
class TestPlot1(unittest.TestCase):
    def test_score_key_outlines_its_white_swatch(self) -> None:
        from benchmarks.metal.campaign import report
        import matplotlib.colors
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(report.SCORE_W, 4))
        try:
            report.score_key(fig, 0.9)
            edges = [
                p
                for p in fig.axes[-1].patches
                if matplotlib.colors.to_hex(p.get_edgecolor()) == report.SCORE_KEY_EDGE
            ]
            self.assertEqual(len(edges), 1)
            self.assertEqual(edges[0].get_x(), 2)  # 1x, the third stop
            # Unclipped: its outer half lies past the key's axes.
            self.assertFalse(edges[0].get_clip_on())
        finally:
            plt.close(fig)

    def test_plot1_scorecard(self) -> None:
        from benchmarks.metal.campaign import report
        import matplotlib
        import matplotlib.pyplot as plt

        def op(kernel: str, mlx_as: str, why: dict, **values: float) -> dict:
            return {
                "kernel": kernel,
                "mlx_as": mlx_as,
                "shapes": 1,
                "values": {k: [v] for k, v in values.items()},
                "why": why,
            }

        ops = [
            op(
                "q6k_matmul",
                report.Q6K_B13311,
                {},
                helion=89.92,
                torch_compile=11.57,
                mlx=38.39,
            ),
            op(
                "int4_gemm",
                "MLX",
                {"torch_compile": "wrong results"},
                helion=3.83,
                mlx=3.59,
            ),
            op("jsd", "mx.compile", {}, helion=14.13, torch_compile=14.03, mlx=6.87),
            op(
                "rope",
                "MLX",
                {"mlx": report.ROPE_NOT_TIMED},
                helion=3.95,
                torch_compile=3.29,
            ),
            op(
                "cross_entropy",
                report.MLX_OPS,
                {},
                helion=2.42,
                torch_compile=2.34,
                mlx=2.44,
            ),
            op("layer_norm-bwd", "MLX", {}, helion=1.47, torch_compile=0.48, mlx=0.84),
        ]
        suite = {"helion": {"wins": 155, "n": 165}}
        figs = []

        def keep(fig: object, out: Path, name: str) -> str:
            figs.append(fig)
            return name

        with patch.object(report, "save", keep):
            name = report.plot_operator_scorecard(
                ops,
                suite,
                Path("."),
                "Apple M5 Max",
                {"torch_eager": {}, "torch_compile": {}},
            )
        self.assertEqual(name, "plot1_operators.png")
        (fig,) = figs
        self.addCleanup(plt.close, fig)
        # One color per system, Plot 4's for Helion, MLX and llama.cpp.
        self.assertEqual(report.T4_HELION_C, report.HELION_C)
        self.assertEqual(
            report.T4_ENGINE_C, {"llamacpp": report.LLAMACPP_C, "mlxlm": report.MLX_C}
        )
        ax = fig.axes[0]
        # Families left to right, sorted by Helion within each; chains marked †.
        self.assertEqual(
            [t.get_text() for t in ax.get_xticklabels()],
            [
                "q6k_matmul",
                "int4_gemm",
                "jsd †",
                "rope",
                "cross_entropy",
                "layer_norm-bwd",
                "all 6 operators",
            ],
        )
        rows = ax.get_yticklabels()
        self.assertEqual(
            [t.get_text() for t in rows],
            ["Helion", "torch.compile\n(Inductor,\nmax-autotune)", "MLX"],
        )
        self.assertEqual(
            [matplotlib.colors.to_hex(t.get_color()) for t in rows],
            [report.HELION_C, report.INDUCTOR_C, report.MLX_C],
        )
        # Every cell prints its value, two decimals below 10x; missing ones a
        # grey dash.
        texts = [t.get_text() for t in ax.texts]
        for value in ("89.9×", "11.6×", "38.4×", "2.42×", "2.44×", "0.48×", "1.47×"):
            self.assertIn(value, texts)
        self.assertEqual(texts.count("—"), 2)
        # The last column, set apart: each system's geomean over the operators, each
        # counted once, top to bottom in the rows' order, under "Suite"; a system
        # without a value on every operator says on how many.
        suite_x = len(ax.get_xticks()) - 1 + report.SCORE_SUITE_GAP + 0.5
        self.assertEqual(
            [t.get_text() for t in ax.texts if t.get_position()[0] == suite_x],
            ["6.39×", "3.59×", "5 of 6", "4.55×", "5 of 6 ‡", "Suite"],
        )
        # The cell colors: white at 1x, green faster, red slower, saturating.
        self.assertEqual(report.score_color(1.0)[0], (1.0, 1.0, 1.0))
        self.assertEqual(
            matplotlib.colors.to_hex(report.score_color(32.0)[0]), report.SCORE_GREEN
        )
        self.assertEqual(
            matplotlib.colors.to_hex(report.score_color(0.25)[0]), report.SCORE_RED
        )
        self.assertTrue(report.score_color(89.9)[1])
        self.assertFalse(report.score_color(1.1)[1])
        # q6k_matmul's third cell: an orange outline with a llama.cpp tag that
        # fits inside it.
        renderer = fig.canvas.get_renderer()
        (tag,) = [t for t in ax.texts if t.get_text() == "llama.cpp"]
        outlines = [
            p
            for p in ax.patches
            if matplotlib.colors.to_hex(p.get_edgecolor()) == report.LLAMACPP_C
        ]
        self.assertEqual(len(outlines), 1)
        box = outlines[0].get_window_extent(renderer)
        tag_box = tag.get_window_extent(renderer)
        self.assertTrue(box.x0 < tag_box.x0 and tag_box.x1 < box.x1)
        # The text from the data.
        notes = " ".join(t.get_text() for t in fig.texts)
        self.assertIn("Helion faster than torch eager on 155 of 165 shapes", notes)
        # A short footnote: what a cell and the Suite column are, what each system
        # is, and what PyTorch's cells of the quantized operators ran.
        self.assertIn("Suite: geomean over operators.", notes)
        self.assertIn(
            'torch.compile: Inductor, mode="max-autotune-no-cudagraphs", '
            "fullgraph=True.",
            notes,
        )
        self.assertIn(
            "MLX: own kernels, else composed ops; †: its composed ops under mx.compile.",
            notes,
        )
        self.assertIn(
            "Orange outline: llama.cpp b13311's Q6_K kernels, which MLX's Suite "
            "value (‡) includes.",
            notes,
        )
        self.assertIn(
            "PyTorch has no Q6_K kernel: q6k_matmul's torch cells dequantize on "
            "every call.",
            notes,
        )
        self.assertIn(
            "4-bit operators: torch eager and torch.compile dequantize on every call.",
            notes,
        )
        self.assertIn(
            "int4_gemm: Helion's format has no scales (0.5 bytes per weight; MLX's "
            "0.5625).",
            notes,
        )
        self.assertNotIn("_weight_int4pack_mm", notes)
        self.assertIn("torch.compile on int4_gemm (wrong results)", notes)
        # Footnote lines fit the figure.
        width = fig.get_window_extent(renderer).width
        for t in fig.texts:
            self.assertLess(t.get_window_extent(renderer).x1, width, t.get_text())

    def test_plot1_suite_cell_fits_at_23_operators(self) -> None:
        # At the suite's width (23 operators), the Suite column's value, tag and
        # mark stay inside their cell.
        from benchmarks.metal.campaign import report
        import matplotlib.pyplot as plt

        def op(kernel: str, mlx_as: str, **values: float) -> dict:
            return {
                "kernel": kernel,
                "mlx_as": mlx_as,
                "shapes": 1,
                "values": {k: [v] for k, v in values.items()},
                "why": {},
            }

        ops = [
            op(f"op{i}", "MLX", helion=1.5, torch_compile=1.2, mlx=1.1)
            for i in range(21)
        ]
        ops += [
            op("rope", "MLX", helion=3.9, torch_compile=3.3),
            op(
                "q6k_matmul",
                report.Q6K_B13311,
                helion=72.4,
                torch_compile=8.4,
                mlx=64.2,
            ),
        ]
        figs = []

        def keep(fig: object, out: Path, name: str) -> str:
            figs.append(fig)
            return name

        with patch.object(report, "save", keep):
            report.plot_operator_scorecard(
                ops, {"helion": {"wins": 23, "n": 23}}, Path("."), "Apple M5 Max", {}
            )
        (fig,) = figs
        self.addCleanup(plt.close, fig)
        ax = fig.axes[0]
        renderer = fig.canvas.get_renderer()
        x0 = len(ops) + report.SCORE_SUITE_GAP
        left = ax.transData.transform((x0, 0))[0]
        right = ax.transData.transform((x0 + 1, 0))[0]
        inside = [
            t
            for t in ax.texts
            if x0 < t.get_position()[0] < x0 + 1 and t.get_text() != "Suite"
        ]
        self.assertEqual(
            sorted(t.get_text() for t in inside),
            sorted(["1.85×", "1.36×", "1.32×", "22 of 23 ‡"]),
        )
        boxes = {t.get_text(): t.get_window_extent(renderer) for t in inside}
        for text, box in boxes.items():
            with self.subTest(text=text):
                self.assertTrue(left < box.x0 and box.x1 < right, (box, left, right))
        # The MLX value and its tag below it do not overlap.
        self.assertFalse(boxes["1.32×"].overlaps(boxes["22 of 23 ‡"]))

    def test_plot1_notes_follow_the_records(self) -> None:
        from benchmarks.metal.campaign import claims
        from benchmarks.metal.campaign import report
        from benchmarks.metal.ops import int4_gemm
        from benchmarks.metal.ops import rope

        # The fixed notes state what the operators' code does.
        self.assertEqual(report.INT4_MLX_BYTES, 0.5 + 4 / int4_gemm.GROUP)
        self.assertIn(
            f"per {int4_gemm.GROUP} weights ({0.5 + 4 / int4_gemm.GROUP:g})",
            report.INT4_GEMM_BYTES,
        )
        tables = 2 / (2 * (rope.Q_HEADS + rope.KV_HEADS))
        self.assertIn(f"add {tables:.1%} to the Q and K bytes", report.ROPE_TABLE_BYTES)
        # What PyTorch ran on the quantized operators comes from each timed
        # cell's recorded dispatches, per system: counts of shapes running the
        # int4 kernel, dequantizing, or recording nothing.
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        (tmp / "t1_cells.csv").write_text(
            "cell,kernel,status,supplementary,torch_eager_kernels,"
            "torch_compile_kernels,torch_eager_issue,torch_compile_issue\n"
            "qmm_affine4:0,qmm_affine4,ok,False,int4pack_mm_x1,int4pack_mm_x1,2.0,2.0\n"
            "qmm_affine4:1,qmm_affine4,ok,False,int4pack_mm_x1,gemm_x1,2.0,2.0\n"
            "int4_gemm:0,int4_gemm,ok,False,copy_x1;gemm_x1,,2.0,\n"
            "qmv_affine4:0,qmv_affine4,ok,False,,gemm_x1,2.0,2.0\n"
            "qmv_affine4:1,qmv_affine4,ok,False,int4pack_mm_x1,gemm_x1,2.0,2.0\n"
        )
        int4 = report.pytorch_int4(tmp)

        def n(timed: int, int4pack: int, unrecorded: int) -> dict[str, int]:
            return {"timed": timed, "int4pack": int4pack, "unrecorded": unrecorded}

        self.assertEqual(
            int4,
            {
                "torch_eager": {
                    "qmv_affine4": n(2, 1, 1),
                    "qmm_affine4": n(2, 2, 0),
                    "int4_gemm": n(1, 0, 0),
                },
                "torch_compile": {
                    "qmv_affine4": n(2, 0, 0),
                    "qmm_affine4": n(2, 1, 0),
                    "int4_gemm": n(0, 0, 0),
                },
            },
        )
        # A cell whose kernel names are only the tracer's placeholders (a
        # dispatch it could not name: "?", or "pso:..." for a pipeline it did
        # not see created) and blits recorded no kernel names: it does not
        # count as dequantizing.
        tmp2 = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp2, ignore_errors=True)
        (tmp2 / "t1_cells.csv").write_text(
            "cell,kernel,status,supplementary,torch_eager_kernels,"
            "torch_compile_kernels,torch_eager_issue,torch_compile_issue\n"
            "qmm_affine4:0,qmm_affine4,ok,False,pso:?x1,?x2;pso:?x1,2.0,2.0\n"
            "qmm_affine4:1,qmm_affine4,ok,False,pso:?x1;int4pack_mm_x1,gemm_x1,2.0,2.0\n"
            "qmm_affine4:2,qmm_affine4,ok,False,pso:?x1;|copyx1,|fillx1,2.0,2.0\n"
        )
        placeholders = report.pytorch_int4(tmp2)
        self.assertEqual(placeholders["torch_eager"]["qmm_affine4"], n(3, 1, 2))
        self.assertEqual(placeholders["torch_compile"]["qmm_affine4"], n(3, 0, 2))
        line = report.quantized_line(
            ["int4_gemm", "q6k_matmul", "qmm_affine4", "qmv_affine4"], int4
        )
        for sentence in (
            (
                "q6k_matmul: torch eager and torch.compile run PyTorch code that "
                "dequantizes the whole weight on every call; Helion and llama.cpp (in "
                "MLX's runtime) read the packed weight."
            ),
            (
                "int4_gemm: torch eager dequantizes the whole weight on every call; "
                "torch.compile has no timing on it."
            ),
            (
                "qmm_affine4: torch eager runs PyTorch's int4 MPS kernel "
                "(_weight_int4pack_mm) on every shape; torch.compile runs PyTorch's int4 "
                "MPS kernel (_weight_int4pack_mm) on 1 of 2 shapes, dequantizes the "
                "whole weight on 1 of 2 shapes."
            ),
            (
                "qmv_affine4: torch eager runs PyTorch's int4 MPS kernel "
                "(_weight_int4pack_mm) on 1 of 2 shapes, recorded no kernel names on 1 "
                "of 2 shapes; torch.compile dequantizes the whole weight on every call."
            ),
        ):
            self.assertIn(sentence, line)
        self.assertIn(
            "int4_gemm, q6k_matmul: torch eager and torch.compile run PyTorch code "
            "that dequantizes the whole weight on every call; Helion reads the "
            "packed weight, as do MLX on int4_gemm and llama.cpp's kernels (in "
            "MLX's runtime) on q6k_matmul. PyTorch's int4 MPS kernel "
            "(_weight_int4pack_mm) has its own packed layout, which these eager "
            "arms do not use.",
            report.quantized_line(["int4_gemm", "q6k_matmul"], {}),
        )
        # Without q6k_matmul, the packed weight's readers are Helion and MLX.
        self.assertIn(
            "Helion and MLX read the packed weight",
            report.quantized_line(["int4_gemm"], {}),
        )
        # The short footnote sums the 4-bit operators' counts per system; with no
        # cell on PyTorch's int4 kernel (records from before manifest llm-6) it
        # says they dequantize on every call.
        four = ["int4_gemm", "qmm_affine4", "qmv_affine4"]
        eager = (n(8, 4, 0), n(15, 12, 0), n(6, 6, 0))
        compiled = (n(8, 4, 0), n(15, 9, 1), n(6, 6, 0))
        counts = {
            "torch_eager": dict(zip(four, eager, strict=True)),
            "torch_compile": dict(zip(four, compiled, strict=True)),
        }
        self.assertIn(
            "4-bit operators: torch runs PyTorch's int4 kernel up to a row cutoff and "
            "dequantizes past it (torch eager: the kernel on 22 of 29 shapes; "
            "torch.compile: the kernel on 19 of 29 shapes, no kernel names on 1).",
            report.quantized_brief(four, counts),
        )
        none = {s: dict.fromkeys(four, n(2, 0, 0)) for s in counts}
        self.assertIn(
            "4-bit operators: torch eager and torch.compile dequantize on every call.",
            report.quantized_brief(four, none),
        )
        # Cells that recorded no kernel names are not counted as dequantizing, nor
        # as on the int4 kernel; a system without a timing is named.
        unnamed = {s: {"qmv_affine4": n(1, 0, 1)} for s in counts}
        self.assertIn(
            "4-bit operators: no torch cell recorded PyTorch's int4 kernel (torch "
            "eager: no kernel names on 1 of 1 shapes; torch.compile: no kernel names "
            "on 1 of 1 shapes).",
            report.quantized_brief(["qmv_affine4"], unnamed),
        )
        untimed = {
            "torch_eager": {"int4_gemm": n(1, 0, 0)},
            "torch_compile": {"int4_gemm": n(0, 0, 0)},
        }
        self.assertIn(
            "4-bit operators: torch eager dequantizes on every call. No timing: "
            "torch.compile on int4_gemm.",
            report.quantized_brief(["int4_gemm"], untimed),
        )
        self.assertIn(
            f"MLX's {report.INT4_MLX_BYTES:g})",
            report.quantized_brief(["int4_gemm"], none),
        )

        # The short MLX note follows the cells a run drew.
        def drawn(kernel: str, mlx_as: str) -> dict:
            return {"kernel": kernel, "mlx_as": mlx_as, "values": {"mlx": [2.0]}}

        for cells, note in (
            ([drawn("rope", "mx.fast.rope")], "MLX: own kernels."),
            (
                [drawn("cross_entropy", report.MLX_OPS), drawn("rope", "mx.fast.rope")],
                "MLX: own kernels, else composed ops.",
            ),
            (
                [drawn("jsd", "mx.compile")],
                "MLX: its composed ops under mx.compile (†).",
            ),
            (
                [drawn("q6k_matmul", report.Q6K_B13311)],
                (
                    "Orange outline: llama.cpp b13311's Q6_K kernels, which MLX's "
                    "Suite value (‡) includes."
                ),
            ),
            ([], ""),
        ):
            with self.subTest(note=note):
                self.assertEqual(report.mlx_brief(cells), note)
        # The regime figures take the shapes timed in both regimes, as
        # reported and held to one, against torch eager and against MLX
        # (mx.compile for the fused chains).
        cols = [
            "cell",
            "kernel",
            "status",
            "supplementary",
            "torch_eager_issue",
            "torch_eager_issue_hold",
            "torch_eager_issue_handoff",
            "mlx_issue",
            "mlx_issue_hold",
            "mlx_issue_handoff",
            "mlx_compile_issue",
            "mlx_compile_issue_hold",
            "mlx_compile_issue_handoff",
        ]
        cells = [
            [
                "softmax:0",
                "softmax",
                "ok",
                "False",
                "4.0",
                "2.0",
                "1.0",
                "2.0",
                "1.0",
                "1.0",
                "",
                "",
                "",
            ],
            [
                "softmax:1",
                "softmax",
                "ok",
                "False",
                "64.0",
                "",
                "",
                "2.0",
                "",
                "",
                "",
                "",
                "",
            ],
            [
                "jsd:0",
                "jsd",
                "ok",
                "False",
                "1.0",
                "1.0",
                "1.0",
                "9.0",
                "9.0",
                "9.0",
                "2.0",
                "4.0",
                "1.0",
            ],
        ]
        (tmp / "t1_cells.csv").write_text(
            "\n".join(",".join(r) for r in [cols, *cells]) + "\n"
        )
        figures = report.regime_figures(tmp)
        self.assertEqual(figures["torch_eager"]["shapes"], 2)
        self.assertAlmostEqual(figures["torch_eager"]["reported"], 2.0)
        self.assertAlmostEqual(figures["torch_eager"]["hold"], 2**0.5)
        self.assertAlmostEqual(figures["torch_eager"]["handoff"], 1.0)
        self.assertEqual(figures["mlx"]["shapes"], 2)
        self.assertAlmostEqual(figures["mlx"]["reported"], 2.0)
        self.assertAlmostEqual(figures["mlx"]["hold"], 2.0)
        # RoPE's rows are the suite against MLX's: a Track 1 mx.fast.rope row
        # without an MLX latency gives way to Track 2's rope_fast.
        with open(tmp / "t1_cells.csv", "a") as f:
            f.write("rope:0,rope,ok,False,1.0,1.0,1.0,,,,,,\n")
        (tmp / "t2_cells.csv").write_text(
            "cell,kernel,status,mlx_issue,mlx_issue_hold,mlx_issue_handoff\n"
            "rope_fast:512,rope_fast,ok,8.0,8.0,8.0\n"
        )
        csv_text = (tmp / "t1_cells.csv").read_text().splitlines()
        csv_text[0] += ",manifest_version"
        csv_text = [csv_text[0]] + [
            line + (",llm-4" if line.startswith("rope:") else ",")
            for line in csv_text[1:]
        ]
        (tmp / "t1_cells.csv").write_text("\n".join(csv_text) + "\n")
        figures = report.regime_figures(tmp)
        self.assertEqual(figures["mlx"]["shapes"], 3)
        self.assertAlmostEqual(figures["mlx"]["reported"], (2.0 * 2.0 * 8.0) ** (1 / 3))
        # The claims table keeps the draft's legacy suite figure, and gives
        # the mx.compile one in its own row.
        red = {
            "suite": {
                "legacy_issue": {"geomean": 1.51, "shapes": 2, "at_or_above_1": 2},
                "legacy_gpu": {"geomean": 1.63, "shapes": 2, "at_or_above_1": 2},
                "compiled_chain_issue": {"geomean": 1.38},
                "compiled_chain_gpu": {"geomean": 1.49},
            },
            "tables": {},
        }
        rows = {
            claim: (w, g) for _, claim, _, w, g, ok in claims.evaluate(red, None) if ok
        }
        self.assertEqual(
            rows["overall geometric mean (rope vs mx.fast.rope)"], ("1.51x", "1.63x")
        )
        self.assertEqual(
            rows[
                "overall geometric mean, mx.compile for the fused chains (not in the "
                "draft)"
            ],
            ("1.38x", "1.49x"),
        )
        # The draft's int4 row figures come from the row sweep at 8192 x 7168:
        # its rows take the sweep's cells, not the suite's at those rows, and
        # all the rows they name.

        def i4(b: int, k: int, n: int, lat: float, gpu: float | None) -> dict:
            p = {"B": b, "L": 1, "K": k, "N": n}
            return {"params": p, "mlx_issue": lat, "mlx_gpu": gpu}

        sweep = [
            i4(1, 8192, 7168, 0.87, 0.72),
            i4(2, 8192, 7168, 0.96, 0.89),
            i4(4, 8192, 7168, 1.15, 1.02),
            i4(16, 8192, 7168, 1.18, 0.99),
        ]
        suite = [i4(1, 8192, 1280, 0.5, 0.4), i4(16, 8192, 7168, 1.11, 0.98)]

        def claim(name: str, *cells: dict) -> tuple[str, str]:
            red["fig3"] = {"int4_gemm": suite, "int4_sweep": list(cells)}
            return claims.values(claims.evaluate(red, None))[name]

        self.assertEqual(claim(claims.I4_FEW, *sweep), ("0.87-1.15x", "0.72-1.02x"))
        self.assertEqual(claim(claims.I4_M16, *sweep), ("1.18x", "0.99x"))
        # Without its 2-row cell the 1-4 row claim has no value; without a GPU
        # time there, none by GPU time.
        self.assertEqual(claim(claims.I4_FEW, sweep[0], *sweep[2:]), ("–", "–"))
        no_gpu = i4(2, 8192, 7168, 0.96, None)
        self.assertEqual(
            claim(claims.I4_FEW, sweep[0], no_gpu, *sweep[2:]), ("0.87-1.15x", "–")
        )


@unittest.skipIf(importlib.util.find_spec("matplotlib") is None, "needs matplotlib")
class TestPlot3(unittest.TestCase):
    def test_inductor_label(self) -> None:
        from benchmarks.metal.campaign import report

        self.assertEqual(
            report.inductor_label({"id": "var_mean_mean_5a1b8c788e4b"}), "var_mean_mean"
        )

    def test_plot3_graphs_along_x(self) -> None:
        from benchmarks.metal.campaign import report
        import matplotlib.colors
        import matplotlib.pyplot as plt

        t3 = {
            "numbers": {
                "qualified": 3,
                "geomean": 1.6,
                "wins": 2,
                "families": {
                    "pointwise": {"n": 1, "geomean": 0.9, "wins": 0},
                    "norms (statistics)": {"n": 2, "geomean": 2.4, "wins": 2},
                },
            }
        }

        def graph(gid: str, fam: str, wall: float, gpu: float) -> dict:
            return {
                "id": gid,
                "family": fam,
                "speedup": wall,
                "gpu_speedup": gpu,
            }

        graphs = [
            graph("pointwise_aa11", "pointwise", 0.9, 1.2),
            graph("var_mean_bb22", "norms (statistics)", 2.0, 3.0),
            graph("mean_var_cc33", "norms (statistics)", 2.9, 4.0),
        ]
        figs = []

        def keep(fig: object, out: Path, name: str) -> str:
            figs.append(fig)
            return name

        with patch.object(report, "save", keep):
            name = report.plot_inductor(t3, graphs, Path("."), "Apple M5 Max")
        self.assertEqual(name, "plot3_inductor.png")
        (fig,) = figs
        self.addCleanup(plt.close, fig)
        (ax,) = fig.axes
        # Families by geomean, graphs by speedup within each, along the x-axis.
        self.assertEqual(
            [t.get_text() for t in ax.get_xticklabels()],
            ["mean_var", "var_mean", "pointwise"],
        )
        # One bar per graph, wall time only, in Helion's color.
        self.assertEqual(
            [round(b.get_height(), 2) for b in ax.patches], [2.9, 2.0, 0.9]
        )
        self.assertEqual(
            {matplotlib.colors.to_hex(b.get_facecolor()) for b in ax.patches},
            {report.HELION_C},
        )
        # Stock Inductor's 1x line in Inductor's color.
        ones = [ln for ln in ax.get_lines() if list(ln.get_ydata()) == [1.0, 1.0]]
        self.assertEqual(
            [matplotlib.colors.to_hex(ln.get_color()) for ln in ones],
            [report.INDUCTOR_C],
        )
        # Every bar prints its value; Helion slower in red.
        values = {t.get_text(): t for t in ax.texts if t.get_rotation() == 90}
        self.assertEqual(set(values), {"2.90×", "2.00×", "0.90×"})
        self.assertEqual(
            matplotlib.colors.to_hex(values["0.90×"].get_color()), report.LOSS_C
        )
        heads = [t.get_text() for t in ax.texts if "faster" in t.get_text()]
        self.assertEqual(
            heads,
            [
                "norms\n(statistics)\n2 graphs, 2 faster\ngeomean 2.40×",
                "pointwise\n1 graph, 0 faster\ngeomean 0.90×",
            ],
        )


@unittest.skipIf(importlib.util.find_spec("matplotlib") is None, "needs matplotlib")
class TestReportTrack4(unittest.TestCase):
    def test_operator_chart_labels_and_notes_clear_each_other(self) -> None:
        from benchmarks.metal.campaign import report
        import matplotlib
        import matplotlib.pyplot as plt

        def op(kernel: str, why: dict[str, str], **values: float) -> dict:
            return {
                "kernel": kernel,
                "mlx_as": "MLX",
                "shapes": 1,
                "values": {k: [v] for k, v in values.items()},
                "why": why,
            }

        # Close bars and missing ones, as in Plot 1: labels of near-equal
        # bars, and notes in place of a missing bar between two labelled ones.
        ops = [
            op("q6k", {}, helion=89.92, torch_compile=11.57, mlx=38.39),
            op("jsd", {}, helion=14.13, torch_compile=14.03, mlx=6.87),
            op("rope", {"mlx": report.ROPE_NOT_TIMED}, helion=3.95, torch_compile=3.29),
            op("int4", {"torch_compile": "wrong results"}, helion=3.83, mlx=3.59),
            op("norm", {}, helion=2.70, torch_compile=2.62, mlx=2.56),
            op("gemm", {}, helion=1.02, torch_compile=0.98, mlx=1.01),
        ]
        figs = []

        def keep(fig: object, out: Path, name: str) -> str:
            figs.append(fig)
            return name

        # At the default DPI, and at one where a box's padding (dpi/72 px)
        # exceeds the placement's 6 px step.
        for dpi in (100, 600):
            with (
                matplotlib.rc_context({"figure.dpi": dpi}),
                patch.object(report, "save", keep),
            ):
                report.plot_operators(
                    ops, Path("."), "M5", report.LAT, "x.png", "torch_eager"
                )
            fig = figs[-1]
            self.addCleanup(plt.close, fig)
            (ax,) = fig.axes
            renderer = fig.canvas.get_renderer()
            frame = ax.get_window_extent(renderer)
            texts = [t for t in ax.texts if t.get_text() != "torch eager = 1x"]
            notes = [t for t in texts if ":" in t.get_text()]
            self.assertEqual(len(notes), 2)
            # Boxes as drawn: a note's white box with its padding.
            boxes = [report.extent(t, renderer) for t in texts]
            for i, a in enumerate(boxes):
                for b in boxes[i + 1 :]:
                    self.assertFalse(a.overlaps(b), (dpi, a, b))
            bars = [p.get_window_extent(renderer) for p in ax.patches]
            for t in notes:
                box = report.extent(t, renderer)
                where = (dpi, t.get_text())
                self.assertTrue(frame.x0 <= box.x0 and box.x1 <= frame.x1, where)
                self.assertTrue(frame.y0 <= box.y0 and box.y1 <= frame.y1, where)
                self.assertFalse(any(box.overlaps(b) for b in bars), where)
                face = t.get_bbox_patch().get_facecolor()[:3]
                self.assertEqual(face, (1.0, 1.0, 1.0))

    def test_value_labels_sit_on_white_boxes_above_lines(self) -> None:
        from benchmarks.metal.campaign import report
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        report.hbar_rows(ax, [{"label": "a", "lat": 1.5, "gpu": 1.7}], "x")
        (label,) = [t for t in ax.texts if t.get_text().startswith("1.50")]
        self.assertEqual(label.get_bbox_patch().get_facecolor()[:3], (1.0, 1.0, 1.0))
        # Above the 1x line and the family geomean lines (zorder 5).
        self.assertGreater(label.get_zorder(), 5)

    def test_plot4_values_and_label_clearance(self) -> None:
        # Values as the figure writes them, and a label over its neighbour raised clear.
        from benchmarks.metal.campaign import report
        import matplotlib.pyplot as plt

        self.assertEqual(
            [report.t4_value(v) for v in (1.004, 1.134, 1.999, 2.04, 6.84)],
            ["1.00×", "1.13×", "2.00×", "2.0×", "6.8×"],
        )
        fig = plt.figure(figsize=(4, 3), dpi=report.DPI)
        self.addCleanup(plt.close, fig)
        ax = fig.add_axes((0.1, 0.1, 0.8, 0.8))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 2)
        renderer = fig.canvas.get_renderer()  # pyrefly: ignore[missing-attribute]
        # The taller bar's label goes above, whichever side it is on, near-equal bars
        # printing different values included; a label clear of its neighbours stays.
        for left, right in ((1.13, 1.14), (1.14, 1.13), (1.1351, 1.1349)):
            for t in list(ax.texts):
                t.remove()
            a = ax.text(
                0.50, 1.0, report.t4_value(left), ha="center", va="bottom", fontsize=8
            )
            b = ax.text(
                0.52, 1.0, report.t4_value(right), ha="center", va="bottom", fontsize=8
            )
            c = ax.text(0.95, 1.0, "2.0×", ha="center", va="bottom", fontsize=8)
            report.t4_unclash(fig, [a, b, c], [left, right, 2.0])
            ea, eb = report.extent(a, renderer), report.extent(b, renderer)
            self.assertFalse(ea.overlaps(eb))
            low, high = (eb, ea) if left > right else (ea, eb)
            self.assertGreaterEqual(high.y0, low.y1)
            unmoved = b if left > right else a
            self.assertEqual(unmoved.get_position()[1], 1.0)
            self.assertEqual(c.get_position()[1], 1.0)
        # Two labels that print the same value sit side by side at the higher one's
        # height, whichever bar is taller, the left one left.
        for t in list(ax.texts):
            t.remove()
        a = ax.text(0.30, 1.02, "1.16×", ha="center", va="bottom", fontsize=8)
        b = ax.text(0.32, 1.0, "1.16×", ha="center", va="bottom", fontsize=8)
        report.t4_unclash(fig, [a, b], [1.1600, 1.1604])
        ea, eb = report.extent(a, renderer), report.extent(b, renderer)
        self.assertFalse(ea.overlaps(eb))
        self.assertEqual(a.get_position()[1], b.get_position()[1])
        self.assertAlmostEqual(a.get_position()[1], 1.02)
        self.assertLess(ea.x1, eb.x0 + 0.5)
        # A third label that overlaps one of the pair lifts both, or neither: the pair
        # stays level.
        for t in list(ax.texts):
            t.remove()
        ax.set_xlim(-0.6, 4.6)
        a = ax.text(-0.21, 1.0, "1240.0×", ha="center", va="bottom", fontsize=8)
        b = ax.text(0.21, 1.0, "1240.0×", ha="center", va="bottom", fontsize=8)
        c = ax.text(0.79, 1.0, "1239.0×", ha="center", va="bottom", fontsize=8)
        report.t4_unclash(fig, [a, b, c], [1240.0, 1240.04, 1239.0])
        # Again after a raised limit (plot_transformers' fit loop): the pair is found again.
        ax.set_ylim(0, 4)
        report.t4_unclash(fig, [a, b, c], [1240.0, 1240.04, 1239.0])
        boxes = [report.extent(t, renderer) for t in (a, b, c)]
        self.assertEqual(a.get_position()[1], b.get_position()[1])
        for i, j in ((0, 1), (0, 2), (1, 2)):
            self.assertFalse(boxes[i].overlaps(boxes[j]), (i, j))
        # Labels of two measurements that print the same value are no pair: a tie within a
        # measurement levels its own two labels.
        for t in list(ax.texts):
            t.remove()
        ax.set_ylim(0, 2)
        d = ax.text(0.21, 1.0, "1240.0×", ha="center", va="bottom", fontsize=8)
        e = ax.text(0.79, 1.0, "1240.0×", ha="center", va="bottom", fontsize=8)
        f = ax.text(1.21, 1.0, "1240.0×", ha="center", va="bottom", fontsize=8)
        report.t4_unclash(fig, [d, e, f], [1240.0, 1240.01, 1240.04], [0, 1, 1])
        self.assertEqual(e.get_position()[1], f.get_position()[1])
        boxes = [report.extent(t, renderer) for t in (d, e, f)]
        for i, j in ((0, 1), (0, 2), (1, 2)):
            self.assertFalse(boxes[i].overlaps(boxes[j]), (i, j))
        # A measurement's two same-value labels are one group even when apart at first:
        # a third label lifting the lower one cannot stack them.
        for t in list(ax.texts):
            t.remove()
        g = ax.text(0.21, 1.0, "1239.0×", ha="center", va="bottom", fontsize=8)
        h = ax.text(0.79, 1.0, "1240.0×", ha="center", va="bottom", fontsize=8)
        k = ax.text(1.21, 1.3, "1240.0×", ha="center", va="bottom", fontsize=8)
        report.t4_unclash(fig, [g, h, k], [1239.0, 1240.0, 1240.04], [0, 1, 1])
        self.assertEqual(h.get_position()[1], k.get_position()[1])
        boxes = [report.extent(t, renderer) for t in (g, h, k)]
        for i, j in ((0, 1), (0, 2), (1, 2)):
            self.assertFalse(boxes[i].overlaps(boxes[j]), (i, j))
        ax.set_xlim(0, 1)
        # A chain: lifting a left label above its right neighbour must not leave it on
        # the label further left; the passes repeat until no two overlap.
        for t in list(ax.texts):
            t.remove()
        chain = [
            ax.text(x, y, s, ha="center", va="bottom", fontsize=8)
            for x, y, s in (
                (0.46, 1.06, "1.24×"),
                (0.50, 1.0, "1.10×"),
                (0.54, 1.0, "1.09×"),
            )
        ]
        report.t4_unclash(fig, chain, [1.24, 1.10, 1.09])
        boxes = [report.extent(t, renderer) for t in chain]
        for i, j in ((0, 1), (0, 2), (1, 2)):
            self.assertFalse(boxes[i].overlaps(boxes[j]), (i, j))
        # The labels of overlapping bars stack in the bars' order.
        self.assertGreaterEqual(boxes[0].y0, boxes[1].y1)
        self.assertGreaterEqual(boxes[1].y0, boxes[2].y1)

    def test_plot4_stacked_labels_stay_inside_their_axes(self) -> None:
        # A tall stack of near-equal labels (each lifted above its right neighbour)
        # ends inside its axes, below the panel's title: the row's y-limit grows.
        from benchmarks.metal.campaign import report
        import matplotlib.pyplot as plt

        rows = [
            {
                "panel": "gguf",
                "checkpoint": "qwen35-27b-gguf",
                "label": label,
                "system": system,
                "baseline": "stock Transformers",
                "speedup": v,
                "speedup_range": [1200.0, 1250.0],
                "rounds": 3,
                "status": "ok",
            }
            for (label, system), v in zip(
                (
                    ("tg128", "llamacpp"),
                    ("tg128", "helion"),
                    ("verify1", "llamacpp"),
                    ("verify1", "helion"),
                    ("verify4", "llamacpp"),
                ),
                (1240.0, 1239.0, 1238.0, 1237.0, 1236.0),
                strict=True,
            )
        ]
        seen: list[bool] = []
        clear: list[bool] = []
        limits: list[tuple[float, ...]] = []

        def check(fig: object, out: Path, name: str) -> str:
            renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
            for ax in fig.axes:  # type: ignore[attr-defined]
                box = ax.get_window_extent(renderer)
                boxes = [
                    report.extent(t, renderer)
                    for t in ax.texts
                    if t.get_text().endswith("×")
                ]
                seen.extend(b.y1 <= box.y1 + 0.5 for b in boxes)
                clear.extend(
                    not a.overlaps(b) for a, b in itertools.combinations(boxes, 2)
                )
            # The GGUF row's three panels (the first three axes) share one limit.
            limits.extend(ax.get_ylim() for ax in fig.axes[:3])  # type: ignore[attr-defined]
            plt.close(fig)  # pyrefly: ignore[bad-argument-type]
            return name

        with patch.object(report, "save", side_effect=check):
            report.plot_transformers({"numbers": {"rows": rows}}, Path("."), "CHIP")
        self.assertEqual(len(seen), 5)
        self.assertTrue(all(seen))
        self.assertTrue(clear and all(clear))
        self.assertEqual(len(set(limits)), 1)
        self.assertGreater(limits[0][1], 1250 * 1.28)

    def test_plot4_footnote(self) -> None:
        # Two short lines in small type: the measurements, with the prefill clause when
        # a drawn checkpoint's first repetitions are listed as capped; then the chip,
        # the rounds the bars took (none when a bar has no count), the range lines,
        # and the GGUF stock path when a GGUF row is drawn, its Qwen3.5 clause with
        # Qwen3.5-27B GGUF. The decode rule is the report text's, not the chart's.
        from benchmarks.metal.campaign import report
        import matplotlib.pyplot as plt

        row = {
            "panel": "gguf",
            "checkpoint": "llama31-8b-gguf",
            "label": "pp2048",
            "system": "helion",
            "baseline": "stock Transformers",
            "speedup": 2.0,
            "rounds": 3,
            "status": "ok",
        }
        seen: list[list[str]] = []
        fits: list[bool] = []

        def capture(fig: object, out: Path, name: str) -> str:
            texts = fig.texts  # type: ignore[attr-defined]
            seen.append([t.get_text() for t in texts])
            renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
            box = fig.get_window_extent(renderer)  # type: ignore[attr-defined]
            boxes = [t.get_window_extent(renderer) for t in texts]
            fits.append(
                all(
                    b.x0 >= 0 and b.y0 >= 0 and b.x1 < box.width and b.y1 <= box.height
                    for b in boxes
                )
            )
            plt.close(fig)  # pyrefly: ignore[bad-argument-type]
            return name

        def footnote(texts: list[str]) -> list[str]:
            return texts[
                texts.index(next(t for t in texts if t.startswith("Decode:"))) :
            ]

        ranged = {**row, "label": "tg128", "rounds": 5, "speedup_range": [1.5, 2.5]}
        qwen = {**row, "checkpoint": "qwen35-27b-gguf"}
        mlx = {**row, "panel": "mlx4", "checkpoint": "llama31-8b-mlx4"}
        listed = {"qwen35-27b-gguf": [{"listed": True}]}
        # Qwen3.5-27B GGUF with a verify bar drawn but no prefill bar: its capped
        # prefill unit adds no clause.
        qwen_verify = {**qwen, "label": "verify4"}
        with patch.object(report, "save", side_effect=capture):
            for t4 in (
                {"numbers": {"rows": [row]}, "decode_rule": "DECODE RULE."},
                {"numbers": {"rows": [row, ranged]}},
                {"numbers": {"rows": [{**row, "rounds": None}]}},
                {"numbers": {"rows": [qwen], "first_rep_capped": listed}},
                {"numbers": {"rows": [mlx], "first_rep_capped": listed}},
                {"numbers": {"rows": [qwen_verify, row], "first_rep_capped": listed}},
            ):
                report.plot_transformers(t4, Path("."), "CHIP")
            # The longest lines: a real chip name, range lines, the capped and Qwen3.5
            # clauses.
            report.plot_transformers(
                {
                    "numbers": {
                        "rows": [
                            qwen,
                            {**qwen, **ranged, "checkpoint": qwen["checkpoint"]},
                        ],
                        "first_rep_capped": listed,
                    }
                },
                Path("."),
                "Apple M5 Max",
            )
            # Prefill bars from prefill-only runs: the cooled clause; with the capped one
            # too, the prefill sentence takes a line of its own.
            cooled_runs = [{"checkpoints": ["qwen35-27b-gguf"], "prefill_depth": 1024}]
            for capped_units in ({}, listed):
                report.plot_transformers(
                    {
                        "numbers": {
                            "rows": [
                                qwen,
                                {**qwen, **ranged, "checkpoint": qwen["checkpoint"]},
                            ],
                            "first_rep_capped": capped_units,
                        },
                        "prefill_runs": cooled_runs,
                    },
                    Path("."),
                    "Apple M5 Max",
                )
        gguf = report.T4_GGUF + "."
        cooled = report.T4_COOLED.format(depth=1024)
        long_chip = (
            "Apple M5 Max; median of 3-5 rounds; thin lines: range."
            + report.T4_GGUF
            + report.T4_GDN
            + "."
        )
        head, _, tail = report.T4_FOOTNOTE.rpartition(" Prefill:")
        self.assertEqual(
            [footnote(texts) for texts in seen],
            [
                [report.T4_FOOTNOTE + ".", "CHIP; median of 3 rounds." + gguf],
                [
                    report.T4_FOOTNOTE + ".",
                    "CHIP; median of 3-5 rounds; thin lines: range." + gguf,
                ],
                [report.T4_FOOTNOTE + ".", "CHIP." + gguf],
                [
                    report.T4_FOOTNOTE + report.T4_CAPPED + ".",
                    "CHIP; median of 3 rounds." + report.T4_GGUF + report.T4_GDN + ".",
                ],
                # The listed checkpoint is not drawn: no capped clause, no GGUF clause.
                [report.T4_FOOTNOTE + ".", "CHIP; median of 3 rounds."],
                [
                    report.T4_FOOTNOTE + ".",
                    "CHIP; median of 3 rounds." + report.T4_GGUF + report.T4_GDN + ".",
                ],
                [
                    report.T4_FOOTNOTE + report.T4_CAPPED + ".",
                    "Apple M5 Max; median of 3-5 rounds; thin lines: range."
                    + report.T4_GGUF
                    + report.T4_GDN
                    + ".",
                ],
                [report.T4_FOOTNOTE + cooled + ".", long_chip],
                [head, "Prefill:" + tail + cooled + report.T4_CAPPED + ".", long_chip],
            ],
        )
        self.assertFalse(any("DECODE RULE." in t for t in seen[0]))
        # Every line fits the figure's width.
        self.assertTrue(all(fits))

    def test_plot4_prefill_tick_names_its_context(self) -> None:
        # With every drawn prefill bar from prefill-only runs, prefill's tick label takes a
        # third line for the context; no two tick labels of a panel overlap, and no tick
        # label reaches the footnote.
        from benchmarks.metal.campaign import report
        import matplotlib.pyplot as plt

        rows = [
            {
                "panel": "gguf",
                "checkpoint": "llama31-8b-gguf",
                "label": label,
                "system": system,
                "baseline": "stock Transformers",
                "speedup": 2.0,
                "rounds": 3,
                "status": "ok",
            }
            for label in report.T4_LABELS
            for system in ("helion", "llamacpp")
        ]
        # A failing prefill row of a checkpoint no prefill-only run re-timed draws no bar,
        # so it does not decide the label.
        failed = {**rows[-1], "checkpoint": "gemma3-12b-gguf", "status": "fail"}
        t4 = {
            "numbers": {"rows": [*rows, failed]},
            "prefill_runs": [
                {"checkpoints": ["llama31-8b-gguf"], "prefill_depth": 1024}
            ],
        }
        checked: list[bool] = []

        def capture(fig: object, out: Path, name: str) -> str:
            renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
            foot = min(
                t.get_window_extent(renderer).y1
                for t in fig.texts  # type: ignore[attr-defined]
                if t.get_text().startswith(("Decode:", "Prefill:"))
            )
            # The lowest separator rule, above the footnote.
            rule = min(
                a.get_window_extent(renderer).y0
                for a in fig.artists  # type: ignore[attr-defined]
            )
            for ax in fig.axes:  # type: ignore[attr-defined]
                labels = [t for t in ax.get_xticklabels() if t.get_text()]
                if not labels:
                    continue
                boxes = [t.get_window_extent(renderer) for t in labels]
                self.assertIn(
                    "Prefill\n2,048\nat 1,024", [t.get_text() for t in labels]
                )
                for a, b in itertools.pairwise(boxes):
                    self.assertLess(a.x1, b.x0)
                self.assertTrue(all(b.y0 > foot for b in boxes))
                self.assertTrue(all(b.y0 > rule for b in boxes))
                checked.append(True)
            plt.close(fig)  # pyrefly: ignore[bad-argument-type]
            return name

        with patch.object(report, "save", side_effect=capture):
            report.plot_transformers(t4, Path("."), "Apple M5 Max")
        self.assertTrue(checked)

    def test_plot4_renders_from_track4_rows(self) -> None:
        from benchmarks import run_metal_campaign
        from benchmarks.metal.campaign import report

        tmp = _synthetic_run(self)
        out = tmp / "report"
        reduce.main(["--t1", str(tmp / "t1"), "--out", str(out)])
        pins = run_metal_campaign.pins_for_run(tmp)
        pins["helion_commit"] = "a" * 40
        (out / "pins.json").write_text(json.dumps(pins))

        def row(panel: str, model: str, label: str, system: str, v: float | None):
            phase = {"pp": "prefill", "tg": "decode", "ve": "verify"}[label[:2]]
            engine = {"helion": "Transformers + Helion", "llamacpp": "llama.cpp"}
            return {
                "panel": panel,
                "checkpoint": f"llama31-8b-{panel}",
                "model": model,
                "phase": phase,
                "label": label,
                "system": system,
                "engine": engine.get(system, "mlx-lm"),
                "baseline": "stock Transformers",
                "speedup": v,
                "speedup_range": None if v is None else [v * 0.9, v * 1.1],
                "status": "ok" if v is not None else "top1 91% < gate",
            }

        rows = [
            row("gguf", "Llama Q4_K_M", "pp2048", "helion", 2.0),
            row("gguf", "Llama Q4_K_M", "tg128", "helion", 0.5),
            row("gguf", "Llama Q4_K_M", "verify4", "helion", 2.0),
            row("gguf", "Llama Q4_K_M", "pp2048", "llamacpp", 2.5),
            row("gguf", "Llama Q4_K_M", "tg128", "llamacpp", 1.2),
            row("gguf", "Llama Q4_K_M", "verify4", "llamacpp", 0.9),
            row("mlx4", "Llama 4-bit", "pp2048", "helion", 1.5),
            row("mlx4", "Llama 4-bit", "tg128", "helion", None),
        ]
        # Decode in both modes; the system's and stock's numbers took their faster one.
        rows[1] |= {
            "system_mode": "own loop",
            "baseline_mode": "synced",
            "modes": {
                "system": {"synced": 30.0, "own loop": 33.0},
                "baseline": {"synced": 66.0, "own loop": 60.0},
            },
        }
        dense = {
            "llama-gguf": {
                "panel": "gguf",
                "model": "Llama Q4_K_M",
                "tokens_identical": True,
                "status": "ok",
                "paths": {
                    "prefill": {
                        "helion_vs_reference_top1": 0.97,
                        "helion_vs_dense": {
                            "top1": 0.95,
                            "kl_mean": 0.01,
                            "kl_max": 0.5,
                        },
                        "reference_vs_dense": {
                            "top1": 0.94,
                            "kl_mean": 0.02,
                            "kl_max": 0.6,
                        },
                    },
                    # Closer to dense on the decode path than Helion: the
                    # precision claim takes the prefill path alone.
                    "decode": {
                        "helion_vs_reference_top1": 0.99,
                        "helion_vs_dense": {
                            "top1": 0.99,
                            "kl_mean": 0.001,
                            "kl_max": 0.05,
                        },
                        "reference_vs_dense": {
                            "top1": 0.98,
                            "kl_mean": 0.0005,
                            "kl_max": 0.04,
                        },
                    },
                },
            },
            # A failed check: shown, but outside the prefill path's count.
            "gemma-gguf": {
                "panel": "gguf",
                "model": "Gemma Q4_K_M",
                "status": "model definition differs from llama.cpp",
                "paths": {
                    "prefill": {
                        "helion_vs_dense": {"top1": 1, "kl_mean": 0.03, "kl_max": 1},
                        "reference_vs_dense": {
                            "top1": 0.9,
                            "kl_mean": 0.01,
                            "kl_max": 0.1,
                        },
                    },
                },
            },
            # No panel: the engine comes from the rows' panel for its model;
            # JSON integers count as numbers; a path the entry lacks has no row.
            "llama-mlx4": {
                "model": "Llama 4-bit",
                "paths": {
                    "prefill": {
                        "helion_vs_dense": {"top1": 1, "kl_mean": 0, "kl_max": 0},
                        "reference_vs_dense": {
                            "top1": 0.9,
                            "kl_mean": 0.01,
                            "kl_max": 0.1,
                        },
                    },
                },
            },
        }
        t4 = out / "t4_summary.json"
        t4.write_text(
            json.dumps(
                {
                    "markdown": "TRACK 4 DETAILS",
                    "helion_commit": "b" * 40,
                    "decode_rule": "DECODE RULE.",
                    "check_paths": {"prefill": "ONE FORWARD", "decode": "STEPPED"},
                    "check_notes": ["GATE NOTE.", "ESTIMATOR NOTE."],
                    "numbers": {"rows": rows, "checks": dense},
                }
            )
        )
        report.main([str(out), "--t4", str(t4), "--out", str(out)])
        self.assertTrue((out / "plot4_transformers.png").exists())
        text = (out / "report.md").read_text()
        self.assertIn("at Helion commit aaaaaaaaa (Plot 4 at bbbbbbbbb).", text)
        # The y-scale note is the text's under the plot (the chart's footnote is two
        # lines); prefill's first repetition only with a summary that records it.
        self.assertIn(
            "The y-axis scale is shared within each row, not between rows.", text
        )
        self.assertNotIn("Prefill is each round's first timed repetition.", text)
        # With a summary that records first repetitions, the prefill sentence.
        summary = json.loads(t4.read_text())
        summary["numbers"]["first_rep_capped"] = {}
        t4.write_text(json.dumps(summary))
        report.main([str(out), "--t4", str(t4), "--out", str(out)])
        self.assertIn(
            "Prefill is each round's first timed repetition.",
            (out / "report.md").read_text(),
        )
        # Every drawn prefill bar from prefill-only runs: the prompt after its context, with
        # the cooldown and the burst named when the summary records them, left unnamed when
        # it does not (a summary from before them).
        drawn = sorted(
            {str(r["checkpoint"]) for r in rows if r.get("label") == "pp2048"}
        )
        for run, want in (
            (
                {"prefill_depth": 1024, "prefill_cool_s": 120, "clock_up_s": 1.0},
                (
                    "after a 120 s GPU cooldown, Transformers and mlx-lm run 1 s of dense "
                    "float16 matmuls"
                ),
            ),
            (
                {"prefill_depth": 1024},
                "after a GPU cooldown, Transformers and mlx-lm run a clock-up",
            ),
        ):
            summary["prefill_runs"] = [
                {"checkpoints": drawn, "helion_head": "e" * 40, "dir": "P/t4", **run}
            ]
            t4.write_text(json.dumps(summary))
            report.main([str(out), "--t4", str(t4), "--out", str(out)])
            text = (out / "report.md").read_text()
            self.assertIn("Prefill is one 2,048-token prompt after a 1,024-token", text)
            self.assertIn(want, text)
        del summary["prefill_runs"]
        t4.write_text(json.dumps(summary))
        # Track 4 from several run directories at different heads names each.
        two = {
            "helion_commit": "b" * 40,
            "runs": [
                {"helion_head": "b" * 40, "checkpoints": ["llama31-8b-gguf"]},
                {"helion_head": "c" * 40, "checkpoints": ["qwen35-27b-gguf"]},
            ],
        }
        header = "\n".join(report.header_lines(pins, "Apple M5 Max", two))
        self.assertIn(
            "(Plot 4 at bbbbbbbbb for Llama 3.1 8B GGUF and ccccccccc for Qwen3.5-27B "
            "GGUF). One command takes every number here: `python "
            "benchmarks/run_metal_campaign.py run OUT` (Appendix: Reproduction), except "
            "Plot 4, which joins 2 Track 4 run directories, each run on its own.",
            header,
        )
        # The Plot 4 heads show without the report's own commit too.
        bare = "\n".join(
            report.header_lines(
                {**pins, "helion_commit": None, "pinned_versions": {}}, "M5", two
            )
        )
        self.assertIn("(Plot 4 at bbbbbbbbb for Llama 3.1 8B GGUF and", bare)
        tldr = text.split("## TL;DR")[1].split("\n## ")[0]
        # Geomeans over models: Helion's per phase, the engine's over every measurement.
        self.assertIn(
            "over stock Transformers on GGUF Q4_K_M checkpoints, prefill **2.00x** and "
            "decode **0.50x** (llama.cpp: 1.39x over stock across measurements); over "
            "stock Transformers on MLX 4-bit checkpoints, prefill **1.50x** (mlx-lm: – "
            "over stock across measurements) (geomean over models).",
            tldr,
        )
        plot4 = text.split("## Plot 4.")[1].split("## Numbers to update")[0]
        self.assertIn("![Plot 4](plot4_transformers.png)", plot4)
        self.assertIn("failed: Llama 4-bit tg128 (helion): top1 91% < gate.", plot4)
        self.assertIn("(the dashed line at 1x)", plot4)
        self.assertIn("DECODE RULE.", plot4)
        self.assertIn("over llama.cpp and mlx-lm directly: Appendix.", plot4)
        self.assertIn(
            "Below stock Transformers, to be looked at before publishing: "
            "Llama Q4_K_M verify4 llama.cpp 0.90x.",
            plot4,
        )
        self.assertIn(
            "| Llama Q4_K_M | llama.cpp | prefill | 1.0e-02 / 5.0e-01, 95.0% | "
            "2.0e-02 / 6.0e-01, 94.0% | 97.0% | yes |",
            plot4,
        )
        self.assertIn(
            "| Llama Q4_K_M | llama.cpp | decode | 1.0e-03 / 5.0e-02, 99.0% | "
            "5.0e-04 / 4.0e-02, 98.0% | 99.0% | yes |",
            plot4,
        )
        self.assertIn(
            "| Llama 4-bit | mlx-lm | prefill | 0.0e+00 / 0.0e+00, 100.0% | "
            "1.0e-02 / 1.0e-01, 90.0% | – | – |",
            plot4,
        )
        self.assertNotIn("| Llama 4-bit | mlx-lm | decode |", plot4)
        self.assertIn(
            "- prefill: ONE FORWARD.\n- decode: STEPPED.\n\nGATE NOTE.\n\nESTIMATOR NOTE.\n",
            plot4,
        )
        self.assertIn(
            "On the prefill path, Helion's mean KL to dense fp32 is at most the "
            "engine's on 2 of 2 checkpoints whose check passed.",
            plot4,
        )
        self.assertIn(
            "| Llama Q4_K_M | Transformers + Helion | 30.0 | 33.0 | 66.0 | 60.0 | "
            "own loop / synced |",
            text.split("### Transformers + Helion details")[1].split("\n### ")[0],
        )
        details = text.split("### Transformers + Helion details")[1]
        self.assertIn("TRACK 4 DETAILS", details.split("\n### ")[0])
        self.assertIn("One command takes every number here", text.split("## TL;DR")[0])
        self.assertIn("Plot 4 comes from Track 4 of the same run", text)
        # This render had no Track 3 summary, so the call shown takes none.
        self.assertIn("\n  --t4 t4_summary.json \\\n", text)
        self.assertNotIn("--t3 OUT/report", text)
        with patch.object(report, "generator_commit", return_value=None):
            shown = report.reproduction_lines(
                pins, None, {"numbers": {"rows": rows}}, True
            )
        self.assertIn(
            "  --t3 OUT/report/t3_summary.json --t4 t4_summary.json \\", shown
        )

        # Every row failed: the records are reported, not called pending, and
        # no chart is drawn.
        failed = [dict(r) for r in rows]
        for r in failed:
            r.update(speedup=None, status="top1 50% < gate")
        t4.write_text(json.dumps({"numbers": {"rows": failed}}))
        (out / "plot4_transformers.png").unlink()
        report.main([str(out), "--t4", str(t4), "--out", str(out)])
        text = (out / "report.md").read_text()
        self.assertFalse((out / "plot4_transformers.png").exists())
        self.assertIn("(Plot 4): no Helion row passed its checks", text)
        plot4 = text.split("## Plot 4.")[1].split("## Numbers to update")[0]
        self.assertNotIn("Measurement pending", plot4)
        self.assertIn("No Transformers + Helion row passed its checks.", plot4)
        self.assertIn("Llama Q4_K_M pp2048 (helion): top1 50% < gate", plot4)
        # No chart, so no bar or axis is described.
        self.assertIn("Each speedup is over stock Transformers on the same file", plot4)
        self.assertNotIn("Each bar", plot4)
        self.assertNotIn("y-axis", plot4)
        # Without the summary's decode rule the report states none.
        self.assertNotIn("faster mode", plot4)
        # Checks without timing rows: the checks are shown, timing is pending.
        t4.write_text(json.dumps({"numbers": {"rows": [], "checks": dense}}))
        report.main([str(out), "--t4", str(t4), "--out", str(out)])
        text = (out / "report.md").read_text()
        self.assertIn("(Plot 4): timing pending", text)
        plot4 = text.split("## Plot 4.")[1].split("## Numbers to update")[0]
        self.assertIn(
            "Timing pending: Track 4's summary has no timing rows yet.", plot4
        )
        self.assertNotIn("Measurement pending", plot4)
        self.assertIn("| Llama Q4_K_M | llama.cpp | prefill |", plot4)
        # No details section to point at without markdown or decode modes.
        self.assertNotIn("### Transformers + Helion details", text)
        self.assertNotIn("its commit, pins and method", text)
        # A named summary that is not there is refused, not rendered as pending.
        with self.assertRaises(SystemExit):
            report.main([str(out), "--t4", str(tmp / "no.json"), "--out", str(out)])

    def test_plot1_names_a_host_side_cause_only_within_one_regime(self) -> None:
        from benchmarks.metal.campaign import report

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        base = {"status": "ok", "supplementary": "False", "regimes": "hold+handoff"}
        cells = [
            # Both latencies from hold; in hold Helion trails by latency
            # while its GPU time is shorter: host-side.
            {
                "cell": "layer_norm:0",
                "kernel": "layer_norm",
                "label": "a",
                "torch_eager_issue": "0.9",
                "torch_eager_gpu": "1.2",
                "helion_issue_regime": "hold",
                "torch_eager_issue_regime": "hold",
                "torch_eager_issue_hold": "0.9",
                "torch_eager_gpu_hold": "1.2",
            },
            # The latencies come from different regimes: no cause.
            {
                "cell": "layer_norm:1",
                "kernel": "layer_norm",
                "label": "b",
                "torch_eager_issue": "0.9",
                "torch_eager_gpu": "1.2",
                "helion_issue_regime": "hold",
                "torch_eager_issue_regime": "handoff",
                "torch_eager_issue_hold": "0.9",
                "torch_eager_gpu_hold": "1.2",
            },
            # One regime ran: the unsuffixed ratios are that regime's.
            {
                "cell": "layer_norm:2",
                "kernel": "layer_norm",
                "label": "c",
                "regimes": "hold",
                "torch_eager_issue": "0.9",
                "torch_eager_gpu": "1.2",
                "helion_issue_regime": "hold",
                "torch_eager_issue_regime": "hold",
            },
        ]
        keys = list(dict.fromkeys(k for c in cells for k in {**base, **c}))
        with open(tmp / "t1_cells.csv", "w") as f:
            f.write(",".join(keys) + "\n")
            for c in cells:
                row = {**base, **c}
                f.write(",".join(row.get(k, "") for k in keys) + "\n")
        losses = report.eager_losses(tmp)
        self.assertEqual(
            [(x["shape"], x["host"]) for x in losses],
            [("layer_norm a", True), ("layer_norm b", False), ("layer_norm c", True)],
        )

    def test_rope_accuracy_names_each_reference(self) -> None:
        from benchmarks.metal.campaign import report

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        base = {"kernel": "rope", "supplementary": "False", "status": "ok"}
        rows = [
            {
                **base,
                "cell": f"rope:{i}",
                "manifest_version": "llm-4",
                "torch_eager_max_abs": str(e),
                "helion_max_abs": str(e),
                "mlx_max_abs": str(m),
                "torch_eager_max_abs_tables": "2e-07",
                "helion_max_abs_tables": str(h),
            }
            for i, (e, m, h) in enumerate(
                ((2.5e-4, 2.6e-4, 1e-7), (4.3e-3, 5e-3, 3e-7))
            )
        ]
        keys = list(rows[0])
        with open(tmp / "t1_cells.csv", "w") as f:
            f.write(",".join(keys) + "\n")
            f.writelines(",".join(r[k] for k in keys) + "\n" for r in rows)
        self.assertEqual(
            report.rope_accuracy(tmp),
            "RoPE accuracy, largest |error| over Track 1's 2 rope shapes: against "
            "RoPE as exact math (float64 angles): torch eager 4.3e-03, Helion "
            "4.3e-03, MLX (mx.fast.rope) 5.0e-03; the table readers against the "
            "float64 product of their tables (FP32 gate): torch eager 2.0e-07, "
            "Helion 3.0e-07.",
        )
        # Earlier records hold no such rows.
        Path(tmp / "t1_cells.csv").write_text(
            "cell,kernel,supplementary,status\nrope:0,rope,False,ok\n"
        )
        self.assertIsNone(report.rope_accuracy(tmp))

    def test_every_baseline_tables_keep_one_mlx_arm_for_rope(self) -> None:
        from benchmarks.metal.campaign import report

        old = {"kernel": "rope", "mlx_issue": 2.0, "mlx_gpu": 2.0}
        new = {**old, "mlx_issue": 3.0, "mlx_gpu": 3.0, "manifest_version": "llm-4"}
        # Beside a row that timed mx.fast.rope, the composed-op row is left
        # out of MLX's figures, not averaged with it.
        mlx = report.baseline_stats([old, new])[0]
        self.assertEqual(mlx["name"], "mlx")
        self.assertAlmostEqual(mlx["issue"][0], 3.0)
        self.assertEqual(mlx["issue"][1:], (1, 1))
        self.assertEqual(mlx["left_out"][0], {report.COMPOSED_ROPE: 1})
        self.assertIn(
            "| rope | 2 | 3.00x (3.00x) | – |",
            report.operator_baseline_table([old, new]),
        )
        # Without such rows, the composed-op rows are MLX's arm; so too per
        # metric, beside a versioned row without an MLX ratio, as in reduce.
        self.assertAlmostEqual(report.baseline_stats([old])[0]["issue"][0], 2.0)
        untimed = {"kernel": "rope", "manifest_version": "llm-4"}
        self.assertAlmostEqual(
            report.baseline_stats([old, untimed])[0]["issue"][0], 2.0
        )

    def test_q6k_baseline_follows_the_cells(self) -> None:
        """Track 1's q6k_matmul MLX arm is llama.cpp b13311's kernels in
        records from manifest llm-5 on, ExecuTorch's port before, and both
        for records that mix them; the charts, their notes and the machine
        table say which, from a pins.json of either age."""
        from benchmarks import run_metal_campaign
        from benchmarks.metal.campaign import report

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        pins = run_metal_campaign.pins_for_run(tmp)
        pins["machine"] = {"chip": "M5 Max"}
        old_pins = json.loads(json.dumps(pins))
        versions = old_pins["pinned_versions"]
        versions["llama_cpp_q6k"] = versions.pop("llama_cpp_q6k_until_llm4")
        port = "nightly-17-v4+mlx-compile+llm-4"
        new = "nightly-17-v4+mlx-compile+llm-5"
        for found, token, phrase, pinned in (
            ([port], reduce.Q6K_PORT, "ExecuTorch", ["8c3f75df"]),
            ([new], reduce.Q6K_B13311, "b13311", ["b13311"]),
            (["llm-12"], reduce.Q6K_B13311, "b13311", ["b13311"]),
            ([port, new], reduce.Q6K_MIXED, "both", ["b13311", "8c3f75df"]),
        ):
            with self.subTest(found=found):
                cells = [
                    {
                        "cell": f"q6k_matmul:{i}",
                        "kernel": "q6k_matmul",
                        "label": "a",
                        "status": "ok",
                        "supplementary": "False",
                        "mlx_issue": "2.0",
                        "manifest_version": version,
                    }
                    for i, version in enumerate(found)
                ]
                Path(tmp / "t1_cells.csv").write_text(
                    "\n".join(
                        [",".join(cells[0])] + [",".join(c.values()) for c in cells]
                    )
                    + "\n"
                )
                (q6k,) = report.operator_rows(tmp, "issue")
                self.assertEqual(q6k["mlx_as"], token)
                self.assertIn(phrase, report.mlx_meaning([q6k]))
                rows = report.suite_cells(tmp)
                self.assertEqual(reduce.q6k_baseline(rows), token)
                table = report.machine_table(pins, None, token)
                (line,) = [x for x in table.splitlines() if "llama.cpp Q6_K" in x]
                for pin in pinned:
                    self.assertIn(pin, line)
        # A pins.json from before llm-5 names the port as llama_cpp_q6k.
        table = report.machine_table(old_pins, None, reduce.Q6K_PORT)
        self.assertIn("8c3f75df", table)
        # No q6k_matmul rows: this checkout's manifest names the arm.
        self.assertEqual(reduce.q6k_baseline([]), reduce.Q6K_B13311)

    def test_plot1_divides_median_times(self) -> None:
        """Another system's speedup over the baseline divides their median
        times, not their speedup columns: in a single-regime record those
        are medians of per-block ratios to Helion (Helion 1, 2, 3 ms over
        three blocks; torch eager 1, 4, 12; MLX 3, 2, 9: medians 2 and 3 of
        the ratios, 4 and 3 of the times), whose quotient would put MLX
        behind torch eager (0.67x) where its time is ahead (1.33x)."""
        from benchmarks.metal.campaign import report

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        row = {
            "cell": "rms_norm:0",
            "kernel": "rms_norm",
            "label": "a",
            "status": "ok",
            "supplementary": "False",
            "torch_eager_issue": "2.0",
            "mlx_issue": "3.0",
            "helion_issue_ms": "2.0",
            "torch_eager_issue_ms": "4.0",
            "mlx_issue_ms": "3.0",
        }
        Path(tmp / "t1_cells.csv").write_text(
            ",".join(row) + "\n" + ",".join(row.values()) + "\n"
        )
        (rms,) = report.operator_rows(tmp, "issue", "torch_eager")
        self.assertEqual(rms["values"]["helion"], [2.0])
        self.assertAlmostEqual(rms["values"]["mlx"][0], 4 / 3)

    def test_plot1_rope_baseline_follows_the_cells(self) -> None:
        from benchmarks.metal.campaign import report

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        t1 = {
            "cell": "rope:0",
            "kernel": "rope",
            "label": "a",
            "status": "ok",
            "supplementary": "False",
            "mlx_issue": "2.0",
            "torch_compile_issue": "4.0",
            "torch_compile_status": "ok",
            "helion_issue_ms": "1.0",
            "mlx_issue_ms": "2.0",
            "torch_compile_issue_ms": "4.0",
        }
        Path(tmp / "t1_cells.csv").write_text(
            ",".join(t1) + "\n" + ",".join(t1.values()) + "\n"
        )
        # Without Track 2's cells, RoPE's 1x is Track 1's composed-op MLX arm.
        (rope,) = report.operator_rows(tmp, "issue")
        self.assertEqual(rope["mlx_as"], "MLX composed ops")
        self.assertEqual(rope["values"], {"helion": [2.0], "torch_compile": [0.5]})
        self.assertIn(
            "its composed ops for RoPE (no mx.fast.rope timing from Track 2)",
            report.mlx_meaning([rope]),
        )
        t2 = {"cell": "rope_fast:0", "kernel": "rope_fast", "status": "ok"}
        t2 |= {"mlx_issue": "1.25"}
        Path(tmp / "t2_cells.csv").write_text(
            ",".join(t2) + "\n" + ",".join(t2.values()) + "\n"
        )
        (rope,) = report.operator_rows(tmp, "issue")
        self.assertEqual(rope["mlx_as"], "mx.fast.rope")
        self.assertEqual(rope["values"], {"helion": [1.25]})
        self.assertEqual(rope["why"]["torch_compile"], "not timed against mx.fast.rope")
        # Track 2 without this metric: Track 1's arm again, as reduce does.
        self.assertEqual(
            report.operator_rows(tmp, "gpu")[0]["mlx_as"], "MLX composed ops"
        )
        # Against torch eager, MLX has no RoPE bar from such records.
        (rope,) = report.operator_rows(tmp, "issue", "torch_eager")
        self.assertEqual(
            rope["why"]["mlx"], "mx.fast.rope not timed against torch eager"
        )
        # Records from manifest llm-4 on time mx.fast.rope in Track 1 itself:
        # it is RoPE's MLX against MLX and against torch eager alike.
        t1 |= {
            "manifest_version": "llm-4",
            "torch_eager_issue": "8.0",
            "torch_eager_issue_ms": "8.0",
        }
        Path(tmp / "t1_cells.csv").write_text(
            ",".join(t1) + "\n" + ",".join(t1.values()) + "\n"
        )
        (rope,) = report.operator_rows(tmp, "issue")
        self.assertEqual(rope["mlx_as"], "mx.fast.rope")
        self.assertEqual(
            rope["values"],
            {"helion": [2.0], "torch_compile": [0.5], "torch_eager": [0.25]},
        )
        (rope,) = report.operator_rows(tmp, "issue", "torch_eager")
        self.assertEqual(
            rope["values"],
            {"helion": [8.0], "torch_compile": [2.0], "mlx": [4.0]},
        )
        self.assertEqual(rope["why"], {})
        # Beside an earlier composed-op row, MLX's bar takes the versioned row
        # only and names why the other has none.
        old = {**t1, "cell": "rope:1", "label": "b", "manifest_version": ""}
        failed = {
            **t1,
            "cell": "rope:2",
            "label": "c",
            "mlx_issue": "",
            "mlx_issue_ms": "",
            "mlx_status": "failed_correctness",
        }
        keys = list(dict.fromkeys([*t1, *old, *failed]))
        with open(tmp / "t1_cells.csv", "w") as f:
            f.write(",".join(keys) + "\n")
            f.writelines(
                ",".join(str(row.get(k, "")) for k in keys) + "\n" for row in (t1, old)
            )
        (rope,) = report.operator_rows(tmp, "issue", "torch_eager")
        self.assertEqual(rope["values"]["mlx"], [4.0])
        self.assertEqual(len(rope["values"]["helion"]), 2)
        self.assertEqual(rope["why"]["mlx"], report.ROPE_NOT_TIMED)
        # mx.fast.rope that failed its check is wrong, not untimed.
        with open(tmp / "t1_cells.csv", "w") as f:
            f.write(",".join(keys) + "\n")
            f.write(",".join(str(failed.get(k, "")) for k in keys) + "\n")
        (rope,) = report.operator_rows(tmp, "issue", "torch_eager")
        self.assertNotIn("mlx", rope["values"])
        self.assertEqual(rope["why"]["mlx"], "wrong results")


class TestJoinedTrack4(unittest.TestCase):
    def test_a_joined_summary_is_recognized(self) -> None:
        # The report step keeps a Track 4 summary that joins run directories; one directory,
        # a missing or an unreadable summary is reduced again.
        from benchmarks import run_metal_campaign as rmc

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        summary = tmp / "t4_summary.json"
        self.assertEqual(rmc.joined_run_directories(summary), [])
        summary.write_text(json.dumps({"runs": [{"dir": "a"}]}))
        self.assertEqual(rmc.joined_run_directories(summary), [])
        summary.write_text('{"runs": [')
        self.assertEqual(rmc.joined_run_directories(summary), [])
        summary.write_text(json.dumps({"runs": [{"dir": "a"}, {"dir": "b c"}]}))
        self.assertEqual(rmc.joined_run_directories(summary), ["a", "b c"])
        # One run directory joined with a verify-only or prefill-only run is a join too.
        summary.write_text(
            json.dumps({"runs": [{"dir": "a"}], "prefill_runs": [{"dir": "p"}]})
        )
        self.assertEqual(rmc.joined_run_directories(summary), ["a"])
        summary.write_text(
            json.dumps({"runs": [{"dir": "a"}], "verify_runs": [{"dir": "v"}]})
        )
        self.assertEqual(rmc.joined_run_directories(summary), ["a"])
        # A recorded path is relative to the summary's directory.
        summary.write_text(
            json.dumps(
                {"runs": [{"dir": "a", "path": "../a"}, {"dir": "b", "path": "b"}]}
            )
        )
        self.assertEqual(
            rmc.joined_run_directories(summary),
            [str((tmp / ".." / "a").resolve()), str((tmp / "b").resolve())],
        )

    def test_a_joined_summary_matches_its_own_run(self) -> None:
        # The report step keeps a joined summary only if its entry for OUT/t4 is that run as
        # its settings hold it: a summary copied from another campaign is refused.
        from benchmarks import run_metal_campaign as rmc

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        t4 = tmp / "t4"
        t4.mkdir()
        (t4 / "settings.json").write_text(
            json.dumps(
                {
                    "request": {
                        "helion_head": "a" * 40,
                        "checkpoints": ["llama31-8b-gguf"],
                        "python": "3.14.10",
                        "torch": "2.16.0",
                    },
                    "chip": "Apple M5 Max",
                }
            )
        )
        (tmp / "report").mkdir()
        summary = tmp / "report" / "t4_summary.json"
        ours = {
            "path": "../t4",
            "helion_head": "a" * 40,
            "checkpoints": ["llama31-8b-gguf"],
            "python": "3.14.10",
            "torch": "2.16.0",
            "chip": "Apple M5 Max",
        }
        other = {**ours, "path": "../b"}
        summary.write_text(json.dumps({"runs": [ours, other]}))
        self.assertIsNone(rmc.joined_entry_problem(summary, t4))
        summary.write_text(
            json.dumps({"runs": [{**ours, "chip": "Apple M4 Max"}, other]})
        )
        self.assertIn(
            "differs from it: chip", rmc.joined_entry_problem(summary, t4) or ""
        )
        summary.write_text(json.dumps({"runs": [other, {**other, "path": "../c"}]}))
        self.assertIn("records no path to", rmc.joined_entry_problem(summary, t4) or "")

    def test_reproduction_of_a_joined_summary(self) -> None:
        # The Reproduction appendix gives the multi-directory reduce (the record's flag only
        # when the summary has one; paths quoted).
        from benchmarks.metal.campaign import report

        t4 = {
            "numbers": {
                "rows": [
                    {"baseline": "stock Transformers", "status": "ok", "speedup": 1.5}
                ]
            },
            "runs": [
                {"dir": "A/t4", "helion_head": "a" * 40, "checkpoints": ["x"]},
                {"dir": "B dir/t4", "helion_head": "b" * 40, "checkpoints": ["y"]},
            ],
            "msl_identity": {"heads": []},
        }
        pins = {"helion_commit": "c" * 40, "machine": {}, "pinned_versions": {}}
        text = "\n".join(report.reproduction_lines(pins, None, t4, False))
        self.assertIn("Plot 4 joins 2 Track 4 run directories", text)
        self.assertIn(
            "reduce DIR1 DIR2 --to OUT/report --msl-identity MSL_IDENTITY.json", text
        )
        self.assertIn("where DIR1 is A/t4; DIR2 is 'B dir/t4'.", text)
        self.assertIn("--t4 OUT/report/t4_summary.json", text)
        self.assertIn("the report module renders any joined summary", text)
        same_head = {**t4, "msl_identity": None}
        self.assertIn(
            "reduce DIR1 DIR2 --to OUT/report\n",
            "\n".join(report.reproduction_lines(pins, None, same_head, False)),
        )


class TestTrack4Runs(unittest.TestCase):
    """``report OUT --t4-run DIR ...``: Plot 4 from Track 4 run directories measured apart
    from the campaign, each on its machine with its Python and torch."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.env = {
            "helion_commit": "c" * 40,
            "helion_ref": "c" * 40,
            "machine": {"id": "m1", "chip": "Apple M5 Max"},
            "runtime_versions": {"python": "3.14.10", "torch": "2.16.0"},
        }
        self.out = self.tmp / "out"
        self.out.mkdir()
        (self.out / "environment.json").write_text(json.dumps(self.env))

    def run_dir(self, name: str, **request: object) -> Path:
        t4 = self.tmp / name / "t4"
        t4.mkdir(parents=True)
        req = {
            "helion_head": "a" * 40,
            "checkpoints": ["llama31-8b-gguf"],
            "python": "3.14.10",
            "torch": "2.16.0",
            "machine_id": "m1",
            **request,
        }
        (t4 / "settings.json").write_text(
            json.dumps({"request": req, "chip": "Apple M5 Max"})
        )
        return t4

    def test_a_run_from_another_commit_joins(self) -> None:
        # Another Helion commit joins; another Python, torch, chip or machine does not, nor a
        # directory without settings, nor a campaign or run without a machine id.
        from benchmarks import run_metal_campaign as rmc

        self.assertIsNone(rmc.t4_run_problem(self.env, self.run_dir("a")))
        for name, req in (
            ("py", {"python": "3.13.1"}),
            ("torch", {"torch": "2.15.0"}),
            ("mac", {"machine_id": "m2"}),
            ("noid", {"machine_id": None}),
        ):
            self.assertIn(
                "was measured with another",
                rmc.t4_run_problem(self.env, self.run_dir(name, **req)) or "",
            )
        chip = self.run_dir("chip")
        settings = json.loads((chip / "settings.json").read_text())
        (chip / "settings.json").write_text(
            json.dumps({**settings, "chip": "Apple M4 Max"})
        )
        self.assertIn("chip", rmc.t4_run_problem(self.env, chip) or "")
        self.assertIn("no settings.json", rmc.t4_run_problem(self.env, self.tmp) or "")
        no_id = {**self.env, "machine": {"chip": "Apple M5 Max"}}
        self.assertIn(
            "no machine id", rmc.t4_run_problem(no_id, self.run_dir("b")) or ""
        )
        # OUT/t4 itself still has to match the campaign's commit.
        self.assertIn(
            "commit", track4.provenance_problem(self.run_dir("c"), self.env) or ""
        )

    def test_report_reduces_the_runs_given(self) -> None:
        # The report step reduces the --t4-run directories (with the MSL-identity record)
        # into OUT/report and renders Plot 4 from that summary; a directory measured
        # elsewhere leaves Plot 4 out, and a record without --t4-run is refused.
        from benchmarks import run_metal_campaign as rmc

        class Steps:
            def __init__(self) -> None:
                self.cmds: dict[str, list[str]] = {}
                self.said: list[str] = []
                self.failed: list[str] = []

            def say(self, text: str) -> None:
                self.said.append(text)

            def run(self, name: str, cmd: list[str]) -> int:
                self.cmds[name] = cmd
                return 0

        a, b = self.run_dir("a"), self.run_dir("b", helion_head="b" * 40)
        record = self.tmp / "msl.json"
        record.write_text("{}")
        argv = ["report", str(self.out), "--t4-run", str(a), "--t4-run", str(b)]
        steps = Steps()
        args = rmc.parse_args([*argv, "--t4-msl-identity", str(record)])
        self.assertEqual(rmc.report(args, self.out, steps), 0)  # type: ignore[arg-type]
        self.assertEqual(
            steps.cmds["t4 reduce"][2:],
            [
                "benchmarks.metal.campaign.track4",
                "reduce",
                str(a.resolve()),
                str(b.resolve()),
                "--to",
                str(self.out / "report"),
                "--msl-identity",
                str(record.resolve()),
            ],
        )
        self.assertIn("--t4", steps.cmds["report"])
        steps = Steps()
        other = self.run_dir("other", torch="2.15.0")
        args = rmc.parse_args([*argv, "--t4-run", str(other)])
        self.assertEqual(rmc.report(args, self.out, steps), 0)  # type: ignore[arg-type]
        self.assertNotIn("t4 reduce", steps.cmds)
        self.assertEqual(steps.failed, ["t4 reduce"])
        self.assertNotIn("--t4", steps.cmds["report"])
        steps = Steps()
        args = rmc.parse_args(
            ["report", str(self.out), "--t4-msl-identity", str(record)]
        )
        self.assertEqual(rmc.report(args, self.out, steps), 2)  # type: ignore[arg-type]
        self.assertIn("--t4-msl-identity needs --t4-run", steps.said[-1])
        # OUT/t4 among the directories: its lock, taken with OUT's tracks, is not taken
        # twice (a finished run keeps its lock file).
        own = self.out / "t4"
        own.mkdir()
        (own / "settings.json").write_text((a / "settings.json").read_text())
        (own / track4.LOCK).write_text("")
        (b / track4.LOCK).write_text("")
        steps = Steps()
        args = rmc.parse_args(
            ["report", str(self.out), "--t4-run", str(own), "--t4-run", str(b)]
        )
        self.assertEqual(rmc.report(args, self.out, steps), 0)  # type: ignore[arg-type]
        self.assertIn("t4 reduce", steps.cmds)
        # One directory alone at another commit than the campaign's is refused.
        steps = Steps()
        args = rmc.parse_args(["report", str(self.out), "--t4-run", str(b)])
        self.assertEqual(rmc.report(args, self.out, steps), 2)  # type: ignore[arg-type]
        self.assertIn("alone is at Helion bbbbbbbbb", steps.said[-1])
        # A verify-only run joins under the same machine check, as --verify-run; alone, it
        # is refused.
        steps = Steps()
        v = self.run_dir("v", helion_head="d" * 40)
        args = rmc.parse_args(
            [*argv, "--t4-msl-identity", str(record), "--t4-verify-run", str(v)]
        )
        self.assertEqual(rmc.report(args, self.out, steps), 0)  # type: ignore[arg-type]
        cmd = steps.cmds["t4 reduce"]
        self.assertEqual(cmd[cmd.index("--verify-run") + 1], str(v.resolve()))
        steps = Steps()
        args = rmc.parse_args(
            [*argv, "--t4-msl-identity", str(record), "--t4-prefill-run", str(v)]
        )
        rmc.report(args, self.out, steps)  # type: ignore[arg-type]
        cmd = steps.cmds["t4 reduce"]
        self.assertEqual(cmd[cmd.index("--prefill-run") + 1], str(v.resolve()))
        steps = Steps()
        args = rmc.parse_args(["report", str(self.out), "--t4-prefill-run", str(v)])
        self.assertEqual(rmc.report(args, self.out, steps), 2)  # type: ignore[arg-type]
        self.assertIn("--t4-prefill-run needs --t4-run", steps.said[-1])
        steps = Steps()
        args = rmc.parse_args(["report", str(self.out), "--t4-verify-run", str(v)])
        self.assertEqual(rmc.report(args, self.out, steps), 2)  # type: ignore[arg-type]
        self.assertIn("--t4-verify-run needs --t4-run", steps.said[-1])
        # run measures OUT/t4 for its report; it takes no --t4-run.
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            rmc.parse_args(["run", str(self.out), "--t4-run", str(a)])
        self.assertEqual(rmc.parse_args(["run", str(self.out)]).t4_run, [])

    def test_reproduction_with_track1_reruns_and_a_joined_plot4(self) -> None:
        # With Track 1 re-runs and a joined Plot 4, each report command carries the other's
        # arguments, so either rebuilds the whole report.
        from benchmarks.metal.campaign import report

        t4 = {
            "numbers": {
                "rows": [
                    {"baseline": "stock Transformers", "status": "ok", "speedup": 1.5}
                ]
            },
            "runs": [
                {"dir": "A/t4", "helion_head": "a" * 40, "checkpoints": ["x"]},
                {"dir": "B/t4", "helion_head": "b" * 40, "checkpoints": ["y"]},
            ],
            "msl_identity": {"heads": []},
        }
        pins = {
            "helion_commit": "c" * 40,
            "machine": {},
            "pinned_versions": {},
            "t1_reruns": [
                {
                    "dir": "R",
                    "helion_commit": "d" * 40,
                    "cells": ["rope:0"],
                    "held": ["rope:0"],
                }
            ],
        }
        text = "\n".join(report.reproduction_lines(pins, None, t4, False))
        self.assertIn(
            "report OUT --t1-rerun OUT2 --t4-run DIR1 --t4-run DIR2 "
            "--t4-msl-identity MSL_IDENTITY.json\n",
            text,
        )
        self.assertIn(
            "report OUT --t1-rerun OUT2 --t4-run DIR1 --t4-run DIR2 "
            "--t4-msl-identity MSL_IDENTITY.json [--findings MD] [--archive-url URL]",
            text,
        )
        # Verify-only runs: both commands, the two-step reduce and the header name them.
        t4["verify_runs"] = [
            {"dir": "E/t4", "helion_head": "e" * 40, "checkpoints": ["llama31-8b-gguf"]}
        ]
        text = "\n".join(report.reproduction_lines(pins, None, t4, False))
        self.assertIn(
            "report OUT --t1-rerun OUT2 --t4-run DIR1 --t4-run DIR2 --t4-verify-run VDIR1 "
            "--t4-msl-identity MSL_IDENTITY.json\n",
            text,
        )
        self.assertIn("reduce DIR1 DIR2 --verify-run VDIR1 --to OUT/report", text)
        self.assertIn("VDIR1 is E/t4.", text)
        self.assertIn("takes its verify rows from 1 verify-only run", text)
        header = "\n".join(report.header_lines(pins, "Apple M5 Max", t4))
        self.assertIn(
            "(Plot 4's verify bars re-timed at eeeeeeeee for Llama 3.1 8B GGUF)",
            header,
        )
        self.assertIn(
            "and takes its verify bars from verify-only runs (`track4 run --verify-only`)",
            header,
        )
        # One run directory and a verify-only run: Plot 4's verify bars are the exception.
        one = {**t4, "runs": t4["runs"][:1]}
        header = "\n".join(report.header_lines(pins, "Apple M5 Max", one))
        self.assertIn(
            "except Plot 4's verify bars, which verify-only runs took", header
        )
        # Prefill-only runs too: both commands, the two-step reduce, the header, the tick
        # label and the prefill wording name them.
        t4["prefill_runs"] = [
            {
                "dir": "P/t4",
                "helion_head": "b" * 40,
                "checkpoints": ["llama31-8b-gguf"],
                "prefill_depth": 1024,
            }
        ]
        text = "\n".join(report.reproduction_lines(pins, None, t4, False))
        self.assertIn(
            "--t4-verify-run VDIR1 --t4-prefill-run PDIR1 --t4-msl-identity", text
        )
        self.assertIn(
            "reduce DIR1 DIR2 --verify-run VDIR1 --prefill-run PDIR1 --to OUT/report",
            text,
        )
        self.assertIn("PDIR1 is P/t4.", text)
        self.assertIn("takes its prefill rows from 1 prefill-only run", text)
        header = "\n".join(report.header_lines(pins, "Apple M5 Max", t4))
        self.assertIn(
            "(Plot 4's prefill bars re-timed at bbbbbbbbb for Llama 3.1 8B GGUF)",
            header,
        )
        self.assertIn(
            "takes its verify and prefill bars from verify-only and prefill-only runs",
            header,
        )
        self.assertEqual(report.t4_prefill_depths(t4), [1024])
        self.assertEqual(report.t4_prefill_cooled(t4), {"llama31-8b-gguf"})
        rows = {
            "numbers": {
                "rows": [
                    {
                        "baseline": "stock Transformers",
                        "status": "ok",
                        "speedup": 1.5,
                        "checkpoint": "llama31-8b-gguf",
                        "label": "pp2048",
                    }
                ]
            }
        }
        self.assertEqual(
            report.t4_label_name("pp2048", {**t4, **rows}), "Prefill\n2,048\nat 1,024"
        )
        self.assertEqual(
            report.t4_label_name("verify4", {**t4, **rows}), "Verify\n4 tokens"
        )
        self.assertEqual(report.t4_label_name("pp2048", rows), "Prefill\n2,048")

    def test_reproduction_names_the_one_step_command(self) -> None:
        from benchmarks.metal.campaign import report

        t4 = {
            "numbers": {
                "rows": [
                    {"baseline": "stock Transformers", "status": "ok", "speedup": 1.5}
                ]
            },
            "runs": [
                {"dir": "A/t4", "helion_head": "a" * 40, "checkpoints": ["x"]},
                {"dir": "B/t4", "helion_head": "b" * 40, "checkpoints": ["y"]},
            ],
            "msl_identity": {"heads": []},
        }
        pins = {"helion_commit": "c" * 40, "machine": {}, "pinned_versions": {}}
        text = "\n".join(report.reproduction_lines(pins, None, t4, False))
        self.assertIn(
            "run_metal_campaign.py report OUT --t4-run DIR1 --t4-run DIR2 "
            "--t4-msl-identity MSL_IDENTITY.json",
            text,
        )


class TestProvenance(unittest.TestCase):
    def test_a_resumed_run_keeps_its_provenance(self) -> None:
        from benchmarks import run_metal_campaign as rmc

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        env = {
            "helion_commit": "abc",
            "machine": {"id": "m1", "chip": "Apple M5 Max", "power": "AC power"},
            "runtime_versions": {"torch": "2.16.0"},
        }
        self.assertEqual(rmc.provenance(tmp, env), (env, None))
        on_battery = {**env, "machine": {**env["machine"], "power": "battery power"}}
        self.assertIsNone(rmc.provenance(tmp, on_battery)[1])
        other_mac = {**env, "machine": {**env["machine"], "id": "m2"}}
        self.assertIn("another machine", rmc.provenance(tmp, other_mac)[1] or "")
        # Records of unknown origin are not claimed for this Mac.
        bare = tmp / "bare"
        (bare / "t1" / "time").mkdir(parents=True)
        (bare / "t1" / "time" / "softmax__0.json").write_text("{}")
        self.assertIn("unknown", rmc.provenance(bare, env)[1] or "")
        roof_only = tmp / "roof_only"
        roof_only.mkdir()
        (roof_only / "roof.jsonl").write_text("{}")
        self.assertIn("unknown", rmc.provenance(roof_only, env)[1] or "")
        no_id = {**env, "machine": {**env["machine"], "id": None}}
        self.assertIn("machine id", rmc.provenance(tmp, no_id)[1] or "")


class TestTrack1Rerun(unittest.TestCase):
    def test_a_rerun_joins_only_from_the_same_machine_and_stack(self) -> None:
        from benchmarks import run_metal_campaign as rmc
        from benchmarks.metal.campaign import report

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        machine = {"id": "m1", "chip": "Apple M5 Max", "macos": "27.2.1"}
        env = {
            "helion_commit": "a" * 40,
            "machine": machine,
            "runtime_versions": {"torch": "2.16.0"},
            "started": "2026-12-12T16:16:53-0800",
        }
        out, rerun = tmp / "out", tmp / "rerun"
        for d in (out, rerun):
            d.mkdir()
        (out / "environment.json").write_text(json.dumps(env))
        self.assertIn("no Track 1 records", rmc.t1_rerun_problem(env, rerun) or "")
        (rerun / "t1" / "time").mkdir(parents=True)
        for name in ("q6k_matmul__0.json", "q6k_matmul__1.json", "rope__0.json"):
            (rerun / "t1" / "time" / name).write_text("{}")
        self.assertIn("no environment.json", rmc.t1_rerun_problem(env, rerun) or "")
        # Another commit and macOS join; the report names them.
        later = {
            **env,
            "helion_commit": "b" * 40,
            "machine": {**machine, "macos": "27.3"},
            "started": "2026-12-16T00:30:00-0800",
        }
        (rerun / "environment.json").write_text(json.dumps(later))
        self.assertIsNone(rmc.t1_rerun_problem(env, rerun))
        cells = ["q6k_matmul:0", "q6k_matmul:1", "rope:0"]
        pins = rmc.t1_rerun_pins(rerun, cells, cells)
        self.assertEqual(
            pins,
            {
                "dir": str(rerun),
                "helion_commit": "b" * 40,
                "macos": "27.3",
                "started": "2026-12-16T00:30:00-0800",
                "cells": cells,
                "kernels": ["q6k_matmul", "rope"],
                "held": cells,
            },
        )
        # The Reproduction appendix: the re-run's command at its commit, the
        # join, and which directory gave which cells.
        lines = "\n".join(report.rerun_reproduction([pins], "c" * 40))
        self.assertIn(f"# from a clean checkout of {'b' * 40}:", lines)
        self.assertIn(
            "run OUT2 --tracks 1 \\\n  --cells t1=q6k_matmul:0,q6k_matmul:1,rope:0",
            lines,
        )
        # The report runs from a checkout that has the join.
        self.assertIn(
            f"# from a checkout that has --t1-rerun, such as {'c' * 40}:\n"
            "python benchmarks/run_metal_campaign.py report OUT --t1-rerun OUT2",
            lines,
        )
        self.assertIn(f"OUT2 is {rerun}, which gave q6k_matmul:0", lines)
        self.assertEqual(report.rerun_reproduction([], None), [])
        # The command times every cell the directory holds, supplementary
        # ones (their ids hold commas) by --extra-cells, even when a later
        # directory wins its suite cell and the report takes only the sweep.
        sweep = ["int4_gemm:@B=1,L=1,K=8192,N=7168", "int4_gemm:@B=2,L=1,K=8192,N=7168"]
        lines = "\n".join(
            report.rerun_reproduction(
                [{**pins, "cells": sweep, "held": ["int4_gemm:0", *sweep]}], None
            )
        )
        self.assertIn(
            f"--cells t1=int4_gemm:0 \\\n  --extra-cells 't1={sweep[0]};{sweep[1]}'",
            lines,
        )
        self.assertIn(f"which gave {sweep[0]}, {sweep[1]}.", lines)
        self.assertEqual(
            report.rerun_clause({"machine": machine, "t1_reruns": [pins]}),
            f" (q6k_matmul and rope re-timed at {'b' * 9} on macOS 27.3 in a later "
            "run)",
        )
        self.assertEqual(report.rerun_clause({"machine": machine}), "")
        # Another machine, or another software stack, does not; nor does a
        # directory that records no machine id or runtime versions to show it.
        for other in (
            {**later, "machine": {**machine, "id": "m2"}},
            {**later, "runtime_versions": {"torch": "2.17.0"}},
        ):
            (rerun / "environment.json").write_text(json.dumps(other))
            self.assertIn("ran with another", rmc.t1_rerun_problem(env, rerun) or "")
        for unproven, why in (
            ({**later, "machine": {**machine, "id": None}}, "no machine id"),
            ({**later, "runtime_versions": {}}, "no runtime versions"),
        ):
            (rerun / "environment.json").write_text(json.dumps(unproven))
            self.assertIn(why, rmc.t1_rerun_problem(env, rerun) or "")


if __name__ == "__main__":
    unittest.main()
