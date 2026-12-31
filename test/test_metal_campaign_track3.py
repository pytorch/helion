"""Track 3 of the Metal campaign (``benchmarks/metal/campaign/track3``): the
pinned points, the Philox oracle, the timing loop's schedule, and the
summary and reduction of a campaign directory.  CPU only."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

from benchmarks.metal.campaign.track3 import campaign
from benchmarks.metal.campaign.track3 import common
from benchmarks.metal.campaign.track3 import oracle
from benchmarks.metal.campaign.track3 import reduction
from benchmarks.metal.campaign.track3 import rng
from benchmarks.metal.campaign.track3 import summary
import pytest
import torch

pytestmark = pytest.mark.cpu_only


def _tmpdir(test: unittest.TestCase) -> Path:
    path = Path(tempfile.mkdtemp())
    test.addCleanup(shutil.rmtree, path, ignore_errors=True)
    return path


class TestPoints(unittest.TestCase):
    def test_the_pinned_51_points(self) -> None:
        # What campaign.DISCOVER builds; the digest is the published manifest's.
        sizes = common.cuda_stream_sizes()
        manifest = [
            {
                "id": i,
                "shape": h,
                "stream_bytes": sizes[i, h],
                "eager_oom": i in oracle.CASES,
            }
            for i, h in sorted(common.points(), key=sizes.__getitem__)
        ]
        self.assertEqual(len(manifest), 51)
        self.assertEqual(campaign.manifest_digest(manifest), campaign.MANIFEST_SHA256)

    def test_special_graphs_are_pinned_points(self) -> None:
        ids = {i for i, _ in common.points()}
        for group in (
            oracle.CASES,
            rng.POINTS,
            campaign.RESCUES,
            campaign.DIRECT_STOCK,
        ):
            self.assertLessEqual(set(group), ids)
        self.assertLessEqual(set(campaign.LARGE_PREFLIGHTS), ids)


class TestBetterBenchmarkPin(unittest.TestCase):
    def test_the_pin_is_the_published_campaigns(self) -> None:
        pins = Path(campaign.__file__).parents[1] / "pins.json"
        published = json.loads(pins.read_text())["pinned_versions"]["better_benchmark"]
        self.assertEqual(published.split()[0], common.BETTER_BENCHMARK_COMMIT)

    def test_the_checkout_is_checked_against_track3s_own_pin(self) -> None:
        # Track 3 runs at BETTER_BENCHMARK_COMMIT, whatever selection.json
        # pins for the CuTe ports' scripts (a later commit): its readers of
        # the checkout draw no warning there, and off it one that names
        # Track 3's commit.
        bb_common = common.bb_common
        root = _tmpdir(self)
        (root / "repro_harness.py").write_text("")
        revisions = [common.BETTER_BENCHMARK_COMMIT, "0" * 40]
        bb_common._check_bb_revision.cache_clear()
        self.addCleanup(bb_common._check_bb_revision.cache_clear)
        with (
            patch.object(bb_common, "BB_ROOT", root),
            patch.object(sys, "path", [str(root), *sys.path]),
            patch.object(bb_common, "git_revision", lambda path: revisions.pop(0)),
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                path = common.graph_path("graph")
            self.assertEqual([str(w.message) for w in caught], [])
            self.assertEqual(path, root / "repros" / "canonical" / "graph" / "repro.py")
            bb_common._check_bb_revision.cache_clear()
            message = (
                f"is at {'0' * 40}; this tool is pinned to "
                f"{common.BETTER_BENCHMARK_COMMIT}"
            )
            with self.assertWarnsRegex(UserWarning, re.escape(message)):
                common.graph_path("graph")


class TestRngOracle(unittest.TestCase):
    def test_self_test(self) -> None:
        # The oracle checks tiny row blocks. A thread pool sized for the
        # whole host can time out on a shared CI runner.
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        # Both Philox streams' known answers; stand-in outputs pass, the wrong
        # stream, the bf16-rounded dropout scale and a zeroed output fail.
        results = rng.self_test()
        self.assertEqual(len(results), 2 * len(rng.POINTS))


class TestBenchmarkSchedule(unittest.TestCase):
    def _run(self, warmup_s: float) -> tuple[dict[str, dict[str, object]], list[str]]:
        calls: list[str] = []
        fns = {name: (lambda name=name: calls.append(name)) for name in ("a", "b", "c")}
        record: dict[str, dict[str, object]] = {name: {} for name in fns}
        with patch("torch.mps.synchronize"):
            common.benchmark(fns, record, 6, warmup_s=warmup_s)
        return record, calls

    def test_orders_balanced_and_same_batch(self) -> None:
        record, calls = self._run(0.0)
        batch = record["a"]["batch"]
        assert isinstance(batch, int)
        self.assertTrue(1 <= batch <= 32)
        # One untimed first call each, then 6 permutations of 3 arms.
        self.assertEqual(calls[:3], ["a", "b", "c"])
        timed = calls[3:]
        self.assertEqual(len(timed), 6 * 3 * batch)
        positions = [timed[i * batch :: 3 * batch][:6] for i in range(3)]
        for name in "abc":
            self.assertEqual(record[name]["batch"], batch)
            self.assertEqual(len(record[name]["samples_us"]), 6)
            for p in positions:
                self.assertEqual(p.count(name), 2)

    def test_warmup_cycles_every_arm(self) -> None:
        record, calls = self._run(0.05)
        batch = record["a"]["batch"]
        assert isinstance(batch, int)
        warmup = len(calls) - 3 - 6 * 3 * batch
        self.assertGreater(warmup, 0)
        self.assertEqual(warmup % (3 * batch), 0)


def _campaign_dir(
    test: unittest.TestCase, records: dict[str, dict[str, object]]
) -> Path:
    """A campaign directory with the real manifest and ``records`` as the
    primaries' raw records (every other point never started)."""
    out = _tmpdir(test)
    sizes = common.cuda_stream_sizes()
    manifest = [
        {
            "id": i,
            "shape": h,
            "stream_bytes": sizes[i, h],
            "eager_oom": i in oracle.CASES,
        }
        for i, h in sorted(common.points(), key=sizes.__getitem__)
    ]
    (out / "manifest.json").write_text(json.dumps(manifest))
    settings = {
        "helion_head": "0" * 40,
        "better_benchmark_head": common.BETTER_BENCHMARK_COMMIT,
        "tuner": {"budget_s": 6, "generations": 2, "seed": 73, "accuracy_check": True},
    }
    (out / "settings.json").write_text(json.dumps(settings))
    shapes = {x["id"]: x for x in manifest}
    events = []
    for i, rec in records.items():
        d = out / "cases" / f"{i}.primary"
        d.mkdir(parents=True)
        (d / "raw.jsonl").write_text(
            json.dumps({"id": i, "shape": shapes[i]["shape"], **rec}) + "\n"
        )
        events.append(
            {**shapes[i], "tag": "primary", "action": "finished", "elapsed_s": 1.0}
        )
    (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return out


class TestSummary(unittest.TestCase):
    def test_pair_selection(self) -> None:
        ok = {"status": "ok", "gate": "eager-mps"}
        out = _campaign_dir(
            self,
            {
                # tuned passes: stock / tuned, even though helion is faster
                "var_mean_var_mean_0dd15b92dc70": {
                    "stock": {**ok, "us": 600.0, "gpu_us": 500.0},
                    "helion": {**ok, "us": 200.0, "gpu_us": 150.0},
                    "tuned": {**ok, "us": 300.0, "gpu_us": 250.0},
                },
                # tuned fails the gate: the untuned arm
                "mean_var_236af0aff0ee": {
                    "stock": {**ok, "us": 200.0},
                    "helion": {**ok, "us": 250.0},
                    "tuned": {"status": "numerics-error", "us": 100.0},
                },
                # stock fails: a timing-only pair, not qualified
                "pointwise_238e96847398": {
                    "stock": {"status": "numerics-error", "us": 500.0},
                    "helion": {**ok, "us": 400.0},
                    "tuned": {**ok, "us": 390.0},
                },
            },
        )
        s = summary.write_summary(out)
        rows = {r["id"]: r for r in csv.DictReader((out / "matrix.csv").open())}
        self.assertEqual(
            rows["var_mean_var_mean_0dd15b92dc70"]["selected_arm"], "tuned"
        )
        self.assertAlmostEqual(
            float(rows["var_mean_var_mean_0dd15b92dc70"]["speedup"]), 2.0
        )
        # GPU time of the same pair (stock / tuned), absent where not measured.
        self.assertAlmostEqual(
            float(rows["var_mean_var_mean_0dd15b92dc70"]["gpu_speedup"]), 2.0
        )
        self.assertEqual(rows["mean_var_236af0aff0ee"]["gpu_speedup"], "")
        self.assertEqual(rows["mean_var_236af0aff0ee"]["selected_arm"], "helion")
        self.assertAlmostEqual(float(rows["mean_var_236af0aff0ee"]["speedup"]), 0.8)
        self.assertEqual(rows["pointwise_238e96847398"]["qualified"], "False")
        self.assertEqual(
            rows["sum_49dda4f7b564"]["primary_classification"], "not-started"
        )
        self.assertEqual(s["selected_qualified"]["pairs"], 2)
        self.assertEqual(s["timing_only"], ["pointwise_238e96847398"])
        self.assertAlmostEqual(
            s["selected_qualified"]["geomean_speedup"], (2.0 * 0.8) ** 0.5
        )

    def test_reduction(self) -> None:
        pytest.importorskip("matplotlib")
        ok = {"status": "ok", "gate": "eager-mps"}
        out = _campaign_dir(
            self,
            {
                "var_mean_var_mean_0dd15b92dc70": {
                    "stock": {**ok, "us": 600.0, "gpu_us": 450.0},
                    "helion": {**ok, "us": 400.0, "gpu_us": 300.0},
                    "tuned": {**ok, "us": 300.0, "gpu_us": 150.0},
                },
                "mean_var_236af0aff0ee": {
                    "stock": {**ok, "us": 200.0, "gpu_us": 100.0},
                    "helion": {**ok, "us": 250.0, "gpu_us": 200.0},
                },
                # stock / tuned qualifies; the untuned arm failed the gate and
                # stays out of the tuning ratios.
                "var_mean_42fad1ece813": {
                    "stock": {**ok, "us": 300.0},
                    "helion": {"status": "numerics-error", "us": 1.0},
                    "tuned": {**ok, "us": 300.0},
                },
            },
        )
        summary.write_summary(out)
        result = reduction.reduce(out, 500.0, out / "report")
        n = result["numbers"]
        self.assertEqual(n["qualified"], 3)
        self.assertEqual(n["wins"], 1)
        self.assertAlmostEqual(n["geomean"], (2.0 * 0.8 * 1.0) ** (1 / 3))
        self.assertAlmostEqual(n["tuned"]["tuning_gain"], 400.0 / 300.0)
        self.assertAlmostEqual(n["tuned"]["default_vs_stock"], 600.0 / 400.0)
        self.assertEqual(n["gpu"]["n"], 2)
        self.assertAlmostEqual(n["gpu"]["geomean"], (3.0 * 0.5) ** 0.5)
        self.assertTrue((out / "report" / "t3_speedup.png").exists())
        self.assertIn("3 qualified graphs", result["headline"])
        self.assertIn("roof 500 GB/s", result["headline"])
        # Without a measured roofline: no shares, no roofline chart.
        bare = reduction.reduce(out, None, out / "bare")
        self.assertIsNone(bare["numbers"]["stock_roof_pct"])
        self.assertNotIn("roof", bare["headline"])
        self.assertFalse((out / "bare" / "t3_roofline.png").exists())


class _FakeTimer:
    """The command-buffer timer's surface ``common.gpu_time`` uses: a host
    clock that ticks one second per reading, and the command buffers the
    fake calls committed."""

    def __init__(self) -> None:
        self.t = 0.0
        self.cbs: list[tuple[float, float, float]] = []
        self.on = False
        self.lost = 0

    def set_cb(self, on: bool) -> None:
        self.on = on

    def now(self) -> float:
        self.t += 1.0
        return self.t

    def drain_cbs(self, settle_s: float) -> list[tuple[float, float, float]]:
        out, self.cbs = self.cbs, []
        return out

    def dropped(self) -> tuple[int, int]:
        return self.lost, 0

    def call(self, gpu_s: float) -> None:
        # One command buffer per call, committed inside the batch's bracket.
        self.t += 0.001
        assert self.on
        self.cbs.append((self.t, self.t + gpu_s, self.t))


class TestGpuTime(unittest.TestCase):
    def test_batches_get_their_own_command_buffers(self) -> None:
        timer = _FakeTimer()
        fns = {"a": lambda: timer.call(0.0001), "b": lambda: timer.call(0.0003)}
        record: dict[str, dict[str, object]] = {"a": {"batch": 4}, "b": {"batch": 4}}
        with patch("torch.mps.synchronize"):
            common.gpu_time(fns, record, 6, timer)
        self.assertFalse(timer.on)
        self.assertAlmostEqual(record["a"]["gpu_us"], 100.0)
        self.assertAlmostEqual(record["b"]["gpu_us"], 300.0)
        self.assertEqual(len(record["a"]["gpu_samples_us"]), 6)

    def test_a_batch_without_command_buffers_is_no_sample(self) -> None:
        timer = _FakeTimer()
        calls = {"n": 0}

        def flaky() -> None:
            calls["n"] += 1
            if calls["n"] > 2:  # the first batch's buffers only
                timer.t += 0.001
                return
            timer.call(0.0001)

        record: dict[str, dict[str, object]] = {"a": {"batch": 2}}
        with patch("torch.mps.synchronize"):
            common.gpu_time({"a": flaky}, record, 6, timer)
        self.assertNotIn("gpu_us", record["a"])
        self.assertEqual(record["a"]["gpu_missing_batches"], 5)
        self.assertEqual(len(record["a"]["gpu_samples_us"]), 1)

    def test_a_batch_missing_some_buffers_is_no_sample(self) -> None:
        # Two buffers per call; one batch keeps only one of them.
        timer = _FakeTimer()
        calls = {"n": 0}

        def two_buffers() -> None:
            calls["n"] += 1
            timer.call(0.0001)
            if calls["n"] != 3:
                timer.call(0.0001)

        record: dict[str, dict[str, object]] = {"a": {"batch": 1}}
        with patch("torch.mps.synchronize"):
            common.gpu_time({"a": two_buffers}, record, 6, timer)
        self.assertNotIn("gpu_us", record["a"])
        self.assertEqual(record["a"]["gpu_missing_batches"], 1)

    def test_dropped_buffers_void_the_pass(self) -> None:
        timer = _FakeTimer()

        def call() -> None:
            timer.call(0.0001)
            timer.lost = 1

        record: dict[str, dict[str, object]] = {"a": {"batch": 1}}
        with patch("torch.mps.synchronize"):
            common.gpu_time({"a": call}, record, 6, timer)
        self.assertNotIn("gpu_us", record["a"])
        self.assertEqual(len(record["a"]["gpu_samples_us"]), 6)

    def test_busy_is_the_union_of_intervals(self) -> None:
        cbs = [(1.0, 2.0, 0.9), (1.5, 2.5, 1.4), (3.0, 3.5, 2.9), (0.0, 0.0, 0.0)]
        self.assertAlmostEqual(common._busy_s(cbs), 2.0)
        self.assertEqual(common._busy_s([]), 0.0)


class TestRequest(unittest.TestCase):
    @patch.object(campaign, "machine_id", return_value="abc")
    def test_a_directory_of_another_request_is_refused(self, _: object) -> None:
        out = _tmpdir(self)
        ids = ["mean_var_236af0aff0ee"]
        wanted = campaign.request("a" * 40, Path.cwd().resolve(), ids, 6, 1.0)
        (out / "settings.json").write_text(json.dumps({"request": wanted}))
        (out / campaign.DONE_MARKER).write_text("done\n")
        # The same request: finished, left as it is.
        self.assertEqual(campaign.run(out, expected_head="a" * 40, ids=ids), 0)
        # A full campaign, another commit or another warm-up: refused.
        self.assertEqual(campaign.run(out, expected_head="a" * 40), 2)
        self.assertEqual(campaign.run(out, expected_head="b" * 40, ids=ids), 2)
        self.assertEqual(
            campaign.run(out, expected_head="a" * 40, ids=ids, warmup_s=0.0), 2
        )
        # A Mac without an id: nothing to resume by.
        with patch.object(campaign, "machine_id", return_value=None):
            self.assertEqual(campaign.run(out, expected_head="a" * 40, ids=ids), 2)

    def test_left_over_counts_due_rescues_and_budget_stops(self) -> None:
        rescue = "var_mean_var_mean_5cc92f5d49c1"  # one of campaign.RESCUES
        out = _campaign_dir(
            self,
            {rescue: {"stock": {"status": "numerics-error", "us": 1.0}}},
        )
        ids = [rescue, "mean_var_236af0aff0ee"]
        # The primary ran, did not qualify, and no rescue has run yet.
        self.assertEqual(
            set(campaign.left_over(out, ids)), {rescue, "mean_var_236af0aff0ee"}
        )
        point = {"id": rescue, "shape": "x", "stream_bytes": 1, "eager_oom": False}
        with (out / "events.jsonl").open("a") as f:
            f.write(
                json.dumps({**point, "tag": "rescue", "action": "budget-stopped"})
                + "\n"
            )
        self.assertEqual(campaign.left_over(out, [rescue]), [rescue])
        with (out / "events.jsonl").open("a") as f:
            f.write(json.dumps({**point, "tag": "rescue", "action": "finished"}) + "\n")
            f.write('{"id": "torn')
        self.assertEqual(campaign.left_over(out, [rescue]), [])

    def test_journal_repair_keeps_a_complete_last_event(self) -> None:
        path = _tmpdir(self) / "events.jsonl"
        path.write_text('{"a": 1}\n{"b": 2}')
        campaign.repair_journal(path)
        self.assertEqual(path.read_text(), '{"a": 1}\n{"b": 2}\n')
        path.write_text('{"a": 1}\n{"b": ')
        campaign.repair_journal(path)
        self.assertEqual(path.read_text(), '{"a": 1}\n')
        path.write_text('{"b": ')
        campaign.repair_journal(path)
        self.assertEqual(path.read_text(), "")

    def test_unknown_ids_write_nothing(self) -> None:
        out = _tmpdir(self) / "t3"
        rc = campaign.run(out, expected_head="0" * 40, ids=["not_a_point"])
        self.assertEqual(rc, 2)
        self.assertFalse(out.exists())

    def test_a_second_driver_is_refused(self) -> None:
        out = _tmpdir(self) / "t3"
        lock = campaign.take_lock(out)
        assert lock is not None
        self.assertIsNone(campaign.take_lock(out))
        self.assertEqual(campaign.run(out, expected_head="0" * 40), 2)
        lock.close()
        second = campaign.take_lock(out)
        assert second is not None
        second.close()

    def test_provenance_problem(self) -> None:
        out = _tmpdir(self)
        request = {
            "helion_head": "0" * 40,
            "python": "3.14.10",
            "torch": "2.16.0",
            "machine_id": "abc",
        }
        settings = {"request": request, "chip": "Apple M4 Max"}
        (out / "settings.json").write_text(json.dumps(settings))
        environment = {
            "helion_commit": "0" * 40,
            "runtime_versions": {"python": "3.14.10", "torch": "2.16.0"},
            "machine": {"chip": "Apple M4 Max", "id": "abc"},
        }
        self.assertIsNone(campaign.provenance_problem(out, environment))
        environment["machine"] = {"chip": "Apple M4 Max", "id": "def"}
        problem = campaign.provenance_problem(out, environment)
        assert problem is not None
        self.assertIn("machine", problem)
        environment["machine"] = {"chip": "Apple M4 Max", "id": None}
        request["machine_id"] = None
        (out / "settings.json").write_text(json.dumps(settings))
        self.assertIsNotNone(campaign.provenance_problem(out, environment))
        environment["machine"] = {"chip": "Apple M4 Max", "id": "abc"}
        request["machine_id"] = "abc"
        (out / "settings.json").write_text(json.dumps(settings))
        environment["helion_commit"] = "f" * 40
        problem = campaign.provenance_problem(out, environment)
        assert problem is not None
        self.assertIn("commit", problem)
