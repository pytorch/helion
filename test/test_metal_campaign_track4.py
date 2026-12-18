"""Track 4 of the Metal campaign (``benchmarks/metal/campaign/track4``): its plan, the
parsing of llama.cpp's outputs, the correctness check's chunking and comparisons, and the
reduction."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

from benchmarks.metal.campaign import protocol
from benchmarks.metal.campaign.track4 import __main__ as cli
from benchmarks.metal.campaign.track4 import campaign
from benchmarks.metal.campaign.track4 import engines
from benchmarks.metal.campaign.track4 import monitor
from benchmarks.metal.campaign.track4 import pins
from benchmarks.metal.campaign.track4 import reduction
import pytest
import torch

pytestmark = pytest.mark.cpu_only


def _tmpdir(test: unittest.TestCase) -> Path:
    path = Path(tempfile.mkdtemp())
    test.addCleanup(shutil.rmtree, path, ignore_errors=True)
    return path


class TestPlan(unittest.TestCase):
    def test_units_and_alternating_rounds(self) -> None:
        units = campaign.plan(["llama31-8b-gguf", "llama31-8b-mlx4"], 3)
        names = [(u["checkpoint"][-4:], campaign.unit_name(u)) for u in units]
        self.assertEqual(
            names,
            [
                # Every tune first, then the rounds (every checkpoint's three engines in an
                # order that rotates each round), then the checks.
                ("gguf", "tune-helion"),
                ("mlx4", "tune-helion"),
                ("gguf", "time-r1a-helion"),
                ("gguf", "time-r1b-stock"),
                ("gguf", "time-r1c-llamacpp"),
                ("mlx4", "time-r1a-helion"),
                ("mlx4", "time-r1b-stock"),
                ("mlx4", "time-r1c-mlxlm"),
                ("gguf", "time-r2a-stock"),
                ("gguf", "time-r2b-llamacpp"),
                ("gguf", "time-r2c-helion"),
                ("mlx4", "time-r2a-stock"),
                ("mlx4", "time-r2b-mlxlm"),
                ("mlx4", "time-r2c-helion"),
                ("gguf", "time-r3a-llamacpp"),
                ("gguf", "time-r3b-helion"),
                ("gguf", "time-r3c-stock"),
                ("mlx4", "time-r3a-mlxlm"),
                ("mlx4", "time-r3b-helion"),
                ("mlx4", "time-r3c-stock"),
                ("gguf", "reference-llamacpp"),
                ("gguf", "dense-dense"),
                ("gguf", "check-helion"),
                ("mlx4", "reference-mlxlm"),
                ("mlx4", "dense-dense"),
                ("mlx4", "check-helion"),
            ],
        )

    def test_left_over_reruns_units_a_check_needs(self) -> None:
        # A passed check deleted the files it compared; once its record is removed, the
        # reference and dense units that wrote them are left over again.
        out = _tmpdir(self)
        units = campaign.plan(["llama31-8b-gguf"], 1)
        for u in units:
            rec = {"rc": 0, "spoiled": False}
            if u["phase"] in ("reference", "dense"):
                path = campaign.unit_path(out, u).with_suffix(".engine.json")
                if u["phase"] == "reference":  # one file per path
                    files: dict[str, object] = {
                        "paths": {
                            p: {"logprobs": str(out / f"{p}.kld")}
                            for p in engines.PATHS
                        }
                    }
                else:  # the batched forward's, and each decode part's
                    files = {
                        "logprobs": str(out / "dense.npy"),
                        "verify": {"logprobs": str(out / "verify.npy")},
                    }
                campaign.write_json(path, files)
            campaign.write_json(campaign.unit_path(out, u), rec)
        self.assertEqual(campaign.left_over(out, units), [])
        check = next(u for u in units if u["phase"] == "check")
        campaign.unit_path(out, check).unlink()
        self.assertEqual(
            [campaign.unit_name(u) for u in campaign.left_over(out, units)],
            ["reference-llamacpp", "dense-dense", "check-helion"],
        )
        for name in ("prefill.kld", "decode.kld", "dense.npy", "verify.npy"):
            (out / name).write_bytes(b"")
        self.assertEqual(campaign.left_over(out, units), [check])
        (out / "decode.kld").unlink()
        self.assertEqual(
            [campaign.unit_name(u) for u in campaign.left_over(out, units)],
            ["reference-llamacpp", "check-helion"],
        )

    def test_left_over_reruns_spoiled_timing_units(self) -> None:
        out = _tmpdir(self)
        units = campaign.plan(["llama31-8b-gguf"], 1)
        for u in units:
            campaign.write_json(campaign.unit_path(out, u), {"spoiled": False})
        self.assertEqual(campaign.left_over(out, units), [])
        u = units[-1]
        campaign.write_json(campaign.unit_path(out, u), {"spoiled": True, "attempt": 0})
        self.assertEqual(campaign.left_over(out, units), [u])
        campaign.write_json(
            campaign.unit_path(out, u),
            {"spoiled": True, "attempt": campaign.EXTRA_ATTEMPTS},
        )
        self.assertEqual(campaign.left_over(out, units), [])

    def test_spoiled(self) -> None:
        clear = {"thermal": {"nominal": True}, "foreign": {"quiet": True}}
        quiet = {"foreign": {"flag": False}, "thermal": "nominal"}
        calm = {"flag": False}
        timed = {"measurements": {"pp512": {"foreign_flag": False}}}
        self.assertFalse(campaign.spoiled(clear, quiet, calm, timed))
        # A gate that gave up, a flag during a measurement or after the unit, a failed
        # reading, a hot end.
        hot = {**clear, "thermal": {"nominal": False}}
        self.assertTrue(campaign.spoiled(hot, quiet, calm, timed))
        flagged = {"measurements": {"pp512": {"foreign_flag": True}}}
        self.assertTrue(campaign.spoiled(clear, quiet, calm, flagged))
        self.assertTrue(
            campaign.spoiled(clear, {**quiet, "foreign": {"flag": True}}, calm, timed)
        )
        self.assertTrue(
            campaign.spoiled(clear, {**quiet, "foreign": {"error": "ps"}}, calm, timed)
        )
        self.assertTrue(
            campaign.spoiled(clear, {**quiet, "thermal": "fair"}, calm, timed)
        )
        # A flag outside the measurements (loading, compiling) does not spoil the unit; a
        # unit without measurement windows is judged on all of its readings.
        self.assertFalse(campaign.spoiled(clear, quiet, {"flag": True}, timed))
        bare = {"measurements": {}}
        self.assertTrue(campaign.spoiled(clear, quiet, {"flag": True}, bare))
        self.assertFalse(campaign.spoiled(clear, quiet, calm, bare))
        # A measurement without spans: the whole unit is judged.
        partial = {**timed, "unspanned": ["pp2048"]}
        self.assertTrue(campaign.spoiled(clear, quiet, {"flag": True}, partial))
        # A measurement whose cooldown gave up, or that started more than PROBE_MARGIN
        # P-states below the probe, spoils the unit; a probe in error turns that off.
        hot = {**timed, "cooldowns_gave_up": ["pp2048"]}
        self.assertTrue(campaign.spoiled(clear, quiet, calm, hot))
        probe = {"pstate_first_s": 13.0}
        slow = {
            "measurements": {"pp512": {"foreign_flag": False, "start_pstate": 11.9}}
        }
        self.assertTrue(campaign.spoiled(clear, quiet, calm, slow, probe))
        fine = {
            "measurements": {"pp512": {"foreign_flag": False, "start_pstate": 12.1}}
        }
        self.assertFalse(campaign.spoiled(clear, quiet, calm, fine, probe))
        self.assertFalse(campaign.spoiled(clear, quiet, calm, slow, {"error": "x"}))
        # Every timed repetition the long-forward rule cooled (here all of them, without
        # ``clock_up``): each one's start is judged (paced_starts) against the probe.
        cooled = {
            "measurements": {
                "pp2048": {
                    "foreign_flag": False,
                    "start_pstate": 12.5,
                    "paced_starts": [12.5, 11.8],
                }
            }
        }
        self.assertTrue(campaign.spoiled(clear, quiet, calm, cooled, probe))
        # A prefill-only run's llama.cpp prompt (``clock_up`` without ``burst``), clocked up by
        # its own fill: its start must reach the probe's full-clock level.
        full = {"pstate_first_s": 12.5, "pstate_last_half_s": 13.0}
        up = {
            "measurements": {
                "pp2048": {
                    "foreign_flag": False,
                    "start_pstate": 12.9,
                    "paced_starts": [12.9],
                    "clock_up": True,
                }
            }
        }
        self.assertFalse(campaign.spoiled(clear, quiet, calm, up, full))
        up["measurements"]["pp2048"]["paced_starts"] = [12.8]
        self.assertTrue(campaign.spoiled(clear, quiet, calm, up, full))
        # Without a reading (a start, a kept probe's full-clock level, a span) it is run
        # again.
        up["measurements"]["pp2048"]["paced_starts"] = [None]
        self.assertTrue(campaign.spoiled(clear, quiet, calm, up, full))
        up["measurements"]["pp2048"]["paced_starts"] = [12.9]
        self.assertTrue(campaign.spoiled(clear, quiet, calm, up, {"error": "x"}))
        capped_end = {**full, "capped_s_last_half_s": 0.2}
        self.assertTrue(campaign.spoiled(clear, quiet, calm, up, capped_end))
        self.assertTrue(
            campaign.spoiled(
                clear, quiet, calm, {**up, "clock_up_unspanned": ["pp2048"]}, full
            )
        )
        up["measurements"]["pp2048"]["clock_up"] = False
        up["measurements"]["pp2048"]["paced_starts"] = [12.8]
        self.assertFalse(campaign.spoiled(clear, quiet, calm, up, full))
        # A burst's clock-up (Transformers, mlx-lm) is judged by its end, not by the prompt's
        # own first second, which is the workload's (here far below even the probe's first
        # second, as a mixture-of-experts prefill's can be): no reading of its end, or an end
        # below the full-clock level, spoils it.
        burst = {
            "measurements": {
                "pp2048": {
                    "foreign_flag": False,
                    "start_pstate": 11.2,
                    "paced_starts": [11.2],
                    "clock_up": True,
                    "burst": True,
                    "clock_up_ends": [12.98],
                }
            }
        }
        self.assertFalse(campaign.spoiled(clear, quiet, calm, burst, full))
        # A non-nominal end state is waived by the clock-up's end too, not by the prompt's
        # start.
        burst["measurements"]["pp2048"]["rep_starts"] = [11.2]
        fair = {**quiet, "thermal": "fair"}
        self.assertFalse(campaign.spoiled(clear, fair, calm, burst, full))
        for ends in ([12.8], [None], []):
            burst["measurements"]["pp2048"]["clock_up_ends"] = ends
            self.assertTrue(campaign.spoiled(clear, quiet, calm, burst, full))
            self.assertTrue(campaign.spoiled(clear, fair, calm, burst, full))
        # Decode is not judged by the probe.
        decode = {
            "measurements": {
                "tg128|synced": {"foreign_flag": False, "start_pstate": 9.0}
            }
        }
        self.assertFalse(campaign.spoiled(clear, quiet, calm, decode, probe))

        # A timed repetition a long-forward cooldown preceded is judged on its own first
        # second too.
        def paced(*starts: float) -> dict:
            pp = {
                "foreign_flag": False,
                "start_pstate": 12.5,
                "paced_starts": list(starts),
            }
            return {"measurements": {"pp2048": pp}}

        self.assertTrue(campaign.spoiled(clear, quiet, calm, paced(12.4, 11.0), probe))
        self.assertFalse(campaign.spoiled(clear, quiet, calm, paced(12.4, 12.2), probe))

        # A non-nominal end state does not spoil a unit whose every timed prefill repetition
        # passed the post-check (each its own first second), with a kept probe and spans.
        def reps(*starts: float, unspanned: tuple[str, ...] = ()) -> dict:
            pp = {
                "foreign_flag": False,
                "start_pstate": 12.5,
                "rep_starts": list(starts),
            }
            return {"measurements": {"pp2048": pp}, "unspanned": list(unspanned)}

        fair = {**quiet, "thermal": "fair"}
        self.assertFalse(campaign.spoiled(clear, fair, calm, reps(12.5, 12.3), probe))
        self.assertTrue(campaign.spoiled(clear, fair, calm, reps(12.5, 11.9), probe))
        self.assertTrue(campaign.spoiled(clear, fair, calm, reps(12.5, 12.3)))
        self.assertTrue(
            campaign.spoiled(
                clear, fair, calm, reps(12.5, unspanned=("pp2048",)), probe
            )
        )
        self.assertTrue(campaign.spoiled(clear, fair, calm, reps(), probe))
        self.assertTrue(campaign.post_checked(reps(12.5, 12.3), 13.0))
        self.assertFalse(campaign.post_checked(reps(12.5, 12.3), None))

    def test_unit_timeout_counts_the_long_forward_cooldowns(self) -> None:
        # Two pace points per timed verify repetition and one per timed prefill repetition.
        self.assertEqual(
            campaign.unit_timeout(3),
            campaign.UNIT_TIMEOUT_S + 3 * (2 * 3 + 1) * campaign.COOL_CAP_S,
        )

    def test_verify_only_runs_no_checks(self) -> None:
        # A verify-only run's request says so (and how its head was built); its driver runs
        # the tune and timing units alone.  An ordinary run's request is as before.
        units = campaign.units_of(["llama31-8b-gguf"], 1, True)
        self.assertEqual({u["phase"] for u in units}, {"tune", "time"})
        self.assertEqual(
            campaign.units_of(["llama31-8b-gguf"], 1, False),
            campaign.plan(["llama31-8b-gguf"], 1),
        )
        req = campaign.request("a" * 40, Path("."), ["x"], 1, 3, True, "d4b6506da + 2")
        self.assertEqual(
            (req["verify_only"], req["head_note"]), (True, "d4b6506da + 2")
        )
        plain = campaign.request("a" * 40, Path("."), ["x"], 1, 3)
        self.assertNotIn("verify_only", plain)
        self.assertNotIn("head_note", plain)
        self.assertNotIn("prefill_only", plain)
        # A prefill-only run: its request says so with llama-bench's sleep, and it runs no
        # checks either; a run is not both.
        units = campaign.units_of(["llama31-8b-gguf"], 1, False, True)
        self.assertEqual({u["phase"] for u in units}, {"tune", "time"})
        req = campaign.request("a" * 40, Path("."), ["x"], 1, 1, False, None, 50, 256)
        self.assertEqual(
            (req["prefill_only"], req["prefill_cool_s"], req["prefill_depth"]),
            (True, 50, 256),
        )
        self.assertEqual(req["prefill_clock_up_s"], pins.CLOCK_UP_S)
        self.assertNotIn("verify_only", req)
        # Refused: both modes, more than one repetition, a sleep shorter than the cooldown,
        # no context (each before the checkout is looked at).
        for kwargs, why in (
            ({"verify_only": True, "prefill_cool_s": 50, "reps": 1}, "not both"),
            ({"prefill_cool_s": 50, "prefill_depth": 1024, "reps": 3}, "--reps 1"),
            ({"prefill_cool_s": 10, "prefill_depth": 1024, "reps": 1}, "a cooldown"),
            ({"prefill_cool_s": 300, "prefill_depth": 1024, "reps": 1}, "a cooldown"),
            ({"prefill_cool_s": 50, "prefill_depth": 0, "reps": 1}, "a context"),
        ):
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                self.assertEqual(
                    campaign.run(_tmpdir(self), expected_head="x", **kwargs), 2
                )
            self.assertIn(why, said.getvalue())
        # The run command takes the prefill-only options with --prefill-only alone.
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            cli.main(["run", "OUT", "--expected-head", "x", "--prefill-depth", "512"])
        # Under --prefill-only they default to a 1024-token context and a 120 s cooldown.
        with patch.object(cli, "run", return_value=0) as run:
            cli.main(
                ["run", "OUT", "--expected-head", "x", "--prefill-only", "--reps", "1"]
            )
        self.assertEqual(
            (
                run.call_args.kwargs["prefill_depth"],
                run.call_args.kwargs["prefill_cool_s"],
            ),
            (1024, 120),
        )
        # A prefill-only run's directory is no input of this reduction.
        d = _run_dir(self, "llama31-8b-gguf", 1)
        settings = json.loads((d / "settings.json").read_text())
        settings["request"]["prefill_only"] = True
        (d / "settings.json").write_text(json.dumps(settings))
        with self.assertRaisesRegex(ValueError, "prefill-only run"):
            reduction.reduce(d, _tmpdir(self))

    def test_hub_cache_seed(self) -> None:
        # A seed names its source, Helion tree, hub commit and torch; one tuned with another
        # Helion tree or torch is refused; without the file the cache was tuned from empty.
        out = _tmpdir(self)
        tree = Path(__file__).resolve().parents[1]
        self.assertEqual(campaign.hub_cache_seed(out, tree), (None, None))
        helion_tree = subprocess.run(
            ["git", "-C", str(tree), "rev-parse", "HEAD:helion"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        torch_version = "2.16.0"
        good = {
            "source": "an earlier run",
            "helion_tree": helion_tree,
            "hub_commit": pins.HUB["commit"],
            "torch": torch_version,
        }
        with patch.object(
            campaign.importlib.metadata, "version", return_value=torch_version
        ):
            campaign.write_json(out / "hub-cache-seed.json", good)
            self.assertEqual(campaign.hub_cache_seed(out, tree), (good, None))
            # Another hub commit needs a note saying why its configs hold.
            noted = {**good, "hub_commit": "f" * 40, "hub_note": "a log line only"}
            campaign.write_json(out / "hub-cache-seed.json", noted)
            self.assertEqual(campaign.hub_cache_seed(out, tree), (noted, None))
            (out / "hub-cache-seed.json").write_text("{not json")
            self.assertIn("is not JSON", campaign.hub_cache_seed(out, tree)[1] or "")
            for bad, why in (
                ({**good, "torch": "2.15.0"}, "tuned with torch 2.15.0"),
                ({**good, "helion_tree": "0" * 40}, "tuned with Helion tree 0000"),
                ({"source": "x"}, "names no helion_tree, hub_commit, torch"),
                ({**good, "torch": 2.16}, "names no torch"),
                ({**good, "hub_commit": "f" * 40}, "no hub_note says why"),
                (
                    {**good, "hub_commit": "f" * 40, "hub_note": ""},
                    "no hub_note says why",
                ),
                (
                    {**good, "hub_commit": "f" * 40, "hub_note": " \n"},
                    "no hub_note says why",
                ),
                (["a list"], "is not a JSON object"),
            ):
                campaign.write_json(out / "hub-cache-seed.json", bad)
                self.assertIn(why, campaign.hub_cache_seed(out, tree)[1] or "")

    def test_stock_kernels_by_panel(self) -> None:
        # A run of GGUF checkpoints needs the GGUF kernels alone; LOCAL_KERNELS names the
        # downloaded ones.
        have = {"ggml-quantization", "ggml-attn", "ggml-norm", "ggml-gated-delta-net"}

        def snapshot(name: str) -> Path | None:
            return Path(f"/hub/{name}") if name in have else None

        with patch.object(pins, "stock_kernel_dir", side_effect=snapshot):
            self.assertIsNone(pins.stock_kernels_problem({"gguf"}))
            self.assertIn(
                "mlx-quantization-metal-kernels",
                pins.stock_kernels_problem({"mlx4"}) or "",
            )
            local = pins.local_kernels()
        self.assertIn("ggml-org/ggml-attn=/hub/ggml-attn", local)
        self.assertNotIn("mlx-quantization", local)
        self.assertEqual(
            {k["panel"] for k in pins.STOCK_KERNELS.values()}, {"gguf", "mlx4"}
        )

    def test_a_directory_of_another_request_is_refused(self) -> None:
        out = _tmpdir(self)
        with patch.object(campaign, "machine_id", return_value="abc"):
            wanted = campaign.request("a" * 40, out, ["llama31-8b-gguf"], 3, 3)
            campaign.write_json(out / "settings.json", {"request": wanted})
            campaign.check_request(out, wanted)
            with self.assertRaises(campaign.RequestMismatch):
                campaign.check_request(out, {**wanted, "rounds": 5})
        with self.assertRaises(campaign.RequestMismatch):
            campaign.check_request(out, {**wanted, "machine_id": None})


class TestMonitor(unittest.TestCase):
    def test_gpu_sample(self) -> None:
        # [end, seconds, OFF, active, mean P-state over the active time, capped seconds,
        # joules]; the cap and the energy are -1 without their channels, the sample None
        # without GPUPH.
        raw = [0.0] * monitor.GS_LEN
        raw[0], raw[1], raw[1 + 11], raw[1 + 12] = 1.0, 0.2, 0.4, 0.4
        raw[17], raw[18], raw[19], raw[20], raw[21] = 0.1, 1.0, 1.0, 12.5, 1.0
        # The second field is the wall-clock time since the previous take, not the
        # residencies' sum (here 1.0).
        got = monitor.gpu_sample(5.0, (raw, 1.25))
        assert got is not None
        self.assertEqual(
            [round(x, 6) for x in got], [5.0, 1.25, 0.2, 0.8, 11.5, 0.1, 12.5]
        )
        raw[19] = raw[21] = 0.0
        got = monitor.gpu_sample(5.0, (raw, 1.0))
        assert got is not None
        self.assertEqual((got[5], got[6]), (-1.0, -1.0))
        raw[18] = 0.0
        self.assertIsNone(monitor.gpu_sample(5.0, (raw, 1.0)))
        self.assertIsNone(monitor.gpu_sample(5.0, None))

    def test_before_needs_a_unit_end(self) -> None:
        # gpu_before needs the GPU reader's last take to have been a unit's final sample: not
        # for a driver process's first unit, nor after a final sample that failed.
        raw = [0.0] * monitor.GS_LEN
        raw[0] = raw[1] = 1.0
        raw[18] = 1.0

        class Stub:
            ok = True
            at_unit_end = False
            fail_next = False

            def take(self) -> tuple[list[float], float] | None:
                failed, self.fail_next = self.fail_next, False
                return None if failed else (raw, 1.0)

        gpu = Stub()
        quiet = {"total_pct": 1.0, "top": [], "flag": False}
        # No periodic sample in between (PERIOD_S): the takes are start's and finish's.
        with (
            patch.object(protocol, "foreign_cpu", return_value=quiet),
            patch.object(monitor, "vm_counters", return_value=None),
            patch.object(monitor, "PERIOD_S", 3600.0),
        ):
            seen = []
            for fail in (False, False, True, False):
                watch = monitor.Monitor(gpu)  # type: ignore[arg-type]
                watch.start(-1)
                gpu.fail_next = fail  # the final take
                watch.finish()
                seen.append(watch.record()["gpu_before"] is not None)
        # first unit: none; second: since the first; third: since the second, but its final
        # take fails; fourth: none.
        self.assertEqual(seen, [False, True, True, False])

    def test_window(self) -> None:
        # GPU samples counted by the share of their interval inside the spans; the foreign
        # readings in a span and the first one after each span.
        rec = {
            "gpu": [
                [10.0, 1.0, 0.0, 1.0, 12.0, 0.0, 30.0],  # 9-10: inside
                [11.0, 1.0, 0.5, 0.5, 10.0, 0.2, 10.0],  # 10-11: half inside
            ],
            "foreign": [
                {
                    "t": 9.5,
                    "total_pct": 50.0,
                    "top": [[40.0, 7, "/bin/a"]],
                    "flag": False,
                },
                {
                    "t": 12.3,
                    "total_pct": 90.0,
                    "top": [[85.0, 8, "/bin/b"]],
                    "flag": True,
                },
                {
                    "t": 20.0,
                    "total_pct": 400.0,
                    "top": [[200.0, 9, "/bin/c"]],
                    "flag": True,
                },
            ],
        }
        w = monitor.window(rec, [[9.0, 10.5]])
        self.assertAlmostEqual(w["gpu_active_s"], 1.25)
        self.assertAlmostEqual(w["gpu_mean_pstate"], (12.0 + 10.0 * 0.25) / 1.25)
        self.assertAlmostEqual(w["gpu_capped_s"], 0.1)
        self.assertAlmostEqual(w["gpu_power_w"], (30.0 + 5.0) / 1.5)
        # The first reading after the span, however late, counts: it is flagged.
        self.assertEqual(w["foreign_max_proc"], [85.0, 8, "/bin/b"])
        self.assertEqual(w["foreign_max_total"], 90.0)
        self.assertTrue(w["foreign_flag"])
        self.assertFalse(monitor.window(rec, [[9.0, 9.4]])["foreign_flag"])
        # Two spans: the GPU summed over both; no sample covers a span: None, not 0.
        two = monitor.window(rec, [[9.0, 9.5], [10.0, 10.5]])
        self.assertAlmostEqual(two["gpu_active_s"], 0.75)
        self.assertEqual(two["seconds"], 1.0)
        bare = monitor.window({"gpu": [], "foreign": []}, [[1.0, 2.0]])
        self.assertEqual(
            (bare["gpu_active_s"], bare["gpu_mean_pstate"], bare["gpu_capped_s"]),
            (None, None, None),
        )
        self.assertTrue(bare["foreign_flag"])  # no reading at all
        no_cltm = {**rec, "gpu": [[10.0, 1.0, 0.0, 1.0, 12.0, -1.0, -1.0]]}
        unmetered = monitor.window(no_cltm, [[9.0, 10.0]])
        self.assertEqual(
            (unmetered["gpu_capped_s"], unmetered["gpu_power_w"]), (None, None)
        )

    def test_foreign_cpu_counts_what_is_not_the_run(self) -> None:
        # The driver's own processes and the engine's process group are the run's; ps itself
        # is not counted; the gate's limits flag a process or the total; a failed or empty
        # ps is an error (counted as flagged).
        listing = (
            "100 100 99.0 /usr/bin/python3\n"
            "500 500 300.0 /path/llama-bench\n"
            "501 500 20.0 /path/llama-perplexity\n"
            "600 600 85.0 /Library/CrashPlan/CrashPlanService\n"
            "601 601 10.0 /usr/libexec/wdavdaemon\n"
            "602 602 5.0 /bin/ps\n"
        )

        def ps(stdout: str, rc: int = 0) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess([], rc, stdout=stdout, stderr="boom")

        with (
            patch.object(protocol, "own_pids", return_value={100}),
            patch.object(protocol.subprocess, "run", return_value=ps(listing)),
        ):
            got = protocol.foreign_cpu({500})
        self.assertEqual(got["total_pct"], 95.0)
        self.assertEqual(
            got["top"][0], [85.0, 600, "/Library/CrashPlan/CrashPlanService"]
        )
        self.assertTrue(got["flag"])
        cases = [
            ("600 600 60.0 /a\n601 601 50.0 /b", 0, False),
            ("\n".join(f"{600 + i} {600 + i} 70.0 /x{i}" for i in range(5)), 0, True),
        ]
        for stdout, rc, flag in cases:
            with (
                patch.object(protocol, "own_pids", return_value=set()),
                patch.object(protocol.subprocess, "run", return_value=ps(stdout, rc)),
            ):
                self.assertEqual(protocol.foreign_cpu()["flag"], flag)
        for stdout, rc in (("600 600 1.0 /a", 1), ("", 0)):
            with (
                patch.object(protocol, "own_pids", return_value=set()),
                patch.object(protocol.subprocess, "run", return_value=ps(stdout, rc)),
            ):
                got = protocol.foreign_cpu()
            self.assertIn("error", got)
            self.assertTrue(got.get("flag", True))

    def test_vm_counters(self) -> None:
        # vm_stat's counters in pages; the change over a span from the readings around it.
        listing = (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free:                                   902595.\n"
            '"Translation faults":                    23599052933.\n'
            "Pageins:                                  1790451770.\n"
            "Pageouts:                                     467282.\n"
            "Swapins:                                    33095869.\n"
            "Swapouts:                                   49356060.\n"
            "Compressions:                              663531082.\n"
            "Decompressions:                            455263286.\n"
        )
        done = subprocess.CompletedProcess([], 0, stdout=listing, stderr="")
        with patch.object(monitor.subprocess, "run", return_value=done):
            got = monitor.vm_counters()
        assert got is not None
        self.assertEqual(
            (got["free"], got["pageins"], got["swapouts"]),
            (902595, 1790451770, 49356060),
        )
        failed = subprocess.CompletedProcess([], 1, stdout=listing, stderr="")
        with patch.object(monitor.subprocess, "run", return_value=failed):
            self.assertIsNone(monitor.vm_counters())
        base = dict.fromkeys(monitor.VM_COUNTERS.values(), 0)
        readings = [
            {"t": 1.0, "vm": {**base, "free": 100, "pageins": 10}},
            {"t": 3.0, "vm": {**base, "free": 50, "pageins": 15}},
            {"t": 5.0, "vm": {**base, "free": 80, "pageins": 40, "swapouts": 2}},
            {"t": 7.0, "vm": None},
        ]
        change = monitor.vm_change(readings, 2.0, 4.0)
        assert change is not None
        self.assertEqual(
            (change["pageins"], change["swapouts"], change["free_min"]), (30, 2, 50)
        )
        self.assertIsNone(monitor.vm_change(readings[:1], 2.0, 4.0))

    def test_previous_unit(self) -> None:
        # Before the last start, the last launched or finished event names the unit whose
        # engine ran: finished (with its end) or interrupted; a unit stopped at the gates is
        # passed over; a last line cut short is dropped before the next event is appended.
        out = _tmpdir(self)
        self.assertIsNone(campaign.previous_unit(out))
        a = {"checkpoint": "c", "phase": "check", "engine": "helion", "round": 0}
        b = {
            "checkpoint": "c",
            "phase": "time",
            "engine": "mlxlm",
            "round": 1,
            "slot": 0,
        }
        c = {
            "checkpoint": "c",
            "phase": "time",
            "engine": "helion",
            "round": 1,
            "slot": 1,
        }

        def event(u: dict, action: str, t: float) -> None:
            campaign.append_event(out, {**u, "action": action, "t": t})

        event(a, "start", 1.0)
        self.assertIsNone(campaign.previous_unit(out))
        event(a, "launched", 1.5)
        event(a, "finished", 2.0)
        event(b, "start", 3.0)
        self.assertEqual(
            campaign.previous_unit(out), {**a, "end": 2.0, "interrupted": False}
        )
        # b stopped at the gates (no launch): passed over when b starts again.
        event(b, "start", 4.0)
        self.assertEqual(campaign.previous_unit(out)["end"], 2.0)
        # b launched and was cut short while writing its end.
        event(b, "launched", 4.5)
        with (out / "events.jsonl").open("a") as f:
            f.write('{"action": "fin')
        event(c, "start", 9.0)
        self.assertEqual(
            campaign.previous_unit(out), {**b, "end": None, "interrupted": True}
        )
        lines = (out / "events.jsonl").read_text().splitlines()
        self.assertEqual(json.loads(lines[-1])["t"], 9.0)
        self.assertTrue(all(json.loads(line) for line in lines))

    def test_wait_gpu_idle(self) -> None:
        # Idle seconds in a row, counted from a fresh baseline (the first take); a busy sample
        # restarts the count; the cap ends the wait; without a reader, or a sample without
        # GPUPH, a plain wait.
        busy = [0.0] * monitor.GS_LEN
        busy[0], busy[2 + 10], busy[18] = 1.0, 1.0, 1.0
        idle = [0.0] * monitor.GS_LEN
        idle[0], idle[1], idle[18] = 1.0, 1.0, 1.0
        blind = [0.0] * monitor.GS_LEN

        class Stub:
            ok = True
            at_unit_end = False

            def __init__(self, seq: list[list[float]]) -> None:
                self.seq = seq

            def take(self) -> tuple[list[float], float]:
                return self.seq.pop(0) if self.seq else idle, 1.0

        with patch.object(monitor.time, "sleep"):
            # The baseline (here an idle interval from before the wait) does not count.
            seq = [idle, idle, busy, idle, idle]
            got = monitor.wait_gpu_idle(Stub(seq), 2.0, 60.0)  # type: ignore[arg-type]
            self.assertEqual((got["cooled"], got["idle_s"]), (True, 2.0))
            self.assertEqual(seq, [])
            got = monitor.wait_gpu_idle(Stub([busy] * 1000), 2.0, 0.0)  # type: ignore[arg-type]
            self.assertEqual((got["cooled"], got["idle_s"]), (False, 0.0))
            got = monitor.wait_gpu_idle(None, 2.0, 60.0)
            self.assertEqual((got["cooled"], got["idle_s"]), (True, None))
            got = monitor.wait_gpu_idle(Stub([idle, blind]), 2.0, 60.0)  # type: ignore[arg-type]
            self.assertEqual((got["cooled"], got["idle_s"]), (True, None))

    def test_probe_level(self) -> None:
        # Kept once taken on a cooled, uncapped GPU with the thermal state nominal; otherwise
        # an error, not kept (the next unit takes it again).
        good = {
            "cooldown": {"cooled": True},
            "pstate_first_s": 13.2,
            "power_w_first_s": 90.0,
            "capped_s_first_s": 0.0,
            "pstate_last_half_s": 13.3,
            "capped_s_last_half_s": 0.0,
        }

        def done(probe: dict) -> subprocess.CompletedProcess[str]:
            line = json.dumps(probe)
            return subprocess.CompletedProcess([], 0, stdout=f"x\n{line}\n", stderr="")

        out = _tmpdir(self)
        with (
            patch.object(campaign.subprocess, "run", return_value=done(good)) as run,
            patch.object(protocol.TRACE, "thermal", return_value="nominal"),
        ):
            self.assertEqual(campaign.probe_level(out)["pstate_first_s"], 13.2)
            self.assertEqual(campaign.probe_level(out)["pstate_first_s"], 13.2)
        self.assertEqual(run.call_count, 1)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--cool-s") + 1], str(campaign.COOL_S))
        # A prefill-only run's probe cools as long as its timing units.
        with (
            patch.object(campaign.subprocess, "run", return_value=done(good)) as run,
            patch.object(protocol.TRACE, "thermal", return_value="nominal"),
        ):
            campaign.probe_level(_tmpdir(self), 120, full_clock=True)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--cool-s") + 1], "120")
        bad = [
            ({**good, "cooldown": {"cooled": False}}, "nominal"),
            ({**good, "capped_s_first_s": 0.3}, "nominal"),
            (good, "fair"),
        ]
        # The full-clock level's window matters to a prefill-only run's probe alone.
        for probe in (
            {**good, "capped_s_last_half_s": 0.1},
            {**good, "pstate_last_half_s": None},
        ):
            for full_clock, kept in ((False, True), (True, False)):
                out = _tmpdir(self)
                with (
                    patch.object(campaign.subprocess, "run", return_value=done(probe)),
                    patch.object(protocol.TRACE, "thermal", return_value="nominal"),
                ):
                    got = campaign.probe_level(out, full_clock=full_clock)
                self.assertEqual("error" not in got, kept)
                self.assertEqual((out / "gpu_probe.json").exists(), kept)
        for probe, thermal in bad:
            out = _tmpdir(self)
            with (
                patch.object(campaign.subprocess, "run", return_value=done(probe)),
                patch.object(protocol.TRACE, "thermal", return_value=thermal),
            ):
                self.assertIn("error", campaign.probe_level(out))
            self.assertFalse((out / "gpu_probe.json").exists())
        failed = subprocess.CompletedProcess([], 1, stdout="", stderr="boom")
        with patch.object(campaign.subprocess, "run", return_value=failed):
            self.assertIn("error", campaign.probe_level(_tmpdir(self)))

    def test_start_of(self) -> None:
        # The first second of the spans together.
        rec = {
            "gpu": [
                [1.0, 1.0, 0.0, 1.0, 13.0, 0.0, 50.0],
                [3.0, 2.0, 0.0, 2.0, 9.0, 0.0, 40.0],
            ],
            "foreign": [],
        }
        got = campaign.start_of(rec, [[0.2, 0.8], [1.5, 2.5]])
        # 0.6 s at P13 and 0.4 s at P9 (the second span cut at 1.9).
        self.assertAlmostEqual(got["start_pstate"], (13.0 * 0.6 + 9.0 * 0.4) / 1.0)

    def test_by_process(self) -> None:
        # Each foreign process's largest CPU use among the readings' top five, by name.
        readings = [
            {
                "top": [
                    [120.0, 9, "/Library/CrashPlan/CrashPlanService"],
                    [30.0, 1, "/sbin/launchd"],
                ]
            },
            {
                "top": [
                    [97.0, 1, "/sbin/launchd"],
                    [40.0, 9, "/Library/CrashPlan/CrashPlanService"],
                ]
            },
        ]
        self.assertEqual(
            monitor.by_process(readings), {"CrashPlanService": 120.0, "launchd": 97.0}
        )

    def test_record_flags(self) -> None:
        # Flagged when a reading passed the limits or failed, or when there was none.
        watch = monitor.Monitor(None)
        self.assertTrue(watch.record()["flag"])
        watch.foreign = [
            {"t": 1.0, "total_pct": 30.0, "top": [[20.0, 1, "a"]], "flag": False}
        ]
        rec = watch.record()
        self.assertFalse(rec["flag"])
        self.assertEqual(
            (rec["foreign_max_proc"], rec["foreign_max_total"]), ([20.0, 1, "a"], 30.0)
        )
        self.assertEqual(rec["limits"], monitor.limits())
        watch.foreign.append({"t": 2.0, "error": "ps"})
        self.assertTrue(watch.record()["flag"])

    def test_monitor_runs_around_a_process(self) -> None:
        # Readings of a real process's lifetime (no GPU reader: foreign CPU alone): the
        # process lives until the first periodic reading, so the test waits on the monitor
        # rather than on a clock.
        watch = monitor.Monitor(None)
        proc = subprocess.Popen(["/bin/sleep", "60"], start_new_session=True)
        try:
            watch.start(proc.pid)
            deadline = time.monotonic() + 30.0
            while not watch.foreign and time.monotonic() < deadline:
                time.sleep(0.05)
        finally:
            proc.kill()
            proc.wait()
        watch.finish()
        rec = watch.record()
        self.assertGreaterEqual(
            len(rec["foreign"]), 2
        )  # a periodic one, one at the end
        self.assertFalse(rec["gpu_ok"])
        self.assertIsNone(rec["gpu_before"])

    def test_diagnostics(self) -> None:
        # Per measurement its spans' summary; the unit's place, thermal states, the GPU
        # before it, its largest foreign readings, the paging over the prefill spans.
        base = dict.fromkeys(monitor.VM_COUNTERS.values(), 0)
        mon = {
            "gpu_before": [10.0, 30.0, 29.0, 1.0, 3.0, 0.0, 15.0],
            "gpu": [[12.0, 2.0, 0.0, 2.0, 12.0, 0.0, 40.0]],
            "foreign": [
                {"t": 9.0, "total_pct": 40.0, "top": [[30.0, 5, "x"]], "vm": base},
                {"t": 11.0, "total_pct": 40.0, "top": [[30.0, 5, "x"]], "vm": base},
                {
                    "t": 13.0,
                    "total_pct": 40.0,
                    "top": [[30.0, 5, "x"]],
                    "vm": {**base, "pageins": 7},
                },
            ],
            "foreign_max_proc": [30.0, 5, "x"],
            "foreign_max_total": 40.0,
            "foreign_by_process": {"x": 30.0},
        }
        result = {
            "measurements": {
                "pp512": {"tps_median": 1.0, "spans": [[10.0, 10.5], [10.6, 11.0]]},
                "pp2048": {"tps_median": 1.0, "spans": [[11.5, 12.0]]},
            }
        }
        u = {"phase": "time", "engine": "helion", "round": 1, "slot": 3}
        prev = {"phase": "time", "engine": "llamacpp", "round": 1, "slot": 2}
        prev |= {"end": 4.0, "interrupted": False}
        d = campaign.diagnostics(u, result, mon, ("nominal", "fair"), prev, 9.5)
        self.assertEqual(
            (d["slot"], d["thermal_start"], d["thermal_end"]), (3, "nominal", "fair")
        )
        self.assertEqual((d["previous_unit"], d["gap_s"]), (prev, 5.5))
        cut = {**prev, "end": None, "interrupted": True}
        self.assertIsNone(
            campaign.diagnostics(u, result, mon, ("nominal",) * 2, cut, 9.5)["gap_s"]
        )
        self.assertEqual(
            d["gpu_before"],
            {
                "seconds": 30.0,
                "off_s": 29.0,
                "active_s": 1.0,
                "mean_pstate": 3.0,
                "power_w": 0.5,
            },
        )
        self.assertAlmostEqual(d["measurements"]["pp512"]["gpu_power_w"], 20.0)
        self.assertAlmostEqual(d["measurements"]["pp512"]["gpu_mean_pstate"], 12.0)
        self.assertAlmostEqual(d["measurements"]["pp512"]["seconds"], 0.9)
        self.assertEqual(d["measurements"]["pp512"]["foreign_max_total"], 40.0)
        self.assertEqual(d["prefill_vm"]["pageins"], 7)  # from 9.0 to 13.0
        self.assertEqual(d["foreign_by_process"], {"x": 30.0})
        # The long-forward rule: each paced repetition's own first second, and the
        # measurements it acted on.
        self.assertEqual(d["long_forward"], {})
        self.assertEqual(d["measurements"]["pp2048"]["paced_starts"], [])
        # A prefill's every timed repetition's own first second.
        (only,) = d["measurements"]["pp2048"]["rep_starts"]
        self.assertAlmostEqual(only, 12.0)
        self.assertEqual(len(d["measurements"]["pp512"]["rep_starts"]), 2)
        # A prefill's timed forwards, each its P-state and capped seconds (as verify's).
        self.assertEqual(len(d["measurements"]["pp512"]["rep_states"]), 2)
        # A prefill-only run's every timed repetition followed its own cooldown: each one's
        # first second is recorded (paced_starts); otherwise only the paced ones.
        self.assertEqual(d["measurements"]["pp512"]["paced_starts"], [])
        self.assertFalse(d["measurements"]["pp512"]["clock_up"])
        self.assertEqual(d["measurements"]["pp512"]["clock_up_ends"], [])
        result["measurements"]["pp512"]["prefill_cooled"] = True
        # A prefill-only measurement without bursts (llama.cpp's shape): its every start.
        d = campaign.diagnostics(u, result, mon, ("nominal", "fair"), prev, 9.5)
        self.assertEqual(len(d["measurements"]["pp512"]["paced_starts"]), 2)
        self.assertTrue(d["measurements"]["pp512"]["clock_up"])
        self.assertFalse(d["measurements"]["pp512"]["burst"])
        # With bursts: each one's end P-state as the engine read it, and its gap to its
        # prompt.
        spans = result["measurements"]["pp512"]["spans"]
        result["measurements"]["pp512"]["clock_ups"] = [
            {"seconds": 1.0, "span": [s0 - 1.01, s0 - 0.01], "end_pstate": 12.9}
            for s0, _ in spans
        ]
        d = campaign.diagnostics(u, result, mon, ("nominal", "fair"), prev, 9.5)
        self.assertTrue(d["measurements"]["pp512"]["burst"])
        self.assertEqual(d["measurements"]["pp512"]["clock_up_ends"], [12.9, 12.9])
        self.assertEqual(
            [round(g, 6) for g in d["measurements"]["pp512"]["clock_up_gaps"]],
            [0.01, 0.01],
        )
        result["measurements"]["pp2048"]["long_forward"] = {
            "threshold_s": 5.0,
            "longest_s": 6.0,
            "cooldowns": [{"cooled": True}],
            "paced": [0],
        }
        paced = campaign.diagnostics(u, result, mon, ("nominal",) * 2, prev, 9.5)
        (start,) = paced["measurements"]["pp2048"]["paced_starts"]
        self.assertAlmostEqual(start, 12.0)
        self.assertEqual(
            paced["long_forward"],
            {
                "pp2048": {
                    "longest_s": 6.0,
                    "cooldowns": 1,
                    "paced": [0],
                    "uncooled": False,
                }
            },
        )
        empty = campaign.diagnostics(
            u, None, {**mon, "gpu_before": None}, ("nominal",) * 2
        )
        self.assertEqual((empty["measurements"], empty["prefill_vm"]), ({}, None))


class TestWindows(unittest.TestCase):
    def test_measure_cools_before_each_measurement(self) -> None:
        # Every measurement and mode in pins.MEASUREMENTS' order, a cooldown before each
        # decode mode, before the verify sizes together and before prefill; each keeps the
        # record of the cooldown before it.
        calls: list[str] = []

        class Engine:
            def prefill(self, ids: list[int]) -> float:
                calls.append(f"pp{len(ids)}")
                return 0.1

            def verify(self, ids: list[int], depth: int, tokens: int) -> float:
                calls.append(f"v{tokens}@{depth}")
                return 0.1

            def __init__(self) -> None:
                self.decoded: list = []

            def picked(self, last: int) -> None:
                # The call's own index as its first token; the readback marks when it runs.
                n = len(calls)

                def read() -> list[int]:
                    calls.append(f"read{n}")
                    return [n, last - 1, last]

                self.decoded.append(read)

            def decode(self, ids: list[int], depth: int, steps: int) -> float:
                calls.append(f"sync{depth}")
                self.picked(3)
                return 0.1

            def own_decode(self, ids: list[int], depth: int, steps: int) -> float:
                calls.append(f"own{depth}")
                self.picked(6)
                return 0.1

        def cool() -> dict:
            calls.append("cool")
            return {"cooled": True, "idle_s": 90.0}

        out = engines.measure(Engine(), list(range(3000)), 1, cool)  # type: ignore[arg-type]
        # Verify and prefill run twice (the untimed repetition, then one timed); each decode
        # mode DECODE_WARM untimed repetitions back to back, then the timed one, whose tokens
        # are read back after the mode's calls.
        warm = pins.DECODE_WARM
        own = 1 + (warm + 1) + 1 + 1 + (warm + 1)  # the timed own-loop call's index
        self.assertEqual(
            calls,
            [
                "cool", *["sync0"] * (warm + 1), f"read{warm + 2}",
                "cool", *["own0"] * (warm + 1), f"read{own}",
                "cool", "v1@1024", "v1@1024", "v4@1024", "v4@1024", "v16@1024", "v16@1024",
                "cool", "pp2048", "pp2048",
            ],
        )  # fmt: skip
        self.assertEqual(out["verify16"]["cooldown"], {"cooled": True, "idle_s": 90.0})
        # Each decode mode keeps its timed decodes' tokens; the others keep none.
        self.assertEqual(
            (out["tg128|synced"]["token_ids"], out["tg128|own loop"]["token_ids"]),
            ([[warm + 2, 2, 3]], [[own, 5, 6]]),
        )
        self.assertNotIn("token_ids", out["verify1"])
        # Two timed repetitions: both kept (not the untimed ones), read back after the calls.
        calls.clear()
        two = engines.measure(Engine(), list(range(3000)), 2, cool)  # type: ignore[arg-type]
        self.assertEqual(
            two["tg128|synced"]["token_ids"], [[warm + 2, 2, 3], [warm + 3, 2, 3]]
        )
        synced = calls[: calls.index("cool", 1)]
        self.assertEqual(
            synced,
            ["cool", *["sync0"] * (warm + 2), f"read{warm + 2}", f"read{warm + 3}"],
        )
        # The own loop's two timed calls follow the synced block and the cooldown.
        own_first = len(synced) + 1 + warm + 1
        self.assertEqual(
            two["tg128|own loop"]["token_ids"],
            [[own_first, 5, 6], [own_first + 1, 5, 6]],
        )
        plain = engines.measure(Engine(), list(range(3000)), 1)  # type: ignore[arg-type]
        self.assertIsNone(plain["pp2048"]["cooldown"])
        # A cooldown that gave up ends the measurements.
        gave_up = iter([{"cooled": True}, {"cooled": False}])
        out = engines.measure(Engine(), list(range(3000)), 1, lambda: next(gave_up))  # type: ignore[arg-type]
        self.assertEqual(list(out), ["tg128|synced", "tg128|own loop"])
        self.assertEqual(out["tg128|own loop"], {"cooldown": {"cooled": False}})

    def test_measure_paces_long_forwards(self) -> None:
        # The long-forward rule: within prefill and verify, a timed forward after a forward
        # over LONG_FORWARD_S waits for the cooldown again; an untimed repetition waits before
        # none of its forwards; decode is not paced.
        calls: list[str] = []
        long = pins.LONG_FORWARD_S + 1

        class Engine:
            def __init__(self) -> None:
                self.decoded: list = []
                self.pacing: engines.Pacing | None = None

            def decode(self, ids: list[int], depth: int, steps: int) -> float:
                calls.append("dec")
                self.decoded.append(lambda: [1])
                return long

            own_decode = decode

            def verify(self, ids: list[int], depth: int, tokens: int) -> float:
                engines.forward_took(self.pacing, long)  # the cache fill
                engines.before_timed(self.pacing)  # before the untimed forward
                engines.forward_took(self.pacing, 0.01)  # the untimed forward
                engines.before_timed(self.pacing)  # before the timed one
                calls.append(f"v{tokens}")
                engines.forward_took(self.pacing, 0.01)
                return 0.01

            def prefill(self, ids: list[int]) -> float:
                engines.before_timed(self.pacing)
                calls.append("pp")
                engines.forward_took(self.pacing, long)
                return long

        def cool() -> dict:
            calls.append("cool")
            return {"cooled": True}

        out = engines.measure(Engine(), list(range(3000)), 2, cool)  # type: ignore[arg-type]
        warm = pins.DECODE_WARM
        self.assertEqual(
            calls,
            [
                "cool", *["dec"] * (warm + 2), "cool", *["dec"] * (warm + 2),
                "cool", "v1", "cool", "v1", "cool", "v1",
                "v4", "cool", "v4", "cool", "v4",
                "v16", "cool", "v16", "cool", "v16",
                "cool", "pp", "cool", "pp", "cool", "pp",
            ],
        )  # fmt: skip
        self.assertEqual(
            out["pp2048"]["long_forward"],
            {
                "threshold_s": pins.LONG_FORWARD_S,
                "longest_s": long,
                "cooldowns": [{"cooled": True}] * 2,
                "paced": [0, 1],
            },
        )
        self.assertEqual(out["verify4"]["long_forward"]["paced"], [0, 1])
        self.assertNotIn("long_forward", out["tg128|synced"])
        # A cooldown that gave up ends the measurements, its record in the measurement's.
        gave_up = iter([{"cooled": True}] * 3 + [{"cooled": False}])
        calls.clear()
        out = engines.measure(Engine(), list(range(3000)), 2, lambda: next(gave_up))  # type: ignore[arg-type]
        self.assertEqual(list(out), ["tg128|synced", "tg128|own loop", "verify1"])
        self.assertEqual(out["verify1"]["cooldown"], {"cooled": False})
        self.assertEqual(out["verify1"]["long_forward"]["paced"], [0])
        # A long forward still waiting for its cooldown carries over to the block's next
        # measurement; an untimed repetition waits at no pace point.
        seen: list[dict] = []

        def cooled() -> dict:
            seen.append({"cooled": True})
            return seen[-1]

        p = engines.Pacing(cooled)
        p.forward(long)
        p.before_timed()
        self.assertEqual(seen, [])
        p.begin()
        p.timed, p.rep = True, 0
        p.before_timed()
        self.assertEqual((seen, p.paced), ([{"cooled": True}], [0]))
        p.before_timed()
        self.assertEqual(len(seen), 1)  # nothing long since that cooldown

    def test_verify_block_times_cooled_after_the_untimed_forwards(self) -> None:
        # Each size's forward once untimed, then the cooldown, then one untimed forward of
        # the first size, then every size's timed forwards back to back in the sizes' order;
        # only running a forward is timed (not preparing its cache or rolling it back); a
        # cooldown that gives up ends it.
        calls: list[str] = []
        clock = [0.0]

        def prepare(n: int) -> str:
            calls.append(f"p{n}")
            clock[0] += 100.0
            return f"c{n}"

        def run(n: int, cache: object) -> None:
            calls.append(f"r{n}:{cache}")
            clock[0] += 0.5 * n

        def rollback(n: int) -> None:
            calls.append(f"b{n}")
            clock[0] += 100.0

        def cool() -> dict:
            calls.append("cool")
            return {"cooled": True}

        with (
            patch.object(engines.time, "perf_counter", lambda: clock[0]),
            patch.object(engines.time, "time", lambda: clock[0]),
        ):
            got = engines.verify_block(prepare, run, rollback, [1, 4], 2, cool)
        one = ["p1", "r1:c1", "b1"]
        four = ["p4", "r4:c4", "b4"]
        self.assertEqual(calls, one + four + ["cool"] + one + one + one + four + four)
        self.assertEqual(got["cooldown"], {"cooled": True})
        self.assertEqual(got["sizes"][1]["seconds"], [0.5, 0.5])
        self.assertEqual(got["sizes"][4]["seconds"], [2.0, 2.0])
        # The span is the run alone: it starts after preparing and ends before the rollback
        # (each untimed forward advances the clock by 200.5 or 202 s, each timed one's
        # preparation by 100 s before its start).
        self.assertEqual(got["sizes"][1]["spans"][0], [703.0, 703.5])
        self.assertEqual(got["sizes"][4]["spans"][0], [1104.0, 1106.0])
        # Transformers' form: no rollback; mlx-lm's: no preparation.
        calls.clear()
        engines.verify_block(None, run, rollback, [1], 1, None)
        self.assertEqual(calls, ["r1:None", "b1", "r1:None", "b1", "r1:None", "b1"])
        gave_up = engines.verify_block(
            prepare, run, None, [1], 2, lambda: {"cooled": False}
        )
        self.assertEqual(gave_up, {"cooldown": {"cooled": False}})

    def test_diagnostics_verify_rep_states(self) -> None:
        # A verify measurement's timed forwards, each its own P-state and capped seconds.
        mon = {
            "gpu_before": [10.0, 30.0, 29.0, 1.0, 3.0, 0.0, 15.0],
            "gpu": [
                [12.4, 0.4, 0.0, 0.4, 11.0, 0.4, 40.0],
                [12.8, 0.4, 0.0, 0.4, 12.0, 0.0, 40.0],
            ],
            "foreign": [],
            "foreign_max_proc": None,
            "foreign_max_total": 0.0,
            "foreign_by_process": {},
        }
        result = {
            "measurements": {
                "verify4": {"tps_median": 1.0, "spans": [[12.0, 12.4], [12.4, 12.8]]}
            }
        }
        u = {"phase": "time", "engine": "stock", "round": 1, "slot": 1}
        d = campaign.diagnostics(u, result, mon, ("nominal",) * 2, None, 9.5)
        states = d["measurements"]["verify4"]["rep_states"]
        self.assertEqual([round(x["pstate"], 3) for x in states], [11.0, 12.0])
        self.assertEqual([round(x["capped_s"], 3) for x in states], [0.4, 0.0])
        self.assertEqual([round(x["seconds"], 3) for x in states], [0.4, 0.4])

    def test_measure_verify_cooled(self) -> None:
        # A verify-only unit's records: the verify sizes alone, in measure's record form, with
        # verify_cooled set; a cooldown that gave up is the first size's record.
        class Engine:
            def __init__(self, cooled: bool) -> None:
                self.cooled = cooled

            def verify_cooled(self, ids, depth, sizes, reps, cool):
                if not self.cooled:
                    return {"cooldown": {"cooled": False}}
                return {
                    "cooldown": {"cooled": True},
                    "sizes": {
                        n: {
                            "seconds": [0.01 * n] * reps,
                            "spans": [[0.0, 0.01 * n]] * reps,
                        }
                        for n in sizes
                    },
                }

        out = engines.measure_verify_cooled(Engine(True), list(range(3000)), 3)  # type: ignore[arg-type]
        self.assertEqual(list(out), ["verify1", "verify4", "verify16"])
        self.assertTrue(out["verify4"]["verify_cooled"])
        self.assertAlmostEqual(out["verify4"]["tps_median"], 100.0)
        self.assertEqual(out["verify4"]["cooldown"], {"cooled": True})
        out = engines.measure_verify_cooled(Engine(False), list(range(3000)), 3)  # type: ignore[arg-type]
        self.assertEqual(out, {"verify1": {"cooldown": {"cooled": False}}})

    def test_measure_prefill_cooled(self) -> None:
        # A prefill-only unit: the full work (context, then the prompt) once untimed, then per
        # timed repetition the context into a kept cache, the cooldown, the clock-up burst
        # and the timed prompt on the kept cache, in measure's record form with each burst's
        # seconds, span and end P-state; a cooldown that gives up ends it, and too few ids
        # are refused.
        calls: list[str] = []

        class Engine:
            pacing = "set"

            def prefill_at(self, ids: list[int], depth: int) -> float:
                calls.append(f"prefill_at{len(ids)}@{depth}")
                return 0.5

            def fill_context(self, ids: list[int]) -> object:
                calls.append(f"fill{len(ids)}")
                return "cache"

            clock = 100.0

            def burst(self, seconds: float) -> list[float]:
                calls.append(f"burst{seconds:g}")
                start = self.clock
                self.clock += seconds
                return [start, self.clock]

            def burst_ready(self) -> None:
                calls.append("ready")

            def prompt_on(self, cache: object, ids: list[int]) -> float:
                calls.append(f"prompt{len(ids)}:{cache}")
                return 0.5

        def cool() -> dict:
            calls.append("cool")
            return {"cooled": True, "waited_s": 120.0}

        class Gpu:
            ok = True

            def take(self) -> tuple[list[float], float]:
                return ([0.0], 0.25)

        eng = Engine()
        with (
            patch.object(engines.monitor, "GpuState", Gpu),
            patch.object(
                engines.monitor,
                "gpu_sample",
                return_value=[0.0, 0.25, 0.0, 0.25, 12.96],
            ),
        ):
            out = engines.measure_prefill_cooled(
                eng,
                list(range(4000)),
                2,
                cool,
                depth=1024,  # type: ignore[arg-type]
            )
        # The burst runs in two parts, the engine reading the GPU around the last one.
        each = ["fill1024", "cool", "burst0.75", "burst0.25", "prompt2048:cache"]
        self.assertEqual(calls, ["prefill_at3072@1024", "ready", *each, *each])
        self.assertIsNone(eng.pacing)
        (m,) = out.values()
        self.assertEqual(list(out), ["pp2048"])
        self.assertTrue(m["prefill_cooled"])
        self.assertEqual(m["depth"], 1024)
        self.assertEqual(len(m["spans"]), 2)
        self.assertEqual(len(m["cooldowns"]), 2)
        self.assertEqual(m["cooldown"], {"cooled": True, "waited_s": 120.0})
        # Each burst's span runs from its first part's start to its last part's end.
        self.assertEqual(
            [
                (round(c["seconds"], 6), c["span"], c["end_pstate"])
                for c in m["clock_ups"]
            ],
            [(1.0, [100.0, 101.0], 12.96), (1.0, [101.0, 102.0], 12.96)],
        )
        self.assertAlmostEqual(m["tps_median"], 4096.0)

        class Failing(Gpu):
            # The take before the burst's last part fails: no reading of its end.
            def take(self) -> tuple[list[float], float] | None:  # type: ignore[override]
                return None

        with (
            patch.object(engines.monitor, "GpuState", Gpu),
            patch.object(
                engines.monitor,
                "gpu_sample",
                return_value=[0.0, 0.25, 0.0, 0.25, 12.96],
            ),
        ):
            gave_up = engines.measure_prefill_cooled(
                Engine(),
                list(range(4000)),
                2,
                lambda: {"cooled": False},  # type: ignore[arg-type]
                1024,
            )
            self.assertEqual(gave_up["pp2048"]["cooldown"], {"cooled": False})
            self.assertNotIn("tps_median", gave_up["pp2048"])
            with patch.object(engines.monitor, "GpuState", Failing):
                unread = engines.measure_prefill_cooled(
                    Engine(),
                    list(range(4000)),
                    1,
                    cool,
                    1024,  # type: ignore[arg-type]
                )
            self.assertIsNone(unread["pp2048"]["clock_ups"][0]["end_pstate"])
            with self.assertRaises(AssertionError):
                engines.measure_prefill_cooled(
                    Engine(), list(range(2049)), 1, None, 1024
                )  # type: ignore[arg-type]
        # Without a GPU reader at all (no build), the burst's end has no reading.
        with patch.object(
            engines.monitor, "GpuState", side_effect=RuntimeError("no clang")
        ):
            unread = engines.measure_prefill_cooled(
                Engine(),
                list(range(4000)),
                1,
                cool,
                1024,  # type: ignore[arg-type]
            )
        self.assertIsNone(unread["pp2048"]["clock_ups"][0]["end_pstate"])

    def test_llama_bench_prefill_cooled(self) -> None:
        # A prefill-only run's llama.cpp unit: one invocation of the prompt test at depths 0
        # (the warm-up) and N (its untimed fill is the clock-up prefix, then the timed
        # prompt), one repetition each, no warm-up run, llama-bench's sleep before each test.
        cmds: list[list[str]] = []

        def run(cmd: list[str]) -> list[tuple[dict, list[list[float]]]]:
            cmds.append(cmd)
            depths = cmd[cmd.index("-d") + 1].split(",")
            return [
                (
                    {
                        "n_prompt": 2048,
                        "n_gen": 0,
                        "n_depth": int(d),
                        "samples_ns": [int((i + 1) * 1e9)],
                    },
                    [[10.0 * i, 10.0 * i + i + 1]],
                )
                for i, d in enumerate(depths)
            ]

        c = pins.CHECKPOINTS["llama31-8b-gguf"]
        with (
            patch.object(engines, "run_jsonl", side_effect=run),
            patch.object(pins, "checkpoint_dir", return_value=Path("/m")),
        ):
            got = engines.llama_bench(
                c, 1, lambda: {"cooled": True}, prefill_delay_s=50, prefill_depth=256
            )
        (cmd,) = cmds
        self.assertEqual(cmd[cmd.index("-p") + 1], "2048")
        self.assertEqual(cmd[cmd.index("-d") + 1], "0,256")
        self.assertEqual(cmd[cmd.index("-r") + 1], "1")
        self.assertEqual(cmd[cmd.index("--delay") + 1], "50")
        self.assertIn("--no-warmup", cmd)
        m = got["measurements"]["pp2048"]
        self.assertEqual(m["seconds"], [2.0])
        self.assertEqual(m["spans"], [[10.0, 12.0]])
        self.assertEqual((m["warmup_s"], m["delay_s"], m["depth"]), (1.0, 50, 256))
        self.assertTrue(m["prefill_cooled"])
        self.assertIsNone(m["cooldown"])
        self.assertEqual(list(got["measurements"]), ["pp2048"])
        # Rows at other depths than asked are refused; so is more than one repetition.
        with (
            patch.object(
                engines,
                "run_jsonl",
                return_value=[({"n_depth": 256, "samples_ns": [1]}, [[0, 1]])] * 2,
            ),
            patch.object(pins, "checkpoint_dir", return_value=Path("/m")),
            self.assertRaises(AssertionError),
        ):
            engines.llama_bench(c, 1, None, prefill_delay_s=50, prefill_depth=256)
        with self.assertRaises(AssertionError):
            engines.llama_bench_prefill_cooled(c, 2, 50, 256)

    def test_llama_bench_verify_only(self) -> None:
        # A verify-only run's llama.cpp unit: the verify invocation alone, after its cooldown.
        cmds: list[list[str]] = []

        def run(cmd: list[str]) -> list[tuple[dict, list[list[float]]]]:
            cmds.append(cmd)
            r = int(cmd[cmd.index("-r") + 1])
            return [
                (
                    {
                        "n_prompt": int(n),
                        "n_gen": 0,
                        "n_depth": int(cmd[-1]),
                        "samples_ns": [int(1e8)] * r,
                    },
                    [],
                )
                for n in cmd[cmd.index("-p") + 1].split(",")
            ]

        c = pins.CHECKPOINTS["llama31-8b-gguf"]
        with (
            patch.object(engines, "run_jsonl", side_effect=run),
            patch.object(pins, "checkpoint_dir", return_value=Path("/m")),
        ):
            m = engines.llama_bench(c, 2, lambda: {"cooled": True}, verify_only=True)[
                "measurements"
            ]
        self.assertEqual(len(cmds), 1)
        self.assertEqual(cmds[0][cmds[0].index("-p") + 1], "1,4,16")
        self.assertEqual(sorted(m), ["verify1", "verify16", "verify4"])

    def test_llama_bench_marks_an_uncooled_long_forward(self) -> None:
        # llama-bench runs its repetitions back to back: a timed prefill or verify forward
        # over LONG_FORWARD_S marks its measurement uncooled (decode carries no such record).
        def run(cmd: list[str]) -> list[tuple[dict, list[list[float]]]]:
            r = int(cmd[cmd.index("-r") + 1])
            n_gen = int(cmd[cmd.index("-n") + 1])
            return [
                (
                    {
                        "n_prompt": int(n),
                        "n_gen": n_gen,
                        "n_depth": int(cmd[-1]),
                        "samples_ns": [int(6e9 if n == "2048" else 1e8)] * r,
                    },
                    [],
                )
                for n in cmd[cmd.index("-p") + 1].split(",")
            ]

        c = pins.CHECKPOINTS["llama31-8b-gguf"]
        with (
            patch.object(engines, "run_jsonl", side_effect=run),
            patch.object(pins, "checkpoint_dir", return_value=Path("/m")),
        ):
            m = engines.llama_bench(c, 2)["measurements"]
        self.assertTrue(m["pp2048"]["long_forward"]["uncooled"])
        self.assertFalse(m["verify4"]["long_forward"]["uncooled"])
        self.assertNotIn("long_forward", m["tg128|synced"])

    def test_llama_bench_runs_each_measurement_after_the_cooldown(self) -> None:
        # One invocation per block (decode; the verify sizes together; prefill), in order,
        # each after the cooldown.
        seen: list[object] = []

        def run(cmd: list[str]) -> list[tuple[dict, list[list[float]]]]:
            seen.append(
                cmd[cmd.index("-r") : cmd.index("-r") + 2] + cmd[cmd.index("-p") :]
            )
            n_gen = int(cmd[cmd.index("-n") + 1])
            r = int(cmd[cmd.index("-r") + 1])
            prompts = [int(n) for n in cmd[cmd.index("-p") + 1].split(",")]
            # Repetition k takes k + 1 tenths of a second, from second k.
            return [
                (
                    {
                        "n_prompt": n,
                        "n_gen": n_gen,
                        "n_depth": int(cmd[-1]),
                        "samples_ns": [(k + 1) * 10**8 for k in range(r)],
                    },
                    [[float(k), k + (k + 1) / 10] for k in range(r)],
                )
                for n in prompts
            ]

        def cool() -> dict:
            seen.append("cool")
            return {"cooled": True}

        c = pins.CHECKPOINTS["llama31-8b-gguf"]
        with (
            patch.object(engines, "run_jsonl", side_effect=run),
            patch.object(pins, "checkpoint_dir", return_value=Path("/m")),
        ):
            out = engines.llama_bench(c, 1, cool)
        # Decode runs DECODE_WARM more repetitions and keeps its last ``reps`` (here 1).
        warm = pins.DECODE_WARM
        self.assertEqual(
            seen,
            [
                "cool", ["-r", str(warm + 1), "-p", "0", "-n", "128", "-d", "0"],
                "cool", ["-r", "1", "-p", "1,4,16", "-n", "0", "-d", "1024"],
                "cool", ["-r", "1", "-p", "2048", "-n", "0", "-d", "0"],
            ],
        )  # fmt: skip
        m = out["measurements"]
        self.assertEqual(
            sorted(m),
            sorted(
                [
                    "tg128|synced",
                    "tg128|own loop",
                    "verify1",
                    "verify4",
                    "verify16",
                    "pp2048",
                ]
            ),
        )
        self.assertEqual(m["verify4"]["cooldown"], {"cooled": True})
        self.assertIs(m["tg128|synced"], m["tg128|own loop"])
        self.assertEqual(len(m["tg128|synced"]["seconds"]), 1)
        self.assertAlmostEqual(m["tg128|synced"]["seconds"][0], (warm + 1) / 10)
        self.assertEqual(
            m["tg128|synced"]["spans"], [[float(warm), warm + (warm + 1) / 10]]
        )
        self.assertAlmostEqual(m["verify4"]["seconds"][0], 0.1)
        # A cooldown that gave up ends the invocations.
        seen.clear()
        gave_up = iter([{"cooled": True}, {"cooled": False}])
        with (
            patch.object(engines, "run_jsonl", side_effect=run),
            patch.object(pins, "checkpoint_dir", return_value=Path("/m")),
        ):
            out = engines.llama_bench(c, 1, lambda: next(gave_up))
        self.assertEqual(len(seen), 1)
        self.assertEqual(
            out["measurements"]["verify1"], {"cooldown": {"cooled": False}}
        )

    def test_timed_reps_spans(self) -> None:
        # One span per timed repetition, ending when it returns, as long as its time.
        calls = []

        def run() -> float:
            calls.append(time.time())
            return 0.5

        out = engines.timed_reps(run, 2, 512)
        self.assertEqual(len(calls), 3)
        calls.clear()
        engines.timed_reps(run, 2, 512, warm=5)
        self.assertEqual(len(calls), 7)
        self.assertEqual(len(out["spans"]), 2)
        for t0, t1 in out["spans"]:
            self.assertAlmostEqual(t1 - t0, 0.5)
        self.assertEqual(out["tps_median"], 1024.0)

    def test_run_jsonl(self) -> None:
        # The k-th progress line of test i starts row i's k-th repetition, which lasts its
        # sample; warm-up and depth lines start nothing; a count that differs gives no spans.
        script = (
            "echo 'llama-bench: benchmark 1/3: warmup prompt run' >&2; "
            "echo 'llama-bench: benchmark 1/3: prompt run 1/2' >&2; sleep 0.2; "
            "echo 'llama-bench: benchmark 1/3: prompt run 2/2' >&2; sleep 0.2; "
            "echo '{\"samples_ns\": [200000000, 150000000]}'; "
            "echo 'llama-bench: benchmark 2/3: depth run 1/1' >&2; sleep 0.2; "
            "echo 'llama-bench: benchmark 2/3: generation run 1/1' >&2; sleep 0.1; "
            "echo '{\"samples_ns\": [100000000]}'; "
            "echo 'llama-bench: benchmark 3/3: prompt run 1/2' >&2; "
            "echo '{\"samples_ns\": [1, 2]}'"
        )
        rows = engines.run_jsonl(["/bin/sh", "-c", script])
        self.assertEqual(len(rows), 3)
        (r1, s1), (r2, s2), (_, s3) = rows
        self.assertEqual(r1["samples_ns"], [200000000, 150000000])
        self.assertEqual([round(b - a, 6) for a, b in s1], [0.2, 0.15])
        self.assertGreater(s1[1][0], s1[0][0] + 0.15)
        self.assertEqual([round(b - a, 6) for a, b in s2], [0.1])
        self.assertEqual(s3, [])
        with self.assertRaises(subprocess.CalledProcessError) as e:
            engines.run_jsonl(["/bin/sh", "-c", "echo boom >&2; exit 3"])
        self.assertEqual((e.exception.returncode, e.exception.stderr), (3, "boom\n"))


class TestLlamaCpp(unittest.TestCase):
    def test_engines_run_without_ggml_variables(self) -> None:
        # GGML_METAL_TENSOR_DISABLE/_ENABLE would choose llama.cpp's matrix kernels.
        # LLAMA_ARG_* would set llama-perplexity's options (the KV cache type, the device).
        # HELION_HUB_* the hub's (the GGUF linears' precision), HELION_* Helion's (its
        # autotuning, the interpreter), and MLX's and PyTorch's variables the engines' runtimes,
        # as the campaign drops them for its other tracks: the hub runs its pinned defaults with
        # Track 4's own settings, also under a driver started on its own.
        keep = {
            "GGML_METAL_TENSOR_DISABLE": "1",
            "LLAMA_ARG_CACHE_TYPE_K": "f32",
            "HELION_HUB_PREFILL_F16": "1",
            "HELION_HUB_AUTOTUNE_EFFORT": "full",
            "HELION_AUTOTUNE_EFFORT": "none",
            "HELION_INTERPRET": "1",
            "MLX_METAL_FAST_SYNCH": "1",
            "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.5",
            "TORCHINDUCTOR_MAX_AUTOTUNE": "1",
            "TORCHDYNAMO_DISABLE": "1",
            "T4_KEEP": "1",
        }
        with patch.dict(os.environ, keep):
            env = campaign.engine_env(_tmpdir(self))
        for name in keep:
            if name not in ("HELION_HUB_AUTOTUNE_EFFORT", "T4_KEEP"):
                self.assertNotIn(name, env)
        self.assertEqual(env["HELION_HUB_AUTOTUNE_EFFORT"], "quick")
        self.assertEqual(env["T4_KEEP"], "1")

    def test_a_killed_attempt_keeps_its_keys(self) -> None:
        # An attempt killed before it wrote its record (no result) added a key to the hub
        # cache; the driver's own reading of the cache keeps it, so the attempt that finds
        # the config cached does not count.
        out = _tmpdir(self)
        u = {
            "checkpoint": "llama31-8b-gguf",
            "phase": "time",
            "engine": "helion",
            "round": 1,
            "slot": 0,
        }
        attempts = []

        def run_unit(out_: Path, unit: dict, *args: object) -> dict:
            attempts.append(unit)
            if len(attempts) == 1:
                cache = out / "hub-cache" / "helion-rope"
                cache.mkdir(parents=True)
                (cache / "apple-m5-max.json").write_text(json.dumps({"k": {}}))
                return {**unit, "rc": "timed-out", "spoiled": True}
            return {
                **unit,
                "rc": 0,
                "spoiled": False,
                "result": {"tuned": {}, "tune_calls": []},
            }

        todo = [[u], [u], []]
        with (
            patch.object(campaign, "text_file", lambda out: out / "text.txt"),
            patch.object(campaign, "run_unit", run_unit),
            patch.object(campaign, "left_over", lambda out, units: todo.pop(0)),
            patch.object(campaign, "units_of", lambda *args: [u]),
        ):
            campaign.campaign(
                out,
                checkpoints=[u["checkpoint"]],
                rounds=1,
                reps=3,
                budget_s=3600.0,
                pass_fds=(),
            )
        rec = json.loads(campaign.unit_path(out, u).read_text())
        self.assertEqual(len(attempts), 2)
        self.assertEqual(rec["cache_added"], {})
        self.assertEqual(
            rec["previous"]["tuned"], {"helion-rope/apple-m5-max.json": ["k"]}
        )
        self.assertEqual(
            reduction.helion_problem(rec, "time"), "tuned 1 kernel shapes during timing"
        )
        self.assertEqual(
            campaign.merge_keys({"a": ["x"]}, {"a": ["y", "x"], "b": []}),
            {"a": ["x", "y"]},
        )
        self.assertEqual(
            json.loads((out / campaign.CACHE_INVENTORY).read_text()),
            {"helion-rope/apple-m5-max.json": ["k"]},
        )
        self.assertFalse(
            campaign.unit_path(out, u).with_suffix(".cache-before.json").exists()
        )

    def test_a_stopped_driver_keeps_the_attempts_keys(self) -> None:
        # A stop of the driver (the signal handler raises SystemExit inside run_unit) leaves
        # no record of the attempt, which cached a key; the hub cache as it stood before the
        # attempt stays on disk, so the next driver's attempt counts the key.
        out = _tmpdir(self)
        u = {
            "checkpoint": "llama31-8b-gguf",
            "phase": "time",
            "engine": "helion",
            "round": 1,
            "slot": 0,
        }

        def stopped(out_: Path, unit: dict, *args: object) -> dict:
            cache = out / "hub-cache" / "helion-rope"
            cache.mkdir(parents=True)
            (cache / "apple-m5-max.json").write_text(json.dumps({"k": {}}))
            raise SystemExit(128 + 15)

        def finished(out_: Path, unit: dict, *args: object) -> dict:
            return {
                **unit,
                "rc": 0,
                "spoiled": False,
                "result": {"tuned": {}, "tune_calls": []},
            }

        for run_unit in (stopped, finished):
            todo = [[u], []]
            with (
                patch.object(campaign, "text_file", lambda out: out / "text.txt"),
                patch.object(campaign, "run_unit", run_unit),
                patch.object(campaign, "left_over", side_effect=todo),
                patch.object(campaign, "units_of", lambda *args: [u]),
                contextlib.suppress(SystemExit),
            ):
                campaign.campaign(
                    out,
                    checkpoints=[u["checkpoint"]],
                    rounds=1,
                    reps=3,
                    budget_s=3600.0,
                    pass_fds=(),
                )
        rec = json.loads(campaign.unit_path(out, u).read_text())
        self.assertEqual(rec["cache_added"], {"helion-rope/apple-m5-max.json": ["k"]})
        self.assertEqual(
            reduction.helion_problem(rec, "time"), "tuned 1 kernel shapes during timing"
        )

    def test_count_tunes(self) -> None:
        # The hub's runtime modules (Compiler and ConfigTables beside autotune) tune a cache
        # miss; one whose search raises leaves no key, and is counted as failed.
        hub = types.ModuleType("_hub_runtime_fake")

        def autotune(kernel: object, args: object, level: str) -> dict:
            if getattr(kernel, "name", "") == "bad":
                raise RuntimeError("no config compiles")
            return {"block_sizes": [16]}

        hub.__dict__.update(autotune=autotune, Compiler=object, ConfigTables=object)
        other = types.ModuleType("_other_fake")
        other.__dict__.update(autotune=autotune)
        with patch.dict(sys.modules, {hub.__name__: hub, other.__name__: other}):
            calls = engines.count_tunes()
            hub.autotune(types.SimpleNamespace(name="good"), (), "quick")
            with self.assertRaises(RuntimeError):
                hub.autotune(types.SimpleNamespace(name="bad"), (), "quick")
        self.assertEqual(
            calls,
            [{"kernel": "good", "failed": False}, {"kernel": "bad", "failed": True}],
        )
        self.assertIs(other.autotune, autotune)

    def test_loaded_kernels(self) -> None:
        # The Hub kernels a process loaded, by their stock names where they are pinned ones.
        attn = types.ModuleType("_ggml_attn_fake")
        attn.__file__ = (
            "/c/hub/kernels--ggml-org--ggml-attn/snapshots/s/build/b/__init__.py"
        )
        topk = types.ModuleType("_topk_fake")
        topk.__file__ = "/c/hub/kernels--transformers-community--topk/snapshots/t/x.py"
        with patch.dict(sys.modules, {"_ggml_attn_fake": attn, "_topk_fake": topk}):
            got = engines.loaded_kernels()
        self.assertEqual(got["ggml-attn"], [attn.__file__])
        self.assertEqual(got["kernels--transformers-community--topk"], [topk.__file__])

    def test_labels(self) -> None:
        # llama-bench's rows -> the measurements: tg128, pp at the verify depth, pp2048.
        label = engines.test_label
        self.assertEqual(label({"n_prompt": 2048, "n_gen": 0, "n_depth": 0}), "pp2048")
        self.assertEqual(label({"n_prompt": 0, "n_gen": 128, "n_depth": 0}), "tg128")
        self.assertEqual(label({"n_prompt": 4, "n_gen": 0, "n_depth": 1024}), "verify4")
        for row in (
            {"n_prompt": 512, "n_gen": 128, "n_depth": 0},
            {"n_prompt": 4, "n_gen": 0, "n_depth": 0},
            {"n_prompt": 2048, "n_gen": 0, "n_depth": 1024},
        ):
            with self.assertRaises(ValueError):
                label(row)
        self.assertEqual(
            [m["label"] for m in pins.MEASUREMENTS],
            ["tg128", "verify1", "verify4", "verify16", "pp2048"],
        )
        self.assertEqual(
            [[m["label"] for m in b] for b in engines.blocks()],
            [["tg128"], ["verify1", "verify4", "verify16"], ["pp2048"]],
        )

    def test_version_commit(self) -> None:
        # What llama-bench --version printed for b13311 (on stderr).
        out = "version: 1.1.1-dev (build 1, commit ea41754)\nbuilt with AppleClang"
        self.assertEqual(pins.llama_cpp_commit(out), "ea41754")
        self.assertTrue(pins.LLAMA_CPP["commit"].startswith("ea41754"))
        self.assertIsNone(pins.llama_cpp_commit("usage: llama-bench [options]"))

    def test_kld_base_file(self) -> None:
        # perplexity.cpp's layout: header, tokens, then per chunk and scored position a row
        # of nv uint16 (two floats, then the rounded logits).
        import numpy as np

        n_ctx, n_vocab, n_chunk = 8, 5, 2
        nv = 2 * ((n_vocab + 1) // 2) + 4
        tokens = list(range(n_chunk * n_ctx))
        body = b"_logits_" + struct.pack("<3i", n_ctx, n_vocab, n_chunk)
        body += struct.pack(f"<{len(tokens)}i", *tokens)
        n_rows = n_ctx - 1 - n_ctx // 2
        expected = []
        for c in range(n_chunk):
            for r in range(n_rows):
                logits = [0] * n_vocab
                top = (c + r) % n_vocab
                logits[top] = 65535
                if r == 1:  # a tie that 16-bit rounding left
                    logits[(top + 1) % n_vocab] = 65535
                row = struct.pack("<2f", 0.1, -16.0) + struct.pack(
                    f"<{n_vocab}H", *logits
                )
                row += b"\0" * (2 * nv - len(row))
                body += row
                expected.append(sorted({top, (top + 1) % n_vocab} if r == 1 else {top}))
        path = _tmpdir(self) / "base.kld"
        path.write_bytes(body)
        got_tokens, rows, got_vocab = engines.read_kld_base(path)
        self.assertEqual((got_tokens, got_vocab), (tokens, n_vocab))
        flat = rows.reshape(-1, nv)
        self.assertEqual(engines.kld_top1(flat, n_vocab), expected)
        # The stored values as perplexity.cpp reads them back; as log probabilities, the
        # tokens at the window's bottom (stored as 0) are unresolved.
        values = engines.kld_values(flat, n_vocab)
        self.assertEqual(values.shape, (n_chunk * n_rows, n_vocab))
        np.testing.assert_allclose(
            values[0], [0.1 * 65535 - 16.0] + [-16.0] * 4, rtol=1e-6
        )
        lp = engines.kld_logprobs(flat, n_vocab)
        self.assertAlmostEqual(float(lp[0, 0]), 0.1 * 65535 - 16.0, places=3)
        self.assertTrue(np.isneginf(lp[0, 1:]).all())


class TestCheck(unittest.TestCase):
    def test_chunks_start_with_bos(self) -> None:
        n = pins.TEXT["n_ctx"] * pins.TEXT["chunks"]
        tokens = list(range(100, 100 + n))
        chunks = engines.chunk_inputs(tokens, bos=1)
        self.assertEqual(len(chunks), pins.TEXT["chunks"])
        self.assertTrue(all(c[0] == 1 and len(c) == pins.TEXT["n_ctx"] for c in chunks))
        self.assertEqual(
            chunks[1][1:], tokens[pins.TEXT["n_ctx"] + 1 : 2 * pins.TEXT["n_ctx"]]
        )
        self.assertEqual(engines.chunk_inputs(tokens, bos=None)[0][0], 100)
        rows = engines.scored_rows()
        self.assertEqual(
            (rows.start, rows.stop), (pins.TEXT["n_ctx"] // 2, pins.TEXT["n_ctx"] - 1)
        )
        self.assertNotEqual(
            engines.chunks_digest(chunks),
            engines.chunks_digest(engines.chunk_inputs(tokens, bos=None)),
        )

    def test_compare(self) -> None:
        import numpy as np

        ref = np.log(np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3]], dtype=np.float32))
        same = engines.compare(ref, ref)
        self.assertEqual((same["top1"], same["kl_max"]), (1.0, 0.0))
        other = np.log(np.array([[0.2, 0.7, 0.1], [0.1, 0.6, 0.3]], dtype=np.float32))
        got = engines.compare(other, ref)
        kl = 0.7 * np.log(0.7 / 0.2) + 0.2 * np.log(0.2 / 0.7)
        self.assertEqual(got["top1"], 0.5)
        self.assertAlmostEqual(got["kl_max"], kl, places=5)
        self.assertAlmostEqual(got["kl_mean"], kl / 2, places=5)
        # Over more positions than one block, and over the ids both know.
        many = engines.compare(np.tile(other, (100, 1)), np.tile(ref, (100, 1)))
        self.assertAlmostEqual(many["kl_mean"], kl / 2, places=5)
        padded = np.concatenate([other, np.full((2, 1), -30.0, np.float32)], axis=1)
        self.assertAlmostEqual(engines.compare(padded, ref)["kl_max"], kl, places=4)

    def test_stepped_check(self) -> None:
        # llama-perplexity's rows (scale, minimum, then rounded values): identical runs differ
        # by nothing; a run one rounding step off differs by the scale.
        import numpy as np

        n_vocab, nv = 3, 2 * ((3 + 1) // 2) + 4
        rows = np.zeros((2, nv), dtype=np.uint16)
        rows[:, :4] = np.array([[0.01, -16.0]], dtype=np.float32).view(np.uint16)
        rows[:, 4 : 4 + n_vocab] = [[100, 900, 5], [700, 10, 20]]
        same = engines.stepped_check(rows, rows.copy(), n_vocab)
        self.assertEqual(
            (same["positions"], same["max_abs_diff"], same["top1"]), (2, 0.0, 1.0)
        )
        off = rows.copy()
        off[0, 5] += 1
        self.assertAlmostEqual(
            engines.stepped_check(rows, off, n_vocab)["max_abs_diff"], 0.01, places=6
        )
        # A stored scale that is not finite: no difference to state.
        broken = rows.copy()
        broken[0, :2] = np.array([np.nan], dtype=np.float32).view(np.uint16)
        got = engines.stepped_check(rows, broken, n_vocab)
        self.assertEqual((got["max_abs_diff"], got["top1"]), (None, None))

    def test_common_support(self) -> None:
        import numpy as np

        # Both sides restricted to the tokens both resolve, each renormalized over them.
        a = np.log(np.array([[0.5, 0.25, 0.25]]))
        b = np.array([[np.log(0.4), np.log(0.3), -np.inf]])
        got_a, got_b = engines.common_support(a, b)
        np.testing.assert_allclose(np.exp(got_a), [[2 / 3, 1 / 3, 0]], atol=1e-12)
        np.testing.assert_allclose(np.exp(got_b), [[4 / 7, 3 / 7, 0]], atol=1e-12)

    def test_compare_flags_what_the_window_cannot_see(self) -> None:
        # Top-1 is the full rows'; a position with a NaN, or without a common support, is a
        # disagreement with KL inf; probability either side puts outside the tokens both
        # resolve is reported, as the window's KL cannot see it.
        import numpy as np

        def log_softmax(x: list[list[float]]) -> np.ndarray:
            y = np.array(x)
            return y - np.log(np.exp(y).sum(-1, keepdims=True))

        ref = log_softmax([[0.0, -1.0, -2.0]])
        got = engines.compare(np.full_like(ref, np.nan), ref)
        self.assertEqual((got["top1"], got["kl_mean"], got["invalid"]), (0.0, None, 1))
        rows = np.concatenate([np.full_like(ref, np.nan), ref])
        both = engines.compare(rows, np.tile(ref, (2, 1)))
        self.assertEqual(
            (both["top1"], both["kl_mean"], both["invalid"]), (0.5, 0.0, 1)
        )
        # A Helion row with a NaN agrees with no reference top token, token 0 included.
        self.assertEqual(engines.top1_agreement(rows, [[0], [0]]), [False, True])
        # Over every token, a token the reference resolves and the other side rules out.
        ruled_out = np.array([[0.0, -np.inf, -1.0]])
        self.assertEqual(engines.compare(ruled_out, ref, window=False)["invalid"], 1)
        # Different winners, 20 nats apart on each side: the common support is token 2 alone.
        got = engines.compare(
            log_softmax([[0.0, -20.0, -1.0]]), log_softmax([[-20.0, 0.0, -1.0]])
        )
        self.assertEqual(got["top1"], 0.0)
        self.assertGreater(got["outside_max"], 0.7)
        # The same winner, each side's runner-up beyond the other's window: KL 0 over the
        # common support, and nearly half of each side's probability outside it.
        a, b = log_softmax([[0.0, -0.1, -20.0]]), log_softmax([[0.0, -20.0, -0.1]])
        got = engines.compare(a, b)
        self.assertEqual((got["top1"], got["kl_mean"]), (1.0, 0.0))
        self.assertAlmostEqual(got["outside_mean"], 1 / (1 + np.exp(0.1)), places=6)
        self.assertGreater(engines.compare(a, b, window=False)["kl_mean"], 9.0)
        # Unresolved everywhere on one side: no common support.
        got = engines.compare(np.full((1, 3), -np.inf), ref)
        self.assertEqual((got["top1"], got["kl_mean"], got["invalid"]), (0.0, None, 1))
        # Over every token each side keeps its own normalization: a candidate's probability on
        # a token the reference rules out counts.
        every = engines.compare(
            log_softmax([[0.0, -1.0]]), np.array([[0.0, -np.inf]]), window=False
        )
        self.assertAlmostEqual(every["kl_mean"], np.log1p(np.exp(-1.0)), places=9)
        # compare_float32 counts a position once that either comparison finds invalid: the
        # first row's windows share no token, the second's candidate rules out a token.
        lp = np.concatenate(
            [log_softmax([[0.0, -20.0, -40.0]]), np.array([[0.0, -np.inf, -1.0]])]
        )
        rf = np.concatenate(
            [log_softmax([[-40.0, -20.0, 0.0]]), log_softmax([[0.0, -1.0, -1.0]])]
        )
        self.assertEqual(engines.compare_float32(lp, rf)["invalid"], 2)

    def test_window(self) -> None:
        # Tokens 16 nats or more below a position's largest are left out on both sides, as
        # llama-perplexity's file leaves them out; compare_float32 adds the KL over every token.
        import numpy as np

        ref = np.array([[np.log(0.9), np.log(0.1) - 20.0, np.log(0.1)]])
        lp = np.array([[np.log(0.9), np.log(0.05), np.log(0.05)]])
        ref = ref - np.log(np.exp(ref).sum(-1, keepdims=True))
        got = engines.compare_float32(lp, ref)
        # Over tokens 0 and 2, each side renormalized: ref (0.9, 0.1), lp (0.9, 0.05) / 0.95.
        window = 0.9 * np.log(0.95) + 0.1 * np.log(0.1 * 0.95 / 0.05)
        self.assertAlmostEqual(got["kl_mean"], window, places=6)
        every = float((np.exp(ref) * (ref - lp)).sum())
        self.assertAlmostEqual(got["kl_mean_all"], every, places=9)
        self.assertNotAlmostEqual(got["kl_mean"], got["kl_mean_all"], places=6)

    def test_compare_against_a_stored_file(self) -> None:
        # Log probabilities stored as llama-perplexity stores them (16 / 65535-nat steps, the
        # tokens below the 16-nat window stored as 0) and read back by kld_logprobs: the
        # rounding is a second-order term of the KL divergence, the unresolved tail carries no
        # probability, and a real divergence comes out at its value.
        import numpy as np

        def stored(lp: np.ndarray) -> np.ndarray:
            n, n_vocab = lp.shape
            rows = np.zeros((n, 2 * ((n_vocab + 1) // 2) + 4), dtype=np.uint16)
            top = lp.max(-1, keepdims=True)
            low = np.maximum(lp.min(-1, keepdims=True), top - 16)
            scale = (top - low) / 65535
            head = np.concatenate([scale, low], axis=1).astype(np.float32)
            rows[:, :4] = head.view(np.uint16)
            rows[:, 4 : 4 + n_vocab] = np.where(
                lp > low, np.rint((lp - low) / scale), 0
            )
            return rows

        def log_softmax(x: np.ndarray) -> np.ndarray:
            return x - np.log(np.exp(x).sum(-1, keepdims=True))

        rng = np.random.default_rng(0)
        logits = rng.normal(0.0, 4.0, size=(8, 4096))
        lp = log_softmax(logits)
        read = engines.kld_logprobs(stored(lp), lp.shape[1])
        same = engines.compare(read, lp.astype(np.float32))
        self.assertEqual(same["top1"], 1.0)
        self.assertLess(same["kl_max"], 1e-7)
        other = log_softmax(logits + rng.normal(0.0, 0.02, size=logits.shape))
        true = (np.exp(lp) * (lp - other)).sum(-1).mean()
        got = engines.compare(engines.kld_logprobs(stored(other), lp.shape[1]), lp)
        self.assertAlmostEqual(got["kl_mean"] / true, 1.0, delta=0.05)

    def test_dense_rows(self) -> None:
        # A packed embedding's rows by transformers' unpacking of the gathered blocks: the
        # rows of the whole table unpacked, in the ids' order and shape.  Only where
        # transformers (with its GGUF integration) is installed, as the Track 4 venv has it.
        dequant = pytest.importorskip("transformers.integrations.gguf.dequant")
        utils = pytest.importorskip("transformers.integrations.gguf.utils")
        GgufEmbedding = utils.GgufEmbedding

        q8_0 = 8  # blocks of 32 int8 values after a float16 scale
        table = GgufEmbedding(5, 64, q8_0)
        gen = torch.Generator().manual_seed(0)
        blocks = torch.randint(-127, 128, (5, 2, 34), generator=gen).to(torch.int8)
        blocks = blocks.view(torch.uint8)
        scales = torch.rand(5, 2, generator=gen).to(torch.float16).view(torch.uint8)
        blocks[:, :, :2] = scales.view(5, 2, 2)
        table.weight.data = blocks.reshape(5, 68)
        ids = torch.tensor([[3, 0], [4, 3]])
        whole = dequant.dequantize(table.weight.data, q8_0, torch.float32).reshape(
            5, 64
        )
        torch.testing.assert_close(engines.dense_rows(table, ids), whole[ids])

    def test_unpack_affine(self) -> None:
        # mlx's layout: eight 4-bit codes per uint32, the first in the low bits; one scale
        # and bias per group of 64 inputs.
        gen = torch.Generator().manual_seed(0)
        codes = torch.randint(0, 16, (3, 128), generator=gen)
        shifts = torch.arange(0, 32, 4)
        words = (codes.view(3, 16, 8) << shifts).sum(-1)
        words = words.to(torch.int32).view(torch.uint32)
        scales = torch.rand(3, 2, generator=gen)
        biases = torch.rand(3, 2, generator=gen)
        got = engines.unpack_affine(words, scales, biases, 64, 4)
        want = codes.view(3, 2, 64).float() * scales[..., None] + biases[..., None]
        torch.testing.assert_close(got, want.view(3, 128))


class TestLinearInputs(unittest.TestCase):
    def test_input_peaks(self) -> None:
        # The largest |input| over every call under watch(), across blocks, the module that
        # received it, and how many modules ran; no hook stays registered after a block.
        def rows(*first: float, n: int = 17) -> torch.Tensor:
            x = torch.zeros(n, 4)
            x[0] = torch.tensor(first)
            return x

        a, b, c = (torch.nn.Linear(4, 4) for _ in range(3))
        peaks = engines.InputPeaks([("a", a), ("b", b), ("c", c)])
        with peaks.watch():
            a(rows(1.0, -7.0, 2.0, 0.0))
            a(rows(3.0, 0.0, 0.0, 0.0))
            c(rows(50.0, 0.0, 0.0, 0.0, n=16))  # 16 rows: float32 operands, not counted
        a(rows(100.0, 0.0, 0.0, 0.0))  # outside the blocks: not counted
        with peaks.watch():
            b(rows(0.5, 0.0, 0.0, -6.0))
        self.assertEqual(
            peaks.result(), {"max": 7.0, "module": "a", "seen": 2, "total": 3}
        )
        self.assertFalse(
            a._forward_pre_hooks or b._forward_pre_hooks or c._forward_pre_hooks
        )
        # A NaN input counts as infinite, whatever came before it, as an infinite one does.
        with peaks.watch():
            c(rows(float("nan"), 0.0, 0.0, 0.0))
        self.assertEqual(peaks.result()["max"], float("inf"))
        self.assertEqual(peaks.result()["module"], "c")
        other = engines.InputPeaks([("a", a), ("b", b), ("c", c)])
        with other.watch():
            b(rows(float("inf"), 0.0, 0.0, 0.0))
        self.assertEqual(other.result()["max"], float("inf"))

    def test_float16_operands(self) -> None:
        # A model computed in float16, or GGUF linears on a hub that rounds their activations
        # to float16 there; not a bfloat16 mlx checkpoint, nor GGUF linears on a hub that
        # keeps float32 operands.
        mlx = pins.CHECKPOINTS["qwen35-27b-mlx4"]
        gguf = pins.CHECKPOINTS["llama31-8b-gguf"]
        self.assertTrue(engines.float16_operands(mlx, "torch.float16"))
        self.assertFalse(engines.float16_operands(mlx, "torch.bfloat16"))
        with patch.object(pins, "HUB_GGUF_FLOAT16", True):
            self.assertTrue(engines.float16_operands(gguf, "torch.float32"))
            self.assertFalse(engines.float16_operands(mlx, "torch.bfloat16"))
        with patch.object(pins, "HUB_GGUF_FLOAT16", False):
            self.assertFalse(engines.float16_operands(gguf, "torch.float32"))

    def test_record_merges_the_fills(self) -> None:
        # The record: the largest input over the prefill path and the fills; the coverage of the
        # prefill path alone; whether the limit applies; a non-finite input as finite false.
        a, b = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
        prefill = engines.InputPeaks([("a", a), ("b", b)])
        fills = engines.InputPeaks([("a", a), ("b", b)])
        with prefill.watch():
            a(torch.full((17, 4), 2.0))
        with fills.watch():
            b(torch.full((17, 4), 5.0))
        self.assertEqual(
            engines.linear_inputs_record(prefill, fills, True),
            {
                "max": 5.0,
                "module": "b",
                "seen": 1,
                "total": 2,
                "limit": 3e4,
                "float16": True,
                "finite": True,
            },
        )
        with fills.watch():
            b(torch.full((17, 4), float("nan")))
        got = engines.linear_inputs_record(prefill, fills, False)
        self.assertEqual((got["max"], got["module"], got["finite"]), (None, "b", False))


def _measurements(scale: float, own: float) -> dict[str, dict[str, float]]:
    """A timing record's measurements: verify and prefill at ``scale`` x 1000 tok/s, decode
    synced at ``scale`` x 80 and in the engine's own loop ``own`` times that."""
    out = {}
    for m in pins.MEASUREMENTS:
        if m["phase"] != "decode":
            out[m["label"]] = {
                "tps_median": scale * 1000.0,
                "ms_median": 1.0,
                "tokens": m["tokens"],
                "seconds": [m["tokens"] / (scale * 1000.0)] * 3,
            }
        else:
            for mode, f, n in (("synced", 1.0, 128), ("own loop", own, 128)):
                out[engines.key(m, mode)] = {
                    "tps_median": scale * 80.0 * f,
                    "ms_median": 1e3 * n / (scale * 80.0 * f),
                    "tokens": n,
                }
    return out


def _run_dir(test: unittest.TestCase, name: str, rounds: int, **over: object) -> Path:
    """A finished Track 4 directory for one checkpoint: against stock Transformers, Helion
    1.1x (verify and prefill) in every round but round 2 (1.3x) and the format's engine 1.2x,
    unless ``over`` changes a unit."""
    out = _tmpdir(test)
    campaign.write_json(
        out / "settings.json",
        {
            "request": {
                "helion_head": "f" * 40,
                "checkpoints": [name],
                "rounds": rounds,
                "reps": 3,
                "decode_warm": 5,
                "verify_warm": True,
                "foreign_limits": {"proc_pct": 150.0, "total_pct": 400.0},
            },
            "checkpoints": {},
            # Pins of another run than the checkout's: the report names the run's.
            "llama_cpp": {**pins.LLAMA_CPP, "tag": "b99999", "commit": "1" * 40},
            "hub": {**pins.HUB, "commit": "2" * 40},
            "versions": {**pins.VERSIONS, "transformers": "9.9.9", "kernels": "8.8.8"},
            "stock_kernels": pins.STOCK_KERNELS,
            "text": pins.TEXT,
        },
    )
    # The hub cache holds what the tune unit added.
    cache = out / "hub-cache" / "helion-gguf-linear"
    cache.mkdir(parents=True)
    (cache / "apple-m5-max.json").write_text(json.dumps({"a": {}, "b": {}}))
    ok_helion = {
        "linears": {"problem": None},
        "stand_in_calls": {"mul_mat_vec": 0, "dequantize": 0},
        "tuned": {},
        "tune_calls": [],
    }
    for u in campaign.plan([name], rounds):
        rec: dict[str, object] = {**u, "rc": 0, "spoiled": False}
        if u["phase"] == "tune":
            rec["result"] = {
                **ok_helion,
                "tuned": {"helion-gguf-linear/apple-m5-max.json": ["a", "b"]},
            }
        elif u["phase"] in ("reference", "dense"):
            rec["result"] = {"chunks_sha256": "c"}
        elif u["phase"] == "check":
            rec["result"] = {
                **ok_helion,
                "positions": 1020,
                "tokens_identical": True,
                "paths": {
                    "prefill": {
                        "helion_vs_reference_top1": 0.985,
                        "helion_vs_dense": {
                            "top1": 0.99,
                            "kl_mean": 0.01,
                            "kl_max": 0.5,
                            "invalid": 0,
                        },
                        "reference_vs_dense": {
                            "top1": 0.98,
                            "kl_mean": 0.02,
                            "kl_max": 0.7,
                            "invalid": 0,
                        },
                    },
                    # llama.cpp's one-token kernels near float32: its definition matches.
                    "decode": {
                        "helion_vs_reference_top1": 0.995,
                        "helion_vs_dense": {
                            "top1": 1.0,
                            "kl_mean": 9e-7,
                            "kl_max": 1e-5,
                            "invalid": 0,
                        },
                        "reference_vs_dense": {
                            "top1": 1.0,
                            "kl_mean": 2e-9,
                            "kl_max": 2e-6,
                            "outside_mean": 4e-7,
                            "outside_max": 1e-5,
                            "invalid": 0,
                        },
                    },
                },
                "reference_stepped": {
                    "positions": 255,
                    "max_abs_diff": 0.0,
                    "top1": 1.0,
                },
                "reference_float32_vs_dense": None,
                "linear_inputs": {
                    "max": 478.0,
                    "module": "model.layers.1.mlp.down_proj",
                    "seen": 225,
                    "total": 225,
                    "limit": 3e4,
                    "float16": True,
                    "finite": True,
                },
                "short": {
                    "depth": 1,
                    "steps": 128,
                    "tokens_identical": True,
                    "helion_vs_dense": {
                        "top1": 1.0,
                        "kl_mean": 0.002,
                        "kl_max": 0.02,
                        "invalid": 0,
                    },
                },
                "verify": {
                    "depth": 1024,
                    "steps": 16,
                    "sizes": [1, 4, 16],
                    "tokens_identical": True,
                    "helion_vs_dense": {
                        "top1": 1.0,
                        "kl_mean": 0.001,
                        "kl_max": 0.01,
                        "invalid": 0,
                    },
                },
            }
        elif u["engine"] == "helion":
            # Its own loop (generate) 5 % faster than synced steps.
            scale = 1.3 if u["round"] == 2 else 1.1
            rec["result"] = {**ok_helion, "measurements": _measurements(scale, 1.05)}
        elif u["engine"] == "stock":
            rec["result"] = {
                "measurements": _measurements(1.0, 1.0),
                "stock": {"problem": None},
            }
        else:
            rec["result"] = {"measurements": _measurements(1.2, 1.0)}
        key = campaign.unit_name(u)
        if key in over:
            rec = over[key](rec)  # type: ignore[operator]
        campaign.write_json(campaign.unit_path(out, u), rec)
    return out


class TestReduction(unittest.TestCase):
    def test_rows(self) -> None:
        out = _run_dir(self, "llama31-8b-gguf", 5)
        summary = reduction.reduce(out, out / "report")
        rows = summary["numbers"]["rows"]
        # Per measurement a Helion row and the engine's, each over stock Transformers.
        self.assertEqual(
            [(r["label"], r["system"]) for r in rows],
            [
                (label, system)
                for label in ("tg128", "verify1", "verify4", "verify16", "pp2048")
                for system in ("helion", "llamacpp")
            ],
        )
        r = rows[8]
        self.assertEqual(
            (r["panel"], r["label"], r["status"], r["rounds"], r["baseline"]),
            ("gguf", "pp2048", "ok", 5, "stock Transformers"),
        )
        self.assertAlmostEqual(r["speedup"], 1.1)
        self.assertAlmostEqual(r["speedup_range"][1], 1.3)
        self.assertAlmostEqual(r["system_tps"], 1100.0)
        self.assertEqual(
            [round(v) for v in r["system_tps_rounds"]], [1100, 1300, 1100, 1100, 1100]
        )
        self.assertEqual([round(v) for v in r["system_tps_range"]], [1100, 1300])
        self.assertEqual(r["baseline_tps_range"], [1000.0, 1000.0])
        self.assertIsNone(r["system_mode"])
        # Transformers + Helion over the engine, round by round (the appendix's table).
        self.assertAlmostEqual(r["over_reference"], 1.1 / 1.2)
        self.assertAlmostEqual(r["over_reference_range"][1], 1.3 / 1.2)
        engine = rows[9]
        self.assertEqual((engine["engine"], engine["status"]), ("llama.cpp", "ok"))
        self.assertAlmostEqual(engine["speedup"], 1.2)
        self.assertNotIn("over_reference", engine)
        # Decode: each engine in its faster mode (a tie, as llama-bench's one loop and
        # these stock runs give: synced).
        tg = rows[0]
        self.assertEqual(
            (tg["system_mode"], tg["baseline_mode"]), ("own loop", "synced")
        )
        self.assertAlmostEqual(tg["speedup"], 1.1 * 1.05)
        self.assertAlmostEqual(tg["modes"]["system"]["synced"], 88.0)
        self.assertAlmostEqual(tg["modes"]["baseline"]["own loop"], 80.0)
        self.assertAlmostEqual(tg["system_ms"], 1e3 / (1.1 * 80 * 1.05))
        self.assertEqual(rows[1]["system_mode"], "synced")
        self.assertEqual(summary["decode_rule"], reduction.DECODE_RULE)
        self.assertEqual(summary["numbers"]["tuning"]["llama31-8b-gguf"]["keys"], 2)
        check = summary["numbers"]["checks"]["llama31-8b-gguf"]
        self.assertEqual(
            (check["panel"], check["engine"], check["n_ctx"], check["positions"]),
            ("gguf", "llama.cpp", 512, 1020),
        )
        self.assertEqual(check["paths"]["prefill"]["helion_vs_dense"]["kl_mean"], 0.01)
        self.assertEqual(check["paths"]["decode"]["helion_vs_reference_top1"], 0.995)
        self.assertEqual(check["reference_stepped"]["max_abs_diff"], 0.0)
        self.assertEqual(check["linear_inputs"]["max"], 478.0)
        self.assertEqual(check["verify"]["helion_vs_dense"]["top1"], 1.0)
        self.assertEqual(check["verify"]["sizes"], [1, 4, 16])
        self.assertEqual(summary["check_paths"], reduction.CHECK_PATHS)
        self.assertEqual(summary["definition_gate"], reduction.DEFINITION_GATE)
        self.assertEqual(
            summary["numbers"]["checks"]["llama31-8b-gguf"]["status"], "ok"
        )
        gate, estimator, mlx, precision = summary["check_notes"]
        self.assertIn("exceeds 1e-04 nats", gate)
        self.assertIn(
            "Llama-3.1-8B Q4_K_M (llama.cpp, on the decode path) 2.0e-09.", gate
        )
        self.assertIn("definition check only", mlx)
        self.assertIn(
            "within 16 nats of the largest log probability on both sides", estimator
        )
        self.assertIn("pinned hub", precision)
        self.assertIn("| Llama-3.1-8B Q4_K_M | 255 | 0 | 100.0% |", summary["markdown"])
        self.assertTrue((out / "report" / "t4_cells.csv").exists())
        md = summary["markdown"]
        self.assertIn(
            "| Llama-3.1-8B Q4_K_M | pp2048 | 1000.0 [1000.0, 1000.0] | "
            "1100.0 [1100.0, 1300.0], 1.10 [1.10, 1.30] | "
            "1200.0 [1200.0, 1200.0] llama.cpp, 1.20 [1.20, 1.20] | ok |",
            md,
        )
        self.assertIn(
            "| Llama-3.1-8B Q4_K_M | pp2048 | llama.cpp | 0.917 [0.917, 1.083] |", md
        )
        # The run's pins, not the checkout's.
        self.assertIn(
            f"at {'2' * 40}; llama.cpp b99999 (111111111, Metal); transformers 9.9.9, "
            "kernels 8.8.8; stock kernels ggml-org/ggml-quantization version 1 at "
            "bc0a1c082;",
            md,
        )

    def test_units_and_history(self) -> None:
        # Every timing unit and attempt, spoiled ones included, with its diagnostics: in the
        # summary and as the appendix's table; each engine's per-round values as a table.
        diag = {
            "slot": 1,
            "thermal_start": "nominal",
            "thermal_end": "nominal",
            "gpu_before": {
                "seconds": 40.0,
                "off_s": 38.0,
                "active_s": 2.0,
                "mean_pstate": 4.0,
                "power_w": 1.5,
            },
            "previous_unit": {
                "checkpoint": "llama31-8b-gguf",
                "phase": "time",
                "engine": "llamacpp",
                "round": 2,
                "slot": 0,
                "end": 1.0,
                "interrupted": False,
            },
            "gap_s": 12.0,
            "foreign_max_proc": [120.0, 9, "/Library/CrashPlan/CrashPlanService"],
            "foreign_max_total": 150.0,
            "measurements": {
                "pp2048": {
                    "gpu_mean_pstate": 11.5,
                    "gpu_power_w": 42.0,
                    "gpu_capped_s": 0.0,
                    "start_pstate": 12.8,
                    "cooldown": {"cooled": True, "idle_s": 90.0},
                }
            },
        }

        def redone(rec: dict) -> dict:
            rec["attempt"] = 1
            rec["diagnostics"] = {**diag, "foreign_max_proc": [20.0, 9, "x"]}
            rec["history"] = [
                {
                    "slot": 2,
                    "attempt": 0,
                    "rc": 0,
                    "spoiled": True,
                    "tps": {"pp2048": 900.0},
                    "diagnostics": diag,
                }
            ]
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"time-r2c-helion": redone})
        campaign.write_json(out / "gpu_probe.json", {"pstate_first_s": 12.64})
        summary = reduction.reduce(out, out / "report")
        units = summary["numbers"]["units"]["llama31-8b-gguf"]
        self.assertIn(
            "The run's probe read P12.64 on a cooled GPU; once it was kept, a unit with a "
            "prefill measurement starting more than 1 below it is spoiled.",
            summary["markdown"],
        )
        self.assertEqual(len(units), 16)
        first, last = [u for u in units if u["round"] == 2 and u["engine"] == "helion"][
            :2
        ]
        self.assertEqual((first["attempt"], first["spoiled"]), (0, True))
        self.assertEqual((last["attempt"], last["spoiled"]), (1, False))
        md = summary["markdown"]
        self.assertIn(
            "| Llama-3.1-8B Q4_K_M | r2c Transformers + Helion | 0 | no | - | "
            "900.0 (12.8 / 11.50, 42.0, 0.0, 90) | CrashPlanService 120 %, 150 % | "
            "- / - | nominal -> nominal | r2a llama.cpp (12) | 38 / 2, 1.5 |",
            md,
        )
        self.assertIn(
            "| Llama-3.1-8B Q4_K_M | pp2048 | Transformers + Helion | 1100.0 | 1300.0 | "
            "1100.0 | 1100.0 | 1100.0 |",
            md,
        )
        self.assertIn(
            "| Llama-3.1-8B Q4_K_M | pp2048 | stock Transformers | 1000.0 | 1000.0 | "
            "1000.0 | 1000.0 | 1000.0 |",
            md,
        )
        self.assertIn("rotates by one place each round", md)
        # The limits the run gated at, from its settings.
        self.assertIn("no foreign process passed 150 % CPU, nor all of them 400 %", md)

    def test_round_labels_and_incomplete_rounds(self) -> None:
        # A dropped round leaves its column empty; values sit under their own rounds.
        def spoiled(rec: dict) -> dict:
            rec["spoiled"] = True
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 6, **{"time-r3a-llamacpp": spoiled})
        summary = reduction.reduce(out, out / "report")
        row = summary["numbers"]["rows"][0]
        self.assertEqual(row["rounds_counted"], [1, 2, 4, 5, 6])
        self.assertEqual(row["status"], "ok")
        self.assertIn(
            "| Llama-3.1-8B Q4_K_M | pp2048 | Transformers + Helion | 1100.0 | 1300.0 | "
            "1100.0 | 1100.0 | 1100.0 |",
            summary["markdown"],
        )
        self.assertIn(
            "| round 1 | round 2 | round 4 | round 5 | round 6 |", summary["markdown"]
        )

        # A failed unit in a round not yet complete still fails the rows.
        out = _run_dir(self, "llama31-8b-gguf", 6)
        for name in ("time-r6b-helion", "time-r6c-stock"):
            (out / "llama31-8b-gguf" / f"{name}.json").unlink()
        path = out / "llama31-8b-gguf" / "time-r6a-llamacpp.json"
        rec = json.loads(path.read_text())
        path.write_text(json.dumps({**rec, "rc": 1, "result": None}))
        row = reduction.reduce(out, out / "report")["numbers"]["rows"][0]
        self.assertEqual(row["status"], "round 6: llama.cpp: time run failed (rc 1)")

        # Stock Transformers on other kernels than the pinned ones fails the rows too.
        def other_kernel(rec: dict) -> dict:
            rec["result"]["stock"] = {"problem": "the stock kernel loaded from x"}
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 3, **{"time-r1b-stock": other_kernel})
        row = reduction.reduce(out, out / "report")["numbers"]["rows"][0]
        self.assertEqual(
            row["status"], "round 1: stock Transformers: the stock kernel loaded from x"
        )

    def test_decode_clocks(self) -> None:
        # Each engine's GPU clock over its decode windows: the medians over counted rounds of
        # its faster mode's window (Helion's own loop here, the others' synced), in the summary
        # and an appendix line; a missing power reading prints as "-".
        faster = {"helion": "own loop", "stock": "synced", "llamacpp": "synced"}
        base = {"helion": (12.8, 48.0), "stock": (12.4, 29.0), "llamacpp": (12.7, 51.0)}

        def windows(engine: str, r: int):
            def apply(rec: dict) -> dict:
                ms = rec["result"]["measurements"]
                ms["tg128|own loop"]["tps_median"] = ms["tg128|synced"][
                    "tps_median"
                ] * (1.2 if faster[engine] == "own loop" else 0.9)
                p, w = base[engine]
                rec["diagnostics"] = {
                    "measurements": {
                        # The faster mode's window moves with the round (round 2's is the
                        # median); the other mode's reads far off.
                        f"tg128|{mode}": (
                            {
                                "gpu_mean_pstate": p + r / 10,
                                "gpu_power_w": None if engine == "stock" else w + r,
                            }
                            if mode == faster[engine]
                            else {"gpu_mean_pstate": 5.0, "gpu_power_w": 5.0}
                        )
                        for mode in pins.MODES
                    }
                }
                return rec

            return apply

        slots = {1: "abc", 2: "cab", 3: "bca"}  # helion, stock, llamacpp per round
        over = {
            f"time-r{r}{slot}-{engine}": windows(engine, r)
            for r, order in slots.items()
            for slot, engine in zip(order, ("helion", "stock", "llamacpp"), strict=True)
        }
        out = _run_dir(self, "llama31-8b-gguf", 3, **over)
        summary = reduction.reduce(out, out / "report")
        got = summary["numbers"]["decode_clocks"]["llama31-8b-gguf"]
        self.assertEqual(
            {
                k["engine"]: (k["mode"], round(k["pstate"], 6), k["power_w"])
                for k in got
            },
            {
                "helion": ("own loop", 13.0, 50.0),
                "stock": ("synced", 12.6, None),
                "llamacpp": ("synced", 12.9, 53.0),
            },
        )
        self.assertIn(
            "Llama-3.1-8B Q4_K_M: Transformers + Helion P13.0 at 50 W, stock Transformers "
            "P12.6 at -, llama.cpp P12.9 at 53 W. Each decode window follows about 640 "
            "tokens of continuous generation",
            summary["markdown"],
        )
        self.assertIn(
            "and for decode after 5 untimed ones back to back", summary["markdown"]
        )
        self.assertIn("1024), timed warm: Transformers and mlx-lm", summary["markdown"])
        # Runs with their own protocol, not this checkout's: a warm verify with one decode
        # warm-up, then neither key recorded.
        settings = json.loads((out / "settings.json").read_text())
        del settings["request"]["decode_warm"]
        (out / "settings.json").write_text(json.dumps(settings))
        older = reduction.reduce(out, out / "report2")["markdown"]
        self.assertNotIn("untimed ones back to back", older)
        self.assertIn("1024), timed warm: Transformers and mlx-lm", older)
        self.assertIn(
            "Each decode window follows a GPU cooldown and one untimed repetition.",
            older,
        )
        del settings["request"]["verify_warm"]
        (out / "settings.json").write_text(json.dumps(settings))
        legacy = reduction.reduce(out, out / "report3")["markdown"]
        self.assertNotIn("timed warm:", legacy)
        self.assertIn(
            "1024) (whether its forward was timed warm is not recorded for this run)",
            legacy,
        )

    def test_decode_tokens(self) -> None:
        # Each engine's timed decodes' tokens against stock Transformers' for the same prompt,
        # in every counted round and mode, as the tokens they share before they first part;
        # llama.cpp keeps none, mlx-lm's own loop is left out; a run without them says so.
        ref = list(range(32))

        def keep(reps: tuple):
            def apply(rec: dict) -> dict:
                for mode in pins.MODES:
                    rec["result"]["measurements"][f"tg128|{mode}"]["token_ids"] = list(
                        reps
                    )
                return rec

            return apply

        def part(step: int) -> list[int]:
            return [*ref[:step], 99, *ref[step + 1 :]]

        slots = {1: "abc", 2: "cab", 3: "bca"}  # helion, stock, mlx-lm per round
        over = {}
        for r, order in slots.items():
            for slot, engine in zip(order, ("helion", "stock", "mlxlm"), strict=True):
                # mlx-lm parts from stock at decode step 5 in round 2's second repetition, and
                # in round 3 at steps 1, 2 (counted early) and 3 (not) after a matching first
                reps = (ref,)
                if engine == "mlxlm":
                    reps = {2: (ref, part(5)), 3: (ref, part(1), part(2), part(3))}.get(
                        r, reps
                    )
                over[f"time-r{r}{slot}-{engine}"] = keep(reps)
        out = _run_dir(self, "llama31-8b-mlx4", 3, **over)
        summary = reduction.reduce(out, _tmpdir(self) / "report")
        got = summary["numbers"]["decode_tokens"]["llama31-8b-mlx4"]
        by = {(t["engine"], t["round"], t["mode"]): t for t in got}
        self.assertEqual(
            (by[("mlxlm", 2, "synced")]["shared"], by[("mlxlm", 2, "synced")]["of"]),
            (5, 32),
        )
        self.assertEqual(by[("mlxlm", 3, "synced")]["shared_each"], [32, 1, 2, 3])
        self.assertEqual(
            by[("mlxlm", 3, "synced")]["parted_each"], [False, True, True, True]
        )
        # mlx-lm's own loop is left out (its end-of-sequence policy is not generate's).
        self.assertNotIn(("mlxlm", 1, "own loop"), by)
        self.assertTrue(all(t["shared"] == 32 for t in got if t["engine"] == "helion"))
        self.assertIn(
            "at least decode steps 0 to 31 from an empty cache, against stock",
            summary["markdown"],
        )
        self.assertIn(
            "Llama-3.1-8B 4-bit: Transformers + Helion all 32 in all 6 timed decodes, mlx-lm "
            "the first 1 of 32 at the fewest of 7 timed decodes (round 3, synced, repetition "
            "2; they part at decode step 1), with 2 of its 7 timed decodes parting within decode "
            "steps 0-2.",
            summary["markdown"],
        )
        bare = reduction.reduce(_run_dir(self, "llama31-8b-gguf", 3), _tmpdir(self))
        self.assertEqual(bare["numbers"]["decode_tokens"]["llama31-8b-gguf"], [])
        self.assertIn(
            "is left out): no counted comparison for Llama-3.1-8B Q4_K_M.",
            bare["markdown"],
        )
        self.assertEqual(reduction.shared_prefix([1, 2, 3], [1, 2, 4]), 2)
        self.assertEqual(reduction.shared_prefix([1, 2], [1, 2, 3]), 2)

    def test_prefill_run_replaces_prefill_rows(self) -> None:
        # A prefill-only run's prefill rows replace those of its checkpoint (with the verify
        # rows of a verify-only run, when both are given), judged by the main run's checks;
        # the appendix names it and its protocol, lists its units, and its capped list is the
        # prefill-only run's.  Its one repetition per unit is no protocol difference; a run
        # that is no prefill-only run is refused.
        name = "llama31-8b-gguf"
        main = _run_dir(self, name, 3)
        pdir = _run_dir(self, name, 3)
        # The prefill-only run judges a non-nominal end state by the post-check (as the
        # driver records); the run directory predates that rule.
        settings = json.loads((pdir / "settings.json").read_text())
        settings["request"] |= {
            "prefill_only": True,
            "prefill_depth": 1024,
            "prefill_cool_s": 90,
            "prefill_clock_up_s": 1.0,
            "reps": 1,
            "end_state_by_post_check": True,
        }
        (pdir / "settings.json").write_text(json.dumps(settings))
        for u in campaign.plan([name], 3):
            path = campaign.unit_path(pdir, u)
            if u["phase"] in reduction.CHECK_PHASES:
                path.unlink()
            elif u["phase"] == "time":
                rec = json.loads(path.read_text())
                ms = rec["result"]["measurements"]
                rec["result"]["measurements"] = {
                    k: {
                        **v,
                        "tps_median": v["tps_median"] * 2,
                        "seconds": [x / 2 for x in v["seconds"]],
                    }
                    if u["engine"] == "helion"
                    else v
                    for k, v in ms.items()
                    if k.startswith("pp")
                }
                path.write_text(json.dumps(rec))
        # The same checkpoint's verify rows from a verify-only run too.
        vdir = _run_dir(self, name, 3)
        vsettings = json.loads((vdir / "settings.json").read_text())
        vsettings["request"] |= {"verify_only": True}
        (vdir / "settings.json").write_text(json.dumps(vsettings))
        for u in campaign.plan([name], 3):
            path = campaign.unit_path(vdir, u)
            if u["phase"] in reduction.CHECK_PHASES:
                path.unlink()
            elif u["phase"] == "time":
                rec = json.loads(path.read_text())
                ms = rec["result"]["measurements"]
                rec["result"]["measurements"] = {
                    k: v for k, v in ms.items() if k.startswith("verify")
                }
                path.write_text(json.dumps(rec))
        # Each prefill's first-second P-state: the main run's (warm) and the prefill-only
        # run's prompt, its Transformers + Helion start more than 0.15 below its warm one.
        for d, starts in (
            (main, {"helion": 13.0, "stock": 12.9}),
            (pdir, {"helion": 12.7, "stock": 12.9}),
        ):
            for u in campaign.plan([name], 3):
                if u["phase"] != "time":
                    continue
                path = campaign.unit_path(d, u)
                rec = json.loads(path.read_text())
                if u["engine"] in starts:
                    rec["diagnostics"] = {
                        "measurements": {
                            "pp2048": {"start_pstate": starts[u["engine"]]}
                        }
                    }
                    # The main run's Transformers + Helion units record each repetition's
                    # own first second: the warm level takes the first's (P13.00, P12.90),
                    # not the combined P12.80, and drops round 3, whose first has none.
                    if d == main and u["engine"] == "helion":
                        rec["diagnostics"]["measurements"]["pp2048"] = {
                            "start_pstate": 12.8 if u["round"] < 3 else 12.0,
                            "rep_starts": {
                                1: [13.0, 12.6],
                                2: [12.9, 12.6],
                                3: [None, 12.0],
                            }[u["round"]],
                        }
                    if d == pdir:
                        # Uneven burst ends and gaps, their medians (P13.00, 8 ms) in
                        # different rounds: neither a mean nor one round's value.
                        rec["diagnostics"]["measurements"]["pp2048"] |= {
                            "clock_up": True,
                            "burst": True,
                            "clock_up_ends": [{1: 13.0, 2: 12.9, 3: 13.1}[u["round"]]],
                            "clock_up_gaps": [
                                {1: 0.002, 2: 0.030, 3: 0.008}[u["round"]]
                            ],
                        }
                # One counted prefill-only unit ended hot (waived by its clock-up's end).
                if d == pdir and u["engine"] == "stock" and u["round"] == 2:
                    rec["after"] = {"thermal": "fair"}
                    rec["probe"] = {"pstate_first_s": 12.7, "pstate_last_half_s": 13.0}
                path.write_text(json.dumps(rec))
        summary = reduction.reduce([main], _tmpdir(self), None, [vdir], [pdir])
        rows = {(r["label"], r["system"]): r for r in summary["numbers"]["rows"]}
        main_rows = {
            (r["label"], r["system"]): r
            for r in reduction.reduce([main], _tmpdir(self))["numbers"]["rows"]
        }
        self.assertAlmostEqual(
            rows[("pp2048", "helion")]["speedup"],
            2 * main_rows[("pp2048", "helion")]["speedup"],
        )
        self.assertAlmostEqual(
            rows[("verify4", "helion")]["speedup"],
            main_rows[("verify4", "helion")]["speedup"],
        )
        self.assertEqual({r["status"] for r in rows.values()}, {"ok"})
        # The re-timed prefill rows name the prompt's context; the others keep theirs.
        self.assertEqual(rows[("pp2048", "helion")]["depth"], 1024)
        self.assertEqual(
            rows[("verify4", "helion")]["depth"],
            main_rows[("verify4", "helion")]["depth"],
        )
        (ph,) = summary["prefill_runs"]
        self.assertEqual(
            (ph["prefill_only"], ph["prefill_depth"], ph["prefill_cool_s"]),
            (True, 1024, 90),
        )
        md = summary["markdown"]
        self.assertIn(
            "Prefill re-timed (the prefill rows of these checkpoints come from prefill-only "
            "runs; their checks, and the rows no other run re-timed, from the run directories",
            md,
        )
        self.assertIn(
            "Verify re-timed (the verify rows of these checkpoints come from verify-only runs; "
            "their checks, and the rows no other run re-timed",
            md,
        )
        self.assertIn("wait for a 90 s GPU cooldown", md)
        self.assertIn(
            "Llama-3.1-8B Q4_K_M Transformers + Helion P12.70 (warm P12.95)", md
        )
        # The listed engine comes with its burst's end and gap to the prompt, and the bias's
        # direction.
        self.assertEqual(
            summary["prefill_cold_starts"],
            [
                (
                    "Llama-3.1-8B Q4_K_M Transformers + Helion P12.70 (warm P12.95; burst end "
                    "P13.00, 8 ms before the prompt; prompt 0.931 s)"
                )
            ],
        )
        self.assertIn(
            "Where a listed engine's clock fell, its prompt ran slower and its own speedup "
            "over stock reads lower; where stock's fell, the engines' read higher; where both "
            "are listed, their relative slowdowns decide the net direction.",
            md,
        )
        self.assertIn("More than 0.15 P-states below its warm start (a difference", md)
        self.assertIn("prompts' own difference): Llama-3.1-8B Q4_K_M", md)
        self.assertIn("for llama.cpp the prompt's first second", md)
        self.assertIn("run 1 s of dense float16 matmuls", md)
        self.assertIn("its own untimed fill of the context, not the burst", md)
        self.assertIn("2048-token prompt after a 1024-token context", md)
        self.assertIn("Llama-3.1-8B Q4_K_M (prefill-only run)", md)
        self.assertIn("2048 tokens after a context of 1024 tokens", md)
        self.assertIn("for the checkpoints under Prefill re-timed", md)
        # The prefill-only run's counted unit that ended hot is listed, with its clock-up's
        # end.
        # It is listed though the run directory has no end-state rule, and does not count
        # against that directory's.
        self.assertIn(
            "stock Transformers, round 2 of the prefill-only run (ended fair; pp2048 "
            "clock-up end P12.90, probe P12.70, full-clock level P13.00).",
            md,
        )
        with self.assertRaisesRegex(ValueError, "is no prefill-only run"):
            reduction.reduce([main], _tmpdir(self), None, None, [main])
        # A prefill-only run judged by an earlier post-check (no ``burst`` in its
        # diagnostics) is refused.
        for u in campaign.plan([name], 3):
            if u["phase"] == "time" and u["engine"] == "helion":
                path = campaign.unit_path(pdir, u)
                rec = json.loads(path.read_text())
                del rec["diagnostics"]["measurements"]["pp2048"]["burst"]
                path.write_text(json.dumps(rec))
        with self.assertRaisesRegex(ValueError, "judged by an earlier post-check"):
            reduction.reduce([main], _tmpdir(self), None, None, [pdir])
        # ... and so is one whose bursts carry no engine reading of their end.
        for u in campaign.plan([name], 3):
            if u["phase"] == "time" and u["engine"] == "helion":
                path = campaign.unit_path(pdir, u)
                rec = json.loads(path.read_text())
                rec["diagnostics"]["measurements"]["pp2048"]["burst"] = True
                rec["result"]["measurements"]["pp2048"]["clock_ups"] = [
                    {"seconds": 1.0, "span": [0.0, 1.0]}
                ]
                path.write_text(json.dumps(rec))
        with self.assertRaisesRegex(
            ValueError, "a monitor window over its bursts' end"
        ):
            reduction.reduce([main], _tmpdir(self), None, None, [pdir])
        # A run still going (a unit without its record) reduces, its rows not counted.
        for u in campaign.plan([name], 3):
            if u["phase"] == "time" and u["engine"] == "helion":
                path = campaign.unit_path(pdir, u)
                rec = json.loads(path.read_text())
                rec["result"]["measurements"]["pp2048"]["clock_ups"][0][
                    "end_pstate"
                ] = 13.0
                path.write_text(json.dumps(rec))
        last = [u for u in campaign.plan([name], 3) if u["phase"] == "time"][-1]
        campaign.unit_path(pdir, last).unlink()
        partial = reduction.reduce([main], _tmpdir(self), None, None, [pdir])
        self.assertIn("prefill_runs", partial)
        # An earlier runner's prefill-only run (no recorded burst clock-up, or no cooldown)
        # is refused too.
        complete = dict(settings["request"])
        for key in ("prefill_clock_up_s", "prefill_cool_s"):
            settings["request"] = {k: v for k, v in complete.items() if k != key}
            (pdir / "settings.json").write_text(json.dumps(settings))
            with self.assertRaisesRegex(
                ValueError, "records no prefill cooldown or clock-up"
            ):
                reduction.reduce([main], _tmpdir(self), None, None, [pdir])

    def test_verify_run_replaces_verify_rows(self) -> None:
        # A verify-only run's verify rows replace those of its checkpoint, judged by the main
        # run's checks; decode and prefill stay the main run's.  The appendix names the run,
        # lists its units and its verify forwards' caps.  Refused: a run that is no
        # verify-only run, one re-timing a checkpoint no run holds, another protocol.
        name = "llama31-8b-gguf"

        def paced_verify(rec: dict) -> dict:
            # The main run's stock verify 4 paced once in its round: superseded by the
            # verify-only run's rows, so the appendix no longer lists it.
            rec["result"]["measurements"]["verify4"]["long_forward"] = {
                "longest_s": 0.1,
                "cooldowns": [5.0],
                "paced": [0],
                "uncooled": False,
            }
            return rec

        main = _run_dir(self, name, 3, **{"time-r1b-stock": paced_verify})
        vdir = _run_dir(self, name, 3)
        settings = json.loads((vdir / "settings.json").read_text())
        settings["request"] |= {"verify_only": True, "helion_head": "e" * 40}
        (vdir / "settings.json").write_text(json.dumps(settings))
        for u in campaign.plan([name], 3):
            path = campaign.unit_path(vdir, u)
            if u["phase"] in reduction.CHECK_PHASES:
                path.unlink()
            elif u["phase"] == "time":
                rec = json.loads(path.read_text())
                ms = rec["result"]["measurements"]
                rec["result"]["measurements"] = {
                    k: {**v, "tps_median": v["tps_median"] * 2}
                    if u["engine"] == "helion"
                    else v
                    for k, v in ms.items()
                    if k.startswith("verify")
                }
                path.write_text(json.dumps(rec))
        record = _tmpdir(self) / "msl.json"
        record.write_text(
            json.dumps(
                {
                    "heads": ["f" * 40, "e" * 40],
                    "kernels": 4,
                    "differing": [],
                    "how": "rendered",
                    "file": "x",
                }
            )
        )
        summary = reduction.reduce([main], _tmpdir(self), record, [vdir])
        rows = {(r["label"], r["system"]): r for r in summary["numbers"]["rows"]}
        self.assertAlmostEqual(rows[("verify4", "helion")]["speedup"], 2.2)
        self.assertAlmostEqual(rows[("pp2048", "helion")]["speedup"], 1.1)
        self.assertEqual({r["status"] for r in rows.values()}, {"ok"})
        self.assertEqual(
            [r["label"] for r in summary["numbers"]["rows"]][:4],
            ["tg128", "tg128", "verify1", "verify1"],
        )
        self.assertNotIn(
            "verify4",
            [t["label"] for t in summary["numbers"]["long_forward"][name]["triggered"]],
        )
        main_only = reduction.reduce([main], _tmpdir(self))
        self.assertIn(
            "verify4",
            [
                t["label"]
                for t in main_only["numbers"]["long_forward"][name]["triggered"]
            ],
        )
        (vh,) = summary["verify_runs"]
        self.assertEqual((vh["helion_head"], vh["verify_only"]), ("e" * 40, True))
        md = summary["markdown"]
        self.assertIn("Verify re-timed (the verify rows of these checkpoints", md)
        self.assertIn("Helion eeeeeeeee", md)
        self.assertIn("Llama-3.1-8B Q4_K_M (verify-only run)", md)
        self.assertIn("Verify forwards under a thermal cap", md)
        # One run directory: the "Verify re-timed" line cites the record.
        self.assertIn("MSL identity: 4 tuned kernels", md)
        # Refusals.
        with self.assertRaisesRegex(ValueError, "is no verify-only run"):
            reduction.reduce([main], _tmpdir(self), record, [main])
        other = _run_dir(self, "gemma3-12b-gguf", 3)
        s2 = json.loads((other / "settings.json").read_text())
        s2["request"] |= {"verify_only": True}
        (other / "settings.json").write_text(json.dumps(s2))
        with self.assertRaisesRegex(ValueError, "which no run holds"):
            reduction.reduce([main], _tmpdir(self), record, [other])
        # The re-timed checkpoint's tuned kernels count toward the record's: a record
        # covering fewer kernels than they are does not join the verify-only run's head.
        small = _tmpdir(self) / "small.json"
        small.write_text(json.dumps({**json.loads(record.read_text()), "kernels": 1}))
        with self.assertRaisesRegex(ValueError, "kernels"):
            reduction.reduce([main], _tmpdir(self), small, [vdir])
        pinned = json.loads(json.dumps(settings))
        pinned.setdefault("checkpoints", {})[name] = {"repo": "r", "revision": "x"}
        (vdir / "settings.json").write_text(json.dumps(pinned))
        with self.assertRaisesRegex(ValueError, "from other files"):
            reduction.reduce([main], _tmpdir(self), record, [vdir])
        settings["request"]["reps"] = 5
        (vdir / "settings.json").write_text(json.dumps(settings))
        with self.assertRaisesRegex(ValueError, "differs from .* in reps"):
            reduction.reduce([main], _tmpdir(self), record, [vdir])

    def test_verify_capped(self) -> None:
        # Per engine and verify measurement: the median over rounds of the share of its timed
        # forwards' seconds under a thermal cap, listed from 5 %.
        def hot(rec: dict) -> dict:
            for k, m in rec["result"]["measurements"].items():
                if k.startswith("verify"):
                    m["spans"] = [[100.0, 100.5]]
            rec["monitor"] = {
                "gpu": [[101.0, 1.0, 0.0, 1.0, 11.0, 0.5, 60.0]],
                "foreign": [],
            }
            return rec

        over = dict.fromkeys(
            ("time-r1b-stock", "time-r2a-stock", "time-r3c-stock"), hot
        )
        summary = reduction.reduce(
            _run_dir(self, "llama31-8b-gguf", 3, **over), _tmpdir(self)
        )
        listed = [
            (u["engine"], u["label"])
            for u in summary["numbers"]["verify_capped"]["llama31-8b-gguf"]
            if u["listed"]
        ]
        self.assertEqual(
            listed, [("stock", "verify1"), ("stock", "verify4"), ("stock", "verify16")]
        )

    def test_long_forward_rule(self) -> None:
        # A run with the long-forward rule: where it ran cooldowns, in the method text and its
        # own appendix line; llama-bench uncooled fails the rows.  A run from before the rule
        # joins one with it only where the rule would not have triggered.
        def paced(rec: dict) -> dict:
            rec["result"]["measurements"]["pp2048"]["long_forward"] = {
                "threshold_s": 5.0,
                "longest_s": 9.5,
                "cooldowns": [{"cooled": True}] * 3,
                "paced": [0, 1, 2],
            }
            return rec

        def with_rule(out: Path) -> Path:
            settings = json.loads((out / "settings.json").read_text())
            settings["request"] |= {
                "long_forward_s": 5.0,
                "end_state_by_post_check": True,
                "helion_head": "e" * 40,
                "machine_id": "m5",
                "python": "3.14.10",
                "torch": "2.16.0",
            }
            (out / "settings.json").write_text(json.dumps(settings))
            return out

        def ended_fair(rec: dict) -> dict:
            rec = paced(rec)
            rec["probe"] = {"pstate_first_s": 12.45}
            rec["diagnostics"] = {
                "thermal_end": "fair",
                "measurements": {"pp2048": {"rep_starts": [12.6, 12.5, 12.7]}},
            }
            return rec

        over = {f"time-r{r}{s}-stock": paced for r, s in ((1, "b"), (2, "a"), (3, "c"))}
        over["time-r2a-stock"] = ended_fair
        d = with_rule(_run_dir(self, "qwen35-27b-gguf", 3, **over))
        summary = reduction.reduce(d, _tmpdir(self))
        lf = summary["numbers"]["long_forward"]["qwen35-27b-gguf"]
        self.assertEqual((lf["longest_s"], lf["timed_only"]), (9.5, True))
        self.assertEqual(
            [
                (t["engine"], t["label"], t["round"], t["cooldowns"])
                for t in lf["triggered"]
            ],
            [("stock", "pp2048", r, 3) for r in (1, 2, 3)],
        )
        md = summary["markdown"]
        self.assertIn(
            "and within prefill and verify a timed forward that follows a forward longer than "
            "5 s",
            md,
        )
        self.assertIn(
            "Counted units that ended with the thermal state not nominal (each timed prefill "
            "repetition started within 1 P-state of the probe; a prefill-only run's clock-up "
            "ended no more than 0.15 P-states below its full-clock level): Qwen3.5-27B "
            "Q4_K_M stock "
            "Transformers, round 2 (ended fair; pp2048 P12.60, 12.50, 12.70, probe P12.45).",
            md,
        )
        self.assertIn(
            "Long-forward cooldowns (a timed forward after a forward over 5 s): Qwen3.5-27B "
            "Q4_K_M stock Transformers pp2048: 9 cooldowns in rounds 1, 2, 3 (each a cooldown before a "
            "timed repetition that engines whose forwards stay under the rule do not get, "
            "which favors this engine).",
            md,
        )
        # Joined with a run from before the rule whose counted forwards are short: accepted,
        # and its entry says the rule would not have triggered.
        old = _run_dir(self, "llama31-8b-gguf", 3)
        settings = json.loads((old / "settings.json").read_text())
        settings["request"] |= {
            "machine_id": "m5",
            "python": "3.14.10",
            "torch": "2.16.0",
        }
        (old / "settings.json").write_text(json.dumps(settings))
        record = _tmpdir(self) / "msl.json"
        record.write_text(
            json.dumps(
                {
                    "heads": ["f" * 40, "e" * 40],
                    "kernels": 4,
                    "differing": [],
                    "how": "rendered",
                    "file": "x",
                }
            )
        )
        joined = reduction.reduce([old, d], _tmpdir(self), record)["markdown"]
        self.assertIn(
            "no long-forward rule: its recorded prefill and verify forwards in counted rounds "
            "(the timed ones; its untimed forwards were not recorded) were all at most 5 s (the "
            "longest 2.05 s, Llama-3.1-8B Q4_K_M ",
            joined,
        )
        self.assertIn(
            "; no end-state rule: none of its counted units ended with the thermal state not "
            "nominal",
            joined,
        )
        self.assertIn(
            "Helion eeeeeeeee, no GPU probe kept, long-forward rule at 5 s, end state judged "
            "by the post-check",
            joined,
        )

        # One whose counted forward was long: refused.
        def slow(rec: dict) -> dict:
            rec["result"]["measurements"]["pp2048"]["seconds"] = [6.0, 6.1, 6.2]
            return rec

        slow_dir = _run_dir(self, "gemma3-12b-gguf", 3, **{"time-r1a-helion": slow})
        settings = json.loads((slow_dir / "settings.json").read_text())
        settings["request"] |= {
            "machine_id": "m5",
            "python": "3.14.10",
            "torch": "2.16.0",
        }
        (slow_dir / "settings.json").write_text(json.dumps(settings))
        with self.assertRaisesRegex(
            ValueError, "forward of 6.20 s is over the rule's 5 s"
        ):
            reduction.reduce([slow_dir, d], _tmpdir(self), record)

        # One whose counted unit ended with the thermal state not nominal: refused.
        def hot_end(rec: dict) -> dict:
            rec["diagnostics"] = {"thermal_end": "fair", "measurements": {}}
            return rec

        hot_dir = _run_dir(self, "gemma3-12b-gguf", 3, **{"time-r1a-helion": hot_end})
        settings = json.loads((hot_dir / "settings.json").read_text())
        settings["request"] |= {
            "machine_id": "m5",
            "python": "3.14.10",
            "torch": "2.16.0",
        }
        (hot_dir / "settings.json").write_text(json.dumps(settings))
        with self.assertRaisesRegex(
            ValueError, "1 of its counted units ended with the"
        ):
            reduction.reduce([hot_dir, d], _tmpdir(self), record)
        # llama-bench's uncooled long forward fails the rows.
        rec = {
            "rc": 0,
            "result": {
                "measurements": {
                    "pp2048": {
                        "long_forward": {
                            "uncooled": True,
                            "longest_s": 6.0,
                            "threshold_s": 5.0,
                        }
                    }
                }
            },
        }
        self.assertIn(
            "pp2048: a forward of 6.00 s, over the long-forward rule's 5 s",
            reduction.engine_problem(rec, "llamacpp") or "",
        )

    def test_prefill_takes_the_first_repetition(self) -> None:
        # Prefill's speedups come from each unit's first timed repetition (the later ones run
        # on a GPU the forwards before them heat), and the appendix lists a first repetition
        # that still ran partly under a thermal cap.
        def heated(rec: dict) -> dict:
            pp = rec["result"]["measurements"]["pp2048"]
            pp["seconds"] = [2.048, 4.0, 4.1]  # stock: 1000 tok/s first, 512 median
            pp["tps_median"], pp["ms_median"] = 2048 / 4.0, 4000.0
            pp["spans"] = [[100.0, 102.048], [102.1, 106.1], [106.2, 110.3]]
            rec["monitor"] = {
                "gpu": [
                    # (end, seconds, off, active, mean P-state, capped seconds, joules)
                    [101.0, 1.0, 0.0, 1.0, 13.0, 0.0, 60.0],
                    [102.0, 1.0, 0.0, 1.0, 11.0, 0.6, 60.0],
                ],
                "foreign": [],
            }
            return rec

        over = dict.fromkeys(
            ("time-r1b-stock", "time-r2a-stock", "time-r3c-stock"), heated
        )
        out = _run_dir(self, "llama31-8b-gguf", 3, **over)
        summary = reduction.reduce(out, out / "report")
        row = next(
            r
            for r in summary["numbers"]["rows"]
            if r["label"] == "pp2048" and r["system"] == "helion"
        )
        # Helion 1.1x or 1.3x of stock's first repetition, not of its median's 512 tok/s.
        self.assertAlmostEqual(row["speedup"], 1.1)
        self.assertAlmostEqual(row["baseline_tps"], 1000.0)
        entries = summary["numbers"]["first_rep_capped"]["llama31-8b-gguf"]
        (capped,) = [u for u in entries if u["listed"]]
        self.assertEqual((capped["engine"], capped["label"]), ("stock", "pp2048"))
        self.assertAlmostEqual(capped["capped_s"], 0.6)
        self.assertAlmostEqual(capped["share"], 0.6 / 2.048)
        # The fixture's other engines record no spans: not judged, rather than "none".
        self.assertEqual(
            sorted(u["engine"] for u in entries if not u["rounds"]),
            ["helion", "llamacpp"],
        )
        md = summary["markdown"]
        self.assertIn("prefill its first timed one (after the cooldown", md)
        self.assertIn(
            "First prefill repetitions under a thermal cap (each counted unit's first timed "
            "repetition, the one prefill is taken at; listed from a median 5% of its seconds "
            "capped over the counted rounds with a span and a cap reading, estimated from the "
            "GPU samples overlapping it; a capped repetition runs slower than at full clocks, so "
            "a capped stock repetition raises the engines' speedups over stock and a capped "
            "engine repetition lowers its own): Llama-3.1-8B Q4_K_M stock Transformers pp2048: "
            "median share 29% over 3 "
            "rounds (median 0.60 s capped, median repetition 2.05 s); not judged (no span or "
            "cap reading): ",
            md,
        )
        self.assertIn("Llama-3.1-8B Q4_K_M llama.cpp pp2048", md)

    def test_value_peak_follows_the_value(self) -> None:
        # Prefill's foreign-CPU split reads the first repetition and the reading after it (the
        # value's), not a spike during a later repetition; other measurements keep their
        # whole timed window.
        def reading(t: float, pct: float) -> dict:
            return {"t": t, "total_pct": pct, "top": [[pct, 1, "x"]], "flag": False}

        unit = {
            "result": {
                "measurements": {
                    "pp2048": {
                        "spans": [[100.0, 102.0], [102.1, 104.0], [104.1, 106.0]]
                    },
                    "verify4": {"spans": [[90.0, 90.1]]},
                }
            },
            "monitor": {
                "gpu": [],
                "foreign": [
                    reading(101.0, 10.0),
                    reading(103.0, 10.0),
                    reading(105.0, 120.0),
                ],
            },
            "diagnostics": {
                "measurements": {
                    "pp2048": {"foreign_max_proc": [120.0, 1, "x"]},
                    "verify4": {"foreign_max_proc": [90.0, 1, "x"]},
                }
            },
        }
        self.assertEqual(reduction.value_peak(unit, "pp2048"), 10.0)
        self.assertEqual(reduction.peak(unit, "pp2048"), 120.0)
        self.assertEqual(reduction.value_peak(unit, "verify4"), 90.0)

    def test_several_run_directories(self) -> None:
        # Run directories with different checkpoints, the same recorded protocol and pins but
        # Helion make one summary, each directory's record and the MSL-identity record cited.
        def run(name: str, rounds: int = 3, head: str = "f", **change: object) -> Path:
            out = _run_dir(self, name, rounds)
            settings = json.loads((out / "settings.json").read_text())
            settings["request"] |= {
                "helion_head": head * 40,
                "machine_id": "m5",
                "python": "3.14.10",
                "torch": "2.16.0",
            }
            settings["checkpoints"] = {name: {"files": name}}
            settings |= change
            (out / "settings.json").write_text(json.dumps(settings))
            return out

        def record(**change: object) -> Path:
            path = _tmpdir(self) / "msl_identity.json"
            path.write_text(
                json.dumps(
                    {
                        "heads": ["f" * 40, "e" * 40],
                        "kernels": 12,
                        "differing": [],
                        "how": "rendered on the M5 Max",
                        "file": "msl/",
                    }
                    | change
                )
            )
            return path

        a = run("llama31-8b-gguf")
        b = run("gemma3-12b-gguf", head="e")
        (b / "gpu_probe.json").write_text(json.dumps({"pstate_first_s": 12.71}))
        report_dir = _tmpdir(self) / "report"
        summary = reduction.reduce([a, b], report_dir, record())
        self.assertEqual(
            {r["checkpoint"] for r in summary["numbers"]["rows"]},
            {"llama31-8b-gguf", "gemma3-12b-gguf"},
        )
        self.assertEqual(
            [(r["checkpoints"], r["helion_head"]) for r in summary["runs"]],
            [(["llama31-8b-gguf"], "f" * 40), (["gemma3-12b-gguf"], "e" * 40)],
        )
        self.assertEqual(summary["helion_commit"], "f" * 40)
        # Each path relative to the summary's directory, so the report step resolves it
        # from anywhere and no local absolute path is published.
        self.assertEqual(
            [(report_dir / r["path"]).resolve() for r in summary["runs"]],
            [a.resolve(), b.resolve()],
        )
        self.assertFalse(any(Path(r["path"]).is_absolute() for r in summary["runs"]))
        self.assertEqual(
            summary["pins"]["checkpoints"],
            {
                "llama31-8b-gguf": {"files": "llama31-8b-gguf"},
                "gemma3-12b-gguf": {"files": "gemma3-12b-gguf"},
            },
        )
        md = summary["markdown"]
        self.assertIn("Run directories (one report: the same protocol, machine", md)
        self.assertIn(
            f"{a} (Llama-3.1-8B Q4_K_M): Helion fffffffff, no GPU probe kept", md
        )
        self.assertIn(
            f"{b} (Gemma-3-12B Q4_K_M): Helion eeeeeeeee, GPU probe P12.71",
            md,
        )
        self.assertIn("Pins: Helion per run directory (above); hub", md)
        self.assertIn(
            "MSL identity: 12 tuned kernels of the earlier directories' checkpoints rendered "
            "at Helion fffffffff and eeeeeeeee (rendered on the M5 Max): every one's MSL is "
            "identical; msl/.",
            md,
        )
        self.assertIn(
            "A run directory's probe (above) read its cooled GPU; once it was kept, a unit "
            "of that directory",
            md,
        )
        self.assertIn("(a directory with no probe kept had no such check)", md)
        # One directory: as before, with no run-directory line.
        single = reduction.reduce(a, _tmpdir(self) / "report1")
        self.assertNotIn("Run directories", single["markdown"])
        self.assertIn("Pins: Helion " + "f" * 40, single["markdown"])
        self.assertEqual(len(single["runs"]), 1)
        # Refused: different heads without a record, or with one that does not hold; the same
        # checkpoint twice; another or an unrecorded protocol; other pins.
        refusals = [
            ([a, b], None, "only with an MSL-identity record"),
            ([a, b], record(heads=["f" * 40]), "does not cover Helion eeeeeeeee"),
            (
                [a, b],
                record(differing=["attn_split|rows16"]),
                "MSL differs: attn_split",
            ),
            (
                [a, b],
                record(kernels=0),
                "rendered 0 kernels; the earlier directories could run 2",
            ),
            (
                [a, b],
                record(kernels=1),
                "rendered 1 kernels; the earlier directories could run 2",
            ),
            ([a, b], record(kernels="12"), "rendered '12' kernels"),
            ([a, b], record(differing=None), "heads and differing must be lists"),
            ([a, b], _tmpdir(self) / "empty.json", "lacks heads"),
            ([a, run("llama31-8b-gguf")], None, "llama31-8b-gguf is in both"),
            (
                [a, run("gemma3-12b-gguf", 4)],
                None,
                "another protocol or pins .*: rounds",
            ),
            ([a, run("gemma3-12b-gguf", hub={"commit": "x"})], None, "pins .*: hub"),
        ]
        null = _tmpdir(self) / "null.json"
        null.write_text("null")
        refusals.append(([a, b], null, "does not hold an MSL-identity record"))
        for dirs, identity, message in refusals:
            if identity is not None and not identity.exists():
                identity.write_text("{}")
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                reduction.reduce(dirs, _tmpdir(self), identity)
        # The configs a directory's hub cache was seeded with count as well as those its
        # tune added: 11 seeded keys beside the 2 tuned ones need 13 kernels.
        seeded = a / "hub-cache" / "helion-attention"
        seeded.mkdir(parents=True)
        (seeded / "apple-m5-max.json").write_text(
            json.dumps({f"k{i}": {} for i in range(11)})
        )
        with self.assertRaisesRegex(
            ValueError, "rendered 12 kernels; the earlier directories could run 13"
        ):
            reduction.reduce([a, b], _tmpdir(self), record())
        reduction.reduce([a, b], _tmpdir(self), record(kernels=13))
        # A config counts by its content: another directory whose cache holds the same
        # configs under the same keys (a cache seeded from this one) adds none, and another
        # config under one of those keys adds one.
        twin = _tmpdir(self) / "twin"
        shutil.copytree(a / "hub-cache", twin / "hub-cache")
        ours = reduction.kernel_configs(a, ["llama31-8b-gguf"])
        self.assertEqual(len(ours | reduction.kernel_configs(twin, [])), len(ours))
        twin_file = twin / "hub-cache" / "helion-attention" / "apple-m5-max.json"
        twin_file.write_text(
            json.dumps({**{f"k{i}": {} for i in range(11)}, "k0": {"num_warps": 4}})
        )
        self.assertEqual(len(ours | reduction.kernel_configs(twin, [])), len(ours) + 1)
        # A directory whose Helion commit has the last one's helion/ tree ran the same
        # compiler: its configs need no record.
        with patch.object(reduction, "helion_tree", lambda head: "same"):
            reduction.reduce([a, b], _tmpdir(self), record(kernels=1))
        # A copy of the cache that lacks keys the run's inventory of it records is refused.
        (a / campaign.CACHE_INVENTORY).write_text(
            json.dumps(
                {
                    "helion-attention/apple-m5-max.json": [f"k{i}" for i in range(12)],
                    "helion-gguf-linear/apple-m5-max.json": ["a", "b"],
                }
            )
        )
        with self.assertRaisesRegex(
            ValueError, "lacks 1 of the configs its run recorded"
        ):
            reduction.reduce([a, b], _tmpdir(self), record(kernels=14))
        # A tuned key gone from the cache is missing too, though its tune record
        # still names it.
        linear = a / "hub-cache" / "helion-gguf-linear" / "apple-m5-max.json"
        linear.write_text(json.dumps({"b": {}}))
        with self.assertRaisesRegex(
            ValueError, "lacks 2 of the configs its run recorded"
        ):
            reduction.reduce([a, b], _tmpdir(self), record(kernels=14))
        linear.write_text(json.dumps({"a": {}, "b": {}}))
        (a / campaign.CACHE_INVENTORY).unlink()
        # An earlier directory's configs that cannot be read are refused, not counted as none.
        (seeded / "apple-m5-max.json").write_text("{")
        with self.assertRaisesRegex(ValueError, "apple-m5-max.json does not read"):
            reduction.reduce([a, b], _tmpdir(self), record(kernels=13))
        (seeded / "apple-m5-max.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "is not a JSON object of configs"):
            reduction.reduce([a, b], _tmpdir(self), record(kernels=13))
        shutil.rmtree(a / "hub-cache")
        (a / "hub-cache").mkdir()
        tune = campaign.unit_path(
            a, {"checkpoint": "llama31-8b-gguf", "phase": "tune", "engine": "helion"}
        )
        tuned = json.loads(tune.read_text())
        tuned["result"]["tuned"] = {}
        tune.write_text(json.dumps(tuned))
        with self.assertRaisesRegex(ValueError, "hub cache holds no configs"):
            reduction.reduce([a, b], _tmpdir(self), record(kernels=13))
        shutil.rmtree(a / "hub-cache")
        with self.assertRaisesRegex(ValueError, "has no hub cache"):
            reduction.reduce([a, b], _tmpdir(self), record(kernels=13))
        unrecorded = run("gemma3-12b-gguf")
        settings = json.loads((unrecorded / "settings.json").read_text())
        del settings["request"]["verify_warm"]
        (unrecorded / "settings.json").write_text(json.dumps(settings))
        with self.assertRaisesRegex(ValueError, "does not record verify_warm"):
            reduction.reduce([a, unrecorded], _tmpdir(self))

    def test_below_stock(self) -> None:
        # A reference engine below stock Transformers is listed for a look, in the summary
        # and the markdown; none in the default run (the engine at 1.2x).
        out = _run_dir(self, "llama31-8b-gguf", 3)
        summary = reduction.reduce(out, out / "report")
        self.assertEqual(summary["numbers"]["below_stock"], [])
        self.assertIn(
            "Reference engines below stock Transformers (each to be looked at before the "
            "numbers are published): none.",
            summary["markdown"],
        )

        def slow(rec: dict) -> dict:
            rec["result"]["measurements"]["verify1"]["tps_median"] = 500.0
            return rec

        over = {
            f"time-r{r}{s}-llamacpp": slow for r, s in ((1, "c"), (2, "b"), (3, "a"))
        }
        out = _run_dir(self, "llama31-8b-gguf", 3, **over)
        summary = reduction.reduce(out, out / "report")
        self.assertEqual(
            [(r["label"], r["engine"]) for r in summary["numbers"]["below_stock"]],
            [("verify1", "llama.cpp")],
        )
        self.assertIn(
            "Llama-3.1-8B Q4_K_M verify1 llama.cpp 0.50x.", summary["markdown"]
        )

    def test_foreign_effect(self) -> None:
        # Measurements whose timed window saw a foreign process above 80 % against the rest:
        # flagged when the medians differ by more than the range of the side with two rounds.
        # A peak between the campaign's 80 % and the fixture's 150 % gate (a clean unit),
        # during pp2048's timed window alone: the other measurements' windows were quiet,
        # whatever the unit-wide peak.
        def busy(rec: dict, slow: float = 1.0) -> dict:
            windows = {
                k: {"foreign_max_proc": [10.0, 9, "x"]}
                for k in rec["result"]["measurements"]
            }
            windows["pp2048"] = {"foreign_max_proc": [120.0, 9, "x"]}
            rec["diagnostics"] = {
                "foreign_max_proc": [120.0, 9, "CrashPlanService"],
                "measurements": windows,
            }
            pp = rec["result"]["measurements"]["pp2048"]
            pp["tps_median"] *= slow
            pp["seconds"] = [t / slow for t in pp["seconds"]]
            return rec

        def effect(over: dict) -> list:
            out = _run_dir(self, "llama31-8b-gguf", 3, **over)
            summary = reduction.reduce(out, out / "report")
            self.markdown = summary["markdown"]
            return summary["numbers"]["foreign_effect"]["llama31-8b-gguf"]

        # One busy round, as fast: compared with the two quiet rounds' range, not flagged;
        # the unit-wide maximum alone does not make the other measurements busy.
        got = effect({"time-r3c-stock": busy})
        self.assertEqual(
            [(e["engine"], e["label"], e["flagged"]) for e in got],
            [("stock", "pp2048", False)],
        )
        self.assertIn("none of 1 differs by more than that range.", self.markdown)
        # One busy round, at half speed: flagged against the quiet rounds' range (0).
        got = effect({"time-r3c-stock": lambda r: busy(r, 0.5)})
        self.assertEqual([e["flagged"] for e in got], [True])
        self.assertIn(
            "Llama-3.1-8B Q4_K_M stock Transformers pp2048: 500.0 vs 1000.0 tok/s (range 0.0) "
            "differ by more than that range.",
            self.markdown,
        )
        # Two busy rounds at half speed, one quiet: measured against the busy rounds' range.
        got = effect(
            {
                "time-r2a-stock": lambda r: busy(r, 0.5),
                "time-r3c-stock": lambda r: busy(r, 0.5),
            }
        )
        self.assertEqual([(e["range"], e["flagged"]) for e in got], [(0.0, True)])
        # A measurement without spans counts by the whole unit's peak, as the spoil rule
        # judges it.
        unit = {
            "diagnostics": {"foreign_max_proc": [120.0, 9, "x"], "measurements": {}}
        }
        self.assertEqual(reduction.peak(unit, "pp2048"), 120.0)
        self.assertEqual(reduction.peak({}, "pp2048"), 0.0)
        # One round on each side (2 rounds): no range, never flagged, counted apart.
        out = _run_dir(
            self, "llama31-8b-gguf", 2, **{"time-r2a-stock": lambda r: busy(r, 0.5)}
        )
        summary = reduction.reduce(out, out / "report")
        got = summary["numbers"]["foreign_effect"]["llama31-8b-gguf"]
        self.assertEqual([(e["range"], e["flagged"]) for e in got], [(None, False)])
        self.assertIn(
            "none of 0 differs by more than that range; 1 with one round on each side have no "
            "range.",
            summary["markdown"],
        )

    def test_rows_wait_for_the_check(self) -> None:
        # The checks run after the timing: a checkpoint's rows count once its check passed.
        out = _run_dir(self, "llama31-8b-gguf", 3)
        (out / "llama31-8b-gguf" / "check-helion.json").unlink()
        rows = reduction.reduce(out, out / "report")["numbers"]["rows"]
        self.assertEqual({r["status"] for r in rows}, {"no check run"})
        self.assertAlmostEqual(rows[8]["speedup"], 1.1)

    def test_timing_gates(self) -> None:
        # A stock unit whose first cooldown gave up has no kernel report: it is spoiled, not
        # a kernel failure; a Helion timing run whose untimed prefill fed a linear past the
        # limit fails.
        def stopped(rec: dict) -> dict:
            rec["spoiled"] = True
            rec["result"]["stock"] = None
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 4, **{"time-r4a-helion": stopped})
        row = reduction.reduce(out, out / "report")["numbers"]["rows"][0]
        self.assertEqual((row["status"], row["rounds"]), ("ok", 3))
        out = _run_dir(self, "llama31-8b-gguf", 4, **{"time-r4b-stock": stopped})
        row = reduction.reduce(out, out / "report")["numbers"]["rows"][0]
        self.assertEqual((row["status"], row["rounds"]), ("ok", 3))

        def hot_input(rec: dict) -> dict:
            rec["result"]["linear_inputs"] = {
                "max": 4e4,
                "module": "model.layers.3.mlp.down_proj",
                "limit": 3e4,
                "float16": True,
                "finite": True,
            }
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 3, **{"time-r1a-helion": hot_input})
        row = reduction.reduce(out, out / "report")["numbers"]["rows"][0]
        self.assertIn(
            "a linear's input reached 4e+04 in the untimed prefill", row["status"]
        )

    def test_a_run_from_before_abba_is_refused(self) -> None:
        out = _run_dir(self, "llama31-8b-gguf", 5)
        (out / "llama31-8b-gguf" / "time-r1-helion.json").write_text("{}")
        row = reduction.reduce(out, out / "report")["numbers"]["rows"][0]
        self.assertIn("from before rounds over stock Transformers", row["status"])

        # An ABBA run against the engine alone (no stock kernels in its settings, a check from
        # before the verify part): refused before its check, its units not read.
        def abba_check(rec: dict) -> dict:
            rec["result"]["deep"] = rec["result"].pop("verify")
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 3, **{"check-helion": abba_check})
        settings = json.loads((out / "settings.json").read_text())
        del settings["stock_kernels"]
        campaign.write_json(out / "settings.json", settings)
        (out / "llama31-8b-gguf" / "time-r1d-helion.json").write_text("{}")
        summary = reduction.reduce(out, out / "report")
        row = summary["numbers"]["rows"][0]
        self.assertIn("from before rounds over stock Transformers", row["status"])
        self.assertEqual(row["rounds"], 0)
        self.assertEqual(summary["numbers"]["units"]["llama31-8b-gguf"], [])

    def test_merged(self) -> None:
        # An engine's round: the geometric mean of its units' medians, and the units' own.
        a = {
            "measurements": {
                "pp512": {"tps_median": 1000.0, "ms_median": 512.0, "tokens": 512}
            }
        }
        b = {
            "measurements": {
                "pp512": {"tps_median": 4000.0, "ms_median": 128.0, "tokens": 512}
            }
        }
        got = reduction.merged([a, b])["pp512"]
        self.assertAlmostEqual(got["tps"], 2000.0)
        self.assertAlmostEqual(got["ms"], 256.0)
        self.assertEqual((got["tokens"], got["units"]), (512, [1000.0, 4000.0]))
        # Prefill takes each unit's first timed repetition, not its median.
        pp = {
            "measurements": {
                "pp2048": {
                    "tps_median": 512.0,
                    "ms_median": 4000.0,
                    "tokens": 2048,
                    "seconds": [2.048, 4.0, 4.1],
                }
            }
        }
        got = reduction.merged([pp])["pp2048"]
        self.assertAlmostEqual(got["tps"], 1000.0)
        self.assertAlmostEqual(got["ms"], 2048.0)

    def test_mlx_definition(self) -> None:
        # mlx-lm's definition is checked with its model cast to float32: a bfloat16 checkpoint
        # leaves both engines near 4e-4 from dense fp32 on both paths, which is precision.
        def bfloat16(rec: dict) -> dict:
            r = rec["result"]
            r["dtype"] = "torch.bfloat16"
            for path in engines.PATHS:
                r["paths"][path]["helion_vs_dense"]["kl_mean"] = 4.9e-4
                r["paths"][path]["reference_vs_dense"]["kl_mean"] = 4.3e-4
            r["reference_stepped"] = None
            r["reference_float32_vs_dense"] = {
                "top1": 1.0,
                "kl_mean": 1.5e-6,
                "kl_max": 2e-4,
                "kl_mean_all": 1.5e-6,
                "kl_max_all": 2e-4,
                "outside_mean": 6e-9,
                "outside_max": 2e-7,
                "invalid": 0,
            }
            return rec

        out = _run_dir(self, "qwen35-27b-mlx4", 5, **{"check-helion": bfloat16})
        summary = reduction.reduce(out, out / "report")
        self.assertEqual(summary["numbers"]["rows"][0]["status"], "ok")
        gate, _, mlx, _ = summary["check_notes"]
        self.assertIn(
            "Qwen3.5-27B 4-bit (mlx-lm, with its model in float32, one token per step) "
            "1.5e-06.",
            gate,
        )
        self.assertIn("(Qwen3.5-27B 4-bit: bfloat16)", mlx)
        self.assertIn(
            "Both engines compute Qwen3.5-27B 4-bit in bfloat16 (7 stored mantissa bits to "
            "float16's 10), so both sit further from dense fp32 there: prefill-path KL "
            "4.9e-04 (Transformers + Helion) and 4.3e-04 (mlx-lm).",
            mlx,
        )

        def other_definition(rec: dict) -> dict:
            rec = bfloat16(rec)
            rec["result"]["reference_float32_vs_dense"]["kl_mean_all"] = 3e-4
            return rec

        out = _run_dir(self, "qwen35-27b-mlx4", 5, **{"check-helion": other_definition})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(
            status,
            "model definition differs from mlx-lm (its KL to dense fp32 with its model in "
            "float32, one token per step 0.0003, gate 1e-04; probability outside the tokens "
            "both resolve 6e-09, gate 1e-04)",
        )

    def test_checks_from_before_the_two_paths_fail(self) -> None:
        # A check record of the one-path format: its comparisons are not gated on, so the
        # rows fail instead of passing unchecked.
        def one_path(rec: dict) -> dict:
            r = rec["result"]
            r["helion_vs_reference_top1"] = r["paths"]["decode"][
                "helion_vs_reference_top1"
            ]
            del r["paths"], r["reference_stepped"]
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"check-helion": one_path})
        summary = reduction.reduce(out, out / "report")
        status = (
            "the check recorded no comparison on both paths (a run from before them)"
        )
        self.assertEqual(summary["numbers"]["rows"][0]["status"], status)
        self.assertEqual(
            summary["numbers"]["checks"]["llama31-8b-gguf"]["status"], status
        )

        # Probability moved beyond the window, which the KL cannot see, fails the definition.
        def moved(rec: dict) -> dict:
            rec["result"]["paths"]["decode"]["reference_vs_dense"]["outside_mean"] = 0.4
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"check-helion": moved})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertIn(
            "probability outside the tokens both resolve 0.4, gate 1e-04", status
        )

        # Every position of the verify part invalid: no KL; the summary still renders.
        def all_invalid(rec: dict) -> dict:
            rec["result"]["verify"]["helion_vs_dense"] = {
                "top1": 0.0,
                "kl_mean": None,
                "kl_max": None,
                "invalid": 20,
            }
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"check-helion": all_invalid})
        summary = reduction.reduce(out, out / "report")
        self.assertIn("(the verify part: 20)", summary["numbers"]["rows"][0]["status"])
        self.assertIn(
            "| verify 1, 4, 16 after 1024 | – / – | 0.0% |", summary["markdown"]
        )

        # A stepped run with a log probability that is not finite fails.
        def unstated(rec: dict) -> dict:
            rec["result"]["reference_stepped"]["max_abs_diff"] = None
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"check-helion": unstated})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertIn("a log probability that is not finite", status)

        # One invalid position (a NaN in Helion's decode) fails the check whatever the top-1.
        def nan_row(rec: dict) -> dict:
            rec["result"]["verify"]["helion_vs_dense"]["invalid"] = 1
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"check-helion": nan_row})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(
            status,
            "the check found positions with a NaN, an infinity or no tokens in common, or "
            "recorded none (the verify part: 1)",
        )

    def test_precision_note_names_the_chip(self) -> None:
        # llama.cpp's matrix kernels: half-staged activations on M1-M4, matmul2d with relaxed
        # precision on the M5; no llama.cpp sentence without a GGUF checkpoint.
        out = _run_dir(self, "llama31-8b-gguf", 5)
        checks = [
            reduction.reduce(out, out / "report")["numbers"]["checks"][
                "llama31-8b-gguf"
            ]
        ]
        hub = {"hub": pins.HUB}
        m5 = reduction.check_notes(checks, {**hub, "chip": "Apple M5 Max"})[-1]
        self.assertIn(
            "(Apple M5 Max): llama.cpp's matrix kernels pass activations to matmul2d",
            m5,
        )
        commit = pins.HUB["commit"][:9]
        self.assertIn(
            f"default of the pinned hub ({commit}: GGUF linears take float16 activations "
            "past 16 rows).",
            m5,
        )
        off = {
            "hub": {**pins.HUB, "gguf_float16_activations": False},
            "chip": "Apple M5 Max",
        }
        self.assertIn(
            f"({commit}: GGUF linears take float32 operands).",
            reduction.check_notes(checks, off)[-1],
        )
        unstated = {
            k: v for k, v in pins.HUB.items() if k != "gguf_float16_activations"
        }
        self.assertIn(
            f"default of the pinned hub ({commit}).",
            reduction.check_notes(checks, {"hub": unstated, "chip": "Apple M5 Max"})[
                -1
            ],
        )
        m4 = reduction.check_notes(checks, {**hub, "chip": "Apple M4 Max"})[-1]
        self.assertIn(
            "(Apple M4 Max): llama.cpp's matrix kernels stage activations as half;", m4
        )
        mlx = [{**checks[0], "reference": "mlxlm"}]
        self.assertNotIn(
            "llama.cpp", reduction.check_notes(mlx, {**hub, "chip": "Apple M5 Max"})[-1]
        )

    def test_estimator_note(self) -> None:
        # The float32 comparisons' window KL against their KL over every token: the largest
        # difference, and both values of a pair past the tolerance.
        def kl(mean: float, every: float | None = None) -> dict:
            d = {"top1": 1.0, "kl_mean": mean, "kl_max": mean}
            return d if every is None else {**d, "kl_mean_all": every}

        check = {
            "model": "Llama",
            "paths": {
                "prefill": {
                    "helion_vs_dense": kl(1e-6, 1e-6 + 2e-9),
                    "reference_vs_dense": kl(2e-4),
                },
                "decode": {
                    "helion_vs_dense": kl(9e-7, 9.5e-7),
                    "reference_vs_dense": None,
                },
            },
            # Every position invalid, or some: left out.
            "short": {
                "helion_vs_dense": {"top1": 0.0, "kl_mean": None, "kl_mean_all": None}
            },
            "reference_float32_vs_dense": {**kl(1e-6, 1e-3), "invalid": 1},
            "verify": {"helion_vs_dense": kl(1e-7, 1e-7)},
        }
        note = reduction.estimator_note([check])
        self.assertIn("on the 3 comparisons of two float32 distributions", note)
        self.assertIn("by at most 5.0e-08", note)
        self.assertIn(
            "past 1e-08: Llama, decode path, helion_vs_dense: 9.000e-07 (window) / "
            "9.500e-07 (every token).",
            note,
        )
        self.assertNotIn("prefill path, helion_vs_dense:", note)

    def test_failures(self) -> None:
        def tuned(rec: dict) -> dict:
            rec["result"]["tuned"] = {"x.json": ["k"]}
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"time-r2c-helion": tuned})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(
            status,
            "round 2: Transformers + Helion: tuned 1 kernel shapes during timing",
        )

        def tuned_before(rec: dict) -> dict:
            # An earlier, spoiled attempt tuned; this one found the configs cached.
            rec["previous"] = {"attempt": 0, "tuned": {"x.json": ["k"]}}
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"time-r1a-helion": tuned_before})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(
            status,
            "round 1: Transformers + Helion: tuned 1 kernel shapes during timing",
        )

        def searched(rec: dict) -> dict:
            # A cache miss whose search raised: no key, the defaults ran.
            rec["result"]["tune_calls"] = [{"kernel": "attention", "failed": True}]
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"time-r2c-helion": searched})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(
            status,
            "round 2: Transformers + Helion: started 1 autotunes during timing (1 failed)",
        )

        def unlogged(rec: dict) -> dict:
            # A record from before tune_calls: its log tells (none here, so no count).
            del rec["result"]["tune_calls"]
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"time-r2c-helion": unlogged})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(
            status,
            "round 2: Transformers + Helion: no record of the hub's autotunes during "
            "timing (no log)",
        )
        u = {"checkpoint": "llama31-8b-gguf", "phase": "time", "engine": "helion"}
        log = campaign.unit_path(out, {**u, "round": 2, "slot": 2}).with_suffix(".log")
        log.write_text(
            "[helion-hub] autotuned rope at quick in 1.2s: {}\n"
            "[helion-hub] autotune of attention (k) failed: RuntimeError: x\n"
        )
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(
            status,
            "round 2: Transformers + Helion: started 2 autotunes during timing (1 failed)",
        )
        log.write_text("[helion-hub] seed {} of rope: not normalized\n")
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(status, "ok")

        def crashed(rec: dict) -> dict:
            # Crashed in every attempt, the last one also outside the gates.
            return {**rec, "rc": 1, "result": None, "spoiled": True}

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"time-r3a-llamacpp": crashed})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(status, "round 3: llama.cpp: time run failed (rc 1)")

        def shallow(rec: dict) -> dict:
            rec["result"]["verify"]["helion_vs_dense"]["top1"] = 0.5
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"check-helion": shallow})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertIn("of the verify 1, 4, 16 after 1024 part", status)

        def low(rec: dict) -> dict:
            rec["result"]["paths"]["decode"]["helion_vs_reference_top1"] = 0.9
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"check-helion": low})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(status, "top-1 agreement on the decode path 90.0% < 95%")

        def other_definition(rec: dict) -> dict:
            # Transformers dropped the GGUF's RoPE scaling: llama.cpp departs from dense.
            rec["result"]["paths"]["decode"]["reference_vs_dense"]["kl_mean"] = 1.2e-3
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"check-helion": other_definition})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(
            status,
            "model definition differs from llama.cpp (its KL to dense fp32 on the decode "
            "path 0.0012, gate 1e-04; probability outside the tokens both resolve 4e-07, "
            "gate 1e-04)",
        )

        def unstepped(rec: dict) -> dict:
            rec["result"]["reference_stepped"]["max_abs_diff"] = 0.5
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"check-helion": unstepped})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertIn("llama.cpp's decode path differs from its stepped run", status)

        def large_input(rec: dict) -> dict:
            rec["result"]["linear_inputs"]["max"] = 4.0e4
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"check-helion": large_input})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(
            status,
            "a linear's input reached 4e+04 (model.layers.1.mlp.down_proj) in a call of more "
            "than 16 rows, >= 30000 (float16 activations)",
        )

        # Operands that are not float16 (GGUF linears on a hub that keeps float32, or a
        # bfloat16 model, whose range is float32's): no range limit.
        def not_float16(rec: dict) -> dict:
            rec = large_input(rec)
            rec["result"]["linear_inputs"]["float16"] = False
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"check-helion": not_float16})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(status, "ok")

        # A non-finite input, which made a position invalid too: the status names the module.
        def not_finite(rec: dict) -> dict:
            inputs = rec["result"]["linear_inputs"]
            inputs.update(max=None, finite=False, float16=False)
            rec["result"]["paths"]["prefill"]["helion_vs_dense"]["invalid"] = 1
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"check-helion": not_finite})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(
            status,
            "a linear's input was not finite (model.layers.1.mlp.down_proj) in a call of more "
            "than 16 rows",
        )

        def unhooked(rec: dict) -> dict:
            rec["result"]["linear_inputs"]["seen"] = 224
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"check-helion": unhooked})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertIn(
            "1 of 225 packed linears did not run through their modules", status
        )

        def unrecorded(rec: dict) -> dict:
            del rec["result"]["linear_inputs"]
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"check-helion": unrecorded})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(
            status,
            "the check recorded no linear inputs (unchecked against float16's range)",
        )

        def other_tokens(rec: dict) -> dict:
            rec["result"]["tokens_identical"] = False
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"check-helion": other_tokens})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(status, "the check's engines ran different token ids")

        def failed(rec: dict) -> dict:
            return {**rec, "rc": 1, "result": None}

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"dense-dense": failed})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(status, "the dense run failed")

        def outside(rec: dict) -> dict:
            rec["result"]["stand_in_calls"] = {"mul_mat_vec": 3, "dequantize": 0}
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 5, **{"tune-helion": outside})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertIn("outside Helion's kernels", status)

        def spoiled(rec: dict) -> dict:
            rec["spoiled"] = True
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 3, **{"time-r3a-llamacpp": spoiled})
        row = reduction.reduce(out, out / "report")["numbers"]["rows"][0]
        self.assertEqual((row["status"], row["rounds"]), ("2 clean rounds < 3", 2))


if __name__ == "__main__":
    unittest.main()
