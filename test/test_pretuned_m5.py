"""CPU-only contract checks for the M5 nightly runner (stdlib unittest)."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.metal import thermal
from benchmarks.metal import timing
from pretuned_kernels.m5 import __main__ as suite
from pretuned_kernels.m5 import attention
from pretuned_kernels.m5 import bench
from pretuned_kernels.m5 import history
from pretuned_kernels.m5 import linear
import pytest
import torch

pytestmark = [pytest.mark.cpu_only, pytest.mark.m5]


def row(t: float = 100.0) -> dict:
    return {
        "kernel": "linear_o",
        "case": "test",
        "helion_us": t,
        "base_us": 90.0,
        "samples_us": [t] * 7,
        "base_samples_us": [90.0] * 7,
        "rel_error": 0.001,
        "tol": 0.01,
    }


class Standalone(unittest.TestCase):
    def test_standalone_imports(self) -> None:
        # Enforce the dependency boundary even when CI has extra packages.
        allowed = sys.stdlib_module_names | {
            "benchmarks",
            "helion",
            "packaging",
            "torch",
        }
        for source in Path(attention.__file__).parent.glob("*.py"):
            for node in ast.walk(ast.parse(source.read_text())):
                if isinstance(node, ast.Import):
                    modules = [item.name for item in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    modules = [node.module or ""]
                else:
                    continue
                for name in modules:
                    self.assertIn(name.split(".")[0], allowed, source.name)

    def test_kernel_digest_covers_local_kernels_and_recipes_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            entry = Path(directory) / "__main__.py"
            with patch.object(suite, "__file__", str(entry)):
                digest = suite.kernel_source_sha()
                for name in (
                    "attention.py",
                    "attention_configs.py",
                    "attention_kernels.py",
                    "linear.py",
                    "linear_kernels.py",
                ):
                    path = entry.with_name(name)
                    path.write_text("first")
                    self.assertNotEqual(suite.kernel_source_sha(), digest)
                    first = suite.kernel_source_sha()
                    path.write_text("second")
                    digest = suite.kernel_source_sha()
                    self.assertNotEqual(digest, first)
                entry.write_text("new timer settings")
                self.assertEqual(suite.kernel_source_sha(), digest)

    def test_protocol_includes_measurement_call(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            entry = Path(directory) / "__main__.py"
            entry.write_text("bench.measure(case)\n")
            with patch.object(suite, "__file__", str(entry)):
                original = suite.protocol()
                entry.write_text("bench.measure(case, rotate=1)\n")
                self.assertNotEqual(suite.protocol(), original)

    def test_matrix(self) -> None:
        cases = [*attention.cases(), *linear.cases()]
        bench.verify_inventory(cases)
        with self.assertRaises(ValueError):
            bench.verify_inventory(cases[:-1])
        with self.assertRaises(ValueError):
            bench.verify_inventory([*cases[:-1], cases[-2]])
        for bad in [None, "Apple M4 Max", "Apple M5 Pro"]:
            with (
                patch.object(
                    torch.backends.mps, "is_available", return_value=bool(bad)
                ),
                patch.object(
                    torch.backends.mps, "get_name", return_value=bad, create=True
                ),
                self.assertRaises(RuntimeError),
            ):
                bench.check_device()

    def test_gpu_timestamps_required(self) -> None:
        with (
            patch.object(torch, "__version__", "2.15.0.dev20260101"),
            self.assertRaisesRegex(RuntimeError, "GPU timestamps"),
        ):
            bench.check_device()

    def test_centered_recipes(self) -> None:
        centered = [c for c in linear.cases() if c["make"].args[0] in (12, 24, 32, 48)]
        self.assertEqual(len(centered), 20)
        self.assertEqual(linear.CENTERED_QUANT, {"block_sizes": [2], "num_warps": 8})
        for c in centered:
            m, _, _, config, _ = c["make"].args
            self.assertEqual(config["metal_matmul"], "mpp")
            self.assertTrue(config["metal_flat_threadgroup"])
            self.assertEqual(config["metal_mpp_stage_buffers"], 2)
            self.assertEqual(config["metal_mpp_stage_nibbles"], 3)
            if m == 48 and c["kernel"] == "linear_down":
                self.assertEqual(
                    (config["block_sizes"], config["num_warps"]), ([32, 32], 2)
                )

    def test_pinned_attention(self) -> None:
        self.assertEqual(attention.cfg.SCALE, 1.0 / math.sqrt(128))
        cases = {
            c["case"]: c["chain"]
            for c in attention.cases()
            if c["kernel"] == "attention_bf16_swa"
        }
        for t in (2, 3, 4, 5, 6, 8):
            self.assertEqual(cases[f"t{t}_kv2048"], "B11")
        self.assertNotIn("t1_kv2048", cases)
        self.assertEqual(cases["t1_kv4096"], "B12")
        self.assertEqual(cases["t2_kv1024"], "B15")
        self.assertEqual(attention.cfg.RING_MAX_START, 2**31 - 513)

    def test_mask_matches_logical_positions(self) -> None:
        # Independent oracle: enumerate the logical interval, then wrap every position.
        for window in (0, 2048):
            for live in (512, 2048, 2560, 8192, 131072):
                mask = attention.mask_for(3, live, window, "cpu")
                for i, pos in enumerate(range(live - 3, live)):
                    slots = 2559 if window else live
                    first = max(0, pos + 1 - window) if window else 0
                    visible = {p % slots for p in range(first, pos + 1)}
                    self.assertEqual(set(mask[i].nonzero().flatten().tolist()), visible)

    def test_nibble_order_and_groups(self) -> None:
        words = torch.tensor([0x76543210, -0x1234568] * 8, dtype=torch.int32).view(
            1, 1, 16
        )
        params = torch.tensor([1, 0, 2, -1, 3, -2, 4, -3], dtype=torch.float16).view(
            1, 1, 8
        )
        result = attention.unpack(words, params).flatten().tolist()
        self.assertEqual(
            result, [(i % 16 - i // 32) * (1 + i // 32) for i in range(128)]
        )

    def test_corrupted_outputs(self) -> None:
        x = torch.ones(100000)
        for y in [x[:2], x.half(), x * float("nan"), x * math.inf, x * 1.02]:
            with self.assertRaises(bench.Incorrect):
                bench.compare(x, y, 0.01)
        single = x.clone()
        single[-1] = 0
        with self.assertRaises(bench.Incorrect):
            bench.compare(single, x, 0.01)
        self.assertEqual(bench.compare(x, x, 0.01), (0, 0))


class Stability(unittest.TestCase):
    def test_cooldown_is_bounded(self) -> None:
        with (
            patch.object(thermal.time, "perf_counter", side_effect=[0, 0, 10, 12]),
            patch.object(thermal.time, "sleep") as sleep,
        ):
            self.assertEqual(
                thermal.wait_for_nominal(lambda: "fair", 12, 10), (12, False)
            )
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [10, 2])
        with (
            patch.object(thermal, "wait_for_nominal", return_value=(240, False)),
            self.assertRaises(thermal.Unstable),
        ):
            thermal.cool_down()

    def test_discard_hot_pair_and_prime_both_sides(self) -> None:
        def sample(bank, side, loops):
            return timing.Batch(0.1 * (side + 1), 0.01, "mps_events")

        with (
            patch.object(
                thermal, "state", side_effect=["nominal", "fair"] + ["nominal"] * 4
            ),
            patch.object(thermal, "cool_down", return_value=3.0),
            patch.object(bench, "_sample", side_effect=sample) as draw,
        ):
            samples, enqueue, retries, waited = bench._measure_pairs([], [2, 3], 2)
        self.assertEqual((retries, waited), (1, 3.0))
        self.assertEqual(samples, [[100.0] * 2, [200.0] * 2])
        self.assertEqual(enqueue, [[10.0] * 2, [10.0] * 2])
        self.assertEqual(
            [c.args[1:] for c in draw.call_args_list],
            [(0, 2), (1, 3), (0, 1), (1, 1), (0, 2), (1, 3), (1, 3), (0, 2)],
        )

    def test_unstable_reference_never_rescales_helion(self) -> None:
        old = {history.identity(row()): row()}
        shifted = {**row(130), "base_us": 180.0, "base_samples_us": [180.0] * 7}
        checks = history.stability([shifted], old)
        self.assertEqual(checks["reference_drift"], 1.0)
        self.assertEqual(shifted["helion_us"], 130.0)
        self.assertEqual(history.noise_floor([1, 100, 100, 100, 100, 100, 999]), 0)
        noisy = {**row(), "samples_us": [90, 90, 99, 100, 101, 110, 110]}
        self.assertGreater(
            history.stability([noisy], {})["helion_noise"], history.LIMIT
        )
        # The 10% trigger still fires. A 15% change within this noise floor
        # must not silently pass, or be called a confirmed regression.
        result = history.gate(
            row(115), {history.identity(noisy): noisy}, lambda: row(115)
        )
        self.assertEqual(result["verdict"], "inconclusive")

    def test_stability_uses_the_recovered_pair(self) -> None:
        old = {history.identity(row()): row()}
        repeat = {**row(), "base_us": 180.0, "base_samples_us": [180.0] * 7}
        recovered = history.gate(row(150), old, lambda: repeat)
        self.assertEqual(recovered["verdict"], "recovered")
        self.assertEqual(history.stability([recovered], old)["reference_drift"], 1.0)
        self.assertEqual(recovered["base_us"], 90.0)

    def test_protocol_pins_shared_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for module in (timing, thermal):
                source = Path(directory) / Path(module.__file__).name
                source.write_text("x = 1\n")
                with patch.object(module, "__file__", str(source)):
                    original = suite.protocol()
                    source.write_text("x = 2\n")
                    self.assertNotEqual(suite.protocol(), original)


class Regression(unittest.TestCase):
    def test_first_night_and_no_retest(self) -> None:
        old = {history.identity(row()): row()}
        self.assertEqual(history.gate(row(), {}, self.fail)["verdict"], "baseline")
        self.assertEqual(history.gate(row(109), old, self.fail)["verdict"], "pass")
        # Losing to PyTorch is not a compiler regression.
        self.assertEqual(history.gate(row(100), old, self.fail)["verdict"], "pass")

    def test_confirmation(self) -> None:
        old = {history.identity(row()): row()}
        bad = history.gate(row(125), old, lambda: row(122))
        self.assertEqual(history.status([bad], [], 1), "regression")
        self.assertEqual(bad["change_pct"], 25)
        retry = history.gate(row(123), old, lambda: row(99))
        self.assertEqual(retry["verdict"], "recovered")
        self.assertEqual(history.status([retry], [], 1), "pass")
        noisy = row(121)
        noisy["samples_us"][:3] = [90] * 3
        verdict = history.gate(noisy, old, lambda: row(123))
        self.assertEqual(verdict["verdict"], "inconclusive")
        self.assertEqual(history.status([verdict], [], 1), "error")
        self.assertEqual(history.status([bad], [], 2), "error")
        self.assertEqual(history.status([bad], ["numerics"], 1), "error")

    def test_bad_measurement(self) -> None:
        for invalid in (
            row(0),
            row(math.nan),
            row(math.inf),
            {**row(), "rel_error": 0.02},
            {**row(), "samples_us": []},
        ):
            with self.assertRaises(ValueError):
                history.gate(invalid, {}, self.fail)

    def test_incompatible_history(self) -> None:
        good = {
            "schema": 2,
            "device": "Apple M5 Max",
            "cores": 40,
            "macos": "a",
            "torch": "b",
            "protocol": "c",
            "status": "baseline",
            "rows": [history.gate(row(), {}, self.fail)],
            "errors": [],
            "helion_sha": "0" * 40,
            "date": "2026-12-01T00:00:00Z",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.json"
            history.write_json(path, good)
            self.assertEqual(json.loads(path.read_text()), good)
            old = history.load_baseline(path, good.copy(), [row()])
            self.assertEqual(len(old), 1)
            clean = history.gate(row(100), old, self.fail)
            history.write_json(path, {**good, "status": "pass", "rows": [clean]})
            self.assertEqual(len(history.load_baseline(path, good.copy(), [row()])), 1)
            recovered = history.gate(row(150), old, lambda: row(100))
            self.assertEqual(history.status([recovered], [], 1), "pass")
            for change in (
                {"status": "pass", "rows": [recovered]},
                {"protocol": "d"},
                {"rows": []},
                {"rows": [row(), row()]},
                {"cores": 32},
                {"status": "regression"},
                {"errors": [1]},
                {"torch": "old"},
            ):
                history.write_json(path, {**good, **change})
                with self.assertRaises(ValueError):
                    history.load_baseline(path, good.copy(), [row()])


if __name__ == "__main__":
    unittest.main()
