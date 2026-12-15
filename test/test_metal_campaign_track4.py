"""Track 4 of the Metal campaign (``benchmarks/metal/campaign/track4``): its plan, the
parsing of llama.cpp's outputs, the correctness check's chunking and comparisons, and the
reduction."""

from __future__ import annotations

from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.metal.campaign.track4 import campaign
from benchmarks.metal.campaign.track4 import engines
from benchmarks.metal.campaign.track4 import pins
from benchmarks.metal.campaign.track4 import reduction
import pytest

pytestmark = pytest.mark.cpu_only


def _tmpdir(test: unittest.TestCase) -> Path:
    path = Path(tempfile.mkdtemp())
    test.addCleanup(shutil.rmtree, path, ignore_errors=True)
    return path


class TestPlan(unittest.TestCase):
    def test_units_and_alternating_rounds(self) -> None:
        units = campaign.plan(["llama31-8b-gguf", "llama31-8b-mlx4"], 3)
        first = [
            campaign.unit_name(u) for u in units if u["checkpoint"] == "llama31-8b-gguf"
        ]
        self.assertEqual(
            first,
            [
                "tune-helion",
                "reference-llamacpp",
                "dense-dense",
                "check-helion",
                "time-r1-helion",
                "time-r1-llamacpp",
                "time-r2-llamacpp",
                "time-r2-helion",
                "time-r3-helion",
                "time-r3-llamacpp",
            ],
        )
        mlx = {u["engine"] for u in units if u["checkpoint"] == "llama31-8b-mlx4"}
        self.assertEqual(mlx, {"helion", "mlxlm", "dense"})

    def test_left_over_reruns_units_a_check_needs(self) -> None:
        # A passed check deleted the files it compared; once its record is removed, the
        # reference and dense units that wrote them are left over again.
        out = _tmpdir(self)
        units = campaign.plan(["llama31-8b-gguf"], 1)
        for u in units:
            rec = {"rc": 0, "spoiled": False}
            if u["phase"] in ("reference", "dense"):
                path = campaign.unit_path(out, u).with_suffix(".engine.json")
                files = {"logprobs": str(out / f"{u['phase']}.npy")}
                if u["phase"] == "dense":
                    files["deep"] = {"logprobs": str(out / "deep.npy")}
                campaign.write_json(path, files)
            campaign.write_json(campaign.unit_path(out, u), rec)
        self.assertEqual(campaign.left_over(out, units), [])
        check = next(u for u in units if u["phase"] == "check")
        campaign.unit_path(out, check).unlink()
        self.assertEqual(
            [campaign.unit_name(u) for u in campaign.left_over(out, units)],
            ["reference-llamacpp", "dense-dense", "check-helion"],
        )
        for name in ("reference.npy", "dense.npy", "deep.npy"):
            (out / name).write_bytes(b"")
        self.assertEqual(campaign.left_over(out, units), [check])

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
        self.assertFalse(campaign.spoiled(clear, quiet))
        # A gate that gave up, a flag, a failed reading, a hot end.
        hot = {**clear, "thermal": {"nominal": False}}
        self.assertTrue(campaign.spoiled(hot, quiet))
        self.assertTrue(campaign.spoiled(clear, {**quiet, "foreign": {"flag": True}}))
        self.assertTrue(campaign.spoiled(clear, {**quiet, "foreign": {"error": "ps"}}))
        self.assertTrue(campaign.spoiled(clear, {**quiet, "thermal": "fair"}))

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


class TestLlamaCpp(unittest.TestCase):
    def test_labels(self) -> None:
        row = {"n_prompt": 512, "n_gen": 0, "n_depth": 0}
        self.assertEqual(engines.test_label(row), "pp512")
        self.assertEqual(
            engines.test_label({"n_prompt": 0, "n_gen": 128, "n_depth": 4096}),
            "tg128@4096",
        )
        with self.assertRaises(ValueError):
            engines.test_label({"n_prompt": 512, "n_gen": 128, "n_depth": 0})
        labels = {m["label"] for m in pins.MEASUREMENTS}
        self.assertEqual(labels, {"pp512", "pp2048", "tg128", "tg128@4096"})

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
        lp = engines.kld_logprobs(flat, n_vocab)
        self.assertEqual(lp.shape, (n_chunk * n_rows, n_vocab))
        np.testing.assert_allclose(lp[0], [0.1 * 65535 - 16.0] + [-16.0] * 4, rtol=1e-6)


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

    def test_renormalized(self) -> None:
        import numpy as np

        lp = np.log(np.array([[0.5, 0.25, 0.25]]))
        # All ids kept: as it is (a stored floor must not become mass); ids dropped: the rest
        # renormalized.
        np.testing.assert_allclose(engines.renormalized(lp, 3), lp)
        np.testing.assert_allclose(
            np.exp(engines.renormalized(lp, 2)), [[2 / 3, 1 / 3]], rtol=1e-12
        )

    def test_unpack_affine(self) -> None:
        # mlx's layout: eight 4-bit codes per uint32, the first in the low bits; one scale
        # and bias per group of 64 inputs.
        import torch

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


def _measurements(scale: float, own: float) -> dict[str, dict[str, float]]:
    """A timing record's measurements: prefill at ``scale`` x 1000 tok/s, decode synced at
    ``scale`` x 80 and in the engine's own loop ``own`` times that."""
    out = {}
    for m in pins.MEASUREMENTS:
        if m["phase"] == "prefill":
            out[m["label"]] = {
                "tps_median": scale * 1000.0,
                "ms_median": 1.0,
                "tokens": 512,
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
    """A finished Track 4 directory for one checkpoint: Helion 1.1x (prefill) in every round
    but round 2 (1.3x), unless ``over`` changes a unit."""
    out = _tmpdir(test)
    campaign.write_json(
        out / "settings.json",
        {
            "request": {
                "helion_head": "f" * 40,
                "checkpoints": [name],
                "rounds": rounds,
                "reps": 3,
            },
            "checkpoints": {},
            "llama_cpp": pins.LLAMA_CPP,
            "hub": pins.HUB,
            "versions": pins.VERSIONS,
            "text": pins.TEXT,
        },
    )
    ok_helion = {
        "linears": {"problem": None},
        "stand_in_calls": {"mul_mat_vec": 0, "dequantize": 0},
        "tuned": {},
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
                "helion_vs_reference_top1": 0.985,
                "helion_vs_dense": {"top1": 0.99, "kl_mean": 0.01, "kl_max": 0.5},
                "reference_vs_dense": {"top1": 0.98, "kl_mean": 0.02, "kl_max": 0.7},
                "short": {
                    "depth": 1,
                    "steps": 128,
                    "tokens_identical": True,
                    "helion_vs_dense": {"top1": 1.0, "kl_mean": 0.002, "kl_max": 0.02},
                },
                "deep": {
                    "depth": 4096,
                    "steps": 64,
                    "tokens_identical": True,
                    "helion_vs_dense": {"top1": 1.0, "kl_mean": 0.001, "kl_max": 0.01},
                },
            }
        elif u["engine"] == "helion":
            # Its own loop (generate) 5 % faster than synced steps.
            scale = 1.3 if u["round"] == 2 else 1.1
            rec["result"] = {**ok_helion, "measurements": _measurements(scale, 1.05)}
        else:
            rec["result"] = {"measurements": _measurements(1.0, 1.0)}
        key = campaign.unit_name(u)
        if key in over:
            rec = over[key](rec)  # type: ignore[operator]
        campaign.write_json(campaign.unit_path(out, u), rec)
    return out


class TestReduction(unittest.TestCase):
    def test_rows(self) -> None:
        out = _run_dir(self, "llama31-8b-gguf", 3)
        summary = reduction.reduce(out, out / "report")
        rows = summary["numbers"]["rows"]
        self.assertEqual(
            [r["label"] for r in rows], ["pp512", "pp2048", "tg128", "tg128@4096"]
        )
        r = rows[0]
        self.assertEqual(
            (r["panel"], r["system"], r["status"], r["rounds"]),
            ("gguf", "helion", "ok", 3),
        )
        self.assertAlmostEqual(r["speedup"], 1.1)
        self.assertAlmostEqual(r["speedup_range"][1], 1.3)
        self.assertIsNone(r["system_mode"])
        # Decode: each engine in its faster mode (llama-bench's one loop ties: synced).
        tg = rows[2]
        self.assertEqual(
            (tg["system_mode"], tg["baseline_mode"]), ("own loop", "synced")
        )
        self.assertAlmostEqual(tg["speedup"], 1.1 * 1.05)
        self.assertAlmostEqual(tg["modes"]["helion"]["synced"], 88.0)
        self.assertAlmostEqual(tg["system_ms"], 1e3 / (1.1 * 80 * 1.05))
        self.assertEqual(summary["stock_absent"], reduction.STOCK_ABSENT)
        self.assertEqual(summary["decode_rule"], reduction.DECODE_RULE)
        self.assertEqual(summary["numbers"]["tuning"]["llama31-8b-gguf"]["keys"], 2)
        check = summary["numbers"]["checks"]["llama31-8b-gguf"]
        self.assertEqual(
            (check["panel"], check["engine"], check["n_ctx"], check["positions"]),
            ("gguf", "llama.cpp", 512, 1020),
        )
        self.assertEqual(check["helion_vs_dense"]["kl_mean"], 0.01)
        self.assertEqual(check["deep"]["helion_vs_dense"]["top1"], 1.0)
        self.assertTrue((out / "report" / "t4_cells.csv").exists())
        self.assertIn("| Llama-3.1-8B Q4_K_M | pp512 |", summary["markdown"])

    def test_failures(self) -> None:
        def tuned(rec: dict) -> dict:
            rec["result"]["tuned"] = {"x.json": ["k"]}
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 3, **{"time-r2-helion": tuned})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(status, "round 2: tuned 1 kernel shapes during timing")

        def tuned_before(rec: dict) -> dict:
            # An earlier, spoiled attempt tuned; this one found the configs cached.
            rec["previous"] = {"attempt": 0, "tuned": {"x.json": ["k"]}}
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 3, **{"time-r1-helion": tuned_before})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(status, "round 1: tuned 1 kernel shapes during timing")

        def crashed(rec: dict) -> dict:
            # Crashed in every attempt, the last one also outside the gates.
            return {**rec, "rc": 1, "result": None, "spoiled": True}

        out = _run_dir(self, "llama31-8b-gguf", 4, **{"time-r3-llamacpp": crashed})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(status, "round 3: the llama.cpp run failed (rc 1)")

        def shallow(rec: dict) -> dict:
            rec["result"]["deep"]["helion_vs_dense"]["top1"] = 0.5
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 3, **{"check-helion": shallow})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertIn("decode after 4096 tokens", status)

        def low(rec: dict) -> dict:
            rec["result"]["helion_vs_reference_top1"] = 0.9
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 3, **{"check-helion": low})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(status, "top-1 agreement 90.0% < 95%")

        def other_tokens(rec: dict) -> dict:
            rec["result"]["tokens_identical"] = False
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 3, **{"check-helion": other_tokens})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(status, "the check's engines ran different token ids")

        def failed(rec: dict) -> dict:
            return {**rec, "rc": 1, "result": None}

        out = _run_dir(self, "llama31-8b-gguf", 3, **{"dense-dense": failed})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertEqual(status, "the dense run failed")

        def outside(rec: dict) -> dict:
            rec["result"]["stand_in_calls"] = {"mul_mat_vec": 3, "dequantize": 0}
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 3, **{"tune-helion": outside})
        status = reduction.reduce(out, out / "report")["numbers"]["rows"][0]["status"]
        self.assertIn("outside Helion's kernels", status)

        def spoiled(rec: dict) -> dict:
            rec["spoiled"] = True
            return rec

        out = _run_dir(self, "llama31-8b-gguf", 3, **{"time-r3-llamacpp": spoiled})
        row = reduction.reduce(out, out / "report")["numbers"]["rows"][0]
        self.assertEqual((row["status"], row["rounds"]), ("2 clean rounds < 3", 2))


if __name__ == "__main__":
    unittest.main()
