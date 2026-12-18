"""Track 2 of the Metal campaign (``benchmarks/metal/campaign/track2.py``):
its registration with the supervisor, and the accuracy gates of its cells
(those need MPS and MLX)."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.metal.campaign import supervisor
import pytest
import torch

# The campaign measures Metal; CI's Linux jobs skip the whole file.
pytestmark = pytest.mark.skipif(
    sys.platform != "darwin", reason="Metal tests require macOS"
)


@pytest.mark.cpu_only
class TestRegistration(unittest.TestCase):
    def test_track_entry(self) -> None:
        track = supervisor.TRACKS["t2"]
        cells = track.default_cells(None)
        self.assertEqual(len(cells), 24)
        self.assertEqual(len(set(cells)), 24)
        self.assertLessEqual(set(track.guard_aa), set(cells))
        self.assertEqual(track.module, "benchmarks.metal.campaign.track2")
        # The fingerprint covers the worker and both kernel files.
        names = {p.name for p in supervisor.source_files(track)}
        self.assertLessEqual(
            {"track2.py", "attn_kernels.py", "pattern_kernels.py"}, names
        )
        self.assertEqual(track.packages, ("mlx-lm",))

    def test_kernels_selects_cases(self) -> None:
        cells = supervisor.TRACKS["t2"].default_cells("gptoss,rope_fast")
        self.assertEqual({c.partition(":")[0] for c in cells}, {"gptoss", "rope_fast"})
        self.assertEqual(len(cells), 8)
        with self.assertRaises(ValueError):
            supervisor.TRACKS["t2"].default_cells("gptoss,typo")

    def test_mlx_lm_pin(self) -> None:
        commit = supervisor.T2_MLX_LM_COMMIT
        for version, ok in (
            (f"0.32.3.dev20+g{commit[:9]}", True),
            (f"0.1.dev1+g{commit[:7]}", True),
            (f"0.1.dev1+g{commit[:9]}.d20261210", False),
            ("0.32.2", False),
            ("0.1.dev1+g0123456789", False),
        ):
            with patch("importlib.metadata.version", return_value=version):
                self.assertEqual(supervisor.t2_mlx_lm_problem() is None, ok, version)

    def test_a_checked_record_is_timed_again(self) -> None:
        """A check-only run (``METAL_CAMPAIGN_CHECK_ONLY``) times nothing: a
        later run under the same fingerprint runs the cell again."""
        checked = {"status": "checked", "fingerprint": "f"}
        self.assertEqual(
            supervisor.plan_cell(checked, "f", set(), False, False), ("run", None)
        )

    @unittest.skipUnless(
        importlib.util.find_spec("mlx") is not None, "Track 2 imports MLX"
    )
    def test_a_missing_mlx_lm_refuses(self) -> None:
        """Without mlx-lm the worker's module still imports, and the cell
        refuses (``mlx_lm_mismatch``) rather than crashes."""
        # Imported here, as TestGates imports it: it loads MLX.
        from benchmarks.metal.campaign import track2

        name = track2.__name__
        package = sys.modules["benchmarks.metal.campaign"]

        def absent(distribution: str) -> str:
            raise importlib.metadata.PackageNotFoundError(distribution)

        try:
            # The module's own imports are loaded already: importing it again
            # with mlx-lm hidden loads nothing new but the module itself.
            with (
                patch.dict(sys.modules, {"mlx_lm": None}),
                patch("importlib.metadata.version", absent),
                tempfile.TemporaryDirectory() as tmp,
            ):
                del sys.modules[name]
                fresh = importlib.import_module(name)
                out = Path(tmp) / "conv__1.json"
                fresh.run("tune", "conv:1", out)
                record = json.loads(out.read_text())
        finally:
            sys.modules[name] = track2
            package.track2 = track2
        self.assertEqual(record["status"], "mlx_lm_mismatch")
        self.assertIn("not installed", record["error"])


_mps_and_mlx = sys.platform == "darwin" and torch.backends.mps.is_available()
_mps_and_mlx = _mps_and_mlx and importlib.util.find_spec("mlx") is not None
_mps_and_mlx = _mps_and_mlx and importlib.util.find_spec("mlx_lm") is not None


@unittest.skipUnless(_mps_and_mlx, "Track 2 needs MPS, MLX and mlx-lm")
class TestGates(unittest.TestCase):
    def test_reference_passes_and_poison_fails(self) -> None:
        from benchmarks.metal.campaign import track2

        for cell in ("conv:1", "gnq:1", "gnn:1", "rope_fast:512x2048"):
            case = track2.Case(cell)
            # Helion's rope_fwd reads the tables: its exact output is their
            # product, which its second gate holds it to.
            ref = case.table_ref if cell.startswith("rope_fast") else case.ref
            self.assertTrue(case.compare("helion", ref)["passed"], cell)
            if isinstance(ref, list):
                bad = [ref[0], torch.full_like(ref[1], float("nan"))]
            else:
                bad = ref.clone()
                bad.view(-1)[-1] = float("nan")
            self.assertFalse(case.compare("helion", bad)["passed"], cell)

    def test_rope_fast_holds_helion_to_its_tables(self) -> None:
        from benchmarks.metal.campaign import track2

        # RoPE as exact math is within the analytic bound, which is all
        # mx.fast.rope (no tables) is held to; Helion reads the tables, and
        # exact RoPE is off their product by more than FP32 allows.
        case = track2.Case("rope_fast:512x2048")
        self.assertTrue(case.compare("mlx", case.ref)["passed"])
        check = case.compare("helion", case.ref)
        self.assertFalse(check["passed"])
        self.assertTrue(check["reason"].startswith("tables: "), check["reason"])
        self.assertLessEqual(check["max_abs"], check["atol"])

    def test_attention_gates(self) -> None:
        from benchmarks.metal.campaign import track2

        case = track2.Case("gemma2:1024x1024")
        self.assertTrue(case.compare("helion", case.ref)["passed"])
        off = case.ref.clone()
        off.view(-1)[0] += 0.05  # past Helion's strict 0.03, within mlx-lm's 0.40
        self.assertFalse(case.compare("helion", off)["passed"])
        self.assertTrue(case.compare("mlx", off)["passed"])
