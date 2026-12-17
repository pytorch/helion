"""Folding a lane loop's index arithmetic over its position's facts
(``metal/lane_index_fold.py``), from CPU binds; the GPU module
``test_metal_lane_index_fold_mps.py`` runs the folded kernels."""

from __future__ import annotations

import ast
import re
import textwrap
import unittest

import pytest
import torch

import helion
from helion._compiler.metal.lane_index_fold import fold_lane_loops
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion._testing.metal_q6k import q6k_dequant_mm

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

#: A tile loop over K's 256-wide tiles, a lane loop of 8 positions a
#: thread, and Q6_K's super-block, half and lane of each position.
_BODY = """
for offset_2 in tl.range(0, 1024, _BLOCK_SIZE_2):
    for lane_2 in range(8):
        indices_2 = offset_2 + tid[0] * 8 + lane_2
        q = c10.metal.floor_divide(indices_2, 256)
        r = c10.metal.remainder(indices_2, 256)
        h = c10.metal.floor_divide(r, 128)
        lane = c10.metal.remainder(r, 32)
"""


def _folded(source: str, launch: tuple[int, int, int] | None) -> dict[str, str]:
    """The lane loop's assignments after the fold, by name."""
    body = ast.parse(textwrap.dedent(source)).body
    out = fold_lane_loops(body, {"_BLOCK_SIZE_2": 256}, launch)
    (tile,) = out
    assert isinstance(tile, ast.For)
    (lane,) = tile.body
    assert isinstance(lane, ast.For)
    return {
        ast.unparse(s.targets[0]): ast.unparse(s.value)
        for s in lane.body
        if isinstance(s, ast.Assign)
    }


class TestFoldLaneLoops(unittest.TestCase):
    def test_folds_over_the_facts(self) -> None:
        """At 32 threads each position lies in its tile's super-block
        ``offset_2 / 256``, at ``8 * tid[0] + lane_2`` within it, in the
        half ``(tid[0] * 8) / 128`` every lane shares; its lane within 32 is
        the only term that reads ``lane_2``."""
        values = _folded(_BODY, (32, 1, 1))
        self.assertEqual(values["q"], "offset_2 / 256")
        self.assertEqual(values["r"], "lane_2 + tid[0] * 8")
        self.assertEqual(values["h"], "tid[0] * 8 / 128")
        self.assertNotIn("floor_divide", values["lane"])
        self.assertIn("lane_2", values["lane"])

    def test_operator_forms(self) -> None:
        """Index arithmetic's own ``//`` and ``%`` (sympy's) fold as the
        calls do."""
        source = (
            _BODY.replace("c10.metal.floor_divide(indices_2, 256)", "indices_2 // 256")
            .replace("c10.metal.remainder(indices_2, 256)", "indices_2 % 256")
            .replace("c10.metal.floor_divide(r, 128)", "r // 128")
        )
        values = _folded(source, (32, 1, 1))
        self.assertEqual(values["q"], "offset_2 / 256")
        self.assertEqual(values["r"], "lane_2 + tid[0] * 8")
        self.assertEqual(values["h"], "tid[0] * 8 / 128")

    def test_no_launch_bounds_no_thread(self) -> None:
        """Without the launch, ``tid`` is unbounded: no term that reads it
        folds."""
        values = _folded(_BODY, None)
        for name in ("q", "r", "h", "lane"):
            self.assertIn("c10.metal.", values[name], name)

    def test_loops_without_facts(self) -> None:
        """A lane loop that assigns its own lane, and a tile loop from a
        runtime start, give no fact."""
        reassigned = _BODY.replace(
            "        lane = c10", "        lane_2 = 0\n        lane = c10"
        )
        self.assertIn("c10.metal.", _folded(reassigned, (32, 1, 1))["q"])
        started = _BODY.replace("tl.range(0, 1024", "tl.range(start, 1024")
        self.assertIn("c10.metal.", _folded(started, (32, 1, 1))["q"])

    def test_rebound_values(self) -> None:
        """A position that a nested loop, a branch or an in-place update
        changes is unknown after it: no term of it folds."""
        head = _BODY.split("        q = ")[0]
        tail = "        q = c10.metal.floor_divide(indices_2, 256)\n"
        for change in (
            "        for j in range(4):\n            indices_2 = indices_2 + 1\n",
            "        if lane_2 > 3:\n            indices_2 = indices_2 + 256\n",
            "        indices_2 += 256\n",
        ):
            with self.subTest(change=change):
                values = _folded(head + change + tail, (32, 1, 1))
                self.assertIn("c10.metal.", values["q"])

    def test_rebound_tid(self) -> None:
        """A kernel that rebinds ``tid`` (an MPP element loop's position)
        bounds none of its components."""
        source = "tid = uint3(e, 0, 0)\n" + _BODY
        body = ast.parse(textwrap.dedent(source)).body
        out = fold_lane_loops(body, {"_BLOCK_SIZE_2": 256}, (32, 1, 1))
        self.assertIn("c10.metal.floor_divide(indices_2, 256)", ast.unparse(out[1]))


class TestQ6kScalar(unittest.TestCase):
    def test_lane_terms(self) -> None:
        """The Q6_K test kernel's scalar lowering (``q6k_dequant_mm``) at 8
        and 16 positions a thread: in its K lane loop every super-block,
        half and quarter term folds, and only the positions' own terms read
        the lane."""
        x = torch.randn(1, 1024, dtype=torch.float16)
        w = torch.randint(0, 255, (16, 4 * 210), dtype=torch.uint8)
        for block_k, threads in ((256, 32), (512, 32), (512, 64)):
            with self.subTest(block_k=block_k, threads=threads):
                msl = render_msl(
                    q6k_dequant_mm,
                    (x, w),
                    helion.Config(
                        block_sizes=[1, 16, block_k],
                        metal_matmul="scalar",
                        num_threads=[1, 1, threads],
                        num_warps=threads // 32,
                    ),
                )
                match = re.search(
                    r"for \(int (lane_\d+) = 0; \1 < (\d+); \1 \+= 1\) \{(.*?)\n        \}",
                    msl,
                    re.DOTALL,
                )
                self.assertIsNotNone(match)
                assert match is not None
                _, extent, body = match.groups()
                self.assertEqual(int(extent), block_k // threads)
                self.assertFalse("floor_divide" in body or "remainder" in body)
                # The super-block from the tile's offset and the half from
                # the thread's first position, the same expression in every
                # lane of the loop.
                self.assertTrue(re.search(r"\(offset_\d+ / 256\)", body))
                self.assertIn(f"((tid[0] * {extent}) / 128)", body)


if __name__ == "__main__":
    unittest.main()
