"""Masked loads that stand alone stay under their mask
(``msl_ast_walker.standalone_loads``), rendered on CPU without a Metal
device: the only load of its run of statements, in no loop but lane loops,
reads only where its mask holds, while loads that issue together (a run of
several, or a device loop's iterations) read unconditionally and select."""

from __future__ import annotations

import ast
import unittest

import pytest
import torch

import helion
from helion._compiler.metal.msl_ast_walker import standalone_loads
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion._testing.metal import row_scaled_sums

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


def _loads(source: str) -> list[str]:
    """The ``tl.load`` calls of ``source`` that stand alone, as source."""
    tree = ast.parse(source)
    alone = standalone_loads(tree.body)
    return [ast.unparse(n) for n in ast.walk(tree) if id(n) in alone]


class TestStandaloneLoads(unittest.TestCase):
    def test_runs_and_loops(self) -> None:
        """Only the run whose single load a later loop reads stands alone, in
        a lane loop too. Not: a run of several loads, a device loop's load, a
        single load read only by a branch or only beside it, and a single
        load beside a vector load (``lane_vectors``)."""
        self.assertEqual(
            _loads(
                "for lane_0 in range(2):\n"
                "    s = tl.load(sx + lane_0, m, other=0)\n"
                "    t = s * 2.0\n"
                "    for offset_1 in tl.range(0, 64, 8):\n"
                "        v = tl.load(x + offset_1, m, other=0)\n"
                "        for lane_1 in range(2):\n"
                "            acc = acc + v * t\n"
                "    a = tl.load(y + lane_0, m, other=0)\n"
                "    b = tl.load(z + lane_0, m, other=0)\n"
                "    c = tl.load(w + lane_0, m, other=0)\n"
                "    if m:\n"
                "        tl.store(out + lane_0, c)\n"
                "    d = tl.load(u + lane_0, m, other=0)\n"
                "    if m:\n"
                "        tl.store(out2 + lane_0, d)\n"
                "    e = tl.load(p + lane_0, m, other=0)\n"
                "    f = e + 1.0\n"
                "    tl.store(out3 + lane_0, f)\n"
                "    for offset_2 in tl.range(0, 64, 8):\n"
                "        acc2 = acc2 + a\n"
                "    g = tl.load(q + lane_0, m, other=0)\n"
                "    h = _helion_vload4(r, lane_0)\n"
                "    for offset_3 in tl.range(0, 64, 8):\n"
                "        acc3 = acc3 + g + h\n"
            ),
            ["tl.load(sx + lane_0, m, other=0)"],
        )

    def test_rendered_row_scale(self) -> None:
        """The row scale beside a row lane loop reads under its mask; the K
        loop's loads of x read unconditionally."""
        x, s = torch.randn(6, 100), torch.randn(6)
        msl = render_msl(
            row_scaled_sums,
            (x, s),
            helion.Config(block_sizes=[8, 32], num_threads=[4, 32], num_warps=4),
        )
        self.assertIn("? s[", msl)
        self.assertNotIn("_helion_masked(s[", msl)
        self.assertIn("_helion_masked(x[", msl)


if __name__ == "__main__":
    unittest.main()
