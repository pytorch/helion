"""``torch.topk``'s Metal codegen from CPU binds (``metal/topk.py``): where the
selection's steps land in the MSL, the SIMD segments it takes on each
launch layout, its scratch, and the lane jams of ``lane_fold``."""

from __future__ import annotations

import ast
import unittest

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal.lane_fold import LANE_JAM
from helion._compiler.metal.lane_fold import LANE_ONCE
from helion._compiler.metal.lane_fold import LANE_TOPK
from helion._compiler.metal.lane_fold import unroll_lane_folds
from helion._compiler.metal.metal_jit import _check_selections_run_once
from helion._compiler.metal.topk import Site
from helion._compiler.metal.topk import check_scratch
from helion._compiler.metal.topk import layout
from helion._compiler.metal.topk import site_scratch_slots
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion._testing.metal_topk import flagged_topk
from helion._testing.metal_topk import gated_topk
from helion._testing.metal_topk import inner_loop_topk
from helion._testing.metal_topk import matmul_then_topk
from helion._testing.metal_topk import positive_topk
from helion._testing.metal_topk import row_topk
from helion._testing.metal_topk import tile_topk

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


def _kernel_body(msl: str) -> str:
    return msl[msl.index("kernel void") :]


class TestMetalTopkCodegen(unittest.TestCase):
    def test_rolled_row(self) -> None:
        """A row past a threadgroup rolls by default: each trip pushes its
        chunk, and the merge runs once, after the loop."""
        x = torch.empty(15, 202048, dtype=torch.float16)
        config = row_topk.bind((x, 16, True)).config_spec.default_config()
        self.assertIsNotNone(config.get("reduction_loops", [None])[0])
        body = _kernel_body(render_msl(row_topk, (x, 16, True), config))
        loop = body.index("for (int roffset_1")
        push = body.index("_topk_push(")
        finish = body.index("_topk_finish(")
        self.assertLess(loop, push)
        self.assertLess(push, finish)
        self.assertEqual(body.count("_topk_finish("), 1)
        self.assertEqual(body.count("_topk_push("), 1)

    def test_lanes_jam(self) -> None:
        """A persistent row on fewer threads pushes each lane of a thread in
        turn, and the results' dim, walked in lanes, reads them after one
        selection rather than selecting again in each of its lanes."""
        x = torch.empty(15, 1024, dtype=torch.float16)
        config = helion.Config.from_dict({"block_sizes": [4], "num_warps": 4})
        body = _kernel_body(render_msl(row_topk, (x, 16, True), config))
        self.assertNotIn("slice_lane", body)
        self.assertEqual(body.count("_topk_finish("), 1)
        # 1024 elements on 32 threads of a row: 32 lanes each.
        self.assertEqual(body.count("_topk_push("), 32)
        self.assertEqual(body.count("_topk_read_value("), 16)
        # Past 64 lanes a thread's pushes would be as many copies.
        config = helion.Config.from_dict({"block_sizes": [16], "num_warps": 4})
        with self.assertRaisesRegex(exc.BackendUnsupported, "128 lanes per thread"):
            render_msl(row_topk, (x, 16, True), config)

    def test_once(self) -> None:
        """Results read in more lanes than a jam unrolls: the selection runs
        in their first lane only, rolled or persistent or under an if every
        lane takes alike, and is refused in an inner loop; k of zero has
        none."""
        for n in (4000, 900):
            x = torch.empty(5, n, dtype=torch.float16)
            config = row_topk.bind((x, 100, True)).config_spec.default_config()
            body = _kernel_body(render_msl(row_topk, (x, 100, True), config))
            with self.subTest(n=n):
                self.assertEqual(body.count("_topk_init("), 1)
                self.assertRegex(
                    body,
                    r"if \(\(slice_lane_\d+ == 0\)\) \{\s*auto _topk_s = _topk_init",
                )
                self.assertEqual(body.count("_topk_read_value("), 1)
        x = torch.empty(3, 300, dtype=torch.float16)
        config = row_topk.bind((x, 0, True)).config_spec.default_config()
        self.assertNotIn("_topk_", render_msl(row_topk, (x, 0, True), config))
        # Under an if that every lane takes alike, the first lane selects
        # inside it; in an inner loop the other lanes would read the last
        # iteration's results, so the selection is refused there.
        x = torch.empty(5, 900, dtype=torch.float16)
        config = flagged_topk.bind((x, 100, 1)).config_spec.default_config()
        body = _kernel_body(render_msl(flagged_topk, (x, 100, 1), config))
        self.assertEqual(body.count("_topk_init("), 1)
        self.assertRegex(
            body,
            r"if \(\w+\) \{[^{}]*if \(\(slice_lane_\d+ == 0\)\) \{\s*"
            r"auto _topk_s = _topk_init",
        )
        x = torch.empty(2, 3, 900, dtype=torch.float16)
        config = inner_loop_topk.bind((x, 100)).config_spec.default_config()
        with self.assertRaisesRegex(exc.BackendUnsupported, "in a loop or a lane"):
            render_msl(inner_loop_topk, (x, 100), config)
        # Results the jam would read under an if its lanes take apart: the
        # first lane selects, as past the jam's copies.
        x = torch.empty(15, 1024, dtype=torch.float16)
        config = helion.Config.from_dict({"block_sizes": [4], "num_warps": 4})
        body = _kernel_body(render_msl(positive_topk, (x, 16), config))
        self.assertEqual(body.count("_topk_init("), 1)
        self.assertEqual(body.count("_topk_push("), 32)
        self.assertEqual(body.count("_topk_read_value("), 1)
        self.assertRegex(
            body, r"if \(\(slice_lane_\d+ == 0\)\) \{\s*auto _topk_s = _topk_init"
        )
        # Results on the selection's own lane loop under the same if: that
        # loop's jam is what selects, so it is refused.
        with self.assertRaisesRegex(
            exc.BackendUnsupported, "has control flow on a lane-dependent value"
        ):
            render_msl(positive_topk, (x, 1024), config)

    def test_one_selection(self) -> None:
        """A lane loop over rows around a loop sharing a load is not jammed
        for speed when it starts a selection; a body a jam copied one into
        is refused; threads past the results read the last one; neither a
        fragment K loop beside one nor its grid rows are split over SIMD
        groups; a sort of a row past the threads stays persistent."""
        x = torch.empty(128, 8, dtype=torch.float16)
        w = torch.empty(128, 256, dtype=torch.float16)
        g = torch.empty(256, dtype=torch.float16)
        config = helion.Config.from_dict({"block_sizes": [64, 16], "num_warps": 1})
        body = _kernel_body(render_msl(gated_topk, (x, w, g, 4), config))
        self.assertEqual(body.count("_topk_init("), 1)
        copied = ast.parse(
            "s__lane0 = _topk_init(b, tid)\ns__lane1 = _topk_init(b, tid)\n"
        )
        with self.assertRaisesRegex(exc.BackendUnsupported, "once per lane"):
            _check_selections_run_once(copied.body, frozenset({"_topk_init"}))
        x = torch.empty(1, 3, dtype=torch.float16)
        config = helion.Config.from_dict({"block_sizes": [1], "num_warps": 4})
        self.assertIn("::metal::min(j, 2u)", render_msl(row_topk, (x, 3, True), config))
        # No SIMD group may take a share of a fragment K loop beside one.
        args = tuple(
            torch.empty(*shape, dtype=torch.float16)
            for shape in ((32, 64), (64, 32), (32, 32))
        )
        config = helion.Config.from_dict(
            {
                "metal_matmul": "fragment",
                "block_sizes": [16, 16],
                "num_threads": [16, 2],
                "num_warps": 2,
            }
        )
        with self.assertRaisesRegex(exc.BackendUnsupported, "torch.topk"):
            render_msl(matmul_then_topk, args, config)
        config = helion.Config.from_dict(
            {
                "metal_matmul": "fragment",
                "block_sizes": [32, 16],
                "metal_fragment_row_split": 2,
            }
        )
        with self.assertRaisesRegex(exc.BackendUnsupported, "rows split.*torch.topk"):
            render_msl(matmul_then_topk, args, config)
        x = torch.empty(3, 2048, dtype=torch.float16)
        config = helion.Config.from_dict({"block_sizes": [1], "num_warps": 32})
        self.assertNotIn("roffset", row_topk.bind((x, 2048, True)).to_code(config))
        dynamic = helion.kernel(row_topk.fn, backend="metal", static_shapes=False)
        bound = dynamic.bind((x, 2048, True))
        self.assertNotIn("roffset", bound.to_code(bound.config_spec.default_config()))
        # A run-time extent could reach the selection's uint sentinel,
        # so a top-k of fewer than the row offers no reduction loop to roll
        # (a static one does) ...
        for static, loops in ((False, []), (True, [None])):
            kernel = helion.kernel(row_topk.fn, backend="metal", static_shapes=static)
            config = kernel.bind((x, 16, True)).config_spec.default_config()
            self.assertEqual(len(config.get("reduction_loops", [])), len(loops))
        # ... and a static extent can step past INT_MAX while every live
        # position still fits below the sentinel.
        scalar = torch.empty(1, 1, dtype=torch.float16)
        config = helion.Config(block_sizes=[1], num_warps=4, reduction_loops=[128])
        for k in (16, 0):
            args = (scalar.expand(1, 2**31 - 1), k, True)
            self.assertIn("for (long roffset_1", render_msl(row_topk, args, config))
            with self.assertRaisesRegex(exc.BackendUnsupported, "uint sentinel"):
                row_topk.bind((scalar.expand(1, 2**32), k, True)).to_code(config)

    def test_tile(self) -> None:
        """A top-k over a tile counts positions from the tile's first
        element."""
        x = torch.empty(5, 4096, dtype=torch.float16)
        config = helion.Config.from_dict({"num_warps": 4})
        code = tile_topk.bind((x, 16, 512)).to_code(config)
        self.assertIn("static_cast(uint, indices_1 - offset_1)", code)

    def test_layouts(self) -> None:
        """The segments of each launch layout: whole SIMD groups on a long
        contiguous axis, several rows' segments in one SIMD group, a row's
        lanes ``below`` apart on a strided axis, and a lane alone where no
        two lanes of a SIMD group share a row or the stride isn't a power of
        two."""
        cases = {
            (0, (1024, 1, 1)): (32, 1, 32, 1),
            (0, (8, 16, 1)): (8, 1, 1, 16),
            (1, (4, 64, 1)): (8, 4, 8, 4),
            (1, (64, 4, 1)): (1, 1, 4, 64),
            (1, (3, 32, 1)): (1, 1, 32, 3),
            (-1, (32, 4, 1)): (1, 1, 1, 128),
        }
        for (axis, dims), expected in cases.items():
            lay = layout(axis, dims[axis] if axis >= 0 else 1, dims)
            with self.subTest(axis=axis, dims=dims):
                self.assertEqual(
                    (lay.width, lay.stride, lay.segments, lay.rows), expected
                )

    def test_scratch(self) -> None:
        """A row's segments merge in rounds that fit half the threadgroup
        memory; rows whose results alone don't fit are refused."""
        site = Site("_topk", 0, 1024, 16, True, torch.float16)
        lay = layout(0, 1024, (1024, 1, 1))
        # 31 lists of 16 after the first segment's, 10 bytes an entry.
        self.assertEqual(site.rounds(lay), 31)
        self.assertEqual(site_scratch_slots(site, lay, "raw"), 31 * 16)
        # 100 results a list: 16 lists a round, two rounds for 31 lists.
        two = Site("_topk", 0, 1024, 100, True, torch.float16)
        self.assertEqual(two.rounds(lay), 16)
        big = Site("_topk", 0, 1024, 1024, True, torch.float32)
        self.assertEqual(big.rounds(lay), 1)
        self.assertEqual(site_scratch_slots(big, lay, "score"), 1024)
        # Results that fit, beside a merge round's lists that don't.
        rounds = Site("_topk", 0, 64, 1024, True, torch.float32)
        with self.assertRaisesRegex(exc.BackendUnsupported, "36876 bytes"):
            check_scratch(rounds, layout(0, 64, (64, 3, 1)))
        many_rows = Site("_topk", 0, 4, 1024, True, torch.float32)
        with self.assertRaisesRegex(exc.BackendUnsupported, "threadgroup memory"):
            check_scratch(many_rows, layout(0, 4, (4, 256, 1)))

    def test_lane_jams(self) -> None:
        """``unroll_lane_folds`` pushes each lane of a top-k's lane loop in
        turn, and jams a lane loop marked for a jam nested in it: the
        statements that don't depend on its lane run once."""
        body = ast.parse(
            "for slice_lane_1 in range(3):\n"
            "    i1 = t + slice_lane_1 * 4\n"
            "    v = x[i1]\n"
            "    s = init()\n"
            f"    s = {LANE_TOPK}(push, s, v, i1, tid, slice_lane_1)\n"
            "    for slice_lane_2 in range(2):\n"
            "        s = finish(s)\n"
            f"        {LANE_JAM}(slice_lane_2)\n"
            "        r = read(s, slice_lane_2)\n"
            "        out[slice_lane_2] = r\n"
        ).body
        jammed = ast.unparse(
            ast.Module(
                body=unroll_lane_folds(body, lambda stmt: set()), type_ignores=[]
            )
        )
        self.assertEqual(
            jammed.splitlines(),
            [
                "i1__lane0 = t + 0 * 4",
                "i1__lane1 = t + 1 * 4",
                "i1__lane2 = t + 2 * 4",
                "v__lane0 = x[i1__lane0]",
                "v__lane1 = x[i1__lane1]",
                "v__lane2 = x[i1__lane2]",
                "s = init()",
                "s = push(s, v__lane0, i1__lane0, tid)",
                "s = push(s, v__lane1, i1__lane1, tid)",
                "s = push(s, v__lane2, i1__lane2, tid)",
                "s = finish(s)",
                "r__lane0 = read(s, 0)",
                "r__lane1 = read(s, 1)",
                "out[0] = r__lane0",
                "out[1] = r__lane1",
            ],
        )

    def test_lane_jams_results_outside(self) -> None:
        """The results' lane loop enclosing the selection's: its jam leaves
        the selection's marker to the inner loop's jam, so the selection
        still runs once."""
        body = ast.parse(
            "for slice_lane_1 in range(2):\n"
            "    for slice_lane_2 in range(3):\n"
            "        b = bias[slice_lane_1]\n"
            "        i2 = t + slice_lane_2 * 4\n"
            "        v = x[i2]\n"
            "        s = init()\n"
            f"        s = {LANE_TOPK}(push, s, v, i2, slice_lane_2)\n"
            "        s = finish(s)\n"
            f"        {LANE_JAM}(slice_lane_1)\n"
            "        r = read(s, slice_lane_1) + b\n"
            "        out[slice_lane_1] = r\n"
        ).body
        jammed = ast.unparse(
            ast.Module(
                body=unroll_lane_folds(body, lambda stmt: set()), type_ignores=[]
            )
        )
        self.assertEqual(
            jammed.splitlines(),
            [
                "b__lane0 = bias[0]",
                "b__lane1 = bias[1]",
                "i2__lane0 = t + 0 * 4",
                "i2__lane1 = t + 1 * 4",
                "i2__lane2 = t + 2 * 4",
                "v__lane0 = x[i2__lane0]",
                "v__lane1 = x[i2__lane1]",
                "v__lane2 = x[i2__lane2]",
                "s = init()",
                "s = push(s, v__lane0, i2__lane0)",
                "s = push(s, v__lane1, i2__lane1)",
                "s = push(s, v__lane2, i2__lane2)",
                "s = finish(s)",
                "r__lane0 = read(s, 0) + b__lane0",
                "r__lane1 = read(s, 1) + b__lane1",
                "out[0] = r__lane0",
                "out[1] = r__lane1",
            ],
        )

    def test_run_once(self) -> None:
        """A long results lane loop runs the selection under ``if L == 0``,
        inside an if whose test the loop doesn't assign; one whose selection
        assigns a value read after it, or sits in a lane-dependent if or an
        inner loop, is refused, since the other lanes would miss it."""
        source = (
            "for slice_lane_1 in range(100):\n"
            "    s = _topk_init(bound, tid)\n"
            "    s = push(s, v)\n"
            "    w = v * 2\n"
            "    s = _topk_finish(s)\n"
            f"    {LANE_ONCE}(slice_lane_1, s, _topk_init)\n"
            "    out[slice_lane_1] = read(slice_lane_1){tail}\n"
        )
        guarded = ast.unparse(
            ast.Module(
                body=unroll_lane_folds(
                    ast.parse(source.format(tail="")).body, lambda stmt: set()
                ),
                type_ignores=[],
            )
        )
        self.assertEqual(
            guarded.splitlines(),
            [
                "for slice_lane_1 in range(100):",
                "    if slice_lane_1 == 0:",
                "        s = _topk_init(bound, tid)",
                "        s = push(s, v)",
                "        w = v * 2",
                "        s = _topk_finish(s)",
                "    out[slice_lane_1] = read(slice_lane_1)",
            ],
        )
        with self.assertRaisesRegex(exc.BackendUnsupported, "first lane only"):
            unroll_lane_folds(
                ast.parse(source.format(tail=" + w")).body, lambda stmt: set()
            )
        # A marker in an if whose test the loop doesn't assign is guarded
        # inside the if; in an if on a lane-dependent name or in an inner
        # loop the other lanes would miss the first lane's results: refused.
        nested = (
            "for slice_lane_1 in range(100):\n"
            "    m = slice_lane_1 < 50\n"
            "    {head}\n"
            "        s = _topk_init(bound, tid)\n"
            "        s = push(s, v)\n"
            "        s = _topk_finish(s)\n"
            f"        {LANE_ONCE}(slice_lane_1, s, _topk_init)\n"
            "        out[slice_lane_1] = read(slice_lane_1)\n"
        )
        guarded = ast.unparse(
            ast.Module(
                body=unroll_lane_folds(
                    ast.parse(nested.format(head="if flag:")).body,
                    lambda stmt: set(),
                ),
                type_ignores=[],
            )
        )
        self.assertEqual(
            guarded.splitlines(),
            [
                "for slice_lane_1 in range(100):",
                "    m = slice_lane_1 < 50",
                "    if flag:",
                "        if slice_lane_1 == 0:",
                "            s = _topk_init(bound, tid)",
                "            s = push(s, v)",
                "            s = _topk_finish(s)",
                "        out[slice_lane_1] = read(slice_lane_1)",
            ],
        )
        for head in ("if m:", "for j in range(n):"):
            with (
                self.subTest(head=head),
                self.assertRaisesRegex(exc.BackendUnsupported, "lane-dependent if"),
            ):
                unroll_lane_folds(
                    ast.parse(nested.format(head=head)).body, lambda stmt: set()
                )


if __name__ == "__main__":
    unittest.main()
