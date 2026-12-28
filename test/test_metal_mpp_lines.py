"""Row values of MPP results kept in registers (``metal/mpp_lines.py``): the
layout check that finds each thread's rows of an op's destination
(``coop_layout.row_layout``), and the MSL of a row reduction folded in
registers, across a row's lanes by ``simd_shuffle_xor`` and across its SIMD
groups through a threadgroup exchange, with attention's row sum folding its
SIMD groups once, after the key loop, and three barriers per key step.
Renders on CPU tensors (``helion._testing.metal.render_msl``), whose layout
is the M5 Max's for the tiles ``coop_layout._shared_rows_layout`` covers; the
GPU runs them in ``test_metal_mpp_lines_mps.py``."""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING
import unittest

import pytest
import torch

import helion
from helion._compiler.metal import coop_layout
from helion._compiler.metal import mpp_lines
from helion._compiler.metal.coop_layout import INVALID
from helion._compiler.metal.coop_layout import RowLayout
from helion._compiler.metal.coop_layout import row_layout
from helion._compiler.metal.metal_jit import assembled_buffers_fit
from helion._compiler.metal.mpp_matmul import RUN
from helion._testing import skipUnlessBackends
from helion._testing.metal import addmm_k_loop
from helion._testing.metal import attention_q_before_loop
from helion._testing.metal import attention_q_before_loop_fast
from helion._testing.metal import centered_column_sums
from helion._testing.metal import held_beside_half_rows
from helion._testing.metal import held_partner_relu
from helion._testing.metal import held_partner_sum
from helion._testing.metal import int_row_sums
from helion._testing.metal import render_msl
from helion._testing.metal import row_and_column_sums
from helion._testing.metal import row_sum_of_column_shift
from helion._testing.metal_fragment import matmul_softmax

if TYPE_CHECKING:
    from helion.runtime.kernel import Kernel

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, pytest.mark.m5, skipUnlessBackends(["metal"])]

H = torch.float16
BARRIER = "threadgroup_barrier(mem_flags::mem_threadgroup);"


def _fm(lane: int) -> int:
    """A lane's row in a 16-row atom of the M5 Max's layout: bits 1, 2, 4."""
    return (lane >> 1 & 1) + (lane >> 2 & 1) * 2 + (lane >> 4 & 1) * 4


def _split_rows(
    group_base: tuple[int, ...], offsets: tuple[int, ...]
) -> coop_layout.Coords:
    """A destination whose SIMD group ``s`` holds the rows ``group_base[s] +
    fm + offsets[r]`` (as the M5 Max lays out 64 x 64 on 4 SIMD groups), each
    row's lanes differing in bits 0 and 3, four columns a slot."""
    coords = []
    for s, base in enumerate(group_base):
        rank = group_base[:s].count(base)
        for lane in range(32):
            col = 4 * (lane & 1) + 8 * (lane >> 3 & 1) + 16 * rank
            coords.append(
                tuple(
                    (base + _fm(lane) + off, col + j)
                    for off in offsets
                    for j in range(4)
                )
            )
    return tuple(coords)


class TestRowLayout(unittest.TestCase):
    """``coop_layout.row_layout`` on layouts each thread's rows lie in as
    the M5 Max's do, and on layouts that keep no row value per thread."""

    def test_rows_every_simdgroup_holds(self) -> None:
        """32 x 128 on 4 SIMD groups: every SIMD group holds every row, each
        lane four of them, the lanes of a row differing in bits 0 and 3."""
        coords = coop_layout._shared_rows_layout(32, 128, 4)
        found = row_layout(coords, 4, 32)
        assert found is not None
        layout, elements = found
        self.assertEqual(
            layout,
            RowLayout(
                4, (0, 8, 16, 24), (0, 1, 2, 0, 4), (0,) * 4, 9, 4, (0, 1, 2, 3), 32
            ),
        )
        self.assertEqual(elements.capacity, 32)
        self.assertEqual([len(elements.of_slot(r)) for r in range(4)], [8] * 4)
        self.assertEqual(
            layout.row_expr(3, "l", "s", "t"),
            "((l >> 1) & 1) + ((l >> 2) & 1) * 2 + ((l >> 4) & 1) * 4 + 24",
        )

    def test_rows_split_between_simdgroups(self) -> None:
        """Two classes of two SIMD groups, each class's rows from a base of
        its own, as the M5 Max lays out 64 x 64 on 4 SIMD groups."""
        coords = _split_rows((0, 0, 16, 16), (0, 8, 32, 40))
        found = row_layout(coords, 4, 64)
        assert found is not None
        layout, _ = found
        self.assertEqual(layout.peers, 2)
        self.assertEqual(layout.rank, (0, 1, 0, 1))
        self.assertEqual(layout.group_base, (0, 0, 16, 16))
        self.assertEqual(
            layout.row_expr(1, "l", "s", "t").split(" + ")[-2:], ["t[s]", "8"]
        )

    def test_rows_no_thread_keeps(self) -> None:
        """No row value per thread: threads holding different slot counts, a
        slot whose row differs past the thread's base, SIMD groups that share
        some rows but not all, and lanes of one row that differ in a bit of
        nonzero weight."""
        shared = coop_layout._shared_rows_layout(16, 64, 4)
        ragged = (shared[0][:-1], *shared[1:])
        self.assertIsNone(row_layout(ragged, 4, 16))
        skewed = list(shared)
        skewed[5] = ((skewed[5][0][0] + 1, skewed[5][0][1]), *skewed[5][1:])
        self.assertIsNone(row_layout(tuple(skewed), 4, 16))
        self.assertIsNone(row_layout(_split_rows((0, 0, 8, 8), (0, 8)), 4, 16))
        invalid = [
            tuple(INVALID if e == 2 else c for e, c in enumerate(t)) for t in shared
        ]
        invalid[7] = shared[7]
        self.assertIsNone(row_layout(tuple(invalid), 4, 16))

    def test_cpu_layout_covers_the_tiles_measured(self) -> None:
        """The CPU's layout is the M5 Max's for tiles of 16 or 32 rows over
        at least as many columns per SIMD group, and none for others, which
        the M5 Max splits between SIMD groups otherwise."""
        for m, n, simdgroups in ((16, 64, 4), (32, 128, 4), (16, 128, 8), (32, 64, 2)):
            self.assertTrue(coop_layout._shared_rows_layout(m, n, simdgroups))
        for m, n, simdgroups in ((32, 64, 4), (64, 64, 4), (32, 128, 8), (64, 128, 2)):
            self.assertEqual(coop_layout._shared_rows_layout(m, n, simdgroups), ())


def _attention(
    block_sizes: tuple[int, int],
    num_warps: int = 4,
    kernel: Kernel = attention_q_before_loop,
) -> str:
    args = (
        torch.randn(2, 64, 128, dtype=H),
        torch.randn(2, 200, 128, dtype=H),
        torch.randn(2, 200, 128, dtype=H),
    )
    config = helion.Config(
        block_sizes=list(block_sizes), num_warps=num_warps, metal_matmul="mpp"
    )
    return render_msl(kernel, args, config)


def _key_loop(msl: str) -> str:
    """The body of the MSL's key loop: from its header to the line before
    the loop's own closing brace."""
    start = msl.index("for (int offset_")
    indent = msl.rindex("\n", 0, start)
    pad = msl[indent + 1 : start]
    end = msl.index(f"\n{pad}}}", start)
    return msl[start:end]


_DEFERRABLE = """
l_i = float(0.0)
for _it in _helion_mpp_lines(('mpp', 2), 64, ['_line_1'], False):
    _line_1 = l_i
for offset_3 in tl.range(0, 64, 16):
    for _it in _helion_mpp_lines(('mpp', 2), 64, ['_line_1_copy'], False):
        _line_1_copy = _line_1
    for _it in _helion_mpp_lines(('mpp', 2), 64, ['alpha'], False):
        alpha = metal.fast.exp2(m_old)
    for _it in _helion_mpp_lines(('mpp', 2), 64, ['v_88'], False):
        v_88 = _line_1_copy * alpha
    for _it in _helion_mpp_line_red(_mpp_c_0, 'sum', '_line_3'):
        _helion_mpp_line_acc(p, True)
    for _it in _helion_mpp_lines(('mpp', 2), 64, ['_line_1'], False):
        _line_1 = v_88 + _line_3
for _it in _helion_mpp_lines(('mpp', 2), 64, ['out'], False):
    out = _line_1
"""


class TestDeferLineSums(unittest.TestCase):
    """``mpp_lines.defer_line_sums`` on hand-written line code: online
    softmax's row sum, and the forms whose SIMD groups' fold must stay in
    the loop."""

    @staticmethod
    def _defer(source: str) -> str:
        stmts = mpp_lines.defer_line_sums(ast.parse(source).body)
        return ast.unparse(ast.fix_missing_locations(ast.Module(stmts, [])))

    def test_row_sum(self) -> None:
        stmts = mpp_lines.defer_line_sums(ast.parse(_DEFERRABLE).body)
        out = ast.unparse(ast.fix_missing_locations(ast.Module(stmts, [])))
        self.assertIn(
            "_helion_mpp_line_red(_mpp_c_0, 'sum', '_line_3', deferred=True)", out
        )
        # The exchange is the statement right after the loop.
        (at,) = [
            i
            for i, s in enumerate(stmts)
            if isinstance(s, ast.For) and "offset_3" in ast.unparse(s.target)
        ]
        self.assertEqual(
            ast.unparse(stmts[at + 1]),
            "_helion_mpp_line_exchange(_mpp_c_0, '_line_1')",
        )

    def test_kept(self) -> None:
        for name, source in {
            # Each SIMD group's partial would start at 1.
            "nonzero start": _DEFERRABLE.replace("float(0.0)", "float(1.0)"),
            # A row max doesn't distribute over the factor.
            "max": _DEFERRABLE.replace("'sum', '_line_3'", "'max', '_line_3'"),
            # The factor reads the sum.
            "factor reads the sum": _DEFERRABLE.replace(
                "metal.fast.exp2(m_old)", "metal.fast.exp2(_line_1_copy)"
            ),
            # The loop reads the running sum other than to carry it.
            "sum read in the loop": _DEFERRABLE.replace(
                "    for _it in _helion_mpp_line_red(",
                "    for _it in _helion_mpp_lines(('mpp', 2), 64, ['w'], False):\n"
                "        w = _line_1_copy + 1.0\n"
                "    for _it in _helion_mpp_line_red(",
            ),
            # The step's sum read twice.
            "sum read twice": _DEFERRABLE.replace(
                "        _line_1 = v_88 + _line_3\n",
                "        _line_1 = v_88 + _line_3\n"
                "    for _it in _helion_mpp_lines(('mpp', 2), 64, ['z'], False):\n"
                "        z = _line_3 * 2.0\n",
            ),
            # Not linear in the sum.
            "not linear": _DEFERRABLE.replace(
                "_line_1 = v_88 + _line_3", "_line_1 = v_88 + _line_3 / _line_3"
            ),
            # The factor reads the carried sum through itself.
            "factor reads the carried sum": _DEFERRABLE.replace(
                "v_88 = _line_1_copy * alpha",
                "v_88 = _line_1_copy * (alpha + _line_1_copy)",
            ),
            # The step's sum read after the loop.
            "sum read after the loop": _DEFERRABLE.replace(
                "    out = _line_1\n", "    out = _line_1 + _line_3\n"
            ),
            # A copy of the carried sum read after the loop.
            "copy read after the loop": _DEFERRABLE.replace(
                "    out = _line_1\n", "    out = _line_1 + _line_1_copy\n"
            ),
        }.items():
            with self.subTest(name=name):
                out = self._defer(source)
                self.assertNotIn("deferred", out)
                self.assertNotIn("_helion_mpp_line_exchange", out)


class TestMppLinesCodegen(unittest.TestCase):
    """Attention's row max and row sum of its scores in registers, and the
    barriers of its key loop."""

    def test_attention(self) -> None:
        """32 x 128 on 4 SIMD groups: S's row max and row sum fold in
        registers, over each row's lanes (``simd_shuffle_xor`` by 1 and 8)
        and its 4 SIMD groups (two exchanges of 2 x 32 rows x 4 partials).
        The row sum ``l = l * alpha + sum(p)``, read only after the key loop,
        folds its SIMD groups once, after the loop
        (``mpp_lines.defer_line_sums``); S isn't materialized, and P is
        staged once, before the PV op's barrier: the key loop takes three
        barriers, the max's exchange's and the PV op's two, and the QK op,
        on q staged before the loop, none."""
        msl = _attention((32, 128))
        self.assertNotIn("_mpp_mat", msl)
        self.assertIn("threadgroup float _mpp_lx[512];", msl)
        self.assertIn("simd_shuffle_xor(_lr, 1)", msl)
        self.assertIn("simd_shuffle_xor(_lr, 8)", msl)
        self.assertIn("isunordered(", msl)
        loop = _key_loop(msl)
        exchange = "threadgroup float* _lxb"
        self.assertEqual(loop.count(exchange), 1)
        self.assertEqual(msl[msl.index(loop) + len(loop) :].count(exchange), 1)
        self.assertEqual(loop.count(BARRIER), 3)
        self.assertNotIn(BARRIER, loop[: loop.index("_mpp_op_0.run(")])
        barriers = [m.start() for m in re.finditer(re.escape(BARRIER), loop)]
        p_writes = [m.start() for m in re.finditer(r"_mpp_tile_1\[", loop)]
        self.assertLess(max(p_writes), barriers[1])
        run = loop.index("_mpp_op_1.run(")
        self.assertLess(barriers[1], run)
        self.assertLess(run, barriers[2])
        self._assert_loop_fenced(msl)

    def test_staged_before_the_loop(self) -> None:
        """32 x 64, S's rows in the Scalar layout: the QK op reads q's tile,
        staged once before the key loop, with no barrier of its own in the
        loop; the barriers before and after the loop order the tile's
        writes and reads."""
        msl = _attention((32, 64))
        self.assertNotIn("_mpp_lx", msl)
        loop = _key_loop(msl)
        self.assertNotIn(BARRIER, loop[: loop.index("_mpp_op_0.run(")])
        self._assert_loop_fenced(msl)

    def _assert_loop_fenced(self, msl: str) -> None:
        """A barrier right before the key loop and right after it."""
        start = msl.index("for (int offset_")
        self.assertTrue(msl[:start].rstrip().endswith(BARRIER))
        after = msl[start + len(_key_loop(msl)) :].lstrip()
        self.assertTrue(after.startswith("}"), after[:40])
        self.assertTrue(after[1:].lstrip().startswith(BARRIER), after[:120])

    def test_fast_math_folds(self) -> None:
        """Under ``fast_math`` the row max folds with MSL's ``max``: no NaN
        tests, over the lanes, which keep the tie-break of +0 against -0,
        and over the exchange."""
        msl = _attention((32, 128), kernel=attention_q_before_loop_fast)
        body = msl[msl.index("kernel void") :]
        self.assertNotIn("isunordered(", body)
        self.assertIn(
            "_lr = (_lr == _lx ? as_type<float>(as_type<uint>(_lr) & "
            "as_type<uint>(_lx)) : ::metal::max(_lr, _lx));",
            body,
        )
        self.assertIn("_lr = metal::max(_lr, _lxb[", body)

    def test_rows_split_between_simdgroups_on_the_cpu(self) -> None:
        """A layout the CPU has none for (``coop_layout._shared_rows_layout``:
        32 x 128 on 8 SIMD groups) keeps the rows in the Scalar layout, S
        materialized as before."""
        msl = _attention((32, 128), num_warps=8)
        self.assertIn("_mpp_mat", msl)
        self.assertNotIn("_mpp_lx", msl)
        self.assertNotIn("_mpp_lane", msl)

    def test_reductions_after_the_k_loop(self) -> None:
        """softmax(x @ y) of a K loop's accumulator: its row max and row sum
        in registers after the loop, read by the store at each element's row
        slot; one exchange each, the store's loop reading the lines."""
        x = torch.randn(32, 64, dtype=H)
        y = torch.randn(64, 128, dtype=H)
        config = helion.Config(block_sizes=[32, 32], num_warps=4, metal_matmul="mpp")
        msl = render_msl(matmul_softmax, (x, y), config)
        self.assertNotIn("_mpp_mat", msl)
        self.assertIn("threadgroup float _mpp_lx[512];", msl)
        self.assertRegex(msl, r"constexpr ushort _ls = 3;")

    def test_element_level_loops(self) -> None:
        """A held value that reads a partner tensor reads it at the element's
        slot; a line reduction that reads a staged vector has a barrier on
        each side, as an element loop does; and a plan whose only row
        reduction stays in the Scalar layout holds no value in registers."""
        x = torch.randn(32, 64, dtype=H)
        y, z = torch.randn(64, 128, dtype=H), torch.randn(64, 128, dtype=H)
        config = helion.Config(block_sizes=[32, 32], num_warps=4, metal_matmul="mpp")
        msl = render_msl(held_partner_sum, (x, y, z), config)
        self.assertIn("float _held_0[32];", msl)
        self.assertIn("b[_ei]", msl)
        w = torch.randn(8, 128, dtype=H)
        msl = render_msl(row_sum_of_column_shift, (x, y, w), config)
        self.assertIn("simd_shuffle_xor(_lr, 8)", msl)
        reduce = msl.index("float _line_")
        self.assertTrue(
            msl[:reduce].rstrip().endswith(BARRIER), msl[reduce - 200 : reduce]
        )
        msl = render_msl(
            held_beside_half_rows, (x, y, torch.zeros(32, dtype=H)), config
        )
        self.assertNotIn("float _held_", msl)

    def test_partner_held_value(self) -> None:
        """A loop over one accumulator that reads a value held of its
        partner reads it at the element's slot, as it reads the partner."""
        x = torch.randn(32, 64, dtype=H)
        y, z = torch.randn(64, 128, dtype=H), torch.randn(64, 128, dtype=H)
        config = helion.Config(block_sizes=[32, 32], num_warps=4, metal_matmul="mpp")
        msl = render_msl(held_partner_relu, (x, y, z), config)
        self.assertIn("float _held_0[", msl)
        self.assertNotRegex(msl, r"_held_0[^\[]")

    def test_grid_runs_beside_an_exchange_dont_fit(self) -> None:
        """The preflight beside a row exchange takes a body with a grid run
        not to fit, whose tile is sized only as the body is emitted, so such
        a pass retries without lines before MSL assembly could refuse it;
        the same body without the grid run fits."""
        launch = (32, 4, 1)
        for grid, fits in (("", True), (", grid=(0, 1)", False)):
            with self.subTest(grid=grid):
                body = ast.parse(f"{RUN}(op, a, b, acc{grid})").body
                self.assertEqual(assembled_buffers_fit(body, [], launch, 1024), fits)

    def test_line_input_in_the_scalar_layout(self) -> None:
        """A row sum whose input a column sum keeps in the Scalar layout
        leaves the plan without lines, rather than re-run a value no
        register holds."""
        x = torch.randn(64, 64, dtype=H)
        y = torch.randn(64, 128, dtype=H)
        config = helion.Config(block_sizes=[32], num_warps=4, metal_matmul="mpp")
        msl = render_msl(row_and_column_sums, (x, y), config)
        self.assertNotIn("_line_", msl)
        self.assertNotIn("_mpp_lane", msl)
        # A line read by a value whose other use keeps it in that layout.
        msl = render_msl(centered_column_sums, (x, y), config)
        self.assertNotIn("_line_", msl)
        self.assertNotIn("_mpp_lane", msl)

    def test_int_terms(self) -> None:
        """An int32 accumulator's elements stay int32 in a line reduction's
        terms (``auto``), converted where the kernel converts them."""
        x = torch.zeros(32, 64, dtype=torch.int8)
        y = torch.zeros(64, 128, dtype=torch.int8)
        config = helion.Config(block_sizes=[32, 16], num_warps=4, metal_matmul="mpp")
        msl = render_msl(int_row_sums, (x, y, 1 << 24), config)
        self.assertIn("simd_shuffle_xor(_lr, 8)", msl)
        self.assertIn("auto _fv = (*_it);", msl)
        self.assertNotIn("float _fv", msl)

    def test_no_row_reduction(self) -> None:
        """A kernel without row reductions plans no lines."""
        x = torch.randn(64, 64, dtype=H)
        y = torch.randn(64, 128, dtype=H)
        config = helion.Config(
            block_sizes=[32, 128, 32], num_warps=4, metal_matmul="mpp"
        )
        msl = render_msl(addmm_k_loop, (x, y), config)
        self.assertNotIn("_mpp_lane", msl)
        self.assertNotIn("_mpp_lx", msl)


if __name__ == "__main__":
    unittest.main()
