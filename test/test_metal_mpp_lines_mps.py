"""Row values of MPP results kept in registers (``metal/mpp_lines.py``) on
the GPU: attention's row max and row sum folded in registers over the
probed layouts of its ops (every SIMD group holding every row, rows split
between classes of SIMD groups, one SIMD group a row), with key and row
tails and a NaN in the scores, a softmax of a K loop's accumulator, an
online log-sum-exp, and held values and line reductions reading a partner
tensor or a staged vector; each against float64 on the CPU.  Which layouts
keep row values in registers is the GPU's: the expectations about it are
the M5 Max's, checked on that GPU only."""

from __future__ import annotations

import sys
import unittest

import pytest
import torch

import helion
from helion._compiler.metal import coop_layout
from helion._testing import skipUnlessBackends
from helion._testing.metal import attention_q_before_loop
from helion._testing.metal import attention_q_before_loop_fast
from helion._testing.metal import held_beside_half_rows
from helion._testing.metal import held_partner_sum
from helion._testing.metal import int_row_sums
from helion._testing.metal import row_sum_of_column_shift
from helion._testing.metal import run_with_msl
from helion._testing.metal_fragment import matmul_softmax
from helion._testing.metal_fragment import online_rescale
from helion._testing.metal_fragment import online_rescale_ref
from helion._testing.metal_fragment import row_lse

DEVICE = "mps"
H = torch.float16

# Metal kernels on macOS only: other backends' suites skip the module.
pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]
_requires_mps = unittest.skipUnless(
    sys.platform == "darwin" and torch.backends.mps.is_available(),
    "requires an Apple GPU",
)


def _config(block_sizes: list[int], num_warps: int) -> helion.Config:
    return helion.Config(
        block_sizes=block_sizes, num_warps=num_warps, metal_matmul="mpp"
    )


def _attention_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    s = q.cpu().double() @ k.cpu().double().transpose(1, 2)
    return torch.softmax(s, -1) @ v.cpu().double()


def _lines(msl: str) -> bool:
    """Whether the MSL folds row values in registers across a row's lanes."""
    return "simd_shuffle_xor(_lr, 1)" in msl


#: The GPU whose layouts the expectations about row values in registers
#: describe; another runs the same kernels against the same references.
_M5 = (
    sys.platform == "darwin"
    and torch.backends.mps.is_available()
    and (coop_layout.gpu_family() in ("M5", "M6"))
)


@pytest.mark.m5
@_requires_mps
class TestMppLinesMps(unittest.TestCase):
    def _close(self, out: torch.Tensor, ref: torch.Tensor, atol: float) -> None:
        torch.testing.assert_close(out.cpu().double(), ref, atol=atol, rtol=1e-2)

    def _lines_as_on_m5(self, msl: str, lines: bool = True) -> None:
        if _M5:
            self.assertEqual(_lines(msl), lines)

    def test_attention(self) -> None:
        """Attention over 200 keys in tiles of 128, 64 or 32 (a key tail) and
        176 query rows (a row tail but at 16-row tiles), on each layout its ops take
        on the M5 Max: every SIMD group holding every row (32 x 128 and 16 x
        128 on 4), rows split between two classes of SIMD groups (64 x 64 on
        4 and 8), one SIMD group per row block (128 x 32 on 4 at a head dim
        of 32: no exchange), and ops whose rows lie differently (32 x 64 on
        4, and 128 x 32 on 4 at a head dim of 128: the PV op's rows lie
        apart from the QK op's), which keep them in the Scalar layout."""
        torch.manual_seed(0)
        inputs = {
            d: tuple(
                torch.randn(2, rows, d, device=DEVICE, dtype=H)
                for rows in (176, 200, 200)
            )
            for d in (32, 128)
        }
        refs = {d: _attention_ref(*args) for d, args in inputs.items()}
        for block_sizes, num_warps, d, lines in (
            ([32, 128], 4, 128, True),
            ([16, 128], 4, 128, True),
            ([64, 64], 4, 128, True),
            ([64, 64], 8, 128, True),
            ([128, 32], 4, 32, True),
            ([32, 64], 4, 128, False),
            ([128, 32], 4, 128, False),
        ):
            with self.subTest(block_sizes=block_sizes, num_warps=num_warps, d=d):
                out, _, msl = run_with_msl(
                    attention_q_before_loop,
                    inputs[d],
                    _config(block_sizes, num_warps),
                    module_key=f"lines_{block_sizes}_{num_warps}_{d}",
                )
                self._close(out, refs[d], atol=2e-2)
                self._lines_as_on_m5(msl, lines)

    def test_attention_fast_math(self) -> None:
        """Under ``fast_math`` (MSL's max, the lanes keeping their tie-break,
        its fast exp and division), 32 x
        128 on 4 SIMD groups and 64 x 64 on 8, over a key tail; 32 x 64 on
        4, whose rows the M5 Max keeps in the Scalar layout (its threadgroup
        reductions); and the fragment lowering's lines, which every GPU
        keeps."""
        torch.manual_seed(2)
        args = tuple(
            torch.randn(2, rows, 128, device=DEVICE, dtype=H) for rows in (64, 200, 200)
        )
        ref = _attention_ref(*args)
        for block_sizes, num_warps, lowering, lines in (
            ([32, 128], 4, "mpp", True),
            ([64, 64], 8, "mpp", True),
            ([32, 64], 4, "mpp", False),
            ([16, 64], 1, "fragment", True),
        ):
            with self.subTest(block_sizes=block_sizes, num_warps=num_warps):
                config = helion.Config(
                    block_sizes=block_sizes, num_warps=num_warps, metal_matmul=lowering
                )
                out, _, msl = run_with_msl(
                    attention_q_before_loop_fast,
                    args,
                    config,
                    f"lines_fast_{lowering}_{block_sizes[0]}_{block_sizes[1]}",
                )
                self._close(out, ref, atol=2e-2)
                if lowering == "fragment":
                    # Fragment lines keep every GPU's rows, as the atom lays
                    # them out.
                    self.assertEqual(_lines(msl), lines)
                else:
                    self._lines_as_on_m5(msl, lines)
                self.assertNotIn("isunordered(", msl)
                # A max over a row's lanes keeps the tie-break of +0 and -0.
                self.assertNotRegex(msl, r"max\(_lr, simd_shuffle_xor")

    def test_int_terms(self) -> None:
        """A line reduction's terms keep the accumulator's int32 type until
        the kernel converts them: each row's accumulator is 2**24 + 1, past
        float32's exact integers, and (acc - 2**24) sums to 128 per row.
        On the M5 only: earlier GPUs' MPP int8 matmuls round the accumulator
        past 2**24 with or without lines (KNOWN_GAPS.md,
        metal-mpp-int8-accumulates-through-float-before-m5)."""
        if not _M5:
            self.skipTest("MPP's int32 accumulator is exact past 2**24 on M5 only")
        k = 1072
        x = torch.zeros(32, k, dtype=torch.int8)
        y = torch.zeros(k, 128, dtype=torch.int8)
        x[:, :1064] = 127  # 1040 * 127 * 127 + 24 * 127 * 1 + 9 = 2**24 + 1
        y[:1040] = 127
        y[1040:1064] = 1
        x[:, 1064], y[1064] = 9, 1
        out, _, msl = run_with_msl(
            int_row_sums,
            (x.to(DEVICE), y.to(DEVICE), 1 << 24),
            _config([32, 16], 4),
            "lines_int",
        )
        self._lines_as_on_m5(msl)
        torch.testing.assert_close(out.cpu(), torch.full((32,), 128.0))

    def test_attention_nan(self) -> None:
        """A NaN in one query row's scores makes that row NaN, as in eager
        PyTorch, and leaves the other rows right: the row max of the
        registers propagates it."""
        torch.manual_seed(1)
        q = torch.randn(2, 32, 128, device=DEVICE, dtype=H)
        k = torch.randn(2, 256, 128, device=DEVICE, dtype=H)
        v = torch.randn(2, 256, 128, device=DEVICE, dtype=H)
        q[1, 5, 7] = float("nan")
        ref = _attention_ref(q, k, v)
        out, _, msl = run_with_msl(
            attention_q_before_loop, (q, k, v), _config([32, 128], 4), "lines_nan"
        )
        self._lines_as_on_m5(msl)
        out = out.cpu().double()
        self.assertTrue(torch.equal(out.isnan(), ref.isnan()))
        self.assertTrue(out[1, 5].isnan().all())
        finite = ~ref.isnan()
        torch.testing.assert_close(out[finite], ref[finite], atol=2e-2, rtol=1e-2)

    def test_softmax_after_k_loop(self) -> None:
        """softmax(x @ y) of a K loop's accumulator over 13 rows (a 16-row
        tile's rows past the block skipped) and 128 columns, its row max and
        sum folded after the loop."""
        torch.manual_seed(2)
        x = torch.randn(13, 64, device=DEVICE, dtype=H)
        y = torch.randn(64, 128, device=DEVICE, dtype=H)
        out, _, msl = run_with_msl(
            matmul_softmax, (x, y), _config([16, 32], 4), "lines_softmax"
        )
        self._lines_as_on_m5(msl)
        ref = torch.softmax(x.cpu().double() @ y.cpu().double(), 1)
        self._close(out, ref, atol=1e-3)

    def test_online_rows(self) -> None:
        """Float32 operands: a log-sum-exp online over N tiles of 64 with an N
        tail (N = 200), and an accumulator rescaled by the running row max
        before each N tile's op, row values carried by the N loop."""
        torch.manual_seed(3)
        x = torch.randn(32, 64, device=DEVICE) * 0.3
        y = torch.randn(64, 200, device=DEVICE) * 0.3
        out, _, msl = run_with_msl(row_lse, (x, y), _config([32, 64], 2), "lines_lse")
        self._lines_as_on_m5(msl)
        ref = torch.logsumexp(x.cpu().double() @ y.cpu().double(), 1)
        self._close(out, ref, atol=2e-3)
        args = tuple(
            torch.randn(*shape, device=DEVICE) * 0.3
            for shape in ((32, 64), (64, 128), (32, 128), (128, 64))
        )
        out, _, msl = run_with_msl(
            online_rescale, args, _config([32, 64], 2), "lines_rescale"
        )
        self._lines_as_on_m5(msl)
        self._close(out, online_rescale_ref(*args, block_n=64), atol=2e-2)

    @unittest.skipUnless(_M5, "the CPU's layout is the M5 Max's")
    def test_cpu_layout_is_the_gpus(self) -> None:
        """The layout the CPU gives a destination whose rows every SIMD
        group holds (``coop_layout._shared_rows_layout``) is the one the GPU
        probe reads: element for element on half and bfloat operands, and
        the same rows (``coop_layout.row_layout``) on float ones, whose
        elements lie in another order."""
        # The CPU model's domain: 16 and 32 rows, at the fewest and more
        # columns per SIMD group, on 1, 2, 4 and 8 SIMD groups.
        for m, n, simdgroups in (
            (16, 64, 4),
            (32, 128, 4),
            (16, 128, 4),
            (32, 64, 2),
            (16, 128, 8),
            (32, 128, 1),
        ):
            cpu = coop_layout._shared_rows_layout(m, n, simdgroups)
            for dtype in ("half", "bfloat", "float"):
                with self.subTest(m=m, n=n, simdgroups=simdgroups, dtype=dtype):
                    op = coop_layout.DestinationOp.of_acc(
                        (m, n, 64),
                        (dtype, dtype, "float"),
                        (False, True),
                        (False, False),
                    )
                    gpu = coop_layout.destination_elements(op, simdgroups, True)
                    if dtype == "float":
                        gpu_rows = coop_layout.row_layout(gpu, simdgroups, m)
                        cpu_rows = coop_layout.row_layout(cpu, simdgroups, m)
                        assert gpu_rows is not None and cpu_rows is not None
                        self.assertEqual(gpu_rows[0], cpu_rows[0])
                    else:
                        self.assertEqual(gpu, cpu)

    def test_element_level_loops(self) -> None:
        """A value held over one accumulator's elements that reads its
        partner's, a line reduction whose elements read a staged column
        vector, and a plan whose only row reduction stays in the Scalar
        layout (no line holds half), at 32 x 128 on 4 SIMD groups."""
        torch.manual_seed(4)
        x = torch.randn(32, 64, device=DEVICE, dtype=H)
        y = torch.randn(64, 128, device=DEVICE, dtype=H)
        z = torch.randn(64, 128, device=DEVICE, dtype=H)
        w = torch.randn(8, 128, device=DEVICE, dtype=H)
        xd, yd, zd, wd = (t.cpu().double() for t in (x, y, z, w))
        config = _config([32, 32], 4)
        (out, out2, rows), _, msl = run_with_msl(
            held_partner_sum, (x, y, z), config, "lines_partner"
        )
        self._lines_as_on_m5(msl)
        ref = xd @ yd + xd @ zd
        self._close(out, ref, atol=2e-2)
        self._close(out2, 2 * ref, atol=4e-2)
        self._close(rows, (xd @ yd).sum(-1), atol=2e-1)
        out, _, msl = run_with_msl(
            row_sum_of_column_shift, (x, y, w), config, "lines_vec"
        )
        self._lines_as_on_m5(msl)
        self._close(out, ((xd @ yd) * 0.5 + wd.amax(0)[None, :]).sum(-1), atol=2e-1)
        rows = torch.zeros(32, device=DEVICE, dtype=H)
        (out, out2), _, msl = run_with_msl(
            held_beside_half_rows, (x, y, rows), config, "lines_half"
        )
        self.assertFalse(_lines(msl))
        e = ((xd @ yd) * 0.1).exp()
        self._close(out, e, atol=1e-2)
        self._close(out2, 2 * e, atol=2e-2)
        self._close(rows, (xd @ yd).sum(-1), atol=2.0)


if __name__ == "__main__":
    unittest.main()
