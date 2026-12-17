"""``hl.barrier()`` on Metal: ticketed phases in one flat launch
(``metal/ticketed_phases.py``), run on the GPU.  What codegen plans for them
is checked without one in ``test_metal_phase_codegen.py``."""

from __future__ import annotations

import sys
import unittest

import pytest
import torch

import helion
from helion._testing import code_and_output
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import run_with_msl
from helion._testing.metal_phases import matvec_then_norm
from helion._testing.metal_phases import pingpong
from helion._testing.metal_phases import row_sums_then_scale
from helion._testing.metal_phases import scale_by_first
from helion._testing.metal_phases import scale_then_matmul
from helion._testing.metal_phases import scale_then_reverse
from helion._testing.metal_phases import shift_through
from helion._testing.metal_phases import split_attention
from helion._testing.metal_phases import split_k_mm
from helion._testing.metal_phases import split_rows_then_sum
from helion._testing.metal_phases import three_phases
from helion._testing.metal_phases import tile_topk_then_scale

# Metal runs on macOS only: CI's Linux jobs skip the whole file, and other
# backends' runs on a Mac skip it too.
pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]

DEVICE = "mps"


def _pingpong_ref(a: torch.Tensor) -> torch.Tensor:
    for _ in range(4):
        a = a.flip(0) * 0.5 + 1.0
    return a


@unittest.skipUnless(torch.backends.mps.is_available(), "requires a Metal GPU")
class TestMetalPhases(unittest.TestCase):
    def test_pingpong(self) -> None:
        """Bit-exact at grids far beyond what the GPU keeps resident (16384
        threadgroups per phase at 1 << 20): no deadlock and no stale reads."""
        for n, block in ((4096, 64), (1 << 20, 64), (1 << 20, 256)):
            a = torch.randn(n, device=DEVICE)
            expected = _pingpong_ref(a.clone())
            _, out = code_and_output(
                pingpong,
                (a, torch.empty_like(a)),
                block_sizes=[block] * 4,
                pid_type="flat",
            )
            torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_scalar_tensor_handed_on(self) -> None:
        """Phase 1 reads the 0-d tensor phase 0 wrote, across 64
        threadgroups."""
        x = torch.randn(4096, device=DEVICE)
        scale = torch.zeros((), device=DEVICE)
        _, out = code_and_output(
            scale_by_first, (x, scale), block_sizes=[1, 64], pid_type="flat"
        )
        torch.testing.assert_close(scale, x[0] * 2.0, rtol=0, atol=0)
        torch.testing.assert_close(out, x * (x[0] * 2.0), rtol=0, atol=0)

    def test_roots_and_views(self) -> None:
        x = torch.randn(64, 96, device=DEVICE)
        _, out = code_and_output(
            row_sums_then_scale,
            (x,),
            block_sizes=[1, 128, 4, 32],
            pid_type="flat",
        )
        expected = x * 2.0 + x.sum(-1).flip(0)[:, None]
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)

    def test_root_layouts(self) -> None:
        """Roots with different thread layouts (32 x 8 and 256) run on one
        flat 256-thread launch, each with its own ``tid``."""
        x = torch.randn(4, 512, device=DEVICE)
        w = torch.randn(1024, 512, device=DEVICE)
        _, out = code_and_output(
            matvec_then_norm,
            (x, w),
            block_sizes=[32, 256, 4, 8, 1],
            num_threads=[32, 256, 1, 8, 1],
            num_warps=8,
            pid_type="flat",
        )
        y = x @ w.T
        expected = y * torch.rsqrt((y * y).mean(-1, keepdim=True))
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)

    def test_topk_root_layout(self) -> None:
        """A ``torch.topk`` root laid out 4 x 64 beside a 256 x 1 one, on
        one flat launch: each tile row's top 4 matches torch."""
        x = torch.randn(16, 128, device=DEVICE)
        y = torch.randn(1024, device=DEVICE)
        _, (vals, out) = code_and_output(
            tile_topk_then_scale,
            (x, y.clone()),
            block_sizes=[256],
            num_warps=8,
            pid_type="flat",
        )
        expected = torch.topk(x.view(16, 2, 64), 4, dim=-1).values
        torch.testing.assert_close(vals, expected, rtol=0, atol=0)
        torch.testing.assert_close(out, y * 2)

    def test_partial_lines(self) -> None:
        """Tiles of 16 fp32 (half a 128-byte line): ``x``, updated in place
        in phase 0, and ``y``, written there, are read back reversed in phase
        1 through their coherent aliases, bit-exact; ``out`` keeps plain
        access."""
        x = torch.randn(1 << 16, device=DEVICE)
        expected_x = x * 2.0 + 1.0
        expected = (expected_x + expected_x * 0.5).flip(0)
        out, _, msl = run_with_msl(
            scale_then_reverse,
            (x, torch.empty_like(x)),
            helion.Config(block_sizes=[16, 16], pid_type="flat"),
        )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        self.assertIn("x__coherent", msl)
        self.assertIn("y__coherent", msl)
        self.assertNotIn("out__coherent", msl)

    def test_surplus_threads(self) -> None:
        """Block 1 beside block 64: phase 0's in-place update lands once,
        though its root runs on all 64 threads of the launch."""
        x = torch.randn(1 << 12, device=DEVICE)
        expected_x = x * 2.0 + 1.0
        expected = (expected_x + expected_x * 0.5).flip(0)
        out, _, _ = run_with_msl(
            scale_then_reverse,
            (x, torch.empty_like(x)),
            helion.Config(block_sizes=[1, 64], pid_type="flat"),
        )
        torch.testing.assert_close(x, expected_x, rtol=0, atol=0)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_coherent_mpp_operand(self) -> None:
        """An MPP matmul stages the operand an earlier phase wrote, as it does
        every operand the kernel writes, through its coherent alias."""
        x = torch.randn(64, 64, device=DEVICE, dtype=torch.float16)
        w = torch.randn(64, 64, device=DEVICE, dtype=torch.float16)
        out, _, msl = run_with_msl(
            scale_then_matmul,
            (x, w),
            helion.Config(block_sizes=[16, 64, 32, 32, 32], pid_type="flat"),
        )
        self.assertIn("matmul2d", msl)
        self.assertIn("xs__coherent[", msl)
        self.assertNotIn("tensor<device coherent", msl)
        expected = (x * 2.0).float() @ w.float()
        torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-2)

    def test_narrow_matmul_roots(self) -> None:
        """Matmul phases whose roots lay out fewer threads than the launch:
        the split-K example (an MPP root of one thread, then a 128-thread sum
        of the partials) at three splits, and an 8 x 16 matmul root in a
        64 x 16 launch."""
        split_k_matmul = import_example("split_k_barrier").split_k_matmul
        for m, n, split_k, block_sizes in (
            (16, 16, 64, [16, 16, 16, 1, 1]),
            (32, 32, 16, [8, 8, 16, 1, 1]),
            (16, 16, 256, [16, 16, 32, 2, 1]),
        ):
            a = torch.randn(m, 4096, device=DEVICE)
            b = torch.randn(4096, n, device=DEVICE)
            with self.subTest(split_k=split_k, block_sizes=block_sizes):
                out, _, _ = run_with_msl(
                    split_k_matmul,
                    (a, b),
                    helion.Config(
                        block_sizes=block_sizes,
                        reduction_loops=[1024],
                        split_k=split_k,
                        pid_type="flat",
                    ),
                )
                torch.testing.assert_close(out, a @ b, rtol=1e-3, atol=1e-2)
        x = torch.randn(64, 64, device=DEVICE, dtype=torch.float16)
        w = torch.randn(64, 64, device=DEVICE, dtype=torch.float16)
        out, _, _ = run_with_msl(
            scale_then_matmul,
            (x, w),
            helion.Config(block_sizes=[1, 64, 32, 32, 32], pid_type="flat"),
        )
        expected = (x * 2.0).float() @ w.float()
        torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-2)

    def test_empty_phases(self) -> None:
        """A phase with no tasks raises no flag: the next phase waits for the
        last earlier phase that has tasks instead of spinning forever (an
        empty input, an MoE expert without tokens)."""
        for n, m in ((4096, 0), (0, 4096), (4096, 4096)):
            a = torch.randn(n, device=DEVICE)
            b = torch.randn(m, device=DEVICE)
            expected = ((a + 1.0) * 3.0).flip(0)
            expected_b = b * 2.0
            with self.subTest(n=n, m=m):
                _, out = code_and_output(
                    three_phases, (a, b), block_sizes=[64, 64, 64], pid_type="flat"
                )
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
                torch.testing.assert_close(b, expected_b, rtol=0, atol=0)

    def test_per_tile_completion(self) -> None:
        """The last arriver of each row tile adds its chunks: right at 0, 1
        and 16 chunks (0: phase 1 runs alone), over 4096 threadgroups at 16
        chunks, and on every call (the counters reset themselves)."""
        x = torch.randn(4096, 1000, device=DEVICE)
        config = helion.Config(block_sizes=[16, 64], pid_type="flat")
        expected = x.sum(-1)
        for chunks in (0, 1, 16):
            out = torch.empty(4096, device=DEVICE)
            fn = split_rows_then_sum.bind((x, out, chunks)).compile_config(config)
            with self.subTest(chunks=chunks):
                for _ in range(3):
                    out.fill_(float("nan"))
                    fn(x, out, chunks)
                    torch.testing.assert_close(
                        out,
                        expected if chunks else torch.zeros_like(out),
                        rtol=1e-5,
                        atol=1e-4,
                    )

    def test_per_tile_counters_reset(self) -> None:
        """10,000 calls in a row on the counters zeroed once: each completed
        launch leaves them zero for the next."""
        x = torch.randn(256, 300, device=DEVICE)
        out = torch.empty(256, device=DEVICE)
        config = helion.Config(block_sizes=[16, 64], pid_type="flat")
        fn = split_rows_then_sum.bind((x, out, 3)).compile_config(config)
        expected = x.sum(-1)
        for i in range(10_000):
            fn(x, out, 3)
            if i % 1000 == 999:
                torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-4)
                out.fill_(float("nan"))

    def test_per_tile_view_overlapping_itself(self) -> None:
        """Phase 1 reads column 1 of a view whose rows overlap, which is the
        next row's column 0: every row sees the next one's write."""
        config = helion.Config(block_sizes=[16], pid_type="flat")
        x = torch.randn(256, device=DEVICE)
        for _ in range(3):
            buf = torch.full((257,), 7.0, device=DEVICE)
            scratch = buf.as_strided((256, 2), (1, 1))
            out, _, msl = run_with_msl(shift_through, (x, scratch), config)
            self.assertIn("_tile_key_each", msl)
            torch.testing.assert_close(out[:255], x[1:])

    def test_per_tile_streams(self) -> None:
        """One compiled per-tile kernel on two MPS streams in turn: each
        stream has counters of its own."""
        x = torch.randn(1024, 300, device=DEVICE)
        y = torch.randn(1024, 300, device=DEVICE)
        config = helion.Config(block_sizes=[16, 64], pid_type="flat")
        out_x = torch.empty(1024, device=DEVICE)
        out_y = torch.empty(1024, device=DEVICE)
        fn = split_rows_then_sum.bind((x, out_x, 4)).compile_config(config)
        # The inputs, written on the current stream, are ready for the others.
        torch.mps.synchronize()
        streams = [torch.mps.Stream(), torch.mps.Stream()]
        for _ in range(20):
            with torch.mps.stream(streams[0]):
                fn(x, out_x, 4)
            with torch.mps.stream(streams[1]):
                fn(y, out_y, 4)
        torch.mps.synchronize()
        torch.testing.assert_close(out_x, x.sum(-1), rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(out_y, y.sum(-1), rtol=1e-5, atol=1e-4)

    def test_ticketed_barrier_choice(self) -> None:
        """``metal_barrier="ticketed"`` keeps the ticketed launch for a kernel
        the per-tile proof holds for."""
        x = torch.randn(1024, 1000, device=DEVICE)
        out = torch.empty(1024, device=DEVICE)
        config = helion.Config(
            block_sizes=[16, 64], pid_type="flat", metal_barrier="ticketed"
        )
        result, _, msl = run_with_msl(split_rows_then_sum, (x, out, 8), config)
        self.assertIn("helion_phase::wait(", msl)
        self.assertNotIn("helion_phase::arrive_tile(", msl)
        torch.testing.assert_close(result, x.sum(-1), rtol=1e-5, atol=1e-4)

    def test_per_tile_matmul(self) -> None:
        """Split-K MPP matmul: each output tile's last K chunk adds the
        partials its element loop stored, which the other chunks' threads
        wrote."""
        a = torch.randn(64, 512, device=DEVICE, dtype=torch.float16)
        b = torch.randn(512, 48, device=DEVICE, dtype=torch.float16)
        out, _, msl = run_with_msl(
            split_k_mm,
            (a, b, 4),
            helion.Config(
                block_sizes=[16, 16, 32], metal_matmul="mpp", pid_type="flat"
            ),
        )
        self.assertIn("helion_phase::arrive_tile(_helion_phase_state", msl)
        self.assertIn("matmul2d", msl)
        torch.testing.assert_close(out, a.float() @ b.float(), rtol=1e-3, atol=1e-2)

    def test_coherent_lane_loads(self) -> None:
        """Split-key attention whose merge reads four partials at a time
        through the coherent alias: right with ``o`` aligned for the vector
        and with it one element off (the element-wise fallback)."""
        q = torch.randn(32, 64, device=DEVICE)
        k = torch.randn(512, 64, device=DEVICE)
        v = torch.randn(512, 64, device=DEVICE)
        expected = torch.softmax(q @ k.T, -1) @ v
        config = helion.Config(
            block_sizes=[16, 64, 32],
            num_threads=[16, 8, 8],
            metal_matmul="scalar",
            pid_type="flat",
        )
        for offset in (0, 1):
            buf = torch.empty(4 * 32 * 64 + 1, device=DEVICE)
            o = buf[offset : offset + 4 * 32 * 64].view(4, 32, 64)
            with self.subTest(offset=offset):
                out, _, msl = run_with_msl(split_attention, (q, k, v, o), config)
                self.assertIn("helion_phase::load4(o__coherent", msl)
                torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)

    def test_per_tile_shared_storage(self) -> None:
        """Row sums written into a view of the input they sum: the per-tile
        launch runs phase 1 after all of phase 0, so every row sums the input
        as it was, and the next call with separate tensors is per tile
        again."""
        config = helion.Config(block_sizes=[16, 64], pid_type="flat")
        x = torch.randn(256, 1000, device=DEVICE)
        expected = x.sum(-1)
        fn = split_rows_then_sum.bind((x, torch.empty(256, device=DEVICE), 5))
        fn = fn.compile_config(config)
        for _ in range(3):
            y = x.clone()
            out = fn(y, y.view(-1)[:256], 5)
            torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-3)
            torch.testing.assert_close(
                fn(x, torch.empty(256, device=DEVICE), 5),
                expected,
                rtol=1e-4,
                atol=1e-3,
            )


if __name__ == "__main__":
    unittest.main()
