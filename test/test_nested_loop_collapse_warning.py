"""Tests for the nested-loop grid-collapse diagnostic.

A ``hl.tile`` loop nested under ``hl.grid`` collapses to an in-kernel
``tl.range`` loop, so the launch grid only covers the outer ``hl.grid``
iterations.  The compiler must warn (``helion.exc.NestedTileUnderGridCollapse``)
unless the nested loop is a genuine reduction (loop-carried accumulator) or is
silenced via ``ignore_warnings``.  Tile loops nested under a *tile* root are
deliberately not flagged: those routinely consume a preceding in-kernel stage
(softmax two-pass) and cannot be flattened to the grid.
"""

from __future__ import annotations

import contextlib
import io
import unittest

import torch

import helion
from helion import exc
from helion._compiler.type_propagation import _device_loop_has_carried_state
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
import helion.language as hl


def _grouped_gemm_nested(A, B, group_offsets, capacity):
    """The issue's shape: tiles nested under an ``hl.grid`` group loop."""
    total_M, K = A.shape
    G = group_offsets.size(0) - 1
    N = B.size(2)
    out = torch.zeros([total_M, N], dtype=A.dtype, device=A.device)
    for g in hl.grid(G):
        start = group_offsets[g]
        end = group_offsets[g + 1]
        for tile_m in hl.tile(capacity):
            rows = start + tile_m.index
            m_ok = rows < end
            for tile_n in hl.tile(N):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(K):
                    acc = torch.addmm(
                        acc,
                        hl.load(A, [rows, tile_k], extra_mask=m_ok[:, None]),
                        hl.load(B, [g, tile_k, tile_n]),
                    )
                hl.store(
                    out, [rows, tile_n], acc.to(out.dtype), extra_mask=m_ok[:, None]
                )
    return out


def _matmul_tiled_k(A, B):
    """Canonical matmul: the nested tile loop is a k-reduction, not collapsed
    parallelism."""
    M, K = A.shape
    N = B.size(1)
    out = torch.zeros([M, N], dtype=A.dtype, device=A.device)
    for tile_m, tile_n in hl.tile([M, N]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(K):
            acc = torch.addmm(acc, A[tile_m, tile_k], B[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _grid_scan_under_tile(X):
    """A nested ``hl.grid`` scalar loop under a tile: documented sequential
    scalar iteration, must not warn even though the scan carries no state."""
    M, N = X.shape
    out = torch.zeros([M], dtype=torch.float32, device=X.device)
    for tile_m in hl.tile(M):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for k in hl.grid(N):
            acc = acc + X[tile_m, k].to(torch.float32)
        out[tile_m] = acc
    return out


def _carried_sum_under_grid(X):
    """Tile loop under ``hl.grid`` whose accumulator is carried across tile
    iterations: the sequential order is required, so it must not warn."""
    M, K = X.shape
    out = torch.zeros([M], dtype=torch.float32, device=X.device)
    for g in hl.grid(M):
        acc = hl.zeros([1], dtype=torch.float32)
        for tile_k in hl.tile(K):
            acc = acc + X[g, tile_k].to(torch.float32).sum()
        out[g] = acc.sum()
    return out


def _run_and_capture_stderr(kernel: helion.Kernel, args: tuple[object, ...]) -> str:
    buffer = io.StringIO()
    with contextlib.redirect_stderr(buffer):
        kernel(*args)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return buffer.getvalue()


@onlyBackends(["triton"])
class TestNestedLoopCollapseWarning(TestCase):
    def setUp(self) -> None:
        super().setUp()
        torch.manual_seed(0)
        self.capacity = 32
        counts = [20, 32, 0, 15]
        starts = [0]
        for rows in counts:
            starts.append(starts[-1] + rows)
        self.total = starts[-1]
        self.group_offsets = torch.tensor(starts, device=DEVICE, dtype=torch.int32)
        self.A = torch.randn(self.total, 64, device=DEVICE, dtype=torch.bfloat16)
        self.B = torch.randn(4, 64, 64, device=DEVICE, dtype=torch.bfloat16)
        self.X = torch.randn(64, 64, device=DEVICE, dtype=torch.bfloat16)

    def _grouped_kernel(
        self, ignore_warnings: list[type[exc.BaseWarning]] | None = None
    ) -> helion.Kernel:
        if ignore_warnings is not None:
            return helion.kernel(
                _grouped_gemm_nested,
                static_shapes=False,
                autotune_effort="none",
                ignore_warnings=ignore_warnings,
            )
        return helion.kernel(
            _grouped_gemm_nested, static_shapes=False, autotune_effort="none"
        )

    @skipIfRefEager("Warning is emitted by the compiler frontend only")
    def test_warns_once_unless_ignored(self) -> None:
        # The warning fires once (the deeper tile loop is covered by the
        # flagged enclosing loop, and the fixed-point second pass must not
        # duplicate it), names the flattening recipe, and ignore_warnings
        # silences it.
        args = (self.A, self.B, self.group_offsets, self.capacity)
        text = _run_and_capture_stderr(self._grouped_kernel(), args)
        self.assertEqual(text.count("WARNING[NestedTileUnderGridCollapse]"), 1)
        self.assertIn("padded row space", text)
        self.assertIn("tile.begin // capacity", text)
        ignored = self._grouped_kernel(
            ignore_warnings=[exc.NestedTileUnderGridCollapse]
        )
        text = _run_and_capture_stderr(ignored, args)
        self.assertNotIn("NestedTileUnderGridCollapse", text)

    @skipIfRefEager("Warning is emitted by the compiler frontend only")
    def test_quiet_for_legitimate_shapes(self) -> None:
        # No warning for: a tiled-K matmul (the k-loop is carried, and
        # tile-under-tile nesting is out of scope since stage-2 loops like
        # softmax two-pass cannot be flattened to the grid); a nested hl.grid
        # scalar scan (the documented sequential scalar loop); and a carried
        # reduction under hl.grid (the sequential order is required).
        cases = [
            (
                helion.kernel(
                    _matmul_tiled_k, static_shapes=True, autotune_effort="none"
                ),
                (self.A[:32], self.B[0]),
            ),
            (
                helion.kernel(
                    _grid_scan_under_tile, static_shapes=True, autotune_effort="none"
                ),
                (self.X,),
            ),
            (
                helion.kernel(
                    _carried_sum_under_grid, static_shapes=False, autotune_effort="none"
                ),
                (self.X,),
            ),
        ]
        for kernel, args in cases:
            with self.subTest(kernel.fn.__name__):
                text = _run_and_capture_stderr(kernel, args)
                self.assertNotIn("NestedTileUnderGridCollapse", text)

        # The carry analysis must treat ``buf[tile] += v`` (a buffer read
        # before its element update) as carried, matching the liveness used
        # by the device-AST rename pass; the opposite direction (a pure store
        # carries nothing) is exercised by the warn test, whose flagged kernel
        # body ends in a store.
        import ast

        tree = ast.parse(
            "def f(buf, X):\n    for t in hl.tile(N):\n        buf[t] += X[t]\n"
        )
        loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For))
        self.assertTrue(_device_loop_has_carried_state(loop))


if __name__ == "__main__":
    unittest.main()
