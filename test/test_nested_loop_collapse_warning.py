"""Tests for the nested-loop grid-collapse diagnostic.

A ``hl.tile`` loop nested under a root ``hl.grid`` collapses to an in-kernel
``tl.range`` loop, so the launch grid only covers the outer ``hl.grid``
iterations.  The compiler must warn (``helion.exc.NestedTileUnderGridCollapse``)
unless the nested loop is a genuine reduction (loop-carried accumulator) or is
silenced via ``ignore_warnings``.  The warning is emitted after device IR
lowering, skipping loops whose blocks ended up in the launch grid via a
backend promotion pass.  Loops whose outermost device loop is a *tile* root
are deliberately not flagged: those routinely consume a preceding in-kernel
stage (softmax two-pass) and cannot be flattened to the grid.  Kernels
whose enclosing ``hl.grid`` loops are all a literal ``hl.grid(1)`` are
exempt as well: a single program is what the author asked for there.
"""

from __future__ import annotations

import contextlib
import io
import types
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


def _independent_tile_under_tile_root(X: torch.Tensor) -> torch.Tensor:
    """A tile root with an independent nested tile loop: never flagged.
    Stage-order loops like this (tile under tile) cannot be flattened to
    the launch grid, which is why the check is grid-root-only."""
    N = X.size(0)
    out = torch.zeros_like(X)
    for _tile_r in hl.tile(4, block_size=1):
        for tile_c in hl.tile(N, block_size=128):
            out[tile_c] = X[tile_c] * 2.0
    return out


def _tile_under_grid_under_grid(X: torch.Tensor) -> torch.Tensor:
    """An independent tile loop under a grid nested in a grid: the inner
    ``hl.grid`` is a sequential scalar loop, so the tile work is still
    collapsed inside each outer program and must warn."""
    M = X.size(0)
    N = X.size(1)
    out = torch.zeros_like(X)
    for g in hl.grid(M // 8):
        for r in hl.grid(8):
            for tile in hl.tile(N, block_size=64):
                out[8 * g + r, tile] = X[8 * g + r, tile] * 2.0
    return out


def _tile_under_nested_grid_under_tile(X: torch.Tensor) -> torch.Tensor:
    """Grid nested under a TILE root with a tile inside it: never flagged.
    The launch grid comes from the tile root, not the ``hl.grid``, so the
    warning would describe a launch grid this kernel does not have."""
    N = X.size(1)
    out = torch.zeros_like(X)
    for tile_b in hl.tile(4, block_size=1):
        for g in hl.grid(8):
            for tile in hl.tile(N, block_size=64):
                row = 8 * tile_b.begin + g
                out[row, tile] = X[row, tile] * 2.0
    return out


def _unit_grid_around_real_grid(X: torch.Tensor) -> torch.Tensor:
    """``hl.grid(1)`` wrapping a real ``hl.grid``: the exemption covers a
    kernel only when EVERY enclosing grid is literal-1; here the real grid
    launches the programs and the tile loop collapses inside each."""
    M = X.size(0)
    N = X.size(1)
    out = torch.zeros_like(X)
    for _ in hl.grid(1):
        for r in hl.grid(M):
            for tile in hl.tile(N, block_size=64):
                out[r, tile] = X[r, tile] * 2.0
    return out


def _real_grid_around_unit_grid(X: torch.Tensor) -> torch.Tensor:
    """Mirror case: a literal ``hl.grid(1)`` nested INSIDE a real
    ``hl.grid``.  Only the innermost grid is literal, so the exemption
    must not apply (the outer grid launches the programs and everything
    below it runs serially)."""
    M = X.size(0)
    N = X.size(1)
    out = torch.zeros_like(X)
    for r in hl.grid(M):
        for _ in hl.grid(1):
            for tile in hl.tile(N, block_size=64):
                out[r, tile] = X[r, tile] * 2.0
    return out


def _literal_four_grid_root(X: torch.Tensor) -> torch.Tensor:
    """A literal extent that is not 1 launches 4 programs; only the
    single-program ``hl.grid(1)`` is exempt, so this must warn."""
    N = X.size(0)
    out = torch.zeros_like(X)
    for _ in hl.grid(4):
        for tile in hl.tile(N, block_size=128):
            out[tile] = X[tile] * 2.0
    return out


def _metadata_read_store_under_grid(X: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Independent tile loop under ``hl.grid`` whose only tensor-metadata
    read is ``out.dtype`` in the store.  Metadata reads are not data
    dependencies, so this must still warn (a check that treated ``out`` as
    read-before-write would miss it)."""
    M = X.size(0)
    N = X.size(1)
    for g in hl.grid(M):
        for tile in hl.tile(N, block_size=64):
            out[g, tile] = X[g, tile].to(out.dtype)
    return out


def _unit_grid_stage_accumulate(X: torch.Tensor) -> torch.Tensor:
    """Pallas-style single-program kernel: ``hl.grid(1)`` root with a tiled
    stage.  The tile loop has no carried state, so the same shape warns
    under an ``hl.grid(N>1)`` root; the warning must stay silent here
    because a one-program grid is what the author asked for."""
    N = X.size(0)
    out = torch.zeros_like(X)
    for _ in hl.grid(1):
        for tile in hl.tile(N, block_size=128):
            out[tile] = X[tile] * 2.0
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
        self.assertIn("size-one", text)
        self.assertIn("grouped_gemm_capacity", text)
        # The location comes from BaseWarning's standard "While processing:"
        # trailer (file:line:col of the user source), not an inline "(at
        # line N)" in the message.
        self.assertIn("While processing", text)
        self.assertNotIn("(at line", text)
        # The trailer's line number is the user-source line of the flagged
        # (outermost collapsed) loop.
        import inspect

        src, start = inspect.getsourcelines(_grouped_gemm_nested)
        want = start + next(
            i for i, ln in enumerate(src) if "for tile_m in hl.tile(capacity)" in ln
        )
        self.assertIn(f"line {want}", text)
        ignored = self._grouped_kernel(
            ignore_warnings=[exc.NestedTileUnderGridCollapse]
        )
        text = _run_and_capture_stderr(ignored, args)
        self.assertNotIn("NestedTileUnderGridCollapse", text)

    @skipIfRefEager("Warning is emitted by the compiler frontend only")
    def test_scope_rules_pinned(self) -> None:
        # Each scope rule of the check gets its own case so deleting any
        # condition breaks a test:
        # - an independent tile under a TILE root stays quiet (root hl.grid
        #   only; stage-order loops cannot be flattened);
        # - likewise for a grid nested under a tile root: the launch grid is
        #   not the hl.grid's there, the warning's claim would be false;
        # - a tile under a grid nested in a grid still warns (a nested
        #   hl.grid is a sequential scalar loop and does not cancel the
        #   collapse);
        # - the literal-extent exemption covers only ``hl.grid(1)``: a
        #   literal ``hl.grid(4)`` launches four programs and still warns,
        #   and ``hl.grid(1)`` around a real ``hl.grid`` still warns;
        # - the store's ``out.dtype`` metadata read does not count as
        #   carried state, so that kernel still warns.
        for fn in (
            _independent_tile_under_tile_root,
            _tile_under_nested_grid_under_tile,
        ):
            with self.subTest(fn.__name__):
                text = _run_and_capture_stderr(
                    helion.kernel(fn, static_shapes=False, autotune_effort="none"),
                    (
                        self.X
                        if fn is _tile_under_nested_grid_under_tile
                        else self.X.flatten(),
                    ),
                )
                self.assertNotIn("NestedTileUnderGridCollapse", text)

        for fn, args in (
            (_tile_under_grid_under_grid, (self.X,)),
            (_unit_grid_around_real_grid, (self.X,)),
            (_real_grid_around_unit_grid, (self.X,)),
            (_literal_four_grid_root, (self.X.flatten(),)),
            (_metadata_read_store_under_grid, (self.X.float(), self.X)),
        ):
            with self.subTest(fn.__name__):
                text = _run_and_capture_stderr(
                    helion.kernel(fn, static_shapes=False, autotune_effort="none"),
                    args,
                )
                self.assertEqual(text.count("WARNING[NestedTileUnderGridCollapse]"), 1)

        # The collapse is reported on the flagged TILE loop, never on a
        # nested ``hl.grid`` (the documented sequential scalar loop, which
        # must never become the candidate itself).
        text = _run_and_capture_stderr(
            helion.kernel(
                _tile_under_grid_under_grid, static_shapes=False, autotune_effort="none"
            ),
            (self.X,),
        )
        trailer = text.split("While processing:", 1)[1]
        self.assertIn("for tile in hl.tile(N, block_size=64):", trailer)
        self.assertNotIn("hl.grid(8)", trailer)

    def test_compiler_inserted_loops_are_not_recorded(self) -> None:
        # Backend AST rewrites insert device loops the user never wrote
        # (``_compiler_inserted``); they must be skipped.  Unit-level: a
        # plain AST stands in for an inserted loop.  Without the guard the
        # check proceeds into the recording path, which consults the active
        # CompileEnvironment/HostFunction, fails outside a compile, and
        # marks the loop as warned -- all of which fail this test.
        import ast

        from helion._compiler.type_propagation import TypePropagation
        import helion.language as language_module

        tree = ast.parse(
            "def f(out, X):\n    for tile in hl.tile(N):\n        out[tile] = X[tile]\n"
        )
        loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For))
        loop._compiler_inserted = True  # type: ignore[attr-defined]

        stub = types.SimpleNamespace(
            device_loop_stack=[(True, 0, False)],
            _recorded_collapse_loops=set(),
            _collapse_carried_loops=set(),
        )
        try:
            TypePropagation._check_device_loop_collapse(
                stub, loop, language_module.tile, None
            )
        except Exception as error:  # the recording path touched an env
            self.fail(f"inserted loop must be skipped before recording: {error!r}")
        self.assertNotIn(id(loop), stub._recorded_collapse_loops)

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

    @skipIfRefEager("Warning is emitted by the compiler frontend only")
    def test_literal_unit_grid_exempt(self) -> None:
        # ``hl.grid(1)`` is the documented way to launch one program
        # (Pallas-style sequential stages); the identical tile loop under a
        # non-unit grid root still warns.
        text = _run_and_capture_stderr(
            helion.kernel(
                _unit_grid_stage_accumulate, static_shapes=False, autotune_effort="none"
            ),
            (self.X.flatten(),),
        )
        self.assertNotIn("NestedTileUnderGridCollapse", text)

        def _nonunit_grid_stage_accumulate(X: torch.Tensor) -> torch.Tensor:
            N = X.size(0)
            out = torch.zeros_like(X)
            for _ in hl.grid(2):
                for tile in hl.tile(N, block_size=128):
                    out[tile] = X[tile] * 2.0
            return out

        text = _run_and_capture_stderr(
            helion.kernel(
                _nonunit_grid_stage_accumulate,
                static_shapes=False,
                autotune_effort="none",
            ),
            (self.X.flatten(),),
        )
        self.assertEqual(text.count("WARNING[NestedTileUnderGridCollapse]"), 1)


if __name__ == "__main__":
    unittest.main()
