from __future__ import annotations

import sys
from types import ModuleType

import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@skipIfRefEagerMark("renders FlyDSL source, which ref mode does not build")
@pytest.mark.parametrize(
    "fixed_end", [False, True], ids=["dynamic-stop", "folded-stop"]
)
def test_shifted_tile_end_casts_integer_bounds(
    fixed_end: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # FlyDSL refuses debug_dtype_asserts (they are Triton checks), which the
    # dtype-asserts job turns on for every kernel.
    @helion.kernel(backend="flydsl", static_shapes=False, debug_dtype_asserts=False)
    def shifted(out, fixed_end: hl.constexpr):
        start = out.size(0) - 8 if fixed_end else 1
        stop = 2 if fixed_end else out.size(0)
        for tile in hl.tile(start, stop):
            out[tile, :] = out[tile, :] + tile.end

    # Rendering only checks that the SDK can be imported; no ROCm device is needed.
    # Restore just the stub. Restoring all of sys.modules would unload
    # lazy compiler imports while leaving their pytree registrations live.
    monkeypatch.setitem(sys.modules, "flydsl", ModuleType("flydsl"))
    with cpu_render_target():
        bound = cpu_bind(shifted, (torch.empty(9, 256), fixed_end))
        source = bound.to_code(helion.Config(block_sizes=[4]))
    # Dynamic stops clamp against zero; a fixed stop folds stop - block_size.
    assert f"fx.Int64({-2 if fixed_end else 0})" in source


@skipIfRefEagerMark("renders FlyDSL source, which ref mode does not build")
@pytest.mark.parametrize("columns", [32, 256])
def test_a_rolled_row_that_a_while_loop_changes_is_refused(
    columns: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without a loop over its chunks the 64 threads read elements 0 to 63 of a wide row,
    # and their sum takes all 64 lanes of a narrow one.
    @helion.kernel(backend="flydsl", static_shapes=True, debug_dtype_asserts=False)
    def fn(x, out):
        for row in hl.tile(x.size(0)):
            a = x[row, :]
            step = hl.full([], 0, dtype=torch.int32)
            while step < 3:
                a = a + 1
                step = step + 1
            out[row] = a.sum(-1)

    monkeypatch.setitem(sys.modules, "flydsl", ModuleType("flydsl"))
    with cpu_render_target():
        bound = cpu_bind(fn, (torch.empty(4, columns), torch.empty(4)))
        with pytest.raises(helion.exc.NestedDeviceLoopsConflict):
            bound.to_code(helion.Config(block_sizes=[1], reduction_loops=[16]))
