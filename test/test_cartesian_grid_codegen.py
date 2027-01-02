from __future__ import annotations

import ast
import builtins
from functools import partial
import inspect
import operator
import re
from types import CodeType
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import sympy
import torch
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.experimental.symbolic_shapes import StatelessSymbolicContext

import helion
from helion import _compat
from helion._compiler import indexing_strategy
from helion._testing import _get_backend
from helion._testing import cpu_render_target
from helion._testing import matchesBackends
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_fragment_simulator import simulate_independent_fragment
from helion._testing.cute_output_addresses import generated_output_address_coverage
from helion._testing.triton_codegen import interpret_triton_kernel
from helion._testing.triton_codegen import interpret_triton_selection
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_fragment import IntegerFragment
from helion.autotuner.config_fragment import PowerOfTwoFragment
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl
from helion.language._tracing_ops import _for_loop_step
from helion.language.tunable_ops import _same_replayed_fragment

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("checks generated Cartesian grid code"),
]


@skipUnlessBackends(["triton"])
def test_tile_index_load_keeps_explicit_and_reduction_masks(tmp_path, monkeypatch):
    @helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
    def masked(
        out: torch.Tensor, total: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        for t in hl.tile(3, block_size=4):
            out[t] = hl.load(t.index, [slice(None)], extra_mask=t.index < 2)
            total[0] = hl.load(t.index, [slice(None)]).sum()
            mask = hl.full([1, 1], True, dtype=torch.bool)
            total[1] = hl.load(t.index, [slice(None)], extra_mask=mask).sum()
        return out, total

    args = (torch.full((4,), -1), torch.zeros(2, dtype=torch.int64))
    with cpu_render_target():
        bound = cpu_bind(masked, args)
        source = bound.to_code(bound.config_spec.default_config())
    interpret_triton_selection(source, args, tmp_path / "tile_masks.py", monkeypatch)
    assert args[0].tolist() == [0, 1, 0, -1]
    assert args[1].tolist() == [3, 3]


@skipUnlessBackends(["triton"])
def test_tile_index_mask_applies_before_new_axes(tmp_path, monkeypatch):
    @helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
    def masked(out: torch.Tensor) -> torch.Tensor:
        for t in hl.tile(4, block_size=4):
            out[t, :] = hl.load(t.index, [slice(None), None], extra_mask=t.index < 2)
        return out

    out = torch.full((4, 4), -1, dtype=torch.int32)
    with cpu_render_target():
        bound = cpu_bind(masked, (out,))
        source = bound.to_code(bound.config_spec.default_config())
    interpret_triton_selection(source, (out,), tmp_path / "tile_column.py", monkeypatch)
    assert out.tolist() == [[0] * 4, [1] * 4, [0] * 4, [0] * 4]


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(("rows", "block"), [(2, 1), (2, 2), (4, 4)])
def test_tile_index_mask_broadcasts_from_row_block(tmp_path, monkeypatch, rows, block):
    @helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
    def masked(
        out: torch.Tensor, columns: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        for row, col in hl.tile([out.size(0), 4]):
            keep_row = (row.index < 1)[:, None]
            out[row, col] = hl.load(col.index, [None, slice(None)], extra_mask=keep_row)
            keep_col = (col.index < 2)[None, :]
            columns[row, col] = hl.load(
                col.index, [None, slice(None)], extra_mask=keep_col
            )
        return out, columns

    args = tuple(torch.full((rows, 4), -1, dtype=torch.int32) for _ in range(2))
    with cpu_render_target():
        bound = cpu_bind(masked, args)
        source = bound.to_code(helion.Config(block_sizes=[block, 4]))
    interpret_triton_selection(source, args, tmp_path / "tile_row.py", monkeypatch)
    assert args[0].tolist() == [[0, 1, 2, 3]] + [[0, 0, 0, 0]] * (rows - 1)
    assert args[1].tolist() == [[0, 1, 0, 0]] * rows


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("rows", [2, 4])
def test_tile_index_mask_keeps_shorter_row_axis(tmp_path, monkeypatch, rows):
    @helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
    def masked(out: torch.Tensor) -> torch.Tensor:
        for batch, row, col in hl.tile([2, 4, 4]):
            valid = (row.index < 1)[:, None]
            out[batch, row, col] = hl.load(
                col.index, [None, None, slice(None)], extra_mask=valid
            )
        return out

    out = torch.full((2, 4, 4), -1, dtype=torch.int32)
    with cpu_render_target():
        bound = cpu_bind(masked, (out,))
        source = bound.to_code(helion.Config(block_sizes=[1, rows, 4]))
    interpret_triton_selection(source, (out,), tmp_path / "tile_batch.py", monkeypatch)
    assert out.tolist() == [[[0, 1, 2, 3]] + [[0] * 4] * 3] * 2


@skipUnlessBackends(["triton"])
def test_tile_index_mask_scalar_and_extra_singleton_dims(tmp_path, monkeypatch):
    @helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
    def masked(
        out: torch.Tensor, flat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        for row, col in hl.tile([2, 4], block_size=[1, 4]):
            mask = (row.index < 2)[:, None]
            out[row.begin, col] = hl.load(col.index, [slice(None)], extra_mask=mask)
        for t in hl.tile(8, block_size=4):
            flat[t] = hl.load(t.index, [slice(None)], extra_mask=t.begin < 4)
        return out, flat

    args = (
        torch.full((2, 4), -1, dtype=torch.int32),
        torch.full((8,), -1, dtype=torch.int32),
    )
    with cpu_render_target():
        bound = cpu_bind(masked, args)
        source = bound.to_code(bound.config_spec.default_config())
    interpret_triton_selection(source, args, tmp_path / "tile_scalar.py", monkeypatch)
    assert args[0].tolist() == [[0, 1, 2, 3]] * 2
    assert args[1].tolist() == [0, 1, 2, 3, 0, 0, 0, 0]


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("block", [2, 4])
def test_tile_index_mask_preserves_independent_column(tmp_path, monkeypatch, block):
    def masked(
        out: torch.Tensor, other: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        for row, col in hl.tile([4, 4]):
            keep_col = (col.index < 2)[None, :]
            out[row, col] = hl.load(row.index, [slice(None), None], extra_mask=keep_col)
            keep_row = (row.index < 2)[None, :, None]
            other[row, col] = hl.load(
                col.index, [None, slice(None)], extra_mask=keep_row
            )
        return out, other

    config = helion.Config(block_sizes=[block, 4])
    args = (
        torch.full((4, 4), -1, dtype=torch.int32),
        torch.full((4, 4), -1, dtype=torch.int32),
    )
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(masked, static_shapes=True, autotune_effort="none"), args
        )
        source = bound.to_code(config)
    interpret_triton_selection(
        source, args, tmp_path / "tile_column_mask.py", monkeypatch
    )
    assert args[0].tolist() == [[i, i, 0, 0] for i in range(4)]
    assert args[1].tolist() == [[0, 1, 2, 3]] * 2 + [[0] * 4] * 2
    ref = helion.kernel(
        masked, static_shapes=True, ref_mode=helion.RefMode.EAGER, config=config
    )
    reference = ref(*(torch.full_like(t, -1) for t in args))
    torch.testing.assert_close(args, reference)


@skipUnlessBackends(["triton"])
def test_tile_index_view_reduces_broadcast_mask_axis(tmp_path, monkeypatch):
    def masked(out: torch.Tensor) -> torch.Tensor:
        for row, col in hl.tile([2, 4], block_size=[2, 4]):
            valid = (row.index < 2)[:, None]
            value = hl.load(col.index, [None, slice(None)], extra_mask=valid)
            out[row, col] = value.sum(0, keepdim=True)
        return out

    out = torch.full((2, 4), -1, dtype=torch.int32)
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(masked, static_shapes=True, autotune_effort="none"), (out,)
        )
        source = bound.to_code(bound.config_spec.default_config())
    interpret_triton_selection(source, (out,), tmp_path / "tile_sum.py", monkeypatch)
    assert out.tolist() == [[0, 2, 4, 6]] * 2
    ref = helion.kernel(masked, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(out, ref(torch.full_like(out, -1)))


@skipUnlessBackends(["triton"])
def test_full_vector_mask_broadcasts_singleton_and_masks_tail(tmp_path, monkeypatch):
    def read(
        x: torch.Tensor, single: torch.Tensor, out: torch.Tensor, counts: torch.Tensor
    ):
        for row in hl.tile(3, block_size=4):
            live = (row.index < 4)[:, None]
            v = hl.load(x, [None, slice(None)], extra_mask=live)
            out[row, :] = v.sum(0, keepdim=True)
        for m, n in hl.tile([2, 4], block_size=[2, 4]):
            pred = (m.index < 2)[:, None] & (n.index < 3)[None, :]
            values = hl.load(single, [None, slice(None)], extra_mask=pred)
            counts[m, n] = values.sum(1, keepdim=True)
        return out, counts

    args = (torch.ones(4), torch.ones(1), torch.zeros(3, 4), torch.zeros(2, 4))
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(read, static_shapes=True, autotune_effort="none"), args
        )
        source = bound.to_code(bound.config_spec.default_config())
    interpret_triton_selection(source, args, tmp_path / "masked_vector.py", monkeypatch)
    assert args[2].tolist() == [[3] * 4] * 3
    assert args[3].tolist() == [[3] * 4] * 2
    ref = helion.kernel(read, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(
        args[2:], ref(*args[:2], *(torch.zeros_like(t) for t in args[2:]))
    )


@skipUnlessBackends(["triton"])
def test_mask_axis_survives_a_single_live_row(tmp_path, monkeypatch):
    def read(out: torch.Tensor) -> torch.Tensor:
        for batch, row, col in hl.tile([2, 3, 4], block_size=[2, 2, 4]):
            pred = (row.index < 3)[:, None] & (col.index < 2)[None, :]
            out[batch, row, col] = hl.load(
                batch.index, [slice(None), None, None], extra_mask=pred
            )
        return out

    out = torch.full((2, 3, 4), -1, dtype=torch.int32)
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(read, static_shapes=True, autotune_effort="none"), (out,)
        )
        source = bound.to_code(bound.config_spec.default_config())
    interpret_triton_selection(
        source, (out,), tmp_path / "masked_batch.py", monkeypatch
    )
    assert out.tolist() == [[[0] * 4] * 3, [[1, 1, 0, 0]] * 3]
    ref = helion.kernel(read, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    torch.testing.assert_close(out, ref(torch.full_like(out, -1)))


@skipUnlessBackends(["triton"])
def test_coordinate_mask_cannot_add_undeclared_leading_axes(tmp_path, monkeypatch):
    @helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
    def masked(out: torch.Tensor) -> torch.Tensor:
        for row, col in hl.tile([2, 4]):
            keep = (row.index < 1)[:, None]
            out[row.begin, col] = hl.load(col.index, [slice(None)], extra_mask=keep)
        return out

    out = torch.full((2, 4), -1, dtype=torch.int32)
    with cpu_render_target():
        bound = cpu_bind(masked, (out,))
        source = bound.to_code(helion.Config(block_sizes=[1, 4]))
        with pytest.raises(helion.exc.InvalidConfig, match="beyond the view"):
            bound.to_code(helion.Config(block_sizes=[2, 4]))
    interpret_triton_selection(source, (out,), tmp_path / "single_row.py", monkeypatch)
    assert out.tolist() == [[0, 1, 2, 3], [0, 0, 0, 0]]


@skipUnlessBackends(["triton"])
def test_coordinate_mask_cannot_expand_an_untraced_axis():
    @helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
    def vector(out: torch.Tensor) -> torch.Tensor:
        for t in hl.tile(2, block_size=1):
            valid = hl.full([4], True, dtype=torch.bool)
            v = hl.load(t.index, [None, slice(None)], extra_mask=valid)
            out[t.begin, :] = v.sum(1)
        return out

    @helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
    def matrix(out: torch.Tensor) -> torch.Tensor:
        for t in hl.tile(2):
            valid = hl.full([2, 4], True, dtype=torch.bool)
            v = hl.load(t.index, [None, slice(None)], extra_mask=valid)
            out[t.begin, :] = v.sum(1)
        return out

    with cpu_render_target():
        for kernel, width in ((vector, 1), (matrix, 2)):
            bound = cpu_bind(kernel, (torch.empty(2, width, dtype=torch.int32),))
            config = (
                bound.config_spec.default_config()
                if width == 1
                else helion.Config(block_sizes=[1])
            )
            with pytest.raises(helion.exc.InvalidConfig, match="beyond the traced"):
                bound.to_code(config)


@skipUnlessBackends(["triton"])
def test_coordinate_mask_shape_constraint_survives_dead_load():
    @helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
    def sizes(out: torch.Tensor) -> torch.Tensor:
        for t in hl.tile(2):
            mask = hl.full([2, 4], True, dtype=torch.bool)
            v = hl.load(t.index, [None, slice(None)], extra_mask=mask)
            out[t] = v.size(1)
        return out

    with cpu_render_target():
        bound = cpu_bind(sizes, (torch.zeros(2, dtype=torch.int32),))
        with pytest.raises(helion.exc.InvalidConfig, match="beyond the traced"):
            bound.to_code(helion.Config(block_sizes=[1]))


@skipUnlessBackends(["triton"])
def test_rolling_keeps_the_original_coordinate_constraints():
    @helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
    def masked(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for row in hl.tile(x.size(0)):
            coord = hl.load(row.index, [slice(None)], extra_mask=row.index < 3)
            out[row] = (x[row, :] + coord[:, None]).sum(1)
        return out

    with cpu_render_target():
        bound = cpu_bind(masked, (torch.ones(8, 128), torch.zeros(8)))
        ir = bound.host_function.device_ir
        assert ir._coordinate_mask_extents
        count = len(ir._coordinate_mask_extents)
        for chunk in (32, 64):
            bound.to_code(helion.Config(block_sizes=[4], reduction_loops=[chunk]))
            assert len(ir._coordinate_mask_extents) == count


@skipUnlessBackends(["triton"])
def test_proven_nonnegative_tile_divmod_uses_plain_integer_instructions():
    @helion.kernel(backend="triton", static_shapes=True)
    def compute(out):
        for t in hl.tile(8):
            descending = torch.ops.prims.iota.default(
                8,
                start=7,
                step=-1,
                dtype=out.dtype,
                device=out.device,
                requires_grad=False,
            )
            out[0, t] = t.index // 3
            out[1, t] = descending // t.block_size
            out[2, t] = (t.index % 5) // 3
            out[3, t] = descending % 3

    with cpu_render_target():
        bound = cpu_bind(compute, (torch.empty((4, 8), dtype=torch.int32),))
        code = bound.to_code(helion.Config(block_sizes=[8]), output_origin_lines=False)
    device = next(
        fn
        for fn in ast.parse(code).body
        if isinstance(fn, ast.FunctionDef) and fn.name.startswith("_helion_")
    )
    operations = [n.op for n in ast.walk(device) if isinstance(n, ast.BinOp)]
    assert sum(isinstance(op, ast.FloorDiv) for op in operations) == 3
    assert sum(isinstance(op, ast.Mod) for op in operations) == 2
    assert not any(isinstance(n, ast.Invert) for n in ast.walk(device))
    assert "signbit" not in ast.unparse(device)
    assert "div_floor_integer" not in ast.unparse(device)


@skipUnlessBackends(["triton"])
def test_iota_over_a_block_size_product_divmod_uses_plain_integer_instructions():
    @helion.kernel(backend="triton", static_shapes=True)
    def split(out, width: hl.constexpr):
        for t in hl.tile(out.size(1) // width):
            flat = hl.arange(t.block_size * width)
            out[0, t.begin * width + flat] = flat // width
            out[1, t.begin * width + flat] = flat % width

    with cpu_render_target():
        bound = cpu_bind(split, (torch.empty((2, 256), dtype=torch.int32), 8))
        code = bound.to_code(helion.Config(block_sizes=[4]), output_origin_lines=False)
    device = next(
        fn
        for fn in ast.parse(code).body
        if isinstance(fn, ast.FunctionDef) and fn.name.startswith("_helion_")
    )
    operations = [n.op for n in ast.walk(device) if isinstance(n, ast.BinOp)]
    assert sum(isinstance(op, ast.FloorDiv) for op in operations) == 1
    assert sum(isinstance(op, ast.Mod) for op in operations) == 1
    assert not any(isinstance(n, ast.Invert) for n in ast.walk(device))
    assert "signbit" not in ast.unparse(device)


@skipUnlessBackends(["triton"])
def test_a_tile_id_below_zero_divides_with_its_sign():
    @helion.kernel(backend="triton", static_shapes=True)
    def ids(out):
        for g in hl.grid(out.size(0)):
            lanes = hl.arange(16)
            for t in hl.tile(-64, 0, block_size=16):
                # The tiles' ids count from -4: Python's floor division.
                out[g, t.index + 64] = (lanes * 0 + t.id) // 3

    with cpu_render_target():
        bound = cpu_bind(ids, (torch.empty((4, 64), dtype=torch.int32),))
        code = bound.to_code(helion.Config(), output_origin_lines=False)
    device = next(
        fn
        for fn in ast.parse(code).body
        if isinstance(fn, ast.FunctionDef) and fn.name.startswith("_helion_")
    )
    assert any(isinstance(n, ast.Invert) for n in ast.walk(device))


def _halving_sum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a + b // 2


@skipUnlessBackends(["triton"])
def test_a_division_in_a_combine_function_compiles():
    @helion.kernel(backend="triton", static_shapes=True)
    def scan(x):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile, :] = hl.associative_scan(_halving_sum, x[tile, :], dim=1)
        return out

    with cpu_render_target():
        bound = cpu_bind(scan, (torch.zeros((4, 16), dtype=torch.int32),))
        code = bound.to_code(helion.Config(block_sizes=[1]), output_origin_lines=False)
    assert "_halving_sum" in code


def _wraps_an_iota(out: torch.Tensor) -> None:
    for g in hl.grid(out.size(0)):
        # int32 lanes 2**31 and up are negative.
        lanes = hl.arange(0, 2**33, 2**30)
        out[g, hl.arange(8)] = lanes % 3


def _divides_an_int_argument(out: torch.Tensor, k: int) -> None:
    for g in hl.grid(out.size(0)):
        lanes = hl.arange(16)
        # The index dtype bounds tensor sizes, not k: int32 makes 2**31 negative.
        out[g, lanes] = (lanes * 0 + max(k, 0)) // 7


def _narrows_a_wide_tile_index(out: torch.Tensor, n: int) -> None:
    for t in hl.tile(n, block_size=1024):
        # Past 2**31 the int32 copy of the 64-bit index is negative.
        narrow = t.index.to(torch.int64).to(torch.int32)
        hl.atomic_add(out, [narrow % 64], torch.ones_like(t.index, dtype=torch.float32))


def _selects_between_two_wraps(out: torch.Tensor) -> None:
    for t in hl.tile(out.size(0)):
        i = t.index
        narrow = (i * 0 + 65536) * 65536 * 65536 * 32768  # 0 in int32
        wide = (i.to(torch.int64) * 0 + 2**62) * 2  # -2**63 in int64
        # The device's values are those modulo 2**32: -2**62 here.
        out[t] = (torch.where(i < 0, wide, narrow) - 2**62) // 3


def _shifts_a_grid_index(out: torch.Tensor) -> None:
    for g in hl.grid(out.size(0)):
        # g << 20 is computed in int32: negative from g = 2048 on.
        out[g, hl.arange(16)] = hl.full([16], g << 20, torch.int32) // 7


def _takes_the_absolute_value_of_a_product(out: torch.Tensor) -> None:
    for g in hl.grid(out.size(0)):
        # abs reads the int32 product, which wraps from g = 2148 on.
        out[g, hl.arange(16)] = hl.full([16], abs(g * 1000003), torch.int32) // 7


def _doubles_a_one_iteration_grid_index(out: torch.Tensor) -> None:
    for r in hl.grid(out.size(0)):
        for g in hl.grid(2**30, 2**30 + 1):
            # The device computes 2 g + 1 = 2**31 + 1 in int32.
            out[r, hl.arange(16)] = hl.full([16], g * 2 + 1, torch.int32) // 7


def _multiplies_two_sizes(out: torch.Tensor, y: torch.Tensor) -> None:
    for g in hl.grid(out.size(0)):
        # Each size fits int32; their product need not.
        out[g, hl.arange(16)] = hl.full([16], out.size(0) * y.size(0), torch.int32) // 7


def _divides_a_size_less_one(x: torch.Tensor, out: torch.Tensor) -> None:
    for g in hl.grid(out.size(0)):
        # A dynamic kernel serves x.size(0) == 0 too: -1.
        out[g, hl.arange(16)] = (hl.arange(16) * 0 + (x.size(0) - 1)) // 7


def _divides_an_inner_tile_count(x: torch.Tensor, out: torch.Tensor) -> None:
    for g in hl.grid(out.size(0)):
        lanes = hl.arange(16)
        for t in hl.tile(x.size(0), block_size=1024):
            # cdiv(end - begin + 1023) passes 2**31 for an end near it.
            out[g, lanes] = (lanes * 0 + t.count) // 7


def _divides_an_inner_tile_end(x: torch.Tensor, out: torch.Tensor) -> None:
    for g in hl.grid(out.size(0)):
        lanes = hl.arange(16)
        for t in hl.tile(x.size(0), block_size=1024):
            # min(begin + 1024, end) passes 2**31 for an end near it.
            out[g, lanes] = (lanes * 0 + t.end) // 7


def _divides_a_count_from_a_negative_begin(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    hl.specialize(y.size(1))
    for g in hl.grid(out.size(0)):
        lanes = hl.arange(16)
        for t in hl.tile(-x.size(0), y.size(0), block_size=8):
            # cdiv(end - begin, 8): end - begin passes 2**31 though both fit.
            out[g, lanes] = (lanes * 0 + t.count) // 7


def _divides_a_begin_beside_an_empty_size(x: torch.Tensor, out: torch.Tensor) -> None:
    hl.specialize(x.size(2))
    for t in hl.tile(x.size(0), block_size=2**20):
        # x.size(1) == 0 leaves x.size(0) up to 2**31 - 1: 16 begin wraps.
        out[t.id, hl.arange(16)] = (hl.arange(16) * 0 + t.begin * 16) // 7


def _divides_an_int32_argument_product(x: torch.Tensor, out: torch.Tensor) -> None:
    hl.specialize(x.size(1))
    for g in hl.grid(out.size(0)):
        lanes = hl.arange(16).to(torch.int64)
        # The size argument is an i32 below 2**31 even with 64-bit indices.
        out[g, lanes] = (lanes * 0 + x.size(0) * 8) // 7


def _divides_a_wide_empty_grid_begin(x: torch.Tensor, out: torch.Tensor) -> None:
    for t in hl.tile(x.size(1), block_size=2**20):
        lanes = hl.arange(16)
        # An empty x may be wider than int32: the begin wraps in the add.
        out[t.id % 16, lanes] = (lanes * 0 + t.begin) // 7


def _divides_a_cube_of_a_runtime_block(x: torch.Tensor, out: torch.Tensor) -> None:
    for t in hl.tile(out.size(0), block_size=x.size(1)):
        lanes = hl.arange(16)
        s = x.size(1)
        # A block size from a tensor's size is the device's int32 argument.
        out[t.begin, lanes] = (lanes * 0 + min(s * s * s, 2**30)) // 7


def _divides_a_minimum_of_a_one_iteration_index(out: torch.Tensor) -> None:
    for g in hl.grid(out.size(0)):
        lanes = hl.arange(16)
        for h in hl.grid(4096, 4097):
            # The device's int32 h * 2**19 is -2**31: so is the minimum.
            out[g, lanes] = (lanes * 0 + min(h * 2**19, 2**30)) // 7


def _divides_a_tile_of_a_loop_that_runs_no_task(out: torch.Tensor, n: int) -> None:
    for g in hl.grid(out.size(0)):
        for t in hl.tile(n, n, block_size=16):
            # No task runs: the evaluator has no coordinate to prove on.
            out[g, :] = t.index // 2


def _divides_a_tile_of_a_loop_over_no_columns(
    x: torch.Tensor, out: torch.Tensor
) -> None:
    for g in hl.grid(out.size(0)):
        for t in hl.tile(x.size(1), x.size(1), block_size=16):
            out[g, :] = t.index // 2


def _divides_lanes_past_their_loop(x: torch.Tensor, out: torch.Tensor) -> None:
    block = hl.register_block_size(16, 16)
    for g in hl.grid(out.size(0)):
        acc = hl.zeros([block], dtype=torch.int32)
        for t in hl.tile(12, block_size=block):
            acc = acc + x[t]
        lanes = hl.arange(block)
        # Past the loop no tile mask is in scope: lanes 12 and up run too.
        out[g, lanes] = (11 - lanes) // 4 + acc


def _divides_lanes_beside_their_loop(x: torch.Tensor, out: torch.Tensor) -> None:
    block = hl.register_block_size(16, 16)
    for t in hl.tile(12, block_size=block):
        x[t] = t.index
    for g in hl.grid(out.size(0)):
        lanes = hl.arange(block)
        # A root without a loop over the block runs every lane.
        out[g, lanes] = (11 - lanes) // 4


def _ints(*shape: int) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.int32)


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    ("kernel", "args", "settings"),
    [
        (_wraps_an_iota, (_ints(4, 8),), {}),
        (_divides_an_int_argument, (_ints(4, 16), 2**31), {}),
        (_narrows_a_wide_tile_index, (torch.zeros(64), 2**32), {}),
        (_selects_between_two_wraps, (torch.zeros(64, dtype=torch.int64),), {}),
        (_shifts_a_grid_index, (_ints(4096, 16),), {}),
        (_takes_the_absolute_value_of_a_product, (_ints(4096, 16),), {}),
        (_doubles_a_one_iteration_grid_index, (_ints(4, 16),), {}),
        (_divides_a_minimum_of_a_one_iteration_index, (_ints(4, 16),), {}),
        (_divides_lanes_past_their_loop, (_ints(12), _ints(4, 16)), {}),
        (_divides_lanes_beside_their_loop, (_ints(12), _ints(4, 16)), {}),
        (
            _multiplies_two_sizes,
            (_ints(4, 16), torch.zeros(8)),
            {"static_shapes": False},
        ),
        (
            _divides_a_size_less_one,
            (torch.zeros(5), _ints(4, 16)),
            {"static_shapes": False},
        ),
        (
            _divides_an_inner_tile_count,
            (torch.zeros(4096), _ints(16, 16)),
            {"static_shapes": False},
        ),
        (
            _divides_an_inner_tile_end,
            (torch.zeros(4096), _ints(16, 16)),
            {"static_shapes": False},
        ),
        (
            _divides_a_count_from_a_negative_begin,
            (torch.zeros(64), torch.zeros(8, 16), _ints(4, 16)),
            {"static_shapes": False},
        ),
        (
            _divides_a_begin_beside_an_empty_size,
            (torch.zeros(64, 4, 16), _ints(2048, 16)),
            {"static_shapes": False},
        ),
        (
            _divides_an_int32_argument_product,
            (torch.zeros(64, 16), torch.zeros(4, 16, dtype=torch.int64)),
            {"static_shapes": False, "index_dtype": torch.int64},
        ),
        (
            _divides_a_wide_empty_grid_begin,
            (torch.empty(0, 2**32), _ints(16, 16)),
            {"static_shapes": False, "index_dtype": torch.int32},
        ),
        (
            _divides_a_cube_of_a_runtime_block,
            (torch.zeros(4, 8), _ints(16, 16)),
            {"static_shapes": False},
        ),
        (_divides_a_tile_of_a_loop_that_runs_no_task, (_ints(4, 16), 5), {}),
        (
            _divides_a_tile_of_a_loop_over_no_columns,
            (torch.zeros(4, 8), _ints(4, 16)),
            {"static_shapes": False},
        ),
    ],
    ids=lambda value: getattr(value, "__name__", None),
)
def test_a_division_of_a_value_the_device_may_wrap_keeps_its_sign(
    kernel, args, settings
):
    from helion._compiler.triton.overrides import HelionTritonOverrides

    proofs = []
    prove = HelionTritonOverrides._can_simplify_div

    def recorded():
        proofs.append(prove())
        return proofs[-1]

    with (
        patch.object(
            HelionTritonOverrides, "_can_simplify_div", staticmethod(recorded)
        ),
        cpu_render_target(),
    ):
        bound = cpu_bind(
            helion.kernel(
                kernel, backend="triton", **{"static_shapes": True, **settings}
            ),
            args,
        )
        default = bound.config_spec.default_config()
        bound.to_code(
            helion.Config(
                **{**default.config, "block_sizes": [16] * len(default.block_sizes)}
            )
        )
    assert proofs and not any(proofs)


def _persistent_count(source: str) -> CodeType:
    (count,) = [
        n.value
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "total_pids"
    ]
    return compile(ast.Expression(count), "<persistent trips>", "eval")


@skipUnlessBackends(["triton", "cute"])
def test_python_stride_checks_its_surviving_device_argument(tmp_path):
    @helion.kernel(backend=_get_backend(), static_shapes=False)
    def write(stop, stride, out):
        for i in hl.grid(0, stop, stride):
            out[i % 8] = i

    out = torch.full((8,), -1)
    stop = torch.tensor(8, dtype=torch.int64)
    with cpu_render_target():
        source = cpu_bind(write, (stop, 2, out)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    path = tmp_path / "python_step.py"
    path.write_text(source)
    run = load_generated_module(path).write
    calls = []
    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        for step in (2**63 - 1, -(2**63)):
            run(stop, step, out, _launcher=lambda *a, **kw: calls.append(a))
        for step in (2**63, -(2**63) - 1):
            with pytest.raises(OverflowError, match="grid argument"):
                run(stop, step, out, _launcher=lambda *a, **kw: calls.append(a))
    assert len(calls) == 2
    assert all(-(2**63) <= v < 2**63 for call in calls for v in call if type(v) is int)


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("step", [2, -2])
def test_persistent_range_counts_every_strided_coordinate(step, tmp_path):
    backend = _get_backend()

    @helion.kernel(backend=backend, static_shapes=False)
    def write(out, limit, stride: hl.constexpr):
        for i in hl.grid(0, limit, stride):
            out[i + 5] = i + 7

    out = torch.full((11,), -73)
    limit = torch.tensor(5 if step > 0 else -5, dtype=torch.int32)
    args = (out, limit, step)
    with cpu_render_target():
        source = cpu_bind(write, args).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    path = tmp_path / "bounded.py"
    path.write_text(source)
    if matchesBackends(["triton"]):
        m = load_generated_module(path)

        with patch.object(helion.runtime, "get_num_sm", return_value=1):
            m.write(*args, _launcher=interpret_triton_kernel)
        expected = torch.full_like(out, -73)
        for i in range(0, int(limit), step):
            expected[i + 5] = i + 7
        torch.testing.assert_close(out, expected)
    else:
        # Count in the generated device program, before its persistent loop.
        # In particular a false billion-trip grid must never be dispatched.
        count = _persistent_count(source)
        for end in (int(limit), 0, -(2**31), 2**31 - 1):
            scope = {
                "limit": [np.int32(end)],
                "cutlass": SimpleNamespace(Int64=np.int64),
            }
            got = eval(count, scope)
            assert got == len(range(0, end, step))


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize(
    "lo,hi,step_value,dtype",
    [
        (0, 8, 2, torch.int64),
        (7, -1, -2, torch.int64),
        (0, 300, 100, torch.int8),
        (0, 8, 2**63, torch.uint64),
    ],
)
def test_root_grid_scalar_tensor_step(tmp_path, lo, hi, step_value, dtype):
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def write(out, step, lo: hl.constexpr, hi: hl.constexpr):
        for i in hl.grid(lo, hi, step):
            out[i] = i

    out = torch.full((max(lo + 1, hi),), -73, dtype=torch.int64)
    step = torch.tensor(step_value, dtype=dtype)
    with cpu_render_target():
        bound = cpu_bind(write, (out, step, lo, hi))
        assert "flat" not in bound.config_spec.allowed_pid_types
        source = bound.to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    if matchesBackends(["triton"]):
        from triton.runtime.errors import InterpreterError

        path = tmp_path / "tensor_step.py"
        path.write_text(source)
        module = load_generated_module(path)
        with patch.object(helion.runtime, "get_num_sm", return_value=1):
            module.write(out, step, lo, hi, _launcher=interpret_triton_kernel)
            # Replace the fatal device assertion with a catchable CPU signal.
            with (
                patch.object(
                    module.helion_triton_helpers,
                    "device_error",
                    side_effect=ValueError("zero device stride"),
                ) as fail,
                pytest.raises(InterpreterError, match="zero device stride"),
            ):
                module.write(
                    out,
                    torch.zeros_like(step),
                    lo,
                    hi,
                    _launcher=interpret_triton_kernel,
                )
            fail.assert_called_once_with("range() arg 3 must not be zero")
        coords = range(lo, hi, step_value)
        assert out.tolist() == [i if i in coords else -73 for i in range(out.numel())]
    else:
        count = _persistent_count(source)
        for stride in (-(2**63), -2, 1, 2) if dtype == torch.int64 else (step_value,):
            scope = {
                "step": [
                    np.uint64(stride).view(np.int64)
                    if dtype == torch.uint64
                    else np.int64(stride)
                ],
                "_BLOCK_SIZE_0": 1,
                "cutlass": SimpleNamespace(Int64=np.int64, Uint64=np.uint64),
            }
            assert eval(count, scope) == len(range(lo, hi, stride))


@skipUnlessBackends(["triton"])
def test_signed_grid_coordinates_with_unsigned_operands(tmp_path):
    @helion.kernel(backend="triton")
    def visit(out, cols, step, lo, hi, u):
        for i in hl.grid(-3, 8, step):
            if i < 0:
                out[i + 3] = i + 17
            else:
                out[i + 3] = i
        for row, col in hl.grid([lo, -1], [hi, u]):
            cols[row, col + 1] = col + 5

    out = torch.full((11,), -73, dtype=torch.int64)
    cols = torch.zeros((1, 4), dtype=torch.int64)
    args = (
        out,
        cols,
        torch.tensor(2, dtype=torch.uint64),
        torch.tensor(0),
        torch.tensor(1),
        torch.tensor(3, dtype=torch.uint32),
    )
    with cpu_render_target():
        source = cpu_bind(visit, args).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    path = tmp_path / "signed_axes.py"
    path.write_text(source)
    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        load_generated_module(path).visit(*args, _launcher=interpret_triton_kernel)
    assert out.tolist() == [14, -73, 16, -73, 1, -73, 3, -73, 5, -73, 7]
    assert cols.tolist() == [[4, 5, 6, 7]]


@skipUnlessBackends(["cute"])
def test_grid_bool_stride_uses_the_logical_value():
    @helion.kernel(backend="cute")
    def write(out, step):
        for i in hl.grid(0, 4, step):
            out[i] = i

    # torch.bool permits any nonzero backing byte; True is a unit stride.
    step = torch.tensor(2, dtype=torch.uint8).view(torch.bool)
    with cpu_render_target():
        source = cpu_bind(write, (torch.empty(4), step)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    counts = generated_output_address_coverage(
        source,
        "out",
        1,
        1,
        scalar_args={"step": [2], "_NUM_SM": 1, "min": min, "max": max},
    )
    assert counts == dict.fromkeys(range(4), 1)


@skipUnlessBackends(["cute"])
def test_tensor_stride_counts_int32_min_without_launching_the_grid():
    @helion.kernel(backend="cute")
    def write(out, end, step):
        for i in hl.grid(0, end, step):
            out[0] = i

    end, step = (
        torch.tensor(-(2**31), dtype=torch.int32),
        torch.tensor(-1, dtype=torch.int32),
    )
    with cpu_render_target():
        src = cpu_bind(write, (torch.zeros(1), end, step)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    count = eval(
        _persistent_count(src),
        {
            "end": [np.int32(end.item())],
            "step": [np.int32(-1)],
            "_BLOCK_SIZE_0": 1,
            "cutlass": SimpleNamespace(Int32=np.int32, Int64=np.int64),
        },
    )
    assert count == len(range(0, end.item(), step.item())) == 2**31


@skipUnlessBackends(["triton", "cute"])
def test_literal_zero_grid_stride():
    @helion.kernel(backend=_get_backend())
    def write(out):
        for i in hl.grid(0, 8, 0):
            out[i] = i

    with (
        cpu_render_target(),
        pytest.raises(helion.exc.InvalidAPIUsage, match="range.*must not be zero"),
    ):
        cpu_bind(write, (torch.empty(8),)).to_code(helion.Config(block_sizes=[]))


@skipUnlessBackends(["triton", "cute"])
def test_tensor_computed_in_the_root_loop_call_is_refused_at_bind():
    # The launch passes a root loop's tensor bound by the host name that holds
    # it, and ``b[0]`` has none: the bind names the working form instead of
    # code generation failing with a KeyError.
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def tile_bound(x, b, out):
        m, n = x.shape
        for tile_m, tile_n in hl.tile([0, b[0]], [m, n], block_size=[None, 4]):
            out[tile_m, tile_n] = x[tile_m, tile_n] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def grid_step(x, b, out):
        for i in hl.grid(0, x.size(0), b[0]):
            out[i, :] = x[i, :] + 1

    x, b = torch.zeros(8, 8), torch.ones(1, dtype=torch.int64)
    for kernel, api, kind in (
        (tile_bound, "tile", "tile bound"),
        (grid_step, "grid", "grid bound or step"),
    ):
        expected = (
            f"hl.{api} argument `b[0]` is a tensor computed in host code, inside "
            f"the loop call. A {kind} must be an int, a SymInt or a 0-dim tensor "
            "argument (or a host variable that holds one): pass it to the kernel "
            "as a 0-dim tensor argument."
        )
        with (
            cpu_render_target(),
            pytest.raises(helion.exc.InvalidAPIUsage, match=re.escape(expected)),
        ):
            cpu_bind(kernel, (x, b, torch.empty_like(x)))


def _outer_trace_slice(
    b: torch.Tensor, static_out: bool = False
) -> tuple[torch.Tensor, ...]:
    """Arguments ``(x, b, out)`` with ``x`` a slice ``whole[1:]`` of a
    FakeTensor of another FakeTensorMode with dynamic sizes, as Dynamo hands
    one in under ``dynamic=True``: its first size is ``s0 - 1`` there, and
    one symbol of its own in the bind, which ``x.size(0)`` names.  ``out`` is
    a tensor like ``x``, or with ``static_out`` a 5 x 8 tensor of static
    sizes, one row longer than ``x``."""
    mode = FakeTensorMode(shape_env=ShapeEnv(), static_shapes=False)
    whole = mode.from_tensor(
        torch.zeros(5, 8),
        source=ConstantSource("x"),
        symbolic_context=StatelessSymbolicContext(
            dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.DYNAMIC]
        ),
    )
    with mode:
        sliced = whole[1:]
        out = torch.empty(5, 8) if static_out else torch.empty_like(sliced)
        args = (sliced, mode.from_tensor(b), out)
    assert not isinstance(sliced.size(0), int)
    return args


@skipUnlessBackends(["triton", "cute"])
def test_number_without_a_host_name_in_the_root_loop_call_is_refused_by_codegen():
    # A number that host code computes inside the loop call has a host
    # origin only once a host variable holds it.  Code generation finds no
    # name for it and names the argument to assign instead; the bind takes
    # the kernel, since a name or a value can still come from the loop body,
    # an hl.specialize after the loop or the config.  An item read in the
    # call, through a bound method, a choice between numbers that an item
    # decides (a symbol of its own, also after the item is named), an item
    # in a starred tuple, and a step that the config leaves holding an item.
    # The argument named is the one whose number has no name, also where an
    # earlier argument holds the same symbol under a host name: the step
    # beside a begin that a host variable holds.
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def tile_bound(x, b, out):
        for tile in hl.tile(b[0].item()):
            out[tile] = x[tile] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def grid_step(x, b, out):
        for i in hl.grid(0, x.size(0), b[0].item()):
            out[i] = x[i] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def bound_method(x, b, out):
        read = b[0].item
        for tile in hl.tile(read()):
            out[tile] = x[tile] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def chosen_by_an_item(x, b, out):
        m = b[0].item()
        for tile in hl.tile(4 if m else 8):
            out[tile] = x[tile] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def starred(x, b, out):
        for i in hl.grid(*(0, b[0].item())):
            out[i] = x[i] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def beside_a_held_begin(x, b, out):
        m = b[0].item() + 1
        for i in hl.grid(m, 32, m + 1):
            out[i] = x[i] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def gated_step(x, b, out):
        for i in hl.grid(
            0,
            x.size(0),
            1 + hl.register_tunable("gate", EnumFragment((0, 1))) * b[0].item(),
        ):
            out[i] = x[i] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=False)
    def beside_a_begin_the_config_makes_equal(x, out):
        # At bias=0 the begin's number is the step's, but code generation
        # reads the begin by `m`: the step is named at both values.
        m = x.stride(0) + hl.register_tunable("bias", EnumFragment((0, 1)))
        for i in hl.grid(m, 32, x.stride(0)):
            out[0, i] = out[0, i] + 1

    def expected(api: str, written: str, verb: str, assigned: str, passed: str):
        return re.escape(
            f"hl.{api} argument `{written}` {verb} a number that host code "
            "computes inside the loop call and that no host variable holds. A "
            "bound, step or block size of a top-level loop that host code "
            f"computes must be held by a host variable: write `<name> = {assigned}` "
            f"before the first top-level loop and pass `{passed}` in its place."
        )

    x, b = torch.zeros(8), torch.tensor([2])
    args = (x, b, torch.empty_like(x))
    for kernel, kernel_args, message in (
        (
            tile_bound,
            args,
            expected("tile", "b[0].item()", "is", "b[0].item()", "<name>"),
        ),
        (
            grid_step,
            args,
            expected("grid", "b[0].item()", "is", "b[0].item()", "<name>"),
        ),
        (bound_method, args, expected("tile", "read()", "is", "read()", "<name>")),
        (
            chosen_by_an_item,
            args,
            expected("tile", "4 if m else 8", "is", "4 if m else 8", "<name>"),
        ),
        (
            starred,
            args,
            expected(
                "grid", "*(0, b[0].item())", "holds", "(0, b[0].item())", "*<name>"
            ),
        ),
        (beside_a_held_begin, args, expected("grid", "m + 1", "is", "m + 1", "<name>")),
    ):
        with cpu_render_target():
            bound = cpu_bind(kernel, kernel_args)
            with pytest.raises(helion.exc.InvalidAPIUsage, match=message):
                bound.to_code(bound.config_spec.default_config())

    matrix = torch.zeros(4, 8)
    with cpu_render_target():
        bound = cpu_bind(
            beside_a_begin_the_config_makes_equal, (matrix, torch.zeros(1, 32))
        )
        default = bound.config_spec.default_config()
        for bias in (0, 1):
            with pytest.raises(
                helion.exc.InvalidAPIUsage,
                match=expected("grid", "x.stride(0)", "is", "x.stride(0)", "<name>"),
            ):
                bound.to_code(helion.Config(**{**default.config, "bias": bias}))

    step = "1 + hl.register_tunable('gate', EnumFragment((0, 1))) * b[0].item()"
    with cpu_render_target():
        bound = cpu_bind(gated_step, args)
        default = bound.config_spec.default_config()
        with pytest.raises(
            helion.exc.InvalidAPIUsage,
            match=expected("grid", step, "is", step, "<name>"),
        ):
            bound.to_code(helion.Config(**{**default.config, "gate": 1}))
        # The binding that refused gate=1 generates gate=0's code, as an
        # autotune search relies on: at 0 the step is 1.
        source = bound.to_code(helion.Config(**{**default.config, "gate": 0}))
    assert "_launcher(" in source


@skipUnlessBackends(["triton", "cute"])
def test_numbers_derived_from_held_arguments_ask_for_their_common_number():
    # Host variables hold the begin and the step as a whole, but the setup
    # derives the extent 32 - m from both, which only a name of the item
    # they are computed from can write: the error names both arguments and
    # asks for that number; computing both from a variable compiles.
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def both_held(x, b, out):
        m = b[0].item() + 1
        step = m + 1
        for i in hl.grid(m, 32, step):
            out[i] = x[i] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def item_held(x, b, out):
        k = b[0].item()
        m = k + 1
        step = k + 2
        for i in hl.grid(m, 32, step):
            out[i] = x[i] + 1

    x, b = torch.zeros(32), torch.tensor([2])
    with cpu_render_target():
        bound = cpu_bind(both_held, (x, b, torch.empty_like(x)))
        with pytest.raises(
            helion.exc.InvalidAPIUsage,
            match=re.escape(
                "hl.grid arguments `m`, `step` are numbers that host code computes "
                "from a number that no host variable holds by itself, and the loop "
                "needs another number computed from them, which only a name of "
                "that number can write. Assign that number to a new variable "
                "before the first top-level loop and compute the arguments from "
                "the variable."
            ),
        ):
            bound.to_code(bound.config_spec.default_config())
        bound = cpu_bind(item_held, (x, b, torch.empty_like(x)))
        source = bound.to_code(bound.config_spec.default_config())
    assert "_launcher(" in source


@skipUnlessBackends(["triton", "cute"])
def test_number_held_by_a_host_variable_generates_code():
    # The spellings the refusal names: the whole argument assigned first.
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def tile_bound(x, b, out):
        m = b[0].item()
        for tile in hl.tile(m):
            out[tile] = x[tile] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def grid_step(x, b, out):
        m = b[0].item()
        for i in hl.grid(0, x.size(0), m):
            out[i] = x[i] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def chosen_by_an_item(x, b, out):
        m = 4 if b[0].item() else 8
        for tile in hl.tile(m):
            out[tile] = x[tile] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def starred(x, b, out):
        m = (0, b[0].item())
        for i in hl.grid(*m):
            out[i] = x[i] + 1

    x, b = torch.zeros(8), torch.tensor([2])
    for kernel in (tile_bound, grid_step, chosen_by_an_item, starred):
        with cpu_render_target():
            bound = cpu_bind(kernel, (x, b, torch.empty_like(x)))
            source = bound.to_code(bound.config_spec.default_config())
        (launch,) = [
            node
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "_launcher"
        ]
        # The launch reads the number by its host name.
        assert "m" in {
            node.id for node in ast.walk(launch) if isinstance(node, ast.Name)
        }


@skipUnlessBackends(["triton", "cute"])
def test_root_loop_numbers_that_code_generation_can_name_are_not_refused():
    # An item in a branch that type propagation drops leaves the bound a
    # literal or a size; a slice's size from an outer trace (Dynamo under
    # dynamic=True, where it is ``s0 - 1``) is one symbol in the bind, which
    # the argument's size names, so the slice's end ``x.size(0) + 1``
    # compiles held by a host variable and written inline.  A stride that
    # the loop body reads too has the origin that device IR records for the
    # body's read; an hl.specialize after the loop makes a step of 1 (the
    # config's gate=0 that removes an item: the refusal test).
    @helion.kernel(backend=_get_backend(), static_shapes=False)
    def stride_read_by_the_body(x, out):
        for tile in hl.tile(x.stride(0)):
            out[0, tile] = x[0, tile] * x.stride(0)

    @helion.kernel(backend=_get_backend(), static_shapes=False)
    def specialized_after_the_loop(x, b, out):
        for i in hl.grid(0, 8, 1 + (x.size(0) - 8) * b[0].item()):
            out[i] = x[i] + 1
        hl.specialize(x.size(0))

    @helion.kernel(backend=_get_backend(), static_shapes=False)
    def sliced_end_inline(x, b, out):
        for tile in hl.tile(x.size(0), x.size(0) + 1):
            out[tile, :] = out[tile, :] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=False)
    def sliced_end_held(x, b, out):
        # Writes the row x.size(0) of `out`, one row longer than `x`.
        end = x.size(0) + 1
        for tile in hl.tile(x.size(0), end):
            out[tile, :] = out[tile, :] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def discarded_branch(x, b, out):
        for tile in hl.tile(8 if True else b[0].item()):
            out[tile] = x[tile] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def discarded_operand(x, b, out):
        for tile in hl.tile(8 or b[0].item()):  # noqa: SIM222
            out[tile] = x[tile] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def times_zero(x, b, out):
        for tile in hl.tile(x.size(0) + 0 * b[0].item()):
            out[tile] = x[tile] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=False)
    def sliced_size(x, b, out):
        for tile in hl.tile(x.size(0)):
            out[tile, :] = x[tile, :] + 1

    x, b = torch.zeros(8), torch.tensor([2])
    matrix = torch.zeros(4, 8)
    for kernel, args in (
        (discarded_branch, (x, b, torch.empty_like(x))),
        (discarded_operand, (x, b, torch.empty_like(x))),
        (times_zero, (x, b, torch.empty_like(x))),
        (sliced_size, _outer_trace_slice(b)),
        (stride_read_by_the_body, (matrix, torch.empty_like(matrix))),
        (specialized_after_the_loop, (x, b, torch.empty_like(x))),
    ):
        with cpu_render_target():
            bound = cpu_bind(kernel, args)
            source = bound.to_code(bound.config_spec.default_config())
        assert "_launcher(" in source

    for kernel in (sliced_end_inline, sliced_end_held):
        with cpu_render_target():
            bound = cpu_bind(kernel, _outer_trace_slice(b, static_out=True))
            source = bound.to_code(bound.config_spec.default_config())
        assert "_launcher(" in source
        assert "x.size(0) + 1" in source


@skipUnlessBackends(["triton", "cute"])
def test_zero_dim_tensor_bound_held_by_a_host_name_generates_code():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def from_argument(x, b0, out):
        m, n = x.shape
        for tile_m, tile_n in hl.tile([0, b0], [m, n], block_size=[None, 4]):
            out[tile_m, tile_n] = x[tile_m, tile_n] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def from_host_variable(x, b, out):
        m, n = x.shape
        b0 = b[0]
        for tile_m, tile_n in hl.tile([0, b0], [m, n], block_size=[None, 4]):
            out[tile_m, tile_n] = x[tile_m, tile_n] + 1

    x = torch.zeros(8, 8)
    for kernel, b in (
        (from_argument, torch.tensor(1)),
        (from_host_variable, torch.ones(1, dtype=torch.int64)),
    ):
        with cpu_render_target():
            bound = cpu_bind(kernel, (x, b, torch.empty_like(x)))
            source = bound.to_code(bound.config_spec.default_config())
        (launch,) = [
            node
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "_launcher"
        ]
        # The launch passes the bound by its host name for the kernel to load.
        assert "b0" in [ast.unparse(arg) for arg in launch.args]


@skipUnlessBackends(["triton", "cute"])
def test_tensor_block_size_is_refused_at_bind():
    # hl.tile dropped a block size it had no case for, and the bind failed
    # unpacking the tiles it never made.
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def add_one(x, bs, out):
        for tile in hl.tile(x.size(0), block_size=bs):
            out[tile] = x[tile] + 1

    x = torch.zeros(8)
    expected = (
        "hl.tile block_size must be an int, None or a SymInt (an int argument, "
        "hl.register_block_size(...) or a tile's block size), got a tensor: a "
        "block size is fixed when the kernel compiles. Pass an int, or None to "
        "let the autotuner choose."
    )
    with (
        cpu_render_target(),
        pytest.raises(helion.exc.InvalidAPIUsage, match=re.escape(expected)),
    ):
        cpu_bind(add_one, (x, torch.tensor(4), torch.empty_like(x)))


@skipUnlessBackends(["triton", "cute"])
def test_keyword_unpacking_in_a_host_api_call_is_refused_at_bind():
    # Host code generation binds an hl call's keywords by name and failed an
    # assertion on ``**``; device code expands ``**`` and keeps working.
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def host_unpacked(x, out):
        for tile in hl.tile(x.size(0), **{"block_size": 4}):  # noqa: PIE804
            out[tile] = x[tile] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def device_unpacked(x, out):
        for tile_m in hl.tile(x.size(0)):
            acc = hl.zeros([tile_m], dtype=torch.float32)
            for tile_n in hl.tile(x.size(1), **{"block_size": 4}):  # noqa: PIE804
                acc = acc + x[tile_m, tile_n].sum(-1)
            out[tile_m] = acc

    expected = (
        "hl.tile() does not accept ** keyword unpacking in host code: pass its "
        "arguments directly in the call instead."
    )
    x = torch.zeros(8, 8)
    with cpu_render_target():
        with pytest.raises(helion.exc.InvalidAPIUsage, match=re.escape(expected)):
            cpu_bind(host_unpacked, (x[0], torch.empty(8)))
        bound = cpu_bind(device_unpacked, (x, torch.empty(8)))
        bound.to_code(bound.config_spec.default_config())


@skipUnlessBackends(["triton", "cute"])
def test_device_api_checks_unpacked_keywords():
    @helion.kernel(backend=_get_backend())
    def named_first(x):
        for t in hl.tile(x.size(0)):
            options = {"index": [0]}
            x[t] = hl.load(x, index=[t], **options)

    @helion.kernel(backend=_get_backend())
    def unpacked_first(x):
        for t in hl.tile(x.size(0)):
            options = {"index": [0]}
            x[t] = hl.load(x, **options, index=[t])

    @helion.kernel(backend=_get_backend())
    def both_unpacked(x):
        for t in hl.tile(x.size(0)):
            first = {"index": [t]}
            second = {"index": [0]}
            x[t] = hl.load(x, **first, **second)

    @helion.kernel(backend=_get_backend())
    def non_string(x):
        for t in hl.tile(x.size(0)):
            x[t] = hl.load(x, [t], **{0: None})

    @helion.kernel(backend=_get_backend())
    def unexpected_origin(x):
        for t in hl.tile(x.size(0)):
            x[t] = hl.load(x, [t], origin=0)

    @helion.kernel(backend=_get_backend())
    def positional_duplicate(x):
        for t in hl.tile(x.size(0)):
            options = {"index": [t]}
            x[t] = hl.load(x, [t], **options)

    @helion.kernel(backend=_get_backend())
    def unknown_keyword(x):
        for t in hl.tile(x.size(0)):
            x[t] = hl.load(x, [t], missing=1)

    with cpu_render_target():
        for kernel, message in (
            (named_first, "multiple values for keyword argument 'index'"),
            (unpacked_first, "multiple values for keyword argument 'index'"),
            (both_unpacked, "multiple values for keyword argument 'index'"),
            (non_string, "keywords must be strings"),
            (unexpected_origin, "unexpected keyword argument 'origin'"),
            (positional_duplicate, "multiple values for argument 'index'"),
            (unknown_keyword, "unexpected keyword argument 'missing'"),
        ):
            with pytest.raises(helion.exc.TypeInferenceError, match=message):
                cpu_bind(kernel, (torch.empty(4),))


@skipUnlessBackends(["triton", "cute"])
def test_device_call_uses_each_unrolled_iterations_keyword_mapping():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def disjoint(x):
        for t in hl.tile(x.size(0)):
            options = ({"extra_mask": None}, {"eviction_policy": None})
            for i in hl.static_range(2):
                x[t] = hl.load(x, [t], **options[i], **options[1 - i])

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def collided(x):
        for t in hl.tile(x.size(0)):
            options = ({}, {"index": [0]})
            for i in hl.static_range(2):
                x[t] = hl.load(x, index=[t], **options[i])

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def late_origin(x):
        for t in hl.tile(x.size(0)):
            options = ({}, {"origin": 0})
            for i in hl.static_range(2):
                x[t] = hl.load(x, [t], **options[i])

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def late_tile_collision(x):
        for t in hl.tile(x.size(0)):
            options = ({}, {"block_size": 4})
            for i in hl.static_range(2):
                for _ in hl.tile(8, block_size=4, **options[i]):
                    x[t] = x[t] + 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def late_missing(x):
        for t in hl.tile(x.size(0)):
            options = (([t],), ())
            for i in hl.static_range(2):
                x[t] = hl.load(x, *options[i])

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def changing_block(x):
        for _ in hl.grid(1):
            options = ({"block_size": 1}, {"block_size": 2})
            for i in hl.static_range(2):
                for t in hl.tile(4, **options[i]):
                    x[t] = t.begin

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def nonstring_torch(x):
        for t in hl.tile(x.size(0)):
            options = {0: None}
            x[t] = torch.sum(x[t], **options)

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def cached_fragment(x):
        for t in hl.tile(x.size(0)):
            options = {"low": 2}
            PowerOfTwoFragment(low=1, high=8, **options)
            x[t] += 1

    with cpu_render_target():
        x = torch.empty(8)
        bound = cpu_bind(disjoint, (x,))
        bound.to_code(bound.config_spec.default_config())
        for kernel, message in (
            (collided, "multiple values for keyword argument 'index'"),
            (late_origin, "unexpected keyword argument 'origin'"),
            (late_tile_collision, "multiple values for keyword argument 'block_size'"),
            (late_missing, "missing a required argument: 'index'"),
            (changing_block, "block_size changed during static unrolling"),
            (nonstring_torch, "keywords must be strings"),
            (cached_fragment, "multiple values for keyword argument 'low'"),
        ):
            with pytest.raises(helion.exc.TypeInferenceError, match=message):
                cpu_bind(kernel, (x,))


@skipUnlessBackends(["triton", "cute"])
def test_replayed_explicit_block_size_must_match_the_declaration():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def write(x, change: hl.constexpr, positional: hl.constexpr):
        for _ in hl.grid(1):
            sizes = (2, 4 if change else 2)
            for i in hl.static_range(2):
                if positional:
                    for t in hl.tile(4, None, sizes[i]):
                        x[i, t] = t.begin
                else:
                    for t in hl.tile(4, block_size=sizes[i]):
                        x[i, t] = t.begin

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def literal(x):
        for _ in hl.grid(1):
            sizes = (2, 4)
            for i in (0, 1):
                for t in hl.tile(4, block_size=sizes[i]):
                    x[i, t] = t.begin

    with cpu_render_target():
        x = torch.empty((2, 4), dtype=torch.int32)
        with pytest.raises(helion.exc.TypeInferenceError, match="block_size changed"):
            cpu_bind(literal, (x,))
        for positional in (True, False):
            bound = cpu_bind(write, (x, False, positional))
            bound.to_code(bound.config_spec.default_config())
            with pytest.raises(
                helion.exc.TypeInferenceError, match="block_size changed"
            ):
                cpu_bind(write, (x, True, positional))


@skipUnlessBackends(["triton", "cute"])
def test_replayed_tile_can_share_a_siblings_block_size():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def write(x):
        for _ in hl.grid(1):
            for i in hl.static_range(2):
                for a in hl.tile(4, block_size=2):
                    x[i, a] = a.begin
                for b in hl.tile(4, block_size=a.block_size):  # pyrefly: ignore [unbound-name]
                    x[i, b] = b.begin
            for j in (0, 1):
                for c in hl.tile(4, block_size=2):
                    x[j, c] = c.begin
                for d in hl.tile(4, block_size=hl.tile_block_size(c)):  # pyrefly: ignore [unbound-name]
                    x[j, d] = d.begin

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def pair(x):
        for _ in hl.grid(1):
            for ij in hl.tile([2, 4], block_size=[1, 2]):
                x[ij[0], ij[1]] = 1
            for i in hl.static_range(2):
                for b in hl.tile(4, block_size=ij[1].block_size):  # pyrefly: ignore [unbound-name]
                    x[i, b] = b.begin
            for j in (0, 1):
                for c in hl.tile(4, block_size=hl.tile_block_size(ij[0])):  # pyrefly: ignore [unbound-name]
                    x[j, c] = c.begin

    with cpu_render_target():
        for kernel in (write, pair):
            bound = cpu_bind(kernel, (torch.zeros(2, 4),))
            bound.to_code(bound.config_spec.default_config())


@skipUnlessBackends(["triton", "cute"])
def test_grid_index_is_local_to_its_own_root():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def write(x):
        a, b = torch.empty_like(x), torch.empty_like(x)
        for i in hl.grid(x.size(0)):
            a[i] = x[i] + 1
        for j in hl.grid(x.size(0)):
            b[j] = x[j] + i  # pyrefly: ignore [unbound-name]
        return a, b

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def pair(x):
        a, b = torch.empty_like(x), torch.empty_like(x)
        for ij in hl.grid([2, 2]):
            a[ij[0] * 2 + ij[1]] = 1
        for k in hl.grid(x.size(0)):
            b[k] = x[k] + ij[0]  # pyrefly: ignore [unbound-name]
        return a, b

    for kernel in (write, pair):
        with (
            cpu_render_target(),
            pytest.raises(helion.exc.CrossRootDeviceValue, match="i"),
        ):
            cpu_bind(kernel, (torch.ones(4),))


@skipUnlessBackends(["triton", "cute"])
def test_device_grid_takes_its_step_from_an_unpacked_mapping():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def write(x):
        for _ in hl.grid(1):
            for i in hl.grid(0, 8, **{"step": 2}):  # noqa: PIE804
                original = {"index": [0]}
                indices = {**original, "index": [i]}
                x[i] = hl.load(x, **indices) + 1
        return x

    with cpu_render_target():
        x = torch.zeros(8)
        bound = cpu_bind(write, (x,))
        bound.to_code(bound.config_spec.default_config())
    # The explicit traversal stride is represented by the stepped loop operator;
    # after dict-display expansion the load also reaches code generation.
    assert bound.host_function is not None
    stepped = [
        node
        for graph in bound.host_function.device_ir.graphs
        for node in graph.graph.nodes
        if node.target is _for_loop_step
    ]
    assert len(stepped) == 1
    assert list(stepped[0].args[4]) == [2]


@skipUnlessBackends(["triton", "cute"])
def test_nested_unpacked_loops_reuse_registered_sizes_and_device_range():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def write(x):
        for _ in hl.grid(1):
            for t in hl.tile(8, **{"block_size": hl.register_block_size(8)}):  # noqa: PIE804
                x[t] += 1
            empty = {}
            for i in range(0, 8, step=2, **empty):
                x[i] += 1
            options = {"step": (2, 1)}
            for i, j in hl.grid([0, 0], [4, 2], **options):
                x[2 * i + j] += 1

    with cpu_render_target():
        bound = cpu_bind(write, (torch.empty(8),))
        bound.to_code(bound.config_spec.default_config())
    assert bound.host_function is not None
    steps = [
        list(node.args[4])
        for graph in bound.host_function.device_ir.graphs
        for node in graph.graph.nodes
        if node.target is _for_loop_step
    ]
    assert steps == [[2], [2, 1]]


@skipUnlessBackends(["triton", "cute"])
def test_unrolled_metadata_checks_actual_bounds_domains_and_shapes():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def standalone(x):
        for _ in hl.grid(1):
            width = hl.register_block_size(8)
            for t in hl.tile(8, block_size=width):
                x[t] += 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def unselected(x):
        for t in hl.tile(x.size(0)):
            options = ({0: None, "unused_keyword": 1, "tensor": x}, {}, {})
            for i in hl.static_range(1, 3):
                x[t] = hl.load(x, [t], **options[i])

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def explicit_step(x):
        for _ in hl.grid(1):
            options = ({"step": "not an integer"}, {}, {})
            for i in hl.static_range(1, 3):
                for j in hl.grid(8, step=2, **options[i]):
                    x[j] += 1

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def bounds(x):
        for _ in hl.grid(1):
            options = ((1, 1), (2, 2))
            for i in hl.static_range(2):
                width = hl.register_block_size(*options[i])
                for t in hl.tile(8, block_size=width):
                    x[t] = t.begin

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def late_origin(x):
        for _ in hl.grid(1):
            options = ({}, {"origin": 0})
            for i in hl.static_range(2):
                width = hl.register_block_size(8, **options[i])
                for t in hl.tile(8, block_size=width):
                    x[t] = t.begin

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def zero_step(x):
        for _ in hl.grid(1):
            options = ({"step": 1}, {"step": 0})
            for i in hl.static_range(2):
                for j in hl.grid(4, **options[i]):
                    x[j] = i

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def changing_shape(x):
        for _ in hl.grid(1):
            options = ({"block_size": [1]}, {"block_size": 1})
            for i in hl.static_range(2):
                for (t,) in hl.tile([4], **options[i]):
                    x[t] = t.begin

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def changing_fragment(x):
        for t in hl.tile(x.size(0)):
            options = ({"high": 4}, {"high": 8})
            for i in hl.static_range(2):
                PowerOfTwoFragment(low=1, **options[i])
                x[t] += 1

    with cpu_render_target():
        x = torch.empty(8)
        for kernel in (standalone, unselected, explicit_step):
            bound = cpu_bind(kernel, (x,))
            bound.to_code(bound.config_spec.default_config())
        for kernel, error, match in (
            (bounds, helion.exc.TypeInferenceError, "bounds changed"),
            (
                late_origin,
                helion.exc.TypeInferenceError,
                "unexpected keyword argument 'origin'",
            ),
            (zero_step, helion.exc.InvalidAPIUsage, "must not be zero"),
            (
                changing_shape,
                helion.exc.IncorrectTileUsage,
                "type hl.tile args to match",
            ),
            (
                changing_fragment,
                helion.exc.TypeInferenceError,
                "fragment constructor arguments changed",
            ),
        ):
            with pytest.raises(error, match=match):
                cpu_bind(kernel, (x,))


_KEYWORD_FRAGMENT_LIMIT = 8


@skipUnlessBackends(["triton", "cute"])
def test_expanded_metadata_snapshots_preserve_symbol_and_block_identity():
    @helion.kernel(backend=_get_backend(), static_shapes=False)
    def fixed(x):
        for _ in hl.grid(1):
            block = hl.register_block_size(8)
            small = hl.register_block_size(2, block)
            large = hl.register_block_size(4, block)
            same = {}
            EnumFragment(choices=(x.size(0) > 4,), **same)
            EnumFragment(choices=(torch.float16, torch.float32), **same)
            EnumFragment(**{"choices": (1, _KEYWORD_FRAGMENT_LIMIT)})  # noqa: PIE804
            for t in hl.tile(8, block_size=small):
                for i in hl.grid(8, **{"step": t}):  # noqa: PIE804
                    x[i] += 1
            for t1 in hl.tile(8, block_size=large):
                x[t1] += 1

    @helion.kernel(backend=_get_backend(), static_shapes=False)
    def changing_block(x):
        for _ in hl.grid(1):
            first = hl.register_block_size(8)
            second = hl.register_block_size(8)
            blocks = (first, second)
            for i in hl.static_range(2):
                width = hl.register_block_size(blocks[i])
                for t in hl.tile(8, block_size=width):
                    x[t] += 1

    @helion.kernel(backend=_get_backend(), static_shapes=False)
    def changing_symbols(x):
        m, n = x.shape
        for t in hl.tile(m):
            options = ({"high": m}, {"high": n})
            for i in hl.static_range(2):
                IntegerFragment(1, **options[i])
                x[t, 0] += 1

    @helion.kernel(backend=_get_backend(), static_shapes=False)
    def equal_minima(x):
        for _ in hl.grid(1):
            a = hl.register_block_size(8, 8)
            b = hl.register_block_size(8, 8)
            options = (a, b)
            for i in hl.static_range(2):
                block = hl.register_block_size(options[i], 16)
                for t in hl.tile(8, block_size=block):
                    x[t] += 1

    @helion.kernel(backend=_get_backend(), static_shapes=False)
    def hidden_zero(x):
        for t in hl.tile(x.size(0)):
            domains = (
                {"choices": (0.0, torch.float16)},
                {"choices": (-0.0, torch.float16)},
            )
            for i in hl.static_range(2):
                EnumFragment(**domains[i])
                x[t] += 1

    with cpu_render_target():
        one = torch.empty(8)
        for kernel in (fixed, equal_minima):
            bound = cpu_bind(kernel, (one,))
            bound.to_code(bound.config_spec.default_config())
        with pytest.raises(
            helion.exc.TypeInferenceError,
            match="fragment constructor arguments changed",
        ):
            cpu_bind(hidden_zero, (one,))
        with pytest.raises(helion.exc.TypeInferenceError, match="bounds changed"):
            cpu_bind(changing_block, (one,))
        with pytest.raises(
            helion.exc.TypeInferenceError,
            match="fragment constructor arguments changed",
        ):
            cpu_bind(changing_symbols, (torch.empty(8, 16),))


@skipUnlessBackends(["triton", "cute"])
def test_fragment_replay_distinguishes_bool_from_a_symbolic_integer_equal_to_one():
    @helion.kernel(backend=_get_backend(), static_shapes=False)
    def increment(x):
        for t in hl.tile(x.size(0)):
            x[t] += 1

    with cpu_render_target():
        bound = cpu_bind(increment, (torch.ones(8),))
        with bound.env as env:
            symbol = env.create_unbacked_symint(hint=1)
            env.shape_env._maybe_guard_rel(sympy.Eq(symbol.node._expr, 1))
            assert env.known_equal(symbol, 1)
            assert not _same_replayed_fragment(
                EnumFragment((True, torch.float16)),
                EnumFragment((symbol, torch.float16)),
                env,
            )


@skipUnlessBackends(["triton", "cute"])
def test_static_steps_share_one_collapse_warning(capsys):
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x):
        out = torch.empty_like(x)
        for j in hl.grid(2):
            for i in hl.static_range(3):
                for t in hl.tile(4):
                    out[j * 4 + t.index] = x[j * 4 + t.index] + i
        return out

    with cpu_render_target():
        cpu_bind(apply, (torch.arange(8.0),))
    assert capsys.readouterr().err.count("WARNING[NestedTileUnderGridCollapse]") == 1


@skipUnlessBackends(["triton", "cute"])
def test_short_circuit_keeps_existing_device_config_slots():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x, enabled: hl.constexpr):
        for t in hl.tile(x.size(0)):
            width = (
                hl.register_block_size(1, 2)
                if enabled
                else hl.register_block_size(1, 4)
            )
            _unused = enabled and hl.register_tunable("extra_k", EnumFragment((1, 2)))
            _chain = 0 < enabled < hl.register_tunable("chain_k", EnumFragment((1, 2)))
            x[t] += width

    with cpu_render_target():
        bound = cpu_bind(apply, (torch.ones(8), False))
        config = bound.config_spec.default_config()
        # Saved configs include the two registrations, even with enabled=False.
        assert config["block_sizes"][-2:] == [2, 4]
        assert config["extra_k"] == config["chain_k"] == 1
        saved = helion.Config(
            **(config.config | {"block_sizes": [8, 1, 4], "extra_k": 2})
        )
        bound.to_code(saved)


@skipUnlessBackends(["triton", "cute"])
def test_static_branches_keep_saved_config_positions(tmp_path, monkeypatch):
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x, enabled: hl.constexpr):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            acc = x[t]
            for i in hl.static_range(2):
                if enabled:
                    # A constexpr statement never reserved a slot.
                    acc = acc + hl.register_block_size(1, 16)
                if i == 1:
                    _unused = enabled and hl.register_tunable(
                        "extra_k", EnumFragment((1, 2))
                    )
                    acc = acc + hl.register_block_size(1, 2)
                j = i + 1
                if j == 6:
                    width = 4
                    _never = hl.register_tunable("never_k", EnumFragment((1, 2)))
                    acc = acc + hl.register_block_size(1, width)
                acc = acc + hl.register_block_size(1, 8)
            out[t] = acc
        return out

    x = torch.arange(8.0)
    with cpu_render_target():
        bound = cpu_bind(apply, (x, False))
        config = bound.config_spec.default_config()
        assert config["block_sizes"] == [8, 2, 4, 8]
        assert config["extra_k"] == config["never_k"] == 1
        saved = helion.Config(block_sizes=[8, 1, 2, 4], extra_k=2, never_k=2)
        source = bound.to_code(saved)
    if _get_backend() == "triton":
        actual = interpret_triton_selection(
            source, (x, False), tmp_path / "saved.py", monkeypatch
        )
        torch.testing.assert_close(actual, x + 9)


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("advance", [True, False])
def test_nested_counted_whiles_keep_saved_config_positions(
    advance, tmp_path, monkeypatch
):
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x, enabled: hl.constexpr):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            acc = x[t]
            i = 0
            j = 0
            if enabled:
                i += 1
            while i < 4:
                if i == 5:
                    acc = acc + hl.register_block_size(1, 8)
                while j < 3:
                    j += 1
                    acc = acc + hl.register_block_size(1, 2)
                acc = acc + hl.register_block_size(1, 4)
                i += 1
            out[t] = acc
        return out

    args = (torch.arange(8.0), advance)
    with cpu_render_target():
        bound = cpu_bind(apply, args)
        # A changed counter was symbolic on the first trip. An unchanged
        # one became symbolic on the second, after both live declarations.
        expected = [8, 8, 2, 4] if advance else [8, 2, 4, 8]
        assert bound.config_spec.default_config()["block_sizes"] == expected
        saved = [8, 4, 1, 2] if advance else [8, 1, 2, 4]
        source = bound.to_code(helion.Config(block_sizes=saved))
    if _get_backend() == "triton":
        actual = interpret_triton_selection(
            source, args, tmp_path / "counted.py", monkeypatch
        )
        torch.testing.assert_close(actual, args[0] + 3 + (4 - advance) * 2)


@skipUnlessBackends(["triton", "cute"])
def test_later_step_supplies_concrete_registration_bounds(tmp_path, monkeypatch):
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            acc = x[t]
            for i in hl.static_range(2):
                if i == 1:
                    k = hl.register_tunable("later_k", EnumFragment((i + 1,)))
                    extra = hl.register_tunable("other_k", EnumFragment((1, i + 2)))
                    width = hl.register_block_size(1, i + 1)
                    for _ in hl.tile(6, block_size=i + 1):
                        acc = acc + width + k + extra
                acc = acc + hl.register_block_size(1, 4)
            out[t] = acc
        return out

    x = torch.arange(8.0)
    with cpu_render_target():
        bound = cpu_bind(apply, (x,))
        config = bound.config_spec.default_config()
        assert config["block_sizes"] == [8, 2, 4]
        assert config["later_k"] == 2
        assert bound.config_spec.user_defined_tunables["other_k"].choices == (1, 3)
        source = bound.to_code(
            helion.Config(block_sizes=[8, 2, 4], later_k=2, other_k=3)
        )
    if _get_backend() == "triton":
        actual = interpret_triton_selection(
            source, (x,), tmp_path / "concrete.py", monkeypatch
        )
        torch.testing.assert_close(actual, x + 29)


@skipUnlessBackends(["triton", "cute"])
def test_skipped_helper_keeps_device_loop_slots():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x, enabled: hl.constexpr):
        def inner(a, row):
            _, width = a.size()
            acc = a[row, 0]
            for k in hl.tile(width):
                acc = acc + a[row, k].sum(-1)
            return acc

        out = torch.empty_like(x[:, 0])
        for t in hl.tile(x.size(0)):
            acc = inner(*(x, t)) if enabled else x[t, 0]
            out[t] = acc + hl.register_block_size(1, 4)
        return out

    with cpu_render_target():
        bound = cpu_bind(apply, (torch.ones(8, 16), False))
        config = bound.config_spec.default_config()
        assert config["block_sizes"][-2:] == [16, 4]
        bound.to_code(helion.Config(block_sizes=[8, 2, 4]))


@skipUnlessBackends(["triton", "cute"])
def test_reservation_leaves_heterogeneous_inputs_and_skipped_calls_alone():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x, y, enabled: hl.constexpr):
        def double(n):
            total = 0
            for _ in hl.static_range(2):
                total += n
            return total

        helpers = (double,)
        ops = (min, max)
        inputs = (x, y)
        for t in hl.tile(x.size(0)):
            dead = ops[1 // 0](2, 3) if enabled else 0
            dead = [pair[0] for pair in (ops, ops)][1 // 0](2, 3) if enabled else dead
            dead = helpers[1 // 0](-2) if enabled else dead
            dead = helpers[1 // 0](x.size(0) - 1) if enabled else dead
            for value in inputs:
                if enabled:
                    dead = hl.register_block_size(1, 4)
                value[t] += dead + 1

    with cpu_render_target():
        bound = cpu_bind(
            apply, (torch.ones(8), torch.ones(8, dtype=torch.int32), False)
        )
        config = bound.config_spec.default_config()
        assert config["block_sizes"] == [8]
        bound.to_code(config)


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("kind", ["augmented", "branch", "walrus"])
def test_reserve_blocks_after_a_rebinding(kind):
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x, form: hl.constexpr):
        for t in hl.tile(x.size(0)):
            for i in hl.static_range(2):
                j = 0
                if form == "augmented":
                    j += i
                elif form == "branch":
                    if i == 1:
                        j = 1
                else:
                    _unused = 3 + (j := j + i)
                if j == 1:
                    x[t] += hl.register_block_size(1, 2)
                x[t] += hl.register_block_size(1, 8)

    with cpu_render_target():
        bound = cpu_bind(apply, (torch.ones(8), kind))
        assert bound.config_spec.default_config()["block_sizes"] == [8, 2, 8]
        bound.to_code(helion.Config(block_sizes=[8, 1, 4]))


@skipUnlessBackends(["triton", "cute"])
def test_reserve_blocks_after_a_static_loop():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x, enabled: hl.constexpr):
        def declare(reg):
            _valid = (alias := reg) is not None
            return alias("extra_k", EnumFragment((1, 2)))

        for t in hl.tile(x.size(0)):
            register = hl.register_tunable
            _unused = enabled and (declare,)[0](register)
            ops = (register,)
            _other = enabled and (ops + ops)[0]("later_k", EnumFragment((1, 3)))
            mapping = {"register": register}
            _union = enabled and (mapping | {})["register"](
                "union_k", EnumFragment((2, 3))
            )
            _third = enabled and [pair[0] for pair in (ops, ops)][1](
                "third_k", EnumFragment((1, 4))
            )
            for i in hl.static_range(2):
                last = i
            if i == 0:
                x[t] += hl.register_block_size(1, 2)
            if last == 0:
                x[t] += hl.register_block_size(1, 4)
            x[t] += hl.register_block_size(1, 8)

    with cpu_render_target():
        bound = cpu_bind(apply, (torch.ones(8), False))
        config = bound.config_spec.default_config()
        assert config["block_sizes"] == [8, 2, 4, 8]
        assert config["extra_k"] == 1
        assert config["later_k"] == 1
        assert config["third_k"] == 1
        assert config["union_k"] == 2
        bound.to_code(
            helion.Config(
                block_sizes=[8, 1, 2, 4], extra_k=2, later_k=3, third_k=4, union_k=3
            )
        )


@skipUnlessBackends(["triton", "cute"])
def test_reserve_display_target_and_body_in_saved_config():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x):
        a, b = 16, 32
        for t in hl.tile(x.size(0)):
            for i in hl.static_range(2):
                if i == 3:
                    for v in [a, b]:  # noqa: B007
                        pass
                    if v == 16:
                        x[t] += hl.register_block_size(1, 32)
                    if i == 4:
                        x[t] += hl.register_block_size(1, 2)
            for w in (a, b):
                last = w
            if w == 16:
                x[t] += hl.register_block_size(1, 8)
            if last == 16:
                x[t] += hl.register_block_size(1, 16)
            x[t] += hl.register_block_size(1, 4)

    with cpu_render_target():
        bound = cpu_bind(apply, (torch.ones(8),))
        # The old source unroller left both targets at 32. The shared
        # reads of i and of w in the assignment to last were symbolic.
        assert bound.config_spec.default_config()["block_sizes"] == [8, 2, 16, 4]
        bound.to_code(helion.Config(block_sizes=[8, 1, 4, 2]))


@skipUnlessBackends(["triton", "cute"])
def test_display_reserves_slots_as_each_field_changes(tmp_path, monkeypatch):
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x):
        a, b = 16, 32
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            acc = x[t]
            for w, v in ((a, a), (a, b), (b, a)):
                if w == 12:
                    acc += hl.register_block_size(1, 8)
                if v == 4:
                    acc += hl.register_block_size(1, 2)
                if w == 16:
                    acc += hl.register_block_size(1, 16)
            out[t] = acc + hl.register_block_size(1, 4)
        return out

    x = torch.arange(8.0)
    with cpu_render_target():
        bound = cpu_bind(apply, (x,))
        # The first step took the last arm. The second made v symbolic,
        # and only the third made w symbolic.
        assert bound.config_spec.default_config()["block_sizes"] == [8, 16, 2, 8, 4]
        source = bound.to_code(helion.Config(block_sizes=[8, 2, 1, 4, 1]))
    if _get_backend() == "triton":
        actual = interpret_triton_selection(
            source, (x,), tmp_path / "display.py", monkeypatch
        )
        torch.testing.assert_close(actual, x + 5)


@skipUnlessBackends(["triton", "cute"])
def test_reserve_through_a_helpers_static_loop():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x):
        def last_index():
            for i in hl.static_range(2):
                last = i
            return last

        def tail():
            items = (0, 1)
            for _j in items:
                pass
            return _j

        for t in hl.tile(x.size(0)):
            j = last_index()
            if j == 0:
                x[t] += hl.register_block_size(1, 2)
            if tail() == 0:
                x[t] += hl.register_block_size(1, 4)
            x[t] += hl.register_block_size(1, 8)

    with cpu_render_target():
        bound = cpu_bind(apply, (torch.ones(8),))
        assert bound.config_spec.default_config()["block_sizes"] == [8, 2, 4, 8]
        bound.to_code(helion.Config(block_sizes=[8, 1, 2, 4]))


@skipUnlessBackends(["triton", "cute"])
def test_skipped_registration_inside_a_helper_argument():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x, enabled: hl.constexpr):
        def use(v):
            key = "inner_k"
            return v + len(key)

        for t in hl.tile(x.size(0)):
            for _ in hl.static_range(2):
                key = "outer_k"
                _value = use(
                    hl.register_tunable(key, EnumFragment((1, 2))) if enabled else 0
                )
            x[t] = x[t] + 1

    with cpu_render_target():
        bound = cpu_bind(apply, (torch.ones(8), False))
        config = bound.config_spec.default_config()
        assert "inner_k" not in config and config["outer_k"] == 1
        bound.to_code(helion.Config(block_sizes=[8], outer_k=2))


@skipUnlessBackends(["triton", "cute"])
def test_reserve_after_a_loop_inside_a_helper():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x):
        def check(k):
            if k == 0:
                hl.register_block_size(1, 4)
            return k

        def tail():
            items = (0, 1)
            for _j in items:
                pass
            if _j == 0:
                hl.register_block_size(1, 2)
            return check(_j)

        for t in hl.tile(x.size(0)):
            x[t] += tail() + hl.register_block_size(1, 8)

    with cpu_render_target():
        bound = cpu_bind(apply, (torch.ones(8),))
        assert bound.config_spec.default_config()["block_sizes"] == [8, 2, 4, 8]
        bound.to_code(helion.Config(block_sizes=[8, 1, 2, 4]))


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("qualified", [False, True])
def test_skipped_helper_keeps_python_range_slot(qualified):
    @helion.kernel(backend="triton", static_shapes=True)
    def apply(x, enabled: hl.constexpr, named: hl.constexpr):
        def inner(a):
            for _ in range(2):
                a = a + 1
            return a

        def qualified_inner(a):
            for _ in builtins.range(2):
                a = a + 1
            return a

        for t in hl.tile(x.size(0)):
            if named:
                value = qualified_inner(x[t]) if enabled else x[t]
            else:
                value = inner(x[t]) if enabled else x[t]
            for _ in range(4):
                value = value + 2
            x[t] = value

    with cpu_render_target():
        bound = cpu_bind(apply, (torch.ones(8), False, qualified))
        assert len(bound.config_spec.static_ranges) == 2
        source = bound.to_code(
            helion.Config(block_sizes=[8], static_ranges=[False, True])
        )
    assert "tl.static_range(" in source


@skipUnlessBackends(["triton", "cute"])
def test_host_helper_body_keeps_its_lowered_registration():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x):
        def width(items):
            for _ in items:
                w = hl.register_block_size(4, 4)
            return w

        amount = width((1,))
        out = torch.empty([amount], device=x.device, dtype=x.dtype)
        for t in hl.tile(x.size(0)):
            out[t] = x[t] + width((1,))
        return out

    with cpu_render_target():
        bound = cpu_bind(apply, (torch.ones(4),))
        code = bound.to_code(bound.config_spec.default_config())
    assert "register_block_size(" not in ast.unparse(ast.parse(code))


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("comprehension", [True, False])
@pytest.mark.parametrize("groups", [((1,), (0,)), ((1, 1, 1), (0, 0))])
def test_reserve_nested_iterables_in_the_enclosing_common_scope(comprehension, groups):
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x, use_list: hl.constexpr, groups: hl.constexpr):
        for t in hl.tile(x.size(0)):
            for i in hl.static_range(1, -1, -1):
                if use_list:
                    values = [
                        2 * hl.register_block_size(1, 4 // j)
                        if j
                        else hl.register_block_size(1, 2)
                        for _, j in enumerate(groups[i])
                    ]
                    x[t] += values[0]
                else:
                    items = groups[i]
                    for j in items:
                        x[t] += (
                            2 * hl.register_block_size(1, 4 // j)
                            if j
                            else hl.register_block_size(1, 2)
                        )

    with cpu_render_target():
        bound = cpu_bind(apply, (torch.ones(8), comprehension, groups))
        assert bound.config_spec.default_config()["block_sizes"] == [8, 4, 2]
        bound.to_code(helion.Config(block_sizes=[8, 2, 1]))


@skipUnlessBackends(["triton", "cute"])
def test_skipped_comprehension_can_have_an_invalid_iterable():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x):
        groups = ((1,), (0,))
        for t in hl.tile(x.size(0)):
            values = [
                sum(
                    [
                        abs(v) + 2 * hl.register_block_size(1, width)
                        for v, width in ((1 // groups[i][0], 4),)
                    ]
                )
                + hl.register_block_size(1, 8)
                if groups[i][0]
                else hl.register_block_size(1, 2)
                for i in (1, 0)
            ]
            x[t] += sum(values)

    with cpu_render_target():
        bound = cpu_bind(apply, (torch.ones(8),))
        assert bound.config_spec.default_config()["block_sizes"] == [8, 4, 8, 2]
        bound.to_code(helion.Config(block_sizes=[8, 2, 4, 1]))


@skipUnlessBackends(["triton", "cute"])
def test_skipped_registration_does_not_type_unrelated_operands():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x, enabled: hl.constexpr):
        groups = ((1,), ())
        for t in hl.tile(x.size(0)):
            _unused = enabled and sum(
                hl.register_tunable(name, EnumFragment((1, 2))) for name in ("extra_k",)
            )
            for i in hl.static_range(1, -1, -1):
                width = (
                    (min, max)[1](groups[i][0], 0) + (hl.register_block_size,)[0](1, 4)
                    if groups[i]
                    else hl.register_block_size(1, 2)
                )
                x[t] += width

    with cpu_render_target():
        bound = cpu_bind(apply, (torch.ones(8), False))
        config = bound.config_spec.default_config()
        assert config["block_sizes"] == [8, 4, 2]
        assert config["extra_k"] == 1
        bound.to_code(helion.Config(block_sizes=[8, 2, 1], extra_k=2))


@skipUnlessBackends(["triton", "cute"])
def test_static_steps_construct_their_own_tunable_domains():
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def distinct(x):
        for t in hl.tile(x.size(0)):
            for i in hl.static_range(2):
                k = hl.register_tunable(
                    ("left_k", "right_k")[i], EnumFragment((i + 1,))
                )
                x[t] += k

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def conflict(x):
        for t in hl.tile(x.size(0)):
            for i in hl.static_range(2):
                k = hl.register_tunable("left_k", EnumFragment((i + 1,)))
                x[t] += k

    x = torch.ones(4)
    with cpu_render_target():
        bound = cpu_bind(distinct, (x,))
        config = bound.config_spec.default_config()
        assert (config["left_k"], config["right_k"]) == (1, 2)
        bound.to_code(config)
        with pytest.raises(helion.exc.TunableNameConflict, match="left_k"):
            cpu_bind(conflict, (x,))


@skipUnlessBackends(["triton", "cute"])
def test_unselected_keywords_do_not_change_a_torch_call_in_a_static_loop(
    tmp_path, monkeypatch
):
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def apply(x):
        for t in hl.tile(x.size(0)):
            options = ({"unused_keyword": 1}, {}, {})
            for i in hl.static_range(1, 3):
                x[t] = torch.sum(x[t], **options[i])

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def through_helper(x):
        def reduce(value, i):
            options = ({"unused_keyword": 1}, {}, {})
            return torch.sum(value, **options[i])

        for t in hl.tile(x.size(0)):
            for i in hl.static_range(1, 3):
                x[t] = reduce(x[t], i)

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def selected_invalid(x):
        for t in hl.tile(x.size(0)):
            options = ({}, {"unused_keyword": 1})
            for i in hl.static_range(2):
                x[t] = torch.sum(x[t], **options[i])

    x = torch.ones(4)
    with cpu_render_target():
        bound = cpu_bind(apply, (x,))
        source = bound.to_code(bound.config_spec.default_config())
        helper = cpu_bind(through_helper, (x,))
        helper_source = helper.to_code(helper.config_spec.default_config())
        with pytest.raises(helion.exc.TorchOpTracingError, match="unused_keyword"):
            cpu_bind(selected_invalid, (x,))
    if _get_backend() == "triton":
        interpret_triton_selection(source, (x,), tmp_path / "mapping.py", monkeypatch)
        torch.testing.assert_close(x, torch.full_like(x, 16))
        y = torch.ones_like(x)
        interpret_triton_selection(
            helper_source, (y,), tmp_path / "helper.py", monkeypatch
        )
        torch.testing.assert_close(y, x)


@skipUnlessBackends(["triton", "cute"])
def test_static_keyword_selection_types_each_reduction_shape(tmp_path, monkeypatch):
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def reduce_rows(x, out):
        for t in hl.tile(4, block_size=4):
            options = ({"dim": 1}, {"dim": 0, "keepdim": True})
            for i in hl.static_range(2):
                result = torch.sum(x[t, :], **options[i])
                if i == 0:
                    out[t, 0] = result
                else:
                    out[t, 1] = result.sum(0)

    x = torch.arange(16.0).reshape(4, 4)
    args = x, torch.empty(4, 2)
    with cpu_render_target():
        bound = cpu_bind(reduce_rows, args)
        source = bound.to_code(bound.config_spec.default_config())
    if _get_backend() == "triton":
        interpret_triton_selection(source, args, tmp_path / "shapes.py", monkeypatch)
        torch.testing.assert_close(args[1], torch.stack((x.sum(1), x.sum(0)), 1))


@skipUnlessBackends(["cute"])
def test_flattened_root_preserves_signed_coordinate_before_branch():
    @helion.kernel(backend="cute", static_shapes=True)
    def scan(x, out):
        for row in hl.grid(2**31 - 1, 2**31 + 1):
            if row > 0:
                out[row % 2, :] = torch.cumsum(x[row % 2, :] + 1, dim=0)

    x = torch.tensor([[2, 4]] * 2)
    with cpu_render_target():
        source = cpu_bind(scan, (x, torch.zeros_like(x))).to_code(
            helion.Config(block_sizes=[])
        )
    tree = ast.parse(source)
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    branch = next(n for n in fn.body if isinstance(n, ast.If))
    index = ast.unparse(branch.test.left)
    # Replay the physical coordinate with the DSL's signed widths. A cast
    # after the shift would leave block 1 negative and skip its store.
    prefix = []
    for n in fn.body:
        prefix.append(n)
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == index:
            break
    constants = [n for n in tree.body if isinstance(n, ast.Assign)]
    mod = compile(ast.Module([*constants, *prefix], []), "<coordinates>", "exec")
    seen = []
    for pid in range(2):
        scope = {
            "cutlass": SimpleNamespace(Int32=np.int32, Int64=np.int64),
            "cute": SimpleNamespace(
                arch=SimpleNamespace(block_idx=lambda pid=pid: (pid, 0, 0))
            ),
        }
        exec(mod, scope)
        seen.append(int(scope[index]))
    assert seen == list(range(2**31 - 1, 2**31 + 1))


@skipUnlessBackends(["cute"])
def test_empty_grouped_grid_has_no_device_decode_division(tmp_path):
    @helion.kernel(backend="cute", static_shapes=True)
    def scan(x, out):
        for i, j in hl.grid([0, 0], [2, 2], [-2, -2]):
            out[i + j, :] = torch.cumsum(x[i + j, :] + 1, dim=0)

    x = torch.ones(4, 2, dtype=torch.int64)
    out = torch.full_like(x, -73)
    with cpu_render_target():
        source = cpu_bind(scan, (x, out)).to_code(
            helion.Config(block_sizes=[], pid_type="flat", l2_groupings=[2])
        )
    path = tmp_path / "empty_grouped.py"
    path.write_text(source)
    grids = []
    load_generated_module(path).scan(
        x, out, _launcher=lambda fn, grid, *ops, block: grids.append(grid)
    )
    assert grids == [(0,)]
    # Evaluate the decoder up to the two PID assignments. A static zero
    # divisor is a compilation error even when the host never dispatches it.
    fn = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    scope = {
        "cutlass": SimpleNamespace(Int32=int),
        "cute": SimpleNamespace(arch=SimpleNamespace(block_idx=lambda: (0, 0, 0))),
    }
    for n in fn.body:
        exec(compile(ast.Module([n], []), "<PID decode>", "exec"), scope)
        if "pid_0" in scope and "pid_1" in scope:
            break
    assert (scope["pid_0"], scope["pid_1"]) == (0, 0)


@helion.kernel(backend="cute", static_shapes=False)
def _persistent_tensor_grid(out, lo, hi, stride: hl.constexpr):
    for i in hl.grid(lo, hi, stride):
        out[i] = i


@helion.kernel(backend="cute", static_shapes=True)
def _crossing_tile_end(out):
    for tile in hl.tile(2**31 - 4, 2**31, block_size=4):
        out[0] = tile.end


@helion.kernel(backend="cute", static_shapes=True)
def _empty_flattened_tiles(x, out):
    for i, j in hl.tile([64, 0], block_size=[64, 32]):
        out[i, j] = x[i, j] + 1


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("step", [3, -3])
def test_full_width_persistent_range_counts_without_signed_subtraction(step):
    out = torch.zeros(8, dtype=torch.int64)
    lo, hi = torch.tensor(1), torch.tensor(6)
    with cpu_render_target():
        source = cpu_bind(_persistent_tensor_grid, (out, lo, hi, step)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    expression = _persistent_count(source)
    low, high = -(2**63), 2**63 - 1
    # Two empty directions, full-width distances with representable quotients,
    # and ordinary reached ranges. Never launch the extreme cases.
    for begin, end in ((1, low), (-1, high), (low, high), (high, low), (1, 6), (6, 1)):
        scope = {
            "lo": [np.int64(begin)],
            "hi": [np.int64(end)],
            "cutlass": SimpleNamespace(Int64=np.int64, Uint64=np.uint64),
        }
        with np.errstate(over="ignore"):
            assert eval(expression, scope) == len(range(begin, end, step))


@skipUnlessBackends(["triton"])
def test_signed_device_range_to_exclusive_int64_ceiling(tmp_path):
    from triton.runtime.errors import InterpreterError

    @helion.kernel(backend="triton", static_shapes=False)
    def write(lo, step, out):
        for i in hl.grid(lo, 2**63, step):
            out[0] = i

    out = torch.zeros(1, dtype=torch.int64)
    with cpu_render_target():
        source = cpu_bind(write, (torch.tensor(0), torch.tensor(1), out)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_interleaved")
        )
    # Interpret the real count and guard. Replace only the work loop so a
    # representable count does not require trillions of iterations.
    tree = ast.parse(source)
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    loop = next(i for i, stmt in enumerate(fn.body) if isinstance(stmt, ast.For))
    fn.body[loop:] = ast.parse("tl.store(out, total_pids)").body
    replay = tmp_path / "count_only.py"
    replay.write_text(ast.unparse(tree))
    module = load_generated_module(replay)
    with (
        patch.object(helion.runtime, "get_num_sm", return_value=1),
        patch.object(
            module.helion_triton_helpers,
            "device_error",
            side_effect=RuntimeError("range overflow"),
        ) as fail,
    ):
        for start in (-(2**63), 0):
            for step in (1, 2, 3):
                args = (torch.tensor(start), torch.tensor(step), out)
                count = -(-(2**63 - start) // step)
                if count >= 2**63:
                    fail.reset_mock()
                    with pytest.raises(InterpreterError, match="range overflow"):
                        module.write(*args, _launcher=interpret_triton_kernel)
                    fail.assert_called_once_with("root grid count exceeds signed Int64")
                else:
                    module.write(*args, _launcher=interpret_triton_kernel)
                    assert out.item() == count


@skipUnlessBackends(["triton"])
def test_cartesian_sibling_uses_signed_start_below_wide_exclusive_stop(tmp_path):
    @helion.kernel(backend="triton", static_shapes=False)
    def write(begin, stop, last, out):
        for i, j in hl.grid([begin, last], [stop, 2**63]):
            out[i] = j

    out = torch.full((2,), -1, dtype=torch.int64)
    args = torch.tensor(0), torch.tensor(1), torch.tensor(2**63 - 1), out
    with cpu_render_target():
        source = cpu_bind(write, args).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_interleaved")
        )
    # The native type checker cannot compare an Int64 load to this literal.
    assert f"< {2**63}" not in source
    path = tmp_path / "wide_sibling.py"
    path.write_text(source)
    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        load_generated_module(path).write(*args, _launcher=interpret_triton_kernel)
    assert out.tolist() == [2**63 - 1, -1]


@skipUnlessBackends(["cute"])
def test_device_grid_checks_the_signed_count_before_scheduling():
    out = torch.zeros(8, dtype=torch.int64)
    with cpu_render_target():
        source = cpu_bind(
            _persistent_tensor_grid, (out, torch.tensor(1), torch.tensor(6), 2)
        ).to_code(helion.Config(block_sizes=[], pid_type="persistent_interleaved"))
    fn = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    loop = next(n for n in fn.body if isinstance(n, ast.For))
    preamble = compile(
        ast.Module(fn.body[: fn.body.index(loop)], []), "<grid guard>", "exec"
    )

    def trap(*args, **kwargs):
        raise OverflowError("device grid overflow")

    scope = {
        "cutlass": SimpleNamespace(Int32=np.int32, Int64=np.int64, Uint64=np.uint64),
        "_cute_inline_asm_elementwise": trap,
    }
    with np.errstate(over="ignore"):
        for lo, hi, total in (
            (0, 2**32, 2**31),
            (6, 1, 0),
            (-(2**63), 2**63 - 2, 2**63 - 1),
        ):
            scope.update(lo=[np.int64(lo)], hi=[np.int64(hi)])
            exec(preamble, scope)
            assert int(scope["total_pids"]) == total
        scope.update(lo=[np.int64(-(2**63))], hi=[np.int64(2**63 - 1)])
        with pytest.raises(OverflowError, match="device grid overflow"):
            exec(preamble, scope)


@skipUnlessBackends(["cute"])
def test_descending_device_grid_skips_overflow_for_an_empty_sibling():
    @helion.kernel(backend="cute", static_shapes=False)
    def reverse(out, stop, rows):
        for i, j in hl.grid([0, 0], [stop, rows], [-1, 1]):
            out[(i + j) % 8] = i

    args = (torch.zeros(8, dtype=torch.int64), torch.tensor(-3), torch.tensor(2))
    with cpu_render_target():
        source = cpu_bind(reverse, args).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_interleaved")
        )
    fn = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    guard = next(
        n for n in fn.body if isinstance(n, ast.If) and "trap;" in ast.unparse(n)
    )
    test = compile(ast.Expression(guard.test), "<grid overflow>", "eval")
    scope = {
        "stop": [np.int64(-(2**63))],
        "cutlass": SimpleNamespace(Int64=np.int64, Uint64=np.uint64),
    }
    with np.errstate(over="ignore"):
        for rows in (-1, 0, 1):
            scope["rows"] = [np.int64(rows)]
            assert bool(eval(test, scope)) == (rows > 0)


@skipUnlessBackends(["cute"])
def test_cartesian_overflow_guard_uses_the_dynamic_sibling_direction():
    @helion.kernel(backend="cute", static_shapes=False)
    def write(a, b, c, step, out):
        for i, j in hl.grid([a, b], [c, -1], [1, step]):
            out[(i + j) % 8] = 1

    args = (
        torch.tensor(0),
        torch.tensor(0, dtype=torch.uint8),
        torch.tensor(1),
        torch.tensor(-1, dtype=torch.int32),
        torch.zeros(8),
    )
    with cpu_render_target():
        source = cpu_bind(write, args).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_interleaved")
        )
    # Evaluate the emitted guard, including CuTe's conditional expression
    # for the sibling, without scheduling the intentional overflow case.
    guard = next(
        n.test
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.If)
        and {"a", "c", "step"}
        <= {t.id for t in ast.walk(n.test) if isinstance(t, ast.Name)}
    )
    test = compile(ast.Expression(guard), "<Cartesian overflow>", "eval")
    scope = {
        "b": [np.uint8(0)],
        "cutlass": SimpleNamespace(Int64=np.int64, Uint64=np.uint64),
    }
    with np.errstate(over="ignore"):
        for a, c in ((0, 1), (-(2**63), 2**63 - 1)):
            for step in (-1, 1):
                scope.update(a=[np.int64(a)], c=[np.int64(c)], step=[np.int32(step)])
                assert bool(eval(test, scope)) == (c - a >= 2**63 and step < 0)


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("pid_type", ["persistent_blocked", "persistent_interleaved"])
def test_persistent_worker_partition_near_the_signed_limit(pid_type):
    out = torch.zeros(8, dtype=torch.int64)
    args = (out, torch.tensor(1), torch.tensor(6), 2)
    with cpu_render_target():
        source = cpu_bind(_persistent_tensor_grid, args).to_code(
            helion.Config(block_sizes=[], pid_type=pid_type)
        )
    fn = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    loop = next(n for n in fn.body if isinstance(n, ast.For))
    assert isinstance(loop.iter, ast.Call)
    preamble = compile(
        ast.Module(fn.body[: fn.body.index(loop)], []), "<grid partition>", "exec"
    )
    bounds = [
        compile(ast.Expression(n), "<worker range>", "eval") for n in loop.iter.args
    ]
    assert isinstance(loop.target, ast.Name)
    # The CuTe front-end may lower a wide range to an iteration count.
    # Replay its actual induction prefix to recover the logical program ID.
    prefix = []
    if loop.target.id != "virtual_pid":
        for stmt in loop.body:
            assert isinstance(stmt, ast.Assign)
            prefix.append(stmt)
            if any(
                isinstance(target, ast.Name) and target.id == "virtual_pid"
                for target in stmt.targets
            ):
                break
        else:
            raise AssertionError("the scheduling loop did not bind virtual_pid")
    induction = compile(ast.Module(prefix, []), "<virtual PID>", "exec")
    # Three physical workers make the last signed update wrap on the old
    # interleaved schedule, and overflow the old (total + workers - 1) on
    # the blocked schedule. Replay just the two endpoints of each worker.
    for total in (2**31, 2**63 - 1):
        for worker in range(3):
            scope = {
                "lo": [np.int64(-(2**63))],
                "hi": [np.int64(-(2**63) + 2 * total)],
                "_NUM_SM": 3,
                "cutlass": SimpleNamespace(
                    Int32=np.int32, Int64=np.int64, Uint64=np.uint64
                ),
                "cute": SimpleNamespace(
                    arch=SimpleNamespace(
                        block_idx=lambda worker=worker: (np.int32(worker), 0, 0)
                    )
                ),
            }
            with np.errstate(over="ignore"):
                exec(preamble, scope)
                endpoints = [int(eval(n, scope)) for n in bounds]
                r = range(*endpoints)
                assert r and r[-1] + r.step <= 2**63 - 1
                logical = []
                for iteration in (r[0], r[-1]):
                    scope[loop.target.id] = np.int64(iteration)
                    exec(induction, scope)
                    logical.append(int(scope["virtual_pid"]))
                if pid_type == "persistent_blocked":
                    width = -(-total // 3)
                    assert logical == [
                        worker * width,
                        min((worker + 1) * width, total) - 1,
                    ]
                else:
                    assert logical == [worker, worker + ((total - 1 - worker) // 3) * 3]


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("group", [1, 2])
def test_persistent_cartesian_product_and_pid_decode_use_wide_counts(group, tmp_path):
    @helion.kernel(backend="triton", static_shapes=False)
    def write(n, m, k, out):
        for i, j, h in hl.grid([1, 1, 1], [n, m, k]):
            out[(i + j + h) % 8] = i

    out = torch.zeros(8)
    with cpu_render_target():
        source = cpu_bind(write, (5, 7, 9, out)).to_code(
            helion.Config(
                block_sizes=[], pid_type="persistent_blocked", l2_groupings=[group]
            )
        )
    count = _persistent_count(source)
    scope = {n: np.int32(65536) for n in count.co_names if n.startswith("grid_length")}
    scope.update(
        tl=SimpleNamespace(cast=lambda x, dtype: dtype(x), int64=np.int64),
        virtual_pid=np.int64(2**32),
    )
    with np.errstate(over="raise", divide="raise"):
        assert eval(count, scope) == 2**48
        loop = next(
            node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.For)
        )
        for stmt in loop.body:
            exec(compile(ast.Module([stmt], []), "<PID decode>", "exec"), scope)
            if "pid_2" in scope:
                break
        assert [scope[f"pid_{i}"] for i in range(3)] == [0, 0, 1]
    path = tmp_path / "host_product.py"
    path.write_text(source)
    run = load_generated_module(path).write
    with patch("helion.runtime.get_num_sm", return_value=3):
        with pytest.raises(OverflowError, match="root grid count"):
            run(
                2**32 + 1,
                2**32 + 1,
                2,
                out,
                _launcher=lambda *args, **kwargs: pytest.fail("oversized launch"),
            )
        run(2**32 + 1, 2**32 + 1, 1, out, _launcher=lambda *args, **kwargs: None)


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_grouped_xyz_flattens_physical_coordinates_in_signed_int64(ndim):
    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def write_2d(out):
        for i, j in hl.grid([65535, 65535]):
            out[(i + j) % 8] = i - j

    @helion.kernel(backend=_get_backend(), static_shapes=True)
    def write_3d(out):
        for i, j, k in hl.grid([65535, 65535, 2]):
            out[(i + j + k) % 8] = i - j + k

    write = write_2d if ndim == 2 else write_3d
    with cpu_render_target():
        source = cpu_bind(write, (torch.zeros(8),)).to_code(
            helion.Config(block_sizes=[], pid_type="xyz", l2_groupings=[8])
        )
    fn = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    x, y, z = physical = (np.int32(0), np.int32(32769), np.int32(1))
    scope = {
        "tl": SimpleNamespace(
            program_id=physical.__getitem__,
            cast=lambda x, dtype: dtype(x),
            int64=np.int64,
        ),
        "cutlass": SimpleNamespace(Int32=np.int32, Int64=np.int64),
        "cute": SimpleNamespace(arch=SimpleNamespace(block_idx=lambda: physical)),
    }
    # Replay only this physical block, using the types actually emitted.
    with np.errstate(over="raise"):
        for stmt in fn.body:
            exec(compile(ast.Module([stmt], []), "<grouped XYZ>", "exec"), scope)
            if f"pid_{ndim - 1}" in scope:
                break
    if ndim == 3:
        # The folded divisor would otherwise be a UInt32 literal in Triton.
        assert isinstance(scope["inner_2d_size"], np.int64)
        assert scope["pid_2"] == z
    flat = int(x) + int(y) * 65535
    group, lane = divmod(flat, 8 * 65535)
    assert flat == 2**31 + 32767
    assert (scope["pid_0"], scope["pid_1"]) == (group * 8 + lane % 8, lane // 8)


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("static", [False, True])
def test_short_l2_group_in_a_flat_launch_uses_only_live_rows(static):
    @helion.kernel(backend=_get_backend(), static_shapes=static)
    def write(shape, out):
        for i, j in hl.grid([2, shape.size(0)]):
            out[i] = j

    n = 2**29
    with cpu_render_target():
        source = cpu_bind(write, (torch.empty(1).expand(n), torch.zeros(2))).to_code(
            helion.Config(block_sizes=[], pid_type="flat", l2_groupings=[8])
        )
    fn = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    # The full launch fits Int32 (2*N), but counting eight rows in its only
    # two-row group would wrap the divisor to zero before the PID is decoded.
    for pid in (np.int32(0), np.int32(2 * n - 1)):
        scope = {
            "shape_size_0": np.int32(n),
            "tl": SimpleNamespace(program_id=lambda dim, pid=pid: pid),
            "cutlass": SimpleNamespace(Int32=np.int32, Int64=np.int64),
            "cute": SimpleNamespace(
                arch=SimpleNamespace(block_idx=lambda pid=pid: (pid, 0, 0))
            ),
        }
        with np.errstate(over="raise", divide="raise"):
            for stmt in fn.body:
                assert isinstance(stmt, ast.Assign)
                if isinstance(stmt.value, ast.Constant):
                    scope[ast.unparse(stmt.targets[0])] = np.int32(stmt.value.value)
                else:
                    exec(compile(ast.Module([stmt], []), "<flat PID>", "exec"), scope)
                if "pid_1" in scope:
                    break
        assert (scope["pid_0"], scope["pid_1"]) == (int(pid) % 2, int(pid) // 2)


@skipUnlessBackends(["cute"])
def test_device_cartesian_product_checks_before_it_wraps():
    @helion.kernel(backend="cute", static_shapes=False)
    def write(lo, hi, out):
        for i, j in hl.grid([0, 0], [lo, hi]):
            out[(i + j) % 8] = i

    with cpu_render_target():
        source = cpu_bind(
            write, (torch.tensor(3), torch.tensor(4), torch.zeros(8))
        ).to_code(helion.Config(block_sizes=[], pid_type="persistent_interleaved"))
    fn = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    stmts = fn.body[: next(i for i, n in enumerate(fn.body) if isinstance(n, ast.For))]
    preamble = compile(ast.Module(stmts, []), "<product guard>", "exec")

    def trap(*args, **kwargs):
        raise OverflowError("grid product")

    scope = {
        "cutlass": SimpleNamespace(Int32=np.int32, Int64=np.int64, Uint64=np.uint64),
        "_cute_inline_asm_elementwise": trap,
    }
    with np.errstate(over="raise", divide="raise"):
        for x, y in [(65536, 65536), (2**63 - 1, 1), (2**63 - 1, 0)]:
            scope.update(lo=[np.int64(x)], hi=[np.int64(y)])
            exec(preamble, scope)
            assert scope["total_pids"] == x * y
        scope.update(lo=[np.int64(2**32)], hi=[np.int64(2**32)])
        with pytest.raises(OverflowError, match="grid product"):
            exec(preamble, scope)


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    "index_dtype,bound_dtype,width",
    [
        (torch.int8, torch.int8, 4),
        (torch.int64, torch.int8, 4),
        (torch.int64, torch.int64, 1),
        (torch.int64, torch.int64, 4),
    ],
)
def test_observed_root_tile_count_uses_the_full_signed_interval(
    tmp_path, index_dtype, bound_dtype, width
):
    @helion.kernel(backend="triton", static_shapes=True, index_dtype=index_dtype)
    def write(lo, hi, out, block: hl.constexpr):
        for tile in hl.tile(lo, hi, block_size=block):
            out[1] = tile.count
            out[2] = tile.count - 34 < 0

    # The largest legal root extent yields INT64_MAX tiles at width one;
    # at width four, its rounded-up numerator overflows. Sample one tile.
    sample = bound_dtype == torch.int64
    lo, hi = (-(2**63), -1) if sample else (-64, 65)
    out = torch.full((4,), -73, dtype=torch.int64)
    args = (
        torch.tensor(lo, dtype=bound_dtype),
        torch.tensor(hi, dtype=bound_dtype),
        out,
        width,
    )
    with cpu_render_target():
        source = cpu_bind(write, args).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    if sample:
        tree = ast.parse(source)
        (loop,) = (n for n in ast.walk(tree) if isinstance(n, ast.For))
        loop.body.append(ast.Break())
        source = ast.unparse(tree)
    path = tmp_path / "count.py"
    path.write_text(source)
    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        load_generated_module(path).write(*args, _launcher=interpret_triton_kernel)
    expected = -(-(hi - lo) // width)
    assert out.tolist() == [-73, expected, int(expected < 34), -73]


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("pid_type", ["flat", "xyz"])
def test_root_count_uses_each_logical_axis(tmp_path, pid_type):
    @helion.kernel(backend="triton", static_shapes=False)
    def write(lo, hi, table, out):
        for m, n in hl.tile([lo, 0], [hi, out.size(1)], block_size=[4, 2]):
            out[m, n] = m.count * 10 + table[n.count]

    table, out = torch.arange(12), torch.full((10, 5), -73)
    with cpu_render_target():
        source = cpu_bind(write, (1, 10, table, out)).to_code(
            helion.Config(block_sizes=[], pid_type=pid_type)
        )
    path = tmp_path / "axes.py"
    path.write_text(source)
    run = load_generated_module(path).write
    for lo, hi in [(1, 10), (3, 7)]:
        out.fill_(-73)
        run(lo, hi, table, out, _launcher=interpret_triton_kernel)
        expected = torch.full_like(out, -73)
        expected[lo:hi] = len(range(lo, hi, 4)) * 10 + len(range(0, out.size(1), 2))
        torch.testing.assert_close(out, expected)


@skipUnlessBackends(["triton"])
def test_l2_grouped_root_count_uses_the_logical_axis(tmp_path):
    @helion.kernel(backend="triton", static_shapes=True, index_dtype=torch.int8)
    def write(lo, hi, table, out):
        for m, n in hl.tile([lo, 0], [hi, 4], block_size=[4, 2]):
            if m.begin == -64 and n.begin == 0:
                out[0] = m.count
                out[1] = table[(m.count + 64) // 32] + n.count

    lo, hi = (torch.tensor(x, dtype=torch.int8) for x in (-64, 65))
    table, out = torch.arange(10, 14), torch.full((2,), -73)
    with cpu_render_target():
        source = cpu_bind(write, (lo, hi, table, out)).to_code(
            helion.Config(
                block_sizes=[], pid_type="persistent_blocked", l2_groupings=[2]
            )
        )
    path = tmp_path / "grouped_count.py"
    path.write_text(source)
    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        load_generated_module(path).write(
            lo, hi, table, out, _launcher=interpret_triton_kernel
        )
    assert out.tolist() == [33, 13 + 2]


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("threads", [4, 1])
def test_single_flattened_root_reports_its_full_count(threads):
    @helion.kernel(backend="cute", static_shapes=False, index_dtype=torch.int64)
    def write(n, table, counts, lookups):
        for tile in hl.tile(n):
            counts[tile.index & 3] = tile.count
            lookups[tile.index & 3] = table[tile.count // (2**61) + 1]

    table, counts = torch.arange(10, 14), torch.full((4,), -73)
    lookups = torch.full_like(counts, -73)
    with cpu_render_target():
        source = cpu_bind(write, (9, table, counts, lookups)).to_code(
            helion.Config(
                block_sizes=[4], num_threads=[threads], pid_type="persistent_blocked"
            )
        )
    # Sample one virtual tile of the real persistent program, including its
    # count and stores, without traversing the full Int64 input domain.
    tree = ast.parse(source)
    (device,) = (
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    (loop,) = (stmt for stmt in device.body if isinstance(stmt, ast.For))
    loop.body.append(ast.Break())
    source = ast.unparse(tree)
    for n in (9, 2**63 - 1):
        for t in range(threads):
            simulate_independent_fragment(
                source,
                {
                    "n": np.int64(n),
                    "grid_extent": np.int64(n),
                    "table": table,
                    "_NUM_SM": 1,
                },
                {"counts": counts, "lookups": lookups},
                1,
                thread=(t, 0, 0),
                int32=np.int32,
                int64=np.int64,
            )
        count = len(range(0, n, 4))
        assert counts.tolist() == [count] * 4
        assert lookups.tolist() == [table[count // (2**61) + 1].item()] * 4


@skipUnlessBackends(["triton"])
def test_root_count_samples_tensor_bounds_before_the_loop(tmp_path):
    @helion.kernel(backend="triton", static_shapes=True)
    def write(lo, hi, out):
        for t in hl.tile(lo, hi, block_size=4):
            if t.begin == 0:
                hi[()] = 4
            out[t.begin // 4] = t.count

    lo, hi, out = torch.tensor(0), torch.tensor(9), torch.full((4,), -73)
    with cpu_render_target():
        source = cpu_bind(write, (lo, hi, out)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    path = tmp_path / "count_at_entry.py"
    path.write_text(source)
    # One persistent worker reads the bound for all three of its tiles.
    # With two workers, this store could race the other worker's first read.
    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        load_generated_module(path).write(
            lo, hi, out, _launcher=interpret_triton_kernel
        )
    assert hi.item() == 4
    assert out.tolist() == [3, 3, 3, -73]


@skipUnlessBackends(["cute", "triton"])
def test_device_tile_count_preserves_the_last_partial_tile_at_signed_max():
    backend = _get_backend()

    @helion.kernel(backend=backend, static_shapes=False)
    def write(lo, hi, out):
        for tile in hl.tile(lo, hi, block_size=4):
            out[tile.index % 8] = tile.index

    with cpu_render_target():
        source = cpu_bind(
            write, (torch.tensor(0), torch.tensor(7), torch.zeros(8, dtype=torch.int64))
        ).to_code(helion.Config(block_sizes=[], pid_type="persistent_blocked"))
    expr = _persistent_count(source)
    scope = {
        "cutlass": SimpleNamespace(Int64=np.int64, Uint64=np.uint64),
        "tl": SimpleNamespace(
            int64=np.int64,
            uint64=np.uint64,
            cast=lambda x, dtype: dtype(x),
            load=operator.itemgetter(0),
        ),
        "_BLOCK_SIZE_0": 4,
    }
    with np.errstate(over="raise"):
        for n in (0, 4, 7, 2**63 - 1):
            scope.update(lo=[np.int64(0)], hi=[np.int64(n)])
            assert eval(expr, scope) == -(-n // 4)

    @helion.kernel(backend=backend, static_shapes=False)
    def from_shape(out):
        for tile in hl.tile(out.size(0), block_size=4):
            out[tile] = 1

    with cpu_render_target():
        source = cpu_bind(from_shape, (torch.zeros(8),)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    expr = _persistent_count(source)
    size_name = next(n for n in expr.co_names if "size_0" in n)
    with np.errstate(over="raise"):
        for dtype in (np.int32, np.int64):
            max_extent = int(np.iinfo(dtype).max)
            scope[size_name] = dtype(max_extent)
            assert eval(expr, scope) == -(-max_extent // 4)


@skipUnlessBackends(["cute"])
def test_descending_grid_widens_int32_minimum_before_counting():
    @helion.kernel(backend="cute", static_shapes=False)
    def write(end, out):
        for i in hl.grid(0, end, -1):
            out[i % 8] = i

    with cpu_render_target():
        source = cpu_bind(
            write, (torch.tensor(-3, dtype=torch.int32), torch.zeros(8))
        ).to_code(helion.Config(block_sizes=[], pid_type="persistent_interleaved"))
    scope = {"end": [np.int32(-(2**31))], "cutlass": SimpleNamespace(Int64=np.int64)}
    with np.errstate(over="raise"):
        assert eval(_persistent_count(source), scope) == 2**31


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("pid_type", ["flat", "persistent_blocked"])
def test_root_sum_checked_before_dispatch(tmp_path, pid_type):
    @helion.kernel(backend="triton", static_shapes=False)
    def write(n, m, out, other):
        for i in hl.grid(1, n):
            out[i % 8] = i
        for j in hl.grid(1, m):
            other[j % 8] = j

    args = torch.zeros(8), torch.zeros(8)
    with cpu_render_target():
        source = cpu_bind(write, (4, 5, *args)).to_code(
            helion.Config(block_sizes=[], pid_type=pid_type)
        )
    path = tmp_path / "root_sum.py"
    path.write_text(source)
    run = load_generated_module(path).write
    with patch("helion.runtime.get_num_sm", return_value=3):
        with pytest.raises(OverflowError, match="root grid count"):
            run(
                2**62 + 1,
                2**62 + 1,
                *args,
                _launcher=lambda *args, **kwargs: pytest.fail("oversized launch"),
            )
        run(2**62 + 1, 2**62, *args, _launcher=lambda *args, **kwargs: None)


@skipUnlessBackends(["triton"])
def test_loaded_tile_extent_controls_coordinate_and_count_width(tmp_path):
    @helion.kernel(backend="triton", static_shapes=False)
    def write(end, out, width: hl.constexpr):
        for tile in hl.tile(end, block_size=width):
            out[tile.index % 8] = tile.index

    out = torch.full((8,), -9, dtype=torch.int64)
    with cpu_render_target():
        wide = cpu_bind(write, (torch.tensor(7), out, 4)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
        host = cpu_bind(write, (7, out, 4)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
        narrow = cpu_bind(write, (torch.tensor(7, dtype=torch.int8), out, 128)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    scope = {
        "tl": SimpleNamespace(
            cast=lambda v, dtype: torch.as_tensor(v).to(dtype),
            int64=torch.int64,
            int32=torch.int32,
            arange=torch.arange,
            load=lambda x: x,
        ),
        "virtual_pid": torch.tensor(2**29),
        "end": torch.tensor(2**31 + 1),
        "_BLOCK_SIZE_0": 4,
    }
    for source in (wide, host):
        scope.pop("mask_0", None)
        loop = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.For))
        for stmt in loop.body:
            exec(compile(ast.Module([stmt], []), "<last tile>", "exec"), scope)
            if "mask_0" in scope:
                break
        assert scope["mask_0"].tolist() == [True, False, False, False]
        assert int(scope["indices_0"][0]) == 2**31
    path = tmp_path / "narrow_extent.py"
    path.write_text(narrow)
    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        load_generated_module(path).write(
            torch.tensor(7, dtype=torch.int8),
            out,
            128,
            _launcher=interpret_triton_kernel,
        )
    assert out.tolist() == [0, 1, 2, 3, 4, 5, 6, -9]


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("static_shapes", [True, False])
def test_automatic_index_width_covers_strided_views(static_shapes: bool) -> None:
    @helion.kernel(static_shapes=static_shapes, index_dtype=None)
    def add_one(x, out):
        for row, col in hl.tile(x.size()):
            out[row, col] = x[row, col] + 1

    # The first view ends at exactly INT32_MAX. Raising its row stride by
    # one takes the sum past it even though both products still fit.
    meta = torch.device("meta")
    out = torch.empty((5, 64), device=meta)
    stride = 2**29 - 16
    near = torch.empty_strided(out.shape, (stride, 1), device=meta)
    far = torch.empty_strided(out.shape, (stride + 1, 1), device=meta)
    with cpu_render_target():
        narrow = add_one.bind((near, out))
        wide = add_one.bind((far, out))
        assert narrow.env.index_dtype == torch.int32
        assert wide.env.index_dtype == torch.int64
        assert add_one.bind((near, out)) is narrow
        assert add_one.bind((far, out)) is wide
        # The view's data pointer already includes its storage offset.
        shifted = torch.empty(2**32, device=meta).as_strided(
            out.shape, near.stride(), storage_offset=2**31
        )
        rebased = add_one.bind((shifted, out))
        assert rebased.env.index_dtype == torch.int32
        if not static_shapes:
            key = add_one._specialization_key
            assert key(near) == key(shifted)
            assert key(near) != key(far)
        rebased.to_code(helion.Config(block_sizes=[4, 32]))
        code = wide.to_code(
            helion.Config(block_sizes=[4, 32]), output_origin_lines=False
        )
    if _get_backend() == "cute":
        assert "cutlass.Int64(indices_0) * cutlass.Int64(x.layout.stride[0])" in code
    else:
        assert (
            "indices_0 = (offset_0 + tl.arange(0, _BLOCK_SIZE_0)).to(tl.int64)" in code
        )


@skipUnlessBackends(["triton"])
def test_empty_input_can_supply_a_wide_nonempty_tile_axis():
    from helion.runtime.kernel import _tensor_key

    @helion.kernel(backend="triton", static_shapes=False)
    def write(x, out):
        for tile in hl.tile(x.size(0), block_size=4):
            out[tile.index % 8] = tile.index

    out = torch.zeros(8, dtype=torch.int64)
    empty = torch.empty(1, 0)
    small, wide = empty.expand(7, 0), empty.expand(2**31 + 1, 0)
    with cpu_render_target():
        assert write._specialization_key(small) != write._specialization_key(wide)
        assert _tensor_key(write, wide) == write._specialization_key(wide)
        source = cpu_bind(write, (wide, out)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
        for dtype in (torch.int16, torch.int32, torch.uint32):
            forced = helion.kernel(
                backend="triton",
                index_dtype=dtype,
                static_shapes=False,
                config=helion.Config(block_sizes=[], pid_type="persistent_blocked"),
            )(write.fn)
            first = forced.bind((small, out))
            assert forced.bind((small, out)) is first
            too_wide = empty.expand(torch.iinfo(dtype).max + 2, 0)
            wide_bound = forced.bind((too_wide, out))
            assert wide_bound is not first
            assert wide_bound.env.index_dtype == dtype
            assert wide_bound.env.wide_empty_grid
            assert forced.bind((too_wide, out)) is wide_bound
            nonempty = torch.empty(1, 1).expand(torch.iinfo(dtype).max + 2, 1)
            with pytest.raises(helion.exc.InputTensorNumelExceedsIndexType):
                forced.bind((nonempty, out))
    loop = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.For))
    scope = {
        "tl": SimpleNamespace(int64=torch.int64, arange=torch.arange),
        "virtual_pid": torch.tensor(2**29),
        "_BLOCK_SIZE_0": 4,
        "x_size_0": 2**31 + 1,
    }
    for stmt in loop.body:
        exec(compile(ast.Module([stmt], []), "<last empty-source tile>", "exec"), scope)
        if "mask_0" in scope:
            break
    assert scope["mask_0"].tolist() == [True, False, False, False]
    assert int(scope["indices_0"][0]) == 2**31


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("pid_type", ["flat", "persistent_blocked"])
@pytest.mark.parametrize("static", [False, True])
def test_narrow_storage_indices_do_not_narrow_empty_tensor_grid(
    pid_type, static, tmp_path
):
    def write(x, out):
        for t in hl.tile(x.size(0), block_size=1):
            if t.begin == 65536:
                out[0] = t.begin

    config = helion.Config(block_sizes=[], pid_type=pid_type)
    empty = torch.empty(1, 0)
    wide = empty.expand(65537, 0)
    out = torch.empty(1, dtype=torch.int64)
    sources = []
    for warm in (False, True):
        kernel = helion.kernel(
            backend="triton",
            index_dtype=torch.int16,
            static_shapes=static,
            config=config,
        )(write)
        with cpu_render_target():
            if warm:
                kernel.bind((empty.expand(7, 0), out))
            bound = kernel.bind((wide, out))
            assert kernel.bind((wide, out)) is bound
            sources.append(bound.to_code(config))
    # The same compiled program must work for a direct wide binding and one
    # populated after the narrow entry, including its actual scheduler.
    assert sources[0] == sources[1]
    path = tmp_path / "last_pid.py"
    path.write_text(sources[0])
    worker = 65536 if pid_type == "flat" else 65536 // -(-65537 // 152)
    out.fill_(-1)
    with patch.object(helion.runtime, "get_num_sm", return_value=152):
        load_generated_module(path).write(
            wide, out, _launcher=partial(interpret_triton_kernel, physical_pid=worker)
        )
    assert out.item() == 65536


@skipUnlessBackends(["triton"])
def test_narrow_storage_indices_keep_loaded_int32_tile_mask(tmp_path):
    @helion.kernel(backend="triton", index_dtype=torch.int16, static_shapes=False)
    def write(end, out):
        for tile in hl.tile(end, block_size=4):
            if tile.begin == 32768:
                out[tile.index & 3] = 1

    end = torch.tensor(32769, dtype=torch.int32)
    out = torch.zeros(4, dtype=torch.int32)
    with cpu_render_target():
        src = cpu_bind(write, (end, out)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_interleaved")
        )
    path = tmp_path / "loaded_stop.py"
    path.write_text(src)
    with patch.object(helion.runtime, "get_num_sm", return_value=152):
        load_generated_module(path).write(
            end,
            out,
            _launcher=partial(interpret_triton_kernel, physical_pid=8192 % 152),
        )
    assert out.bool().tolist() == [True, False, False, False]


@skipUnlessBackends(["triton", "cute"])
def test_narrow_loaded_stop_masks_padded_physical_lanes(tmp_path):
    backend = _get_backend()

    @helion.kernel(backend=backend, index_dtype=torch.int8, static_shapes=True)
    def write(end, out):
        for tile in hl.tile(end, block_size=256):
            out[tile.index & 1] = 1

    end = torch.tensor(1, dtype=torch.int8)
    out = torch.zeros(2, dtype=torch.int32)
    with cpu_render_target():
        source = cpu_bind(write, (end, out)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_interleaved")
        )
    if matchesBackends(["triton"]):
        path = tmp_path / "padded_lanes.py"
        path.write_text(source)
        with patch.object(helion.runtime, "get_num_sm", return_value=1):
            load_generated_module(path).write(
                end, out, _launcher=interpret_triton_kernel
            )
    else:
        # Lane 129 would wrap to -127 and write element 1 under an Int8 mask.
        for lane in (0, 1, 129):
            simulate_independent_fragment(
                source,
                {"end": [np.int8(1)], "_NUM_SM": 1},
                {"out": out},
                1,
                thread=(np.int32(lane), 0, 0),
                int32=np.int32,
                int64=np.int64,
            )
    assert out.tolist() == [1, 0]


@skipUnlessBackends(["triton", "cute"])
def test_unsigned_storage_index_keeps_flat_pid_division_signed(tmp_path):
    backend = _get_backend()

    @helion.kernel(backend=backend, index_dtype=torch.uint32, static_shapes=True)
    def write(out):
        for i, j in hl.grid([3, 4]):
            out[i * 4 + j] = i * 4 + j

    out = torch.full((12,), -1, dtype=torch.int32)
    with cpu_render_target():
        source = cpu_bind(write, (out,)).to_code(
            helion.Config(block_sizes=[], pid_type="flat")
        )
    if matchesBackends(["triton"]):
        path = tmp_path / "unsigned_storage.py"
        path.write_text(source)
        load_generated_module(path).write(out, _launcher=interpret_triton_kernel)
    else:
        simulate_independent_fragment(source, {}, {"out": out}, 12, int32=np.int32)
    assert out.tolist() == list(range(12))


@skipUnlessBackends(["triton"])
def test_unsigned_tile_end_widens_the_unwrapped_origin(tmp_path):
    @helion.kernel(backend="triton", index_dtype=torch.uint32, static_shapes=True)
    def write(out):
        for tile in hl.tile(2**31 + 1, block_size=4):
            out[tile.index & 3] = tile.end

    out = torch.full((4,), -1, dtype=torch.int64)
    with cpu_render_target():
        source = cpu_bind(write, (out,)).to_code(helion.Config(block_sizes=[]))
    path = tmp_path / "unsigned_tile_end.py"
    path.write_text(source)
    load_generated_module(path).write(
        out, _launcher=partial(interpret_triton_kernel, physical_pid=2**29)
    )
    assert out.tolist() == [2**31 + 1, -1, -1, -1]


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("n", [2**31, 2**31 + 1])
def test_single_static_pid_divisor_is_signed(n):
    @helion.kernel(backend="triton", static_shapes=True)
    def write(n: hl.constexpr, out):
        for i, j in hl.grid([n, 2]):
            out[(i + j) % 8] = j - i

    with cpu_render_target():
        src = cpu_bind(write, (n, torch.zeros(8))).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    fn = next(
        x
        for x in ast.parse(src).body
        if isinstance(x, ast.FunctionDef) and x.name.startswith("_helion_")
    )
    loop = next(x for x in fn.body if isinstance(x, ast.For))
    scope = {
        "virtual_pid": np.int64(n + 1),
        "tl": SimpleNamespace(cast=lambda v, t: t(v), int64=np.int64),
    }
    for stmt in loop.body:
        exec(compile(ast.Module([stmt], []), "<signed PID divisor>", "exec"), scope)
        if "pid_1" in scope:
            break
    assert isinstance(scope["num_blocks_0"], np.int64)
    assert (scope["pid_0"], scope["pid_1"]) == (1, 1)


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("step_on_empty", [False, True])
def test_empty_root_checks_a_device_step_before_folding(tmp_path, step_on_empty):
    from triton.runtime.errors import InterpreterError

    @helion.kernel(backend="triton", static_shapes=False)
    def write(n, step, out, on_empty: hl.constexpr):
        steps = [1, step] if on_empty else [step, 1]
        for i, j in hl.grid([0, 0], [n, 0], steps):
            out[(i + j) % 8] = i

    out = torch.full((8,), -1)
    with cpu_render_target():
        source = cpu_bind(write, (8, torch.tensor(2), out, step_on_empty)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    path = tmp_path / "empty_device_step.py"
    path.write_text(source)
    module = load_generated_module(path)
    with (
        patch.object(helion.runtime, "get_num_sm", return_value=1),
        patch.object(
            module.helion_triton_helpers,
            "device_error",
            side_effect=RuntimeError("zero device stride"),
        ) as fail,
    ):
        module.write(
            2**63,
            torch.tensor(1),
            out,
            step_on_empty,
            _launcher=interpret_triton_kernel,
        )
        assert out.tolist() == [-1] * 8
        with pytest.raises(InterpreterError, match="zero device stride"):
            module.write(
                2**63,
                torch.tensor(0),
                out,
                step_on_empty,
                _launcher=interpret_triton_kernel,
            )
        fail.assert_called_once_with("range() arg 3 must not be zero")


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("dtype", [torch.int64, torch.uint8])
def test_grid_checks_host_endpoints_with_a_device_stride(tmp_path, dtype):
    from triton.runtime.errors import InterpreterError

    @helion.kernel(backend="triton", static_shapes=False)
    def write(n, a, b, step, out):
        for i, j in hl.grid([-1, a], [n, b], [1, step]):
            out[(i + j) % 8] = 1

    out = torch.full((8,), -1)
    with cpu_render_target():
        source = cpu_bind(write, (9, 2, 5, torch.tensor(1, dtype=dtype), out)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    path = tmp_path / "dynamic_empty_sibling.py"
    path.write_text(source)
    module = load_generated_module(path)
    with (
        patch.object(helion.runtime, "get_num_sm", return_value=1),
        patch.object(
            module.helion_triton_helpers,
            "device_error",
            side_effect=RuntimeError("zero device stride"),
        ),
    ):
        # Equal endpoints are empty for both signs. Unsigned device strides
        # also prove that a reversed range is empty, without a scalar readback.
        empty = [(7, 7, 1), (7, 7, -1)] if dtype.is_signed else [(7, 7, 1), (9, 7, 1)]
        for a, b, step in empty:
            module.write(
                2**63 - 1,
                a,
                b,
                torch.tensor(step, dtype=dtype),
                out,
                _launcher=interpret_triton_kernel,
            )
        assert out.tolist() == [-1] * 8
        with pytest.raises(InterpreterError, match="zero device stride"):
            module.write(
                2**63 - 1,
                7,
                7,
                torch.tensor(0, dtype=dtype),
                out,
                _launcher=interpret_triton_kernel,
            )
        # A forward range with a positive stride still cannot excuse overflow.
        with pytest.raises(OverflowError, match="root grid axis length"):
            module.write(
                2**63 - 1,
                7,
                9,
                torch.tensor(1, dtype=dtype),
                out,
                _launcher=lambda *args, **kwargs: pytest.fail("unexpected launch"),
            )


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    ("tiles", "workers", "active"), [(2**31 - 257, 128, 128), (2049, 2048, 1025)]
)
def test_static_xcd_active_workers_use_safe_ceiling_division(tiles, workers, active):
    @helion.kernel(backend="triton", static_shapes=True)
    def write(out, count: hl.constexpr):
        for i in hl.grid(count):
            out[i % 8] = i

    with (
        cpu_render_target(),
        patch("helion._compat.supports_amd_cdna_tunables", return_value=True),
    ):
        bound = cpu_bind(write, (torch.zeros(8), tiles))
        bound.config_spec.num_xcd = 8
        source = bound.to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked", xcd_remap=True)
        )
    fn = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    scope = {
        "tl": SimpleNamespace(maximum=max, cdiv=lambda a, b: (a + b - 1) // b),
        "_NUM_SM": np.int32(workers),
    }
    with np.errstate(over="raise"):
        for stmt in fn.body:
            exec(compile(ast.Module([stmt], []), "<static XCD workers>", "exec"), scope)
            if isinstance(stmt, ast.Assign):
                name = ast.unparse(stmt.targets[0])
                scope[name] = np.int32(scope[name])
            if "xcd_active_workers" in scope:
                break
    assert scope["xcd_active_workers"] == active


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("pid_type", ["flat", "xyz"])
def test_nonpersistent_python_grid_count_is_checked_before_launch(pid_type, tmp_path):
    @helion.kernel(backend="triton", static_shapes=False)
    def flat(n, out):
        for i in hl.grid(n):
            out[i % 8] = i

    @helion.kernel(backend="triton", static_shapes=False)
    def xyz(n, out):
        for i, j in hl.grid([n, 3]):
            out[(i + j) % 8] = i

    kernel = xyz if pid_type == "xyz" else flat
    out = torch.zeros(8)
    with cpu_render_target():
        source = cpu_bind(kernel, (7, out)).to_code(
            helion.Config(block_sizes=[], pid_type=pid_type)
        )
    path = tmp_path / "host_launch.py"
    path.write_text(source)
    with pytest.raises(OverflowError, match="signed Int64"):
        getattr(load_generated_module(path), kernel.fn.__name__)(
            2**63,
            out,
            _launcher=lambda *args, **kwargs: pytest.fail("oversized launch"),
        )


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("computed", [False, True])
def test_host_stop_checks_the_signed_device_bound(tmp_path, computed):
    @helion.kernel(static_shapes=False)
    def edges(n, stop, out, computed: hl.constexpr):
        for t in hl.tile(n, n + 5 if computed else stop, block_size=4):
            out[t.index & 7] = t.end // 2

    out = torch.zeros(8, dtype=torch.int64)
    with cpu_render_target():
        src = cpu_bind(edges, (7, 12, out, computed)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    path = tmp_path / "edges.py"
    path.write_text(src)
    run = load_generated_module(path).edges
    calls = []
    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        for n in (-7, 7, 2**63 - 6):
            run(n, n + 5, out, computed, _launcher=lambda *a, **kw: calls.append(a))
        with pytest.raises(OverflowError, match="runtime root grid bound"):
            run(
                2**63 - 5,
                2**63,
                out,
                computed,
                _launcher=lambda *a, **kw: calls.append(a),
            )
    assert len(calls) == 3


@skipUnlessBackends(["triton", "cute"])
def test_device_endpoint_does_not_hide_a_wide_host_bound(tmp_path):
    @helion.kernel(backend=_get_backend(), static_shapes=False)
    def write(lo, n, out, start_on_device: hl.constexpr):
        start, stop = (lo, n + 5) if start_on_device else (n - 5, lo)
        for tile in hl.tile(start, stop, block_size=4):
            out[tile.index % 8] = tile.end // 2

    out, lo = torch.zeros(8, dtype=torch.int64), torch.tensor(7)
    for start_on_device in (True, False):
        with cpu_render_target():
            source = cpu_bind(write, (lo, 7, out, start_on_device)).to_code(
                helion.Config(block_sizes=[], pid_type="persistent_blocked")
            )
        path = tmp_path / f"mixed_bound_{start_on_device}.py"
        path.write_text(source)
        run = load_generated_module(path).write
        with patch.object(helion.runtime, "get_num_sm", return_value=1):
            run(lo, -7, out, start_on_device, _launcher=lambda *args, **kwargs: None)
            with pytest.raises(OverflowError, match="runtime root grid bound"):
                run(
                    lo,
                    2**63 - 5 if start_on_device else -(2**63) + 4,
                    out,
                    start_on_device,
                    _launcher=lambda *args, **kwargs: pytest.fail(
                        "oversized bound reached launcher"
                    ),
                )


@skipUnlessBackends(["triton", "cute"])
def test_zero_origin_tile_checks_plain_python_stop_before_rounding(tmp_path):
    @helion.kernel(backend=_get_backend(), static_shapes=False)
    def edges(n, m, out):
        for t, col in hl.tile([n, m], block_size=[4, 1]):
            out[t.index % 8, col] = t.end // 2

    out = torch.zeros(8, 1, dtype=torch.int64)
    with cpu_render_target():
        source = cpu_bind(edges, (7, 1, out)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    path = tmp_path / "plain_stop.py"
    path.write_text(source)
    run = load_generated_module(path).edges
    calls = []

    def record(*args, **kwargs):
        assert all(-(2**63) <= v < 2**63 for v in args if type(v) is int)
        calls.append(args)

    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        run(2**63 - 1, 1, out, _launcher=record)
        run(2**63 - 1, 0, out, _launcher=record)
        for n, m in ((2**63, 1), (2**64, 0)):
            with pytest.raises(OverflowError, match="signed Int64"):
                run(n, m, out, _launcher=record)
    assert len(calls) == 2


@skipUnlessBackends(["triton"])
def test_an_empty_root_does_not_narrow_a_later_live_root(tmp_path):
    # Without dtype asserts: they cast the later root's tile.index to its
    # traced Int32 (KNOWN_GAPS.md, tile-index-traced-narrower-than-widened-root).
    @helion.kernel(backend="triton", static_shapes=True, debug_dtype_asserts=False)
    def write(out, other):
        bs = hl.register_block_size(4)
        for t in hl.tile(0, block_size=bs):
            out[t.index % 8] = t.index
        for t in hl.tile(2**31, 2**31 + 2, block_size=bs):
            other[t.index % 8] = t.index

    args = (
        torch.full((8,), -1, dtype=torch.int64),
        torch.full((8,), -1, dtype=torch.int64),
    )
    with cpu_render_target():
        bound = cpu_bind(write, args)
        assert len(bound.config_spec.block_sizes) == 1
        source = bound.to_code(
            helion.Config(block_sizes=[4], pid_type="persistent_blocked")
        )
    path = tmp_path / "distinct_roots.py"
    path.write_text(source)
    with patch.object(helion.runtime, "get_num_sm", return_value=2):
        load_generated_module(path).write(*args, _launcher=interpret_triton_kernel)
    assert args[0].tolist() == [-1] * 8
    assert args[1].tolist() == [2**31, 2**31 + 1] + [-1] * 6


@skipUnlessBackends(["triton"])
def test_old_block_pointers_narrow_only_exact_offsets():
    # Block pointers before Triton 3.8 take Int32 offsets only. An offset of
    # a root with Int64 coordinates (a block size the config does not fix, a
    # dynamic, shifted or distant root) is narrowed where its origin is
    # proven inside a dim that fits Int32; otherwise the access uses pointer
    # indexing, as narrowed, a distant origin of 2**32 would land on element
    # 0.
    @helion.kernel(backend="triton", static_shapes=True)
    def arg_block(x, block_size: int):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0), block_size=block_size):
            out[tile] = torch.sin(x[tile])
        return out

    @helion.kernel(backend="triton", static_shapes=False)
    def column_sums(x):
        m, n = x.size()
        out = torch.empty([n], dtype=torch.float32, device=x.device)
        for tile_n in hl.tile(n):
            acc = hl.zeros([tile_n], dtype=torch.float32)
            for tile_m in hl.tile(m):
                acc += x[tile_m, tile_n].sum(0)
            out[tile_n] = acc
        return out

    @helion.kernel(backend="triton", static_shapes=True)
    def shifted(x, block_size: int):
        out = torch.zeros_like(x)
        for tile in hl.tile(1, x.size(0), block_size=block_size):
            out[tile] = torch.sin(x[tile])
        return out

    @helion.kernel(backend="triton", static_shapes=True)
    def distant(out):
        for tile in hl.tile(2**32, 2**32 + 4, block_size=4):
            out[tile] = 1.0

    @helion.kernel(backend="triton", static_shapes=False)
    def rows(x):
        out = torch.zeros_like(x)
        for i in hl.grid(1, x.size(0)):
            for tile in hl.tile(x.size(1)):
                out[i - 1, tile] = x[i - 1, tile] * 2
        return out

    @helion.kernel(backend="triton", static_shapes=True)
    def broadcast(x, out, block_size: int):
        for row, col in hl.tile([1, 0], [5, 4], block_size=[block_size, 4]):
            out[row.index - 1, col] = x[row, col]

    @helion.kernel(backend="triton", static_shapes=False)
    def scalar(x):
        out = torch.zeros_like(x)
        for i in hl.grid(1, x.size(0)):
            out[i] = x[i] * 2
        return out

    @helion.kernel(backend="triton", static_shapes=True)
    def mixed(small):
        big = torch.zeros(2**32 + 4, dtype=torch.uint8, device=small.device)
        for row, col in hl.tile([2**31, 0], [2**31 + 4, 4], block_size=[4, 4]):
            small[row.index % 4] = 1
            big[col] = 1
        return big

    def render(kernel, args, block_sizes=()):
        with (
            cpu_render_target(),
            patch.object(_compat, "_supports_block_ptr", lambda: True),
            patch.object(
                indexing_strategy, "block_ptr_offsets_must_fit_int32", lambda: True
            ),
        ):
            return cpu_bind(kernel, args).to_code(
                helion.Config(block_sizes=list(block_sizes), indexing="block_ptr")
            )

    source = render(arg_block, (torch.randn(1024), 32))
    assert "tl.cast(pid_0, tl.int64)" in source, source
    assert "[tl.cast(offset_0, tl.int32)], [_BLOCK_SIZE_0]" in source, source
    # Dynamic dims fit Int32 where they are an argument's: Int32 indexing
    # requires each argument to fit.
    source = render(column_sums, (torch.randn(20, 64),), [32, 16])
    assert "tl.cast(pid_0, tl.int64)" in source, source
    # The inner loop's offset is not a root's: it stays as it was.
    assert "[offset_1, tl.cast(offset_0, tl.int32)]" in source, source
    assert "tl.make_block_ptr(out, [x_size_1], [1], [tl.cast(offset_0, tl.int32)]" in (
        source
    ), source
    # Unproven origins (a masked shifted tile, a distant one, arithmetic on a
    # shifted grid index) take pointer indexing within the tensor's bounds,
    # which the block pointer's boundary check gave.
    for source, bound in (
        (render(shifted, (torch.randn(1025), 32)), "< 1025)"),
        (render(distant, (torch.zeros(4),)), "< 4)"),
        (render(rows, (torch.randn(8, 16),), [16]), "< x_size_0)"),
    ):
        assert "tl.cast(pid_0, tl.int64)" in source, source
        assert "tl.make_block_ptr(" not in source, source
        (store,) = [line for line in source.splitlines() if "tl.store(out" in line]
        assert bound in store, source
    # Accesses that make no block pointer (a size-one broadcast, a scalar)
    # keep plain pointer indexing.
    for source in (
        render(broadcast, (torch.randn(5, 1), torch.zeros(4, 4), 4)),
        render(scalar, (torch.randn(8),)),
    ):
        assert "tl.cast(pid_0, tl.int64)" in source, source
        assert "tl.make_block_ptr(" not in source, source
        assert "tl.reshape(" not in source, source
    # A root's Int32 axis keeps its block pointer as it was, beside an Int64
    # axis of the same root.
    source = render(mixed, (torch.zeros(4),))
    assert "tl.cast(pid_0, tl.int64)" in source, source
    assert "tl.make_block_ptr(big, [4294967300], [1], [offset_1]," in source, source


@skipUnlessBackends(["triton"])
def test_old_static_range_config_keeps_the_descending_loop_slot():
    @helion.kernel(backend="triton", static_shapes=False)
    def add(out):
        for tile in hl.tile(out.size(0)):
            result = out[tile]
            for i in hl.grid(8, 0, -1):
                result = result + i
            for j in hl.grid(3):
                result = result + j
            out[tile] = result

    with cpu_render_target():
        source = cpu_bind(add, (torch.zeros(8, dtype=torch.int32),)).to_code(
            helion.Config(block_sizes=[4], static_ranges=[True])
        )
    loops = [
        ast.unparse(n.iter.func)
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.For) and isinstance(n.iter, ast.Call)
    ]
    # A preexisting one-slot config unrolls the second loop. Inserting a slot
    # for the eight descending trips would move that setting to the wrong loop.
    assert loops == ["tl.range", "tl.static_range"]


@skipUnlessBackends(["triton"])
def test_scalar_grid_checks_host_count_and_remaps_wide_xcd_workers(tmp_path):
    @helion.kernel(backend="triton", static_shapes=False)
    def write(n, out):
        for i in hl.grid(n):
            out[i % 8] = i

    out = torch.zeros(8)
    with (
        cpu_render_target(),
        patch("helion._compat.supports_amd_cdna_tunables", return_value=True),
    ):
        bound = cpu_bind(write, (7, out))
        bound.config_spec.num_xcd = 8
        source = bound.to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked", xcd_remap=True)
        )
    path = tmp_path / "single_xcd.py"
    path.write_text(source)
    run = load_generated_module(path).write
    with (
        patch.object(helion.runtime, "get_num_sm", return_value=128),
        patch.object(helion.runtime, "get_num_xcd", return_value=8),
        pytest.raises(OverflowError, match="runtime root grid bound"),
    ):
        run(
            2**63,
            out,
            _launcher=lambda *args, **kwargs: pytest.fail("oversized host grid"),
        )
    device = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    loop = next(n for n in device.body if isinstance(n, ast.For))
    preamble = compile(
        ast.Module(device.body[: device.body.index(loop)], []),
        "<XCD partition>",
        "exec",
    )
    scope = {
        "_NUM_SM": 128,
        "_NUM_XCDS": 8,
        "grid_extent": np.int64(2**63 - 1),
        "tl": SimpleNamespace(
            int64=np.int64,
            uint64=np.uint64,
            cast=lambda x, dtype: dtype(x),
            maximum=max,
            where=lambda c, a, b: a if c else b,
            program_id=lambda _: np.int32(127),
        ),
    }
    with np.errstate(over="raise"):
        exec(preamble, scope)
        assert scope["xcd_active_workers"] == 128
        assert scope["end_pid"] == 2**63 - 1
        assert scope["start_pid"] == 127 * (2**56)
        # The interleaved XCD mapper uses the same per-XCD ceiling division
        # over the virtual programs, rather than over the physical workers.
        stmt = next(
            n
            for n in device.body
            if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "xcd_pids_per"
        )
        scope["xcd_active_workers"] = np.int64(2**63 - 1)
        exec(compile(ast.Module([stmt], []), "<virtual XCD groups>", "exec"), scope)
        assert scope["xcd_pids_per"] == 2**60


@skipUnlessBackends(["cute"])
def test_shifted_lane_scheduler_checks_extent_before_tile_division(tmp_path):
    @helion.kernel(backend="cute", static_shapes=False)
    def write(x, out):
        for tile in hl.tile(8 - 2**63, x.size(0)):
            out[tile.index & 3] = tile.index

    out = torch.zeros(4, dtype=torch.int64)

    def check(pid):
        with cpu_render_target():
            source = cpu_bind(write, (torch.empty(7), out)).to_code(
                helion.Config(block_sizes=[128], num_threads=[32], pid_type=pid)
            )
        path = tmp_path / f"{pid}.py"
        path.write_text(source)
        module = load_generated_module(path)
        counts = []

        def record(entry, grid, *args, block):
            if pid == "flat":
                counts.append(grid[0])
                return
            # Match the launch ABI instead of evaluating the Python host's
            # unbounded expression in place of the generated device arithmetic.
            scope = {
                name: np.int64(value)
                for name, value in inspect.signature(entry)
                .bind(*args)
                .arguments.items()
                if isinstance(value, int)
            }
            scope.update(_BLOCK_SIZE_0=128, cutlass=SimpleNamespace(Int64=np.int64))
            counts.append(eval(_persistent_count(source), scope))

        with patch.object(helion.runtime, "get_num_sm", return_value=1):
            module.write(torch.empty(7), out, _launcher=record)
            if pid == "flat":
                module.write(torch.empty(8), out, _launcher=record)
                assert counts == [2**56, 2**56]
            else:
                with pytest.raises(OverflowError, match="does not fit signed Int64"):
                    module.write(torch.empty(8), out, _launcher=record)
                assert counts == [2**56]

    check("flat")
    check("persistent_blocked")


@skipUnlessBackends(["triton", "cute"])
def test_flat_grid_uses_signed_product_before_rounding_tile_count(tmp_path):
    backend = _get_backend()

    @helion.kernel(backend=backend, static_shapes=False)
    def write(x, y, out):
        for i, j in hl.tile([x.size(0), y.size(0)]):
            out[i, j] = 1

    out = torch.zeros(5, 7)
    with cpu_render_target():
        source = cpu_bind(write, (torch.zeros(5), torch.zeros(7), out)).to_code(
            helion.Config(
                block_sizes=[16, 16],
                flatten_loops=[True],
                pid_type="persistent_blocked",
            )
        )
    count = _persistent_count(source)
    scope = {
        name: np.int32(65536) for name in count.co_names if name.endswith("_size_0")
    }
    scope.update(
        {name: 256 for name in count.co_names if name.startswith("_BLOCK_SIZE")}
    )
    scope.update(
        tl=SimpleNamespace(cast=lambda x, dtype: dtype(x), int64=np.int64),
        cutlass=SimpleNamespace(Int64=np.int64),
    )
    with np.errstate(over="raise"):
        assert eval(count, scope) == 2**24
    path = tmp_path / "flat_grid.py"
    path.write_text(source)
    run = load_generated_module(path).write
    x = torch.empty(1).expand(2**31)
    y = torch.empty(1).expand(2**32)
    error = "before dividing by the tile width"
    with patch.object(helion.runtime, "get_num_sm", return_value=128):
        # The boundary has only 2**55 programs, but its raw count is 2**63.
        for left in (x, y):
            with pytest.raises(OverflowError, match=error):
                run(
                    left,
                    y,
                    out,
                    _launcher=lambda *args, **kwargs: pytest.fail(
                        "launched oversized grid"
                    ),
                )
    static = helion.kernel(backend=backend, static_shapes=True)(write.fn)
    with cpu_render_target(), pytest.raises(helion.exc.InvalidConfig, match=error):
        cpu_bind(static, (x, y, out)).to_code(
            helion.Config(
                block_sizes=[16, 16],
                flatten_loops=[True],
                pid_type="persistent_blocked",
            )
        )


@skipUnlessBackends(["triton"])
def test_flat_xyz_checks_raw_grid_and_shifted_product_before_launch(tmp_path):
    @helion.kernel(backend="triton", static_shapes=False)
    def tiles(x, y, out):
        for i, j in hl.tile([x.size(0), y.size(0)]):
            out[i, j] = 1

    @helion.kernel(backend="triton", static_shapes=False)
    def shifted(n, m, out):
        for i, j in hl.grid([1, 1], [n, m]):
            out[(i + j) % 8] = 1

    out = torch.zeros(5, 7)
    with cpu_render_target():
        xyz = cpu_bind(tiles, (torch.zeros(5), torch.zeros(7), out)).to_code(
            helion.Config(block_sizes=[16, 16], flatten_loops=[True], pid_type="xyz")
        )
        flat = cpu_bind(shifted, (5, 7, torch.zeros(8))).to_code(
            helion.Config(block_sizes=[], pid_type="flat")
        )
    path = tmp_path / "xyz.py"
    path.write_text(xyz)
    run = load_generated_module(path).tiles
    y = torch.empty(1).expand(2**32)
    x = torch.empty(1).expand(2**31)
    with pytest.raises(OverflowError, match="before dividing by the tile width"):
        run(
            x, y, out, _launcher=lambda *a, **kw: pytest.fail("launched oversized grid")
        )
    calls = []
    run(x[:-1], y, out, _launcher=lambda *a, **kw: calls.append(a))
    assert calls
    path = tmp_path / "shifted.py"
    path.write_text(flat)
    with pytest.raises(OverflowError, match="root grid count"):
        load_generated_module(path).shifted(
            2**32 + 1,
            2**32 + 1,
            torch.zeros(8),
            _launcher=lambda *a, **kw: pytest.fail("launched oversized grid"),
        )


@helion.kernel(backend=_get_backend(), static_shapes=True)
def _xyz_tile_1d(x):
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1.0
    return out


@helion.kernel(backend=_get_backend(), static_shapes=True)
def _xyz_grid_1d(x):
    out = torch.empty_like(x)
    for i in hl.grid(x.size(0)):
        out[i] = x[i] + 1.0
    return out


@helion.kernel(backend=_get_backend(), static_shapes=True)
def _xyz_tile(x):
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + 1.0
    return out


@helion.kernel(backend=_get_backend(), static_shapes=True)
def _xyz_grid(x):
    out = torch.empty_like(x)
    for index in hl.grid(x.size()):
        out[index] = x[index] + 1.0
    return out


def _with_pid_type(bound, pid_type, **extra):
    config = bound.config_spec.default_config().config
    return helion.Config(**{**config, **extra, "pid_type": pid_type})


@skipUnlessBackends(["triton", "cute", "metal"])
@pytest.mark.parametrize(
    ("kernel", "shape", "extra"),
    [
        (_xyz_tile_1d, [64], {}),
        (_xyz_grid_1d, [64], {}),
        (_xyz_tile, [2, 2, 4, 8], {}),
        (_xyz_tile, [2, 2, 4, 8], {"flatten_loops": [True]}),
        (_xyz_grid, [2, 2, 4, 8], {}),
    ],
    ids=["tile-1d", "grid-1d", "tile-4d", "tile-4d-flattened", "grid-4d"],
)
def test_xyz_pid_type_on_a_root_of_other_than_two_or_three_dims_is_refused(
    kernel, shape, extra
):
    """The config spec offers ``pid_type="xyz"`` only for a root of 2 or 3
    dims, but a config written or saved for another kernel can still ask for
    it; a root of other dims, flattened or not, refuses it as a config error."""
    dims = f"{len(shape)} dim" if len(shape) == 1 else f"{len(shape)} dims"
    with cpu_render_target():
        bound = cpu_bind(kernel, (torch.zeros(shape),))
        saved = helion.Config.from_json(_with_pid_type(bound, "xyz", **extra).to_json())
        with pytest.raises(
            helion.exc.InvalidConfig,
            match=r"pid_type='xyz' can only be used with a root loop of 2 or 3 dims, "
            rf"got a root loop of {dims}\b",
        ):
            bound.to_code(saved)


@helion.kernel(backend=_get_backend(), static_shapes=True)
def _xyz_two_tiles(x, y):
    a, b = torch.empty_like(x), torch.empty_like(y)
    for tile in hl.tile(x.size()):
        a[tile] = x[tile] + 1.0
    for tile in hl.tile(y.size()):
        b[tile] = y[tile] + 1.0
    return a, b


@helion.kernel(backend=_get_backend(), static_shapes=True)
def _xyz_three_tiles(x, y, z):
    a, b, c = torch.empty_like(x), torch.empty_like(y), torch.empty_like(z)
    for tile in hl.tile(x.size()):
        a[tile] = x[tile] + 1.0
    for tile in hl.tile(y.size()):
        b[tile] = y[tile] + 1.0
    for tile in hl.tile(z.size()):
        c[tile] = z[tile] + 1.0
    return a, b, c


@helion.kernel(backend=_get_backend(), static_shapes=True)
def _xyz_two_grids(a, b):
    for i, j in hl.grid([2, 2]):
        a[i % 2, j % 2] = 1.0
    for i, j in hl.grid([2, 2]):
        b[i % 2, j % 2] = 1.0
    return a, b


@skipUnlessBackends(["triton", "cute", "metal"])
@pytest.mark.parametrize(
    ("kernel", "shapes"),
    [
        (_xyz_two_tiles, [[64, 64], [64, 64]]),
        (_xyz_two_tiles, [[16, 32], [4, 8, 8]]),
        (_xyz_three_tiles, [[16, 32], [8, 8], [32, 16]]),
        (_xyz_two_grids, [[2, 2], [2, 2]]),
        # Right by coincidence before the refusal: no tile in the first root
        # and one tile along the second root's second dim.
        (_xyz_two_tiles, [[0, 16], [64, 8]]),
    ],
    ids=["two-2d", "2d-and-3d", "three-2d", "two-grids", "first-empty"],
)
def test_xyz_pid_type_on_roots_that_share_program_ids_is_refused(kernel, shapes):
    """Roots that share program IDs launch one flat grid; xyz would read
    ``program_id(1)`` and each root's raw ``program_id(0)`` from it."""
    with cpu_render_target():
        bound = cpu_bind(kernel, tuple(torch.zeros(shape) for shape in shapes))
        with pytest.raises(
            helion.exc.InvalidConfig,
            match=r"pid_type='xyz' can only be used with one root loop, got several "
            r"root loops that share program IDs",
        ):
            bound.to_code(_with_pid_type(bound, "xyz"))


@skipUnlessBackends(["triton", "cute", "metal"])
@pytest.mark.parametrize("shape", [[8, 16], [4, 4, 8]])
def test_xyz_pid_type_on_a_root_of_two_or_three_dims_reads_an_axis_per_dim(shape):
    with cpu_render_target():
        bound = cpu_bind(_xyz_tile, (torch.zeros(shape),))
        code = bound.to_code(_with_pid_type(bound, "xyz"))
    if matchesBackends(["triton"]):  # TileIR keeps Triton's program ids
        axis = "tl.program_id({})"
    else:
        axis = {"cute": "cute.arch.block_idx()[{}]", "metal": "tgid[{}]"}[
            _get_backend()
        ]
    assert all(axis.format(dim) in code for dim in range(len(shape)))


@skipUnlessBackends(["triton", "cute", "metal"])
def test_xyz_pid_type_is_not_searched_on_a_one_dim_root():
    with cpu_render_target():
        one_dim = cpu_bind(_xyz_tile_1d, (torch.zeros(64),)).config_spec
        two_dim = cpu_bind(_xyz_tile, (torch.zeros(8, 16),)).config_spec
        configs = ConfigGeneration(one_dim).random_population(16)
    assert "xyz" not in one_dim.allowed_pid_types
    assert one_dim.disallowed_pid_type_reasons["xyz"].startswith(
        "grid does not fit the y/z launch grid"
    )
    # The search's pid_type choices (CuTe's search has the fragment only for
    # seeds that ask for xyz), and a sample of its configs.
    fragment = one_dim._flat_fields().get("pid_type")
    assert fragment is None or "xyz" not in fragment.choices
    assert all(config.config.get("pid_type") != "xyz" for config in configs)
    assert "xyz" in two_dim.allowed_pid_types


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64])
def test_flat_grid_checks_device_scalar_factors_before_multiplying(tmp_path, dtype):
    from triton.runtime.errors import InterpreterError

    @helion.kernel(backend="triton", static_shapes=False)
    def write(m, n, out):
        for i, j in hl.tile([m, n]):
            out[i, j] = 1

    out = torch.zeros(8, 8)
    args = torch.tensor(5, dtype=dtype), torch.tensor(7, dtype=dtype), out
    with cpu_render_target():
        source = cpu_bind(write, args).to_code(
            helion.Config(
                block_sizes=[4, 4], flatten_loops=[True], pid_type="persistent_blocked"
            )
        )
    path = tmp_path / "device_product.py"
    path.write_text(source)
    module = load_generated_module(path)
    with patch.object(helion.runtime, "get_num_sm", return_value=2):
        module.write(*args, _launcher=interpret_triton_kernel)
        assert torch.equal(out, (torch.arange(8)[:, None] < 5) & (torch.arange(8) < 7))
        with (
            patch.object(
                module.helion_triton_helpers,
                "device_error",
                side_effect=RuntimeError("unsupported raw grid"),
            ) as fail,
            pytest.raises(InterpreterError, match="unsupported raw grid"),
        ):
            module.write(
                torch.tensor(2**31, dtype=dtype),
                torch.tensor(2**32, dtype=dtype),
                out,
                _launcher=interpret_triton_kernel,
            )
        fail.assert_called_once_with(
            "flattened root grid count exceeds signed Int64 before dividing by the tile width"
        )


@skipUnlessBackends(["cute", "triton"])
def test_unreachable_literal_axis_is_not_validated():
    backend = _get_backend()

    @helion.kernel(backend=backend, static_shapes=True)
    def write(out):
        for i, j in hl.grid([-(2**62), 0], [2**62 + 1, 0]):
            out[(i + j) % 8] = i

    with cpu_render_target():
        source = cpu_bind(write, (torch.zeros(8),)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    assert eval(_persistent_count(source), {}) == 0


@skipUnlessBackends(["triton"])
def test_uint32_grid_axes_decode_with_signed_virtual_pid(tmp_path):
    @helion.kernel(backend="triton", static_shapes=False)
    def write(x, y, out):
        for i, j in hl.grid([x, y]):
            out[i, j] = i * 4 + j

    args = (
        torch.tensor(3, dtype=torch.uint32),
        torch.tensor(4, dtype=torch.uint32),
        torch.full((3, 4), -1),
    )
    with cpu_render_target():
        source = cpu_bind(write, args).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    path = tmp_path / "unsigned_decode.py"
    path.write_text(source)
    with patch.object(helion.runtime, "get_num_sm", return_value=4):
        load_generated_module(path).write(*args, _launcher=interpret_triton_kernel)
    torch.testing.assert_close(args[-1], torch.arange(12).view(3, 4))


@skipUnlessBackends(["triton"])
def test_oversized_literal_root_rejected_before_launch():
    @helion.kernel(backend="triton", static_shapes=True)
    def write(out):
        for i in hl.grid(-(2**62), 2**62):
            out[i % 8] = i

    with (
        cpu_render_target(),
        pytest.raises(helion.exc.InvalidConfig, match="root grid count exceeds"),
    ):
        cpu_bind(write, (torch.zeros(8),)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )


@skipUnlessBackends(["triton"])
def test_symbolic_stride_uses_host_extents_for_each_launch(tmp_path):
    @helion.kernel(backend="triton", static_shapes=False)
    def copy(out, stride):
        for i, j in hl.grid([0, 0], [out.size(0), 1], [stride, 1]):
            out[i + j] = i

    out = torch.zeros(5, dtype=torch.int32)
    with cpu_render_target():
        source = cpu_bind(copy, (out, 2)).to_code(helion.Config(block_sizes=[]))
    path = tmp_path / "symbolic_grid.py"
    path.write_text(source)
    fn = load_generated_module(path).copy
    grids = []
    for tensor, stride in ((out, 2), (out, -2), (torch.zeros_like(out)[:3], 2)):
        fn(
            tensor,
            stride,
            _launcher=lambda kernel, grid, *args, **kwargs: grids.append(grid),
        )
    assert grids == [(3,), (0,), (2,)]


@skipUnlessBackends(["triton"])
def test_flattened_launch_uses_host_shape_for_each_axis(tmp_path):
    @helion.kernel(backend="triton", static_shapes=False)
    def copy(x):
        matrix = x.view(-1, x.size(-1))
        for row, col in hl.tile(matrix.size()):
            matrix[row, col] = matrix[row, col] + 1

    x = torch.zeros(3, 5, 7)
    with cpu_render_target():
        source = cpu_bind(copy, (x,)).to_code(
            helion.Config(block_sizes=[16, 16], flatten_loops=[True], pid_type="flat")
        )
    path = tmp_path / "flattened.py"
    path.write_text(source)
    run = load_generated_module(path).copy
    grids = []
    for tensor in (x, torch.zeros(5, 7, 11)):
        run(tensor, _launcher=lambda fn, grid, *op, **kw: grids.append(grid))
    assert grids == [(1,), (2,)]


@skipUnlessBackends(["triton"])
def test_flat_grid_extent_can_shadow_max(tmp_path):
    @helion.kernel(backend="triton", static_shapes=False)
    def write(out, max):  # noqa: A002 - exercise a legal argument name
        for i in hl.grid(max):
            out[i] = i

    out = torch.zeros(8)
    with cpu_render_target():
        source = cpu_bind(write, (out, 4)).to_code(
            helion.Config(block_sizes=[], pid_type="flat")
        )
    path = tmp_path / "extent.py"
    path.write_text(source)
    run = load_generated_module(path).write
    grids = []
    for extent in (4, -2):
        run(out, extent, _launcher=lambda fn, grid, *op, **kw: grids.append(grid))
    assert grids == [(4,), (0,)]


@skipUnlessBackends(["triton"])
def test_shifted_tile_masks_padded_indices_past_int32(tmp_path):
    @helion.kernel(backend="triton", static_shapes=True)
    def write(out):
        for tile in hl.tile(2**31 - 6, 2**31 - 1, block_size=4):
            # All eight addresses are valid, even for a wrapped lane.
            # Only the five live indices should write.
            out[(tile.index.to(torch.int64) - (2**31 - 6)) % 8] = 1

    out = torch.zeros(8, dtype=torch.int32)
    with cpu_render_target():
        source = cpu_bind(write, (out,)).to_code(helion.Config(block_sizes=[]))
    path = tmp_path / "padded.py"
    path.write_text(source)
    load_generated_module(path).write(
        out,
        _launcher=interpret_triton_kernel,
    )
    assert out.tolist() == [1, 1, 1, 1, 1, 0, 0, 0]


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    ("backend", "bound_source"),
    [
        ("triton", "loaded"),
        ("triton", "mixed"),
        ("triton", "host"),
        ("tileir", "loaded"),
    ],
)
def test_nested_tile_keeps_four_writes_above_uint32(
    tmp_path, monkeypatch, backend, bound_source
):
    if backend == "tileir":
        monkeypatch.setenv("ENABLE_TILE", "1")

    @helion.kernel(backend=backend, static_shapes=False, index_dtype=torch.int32)
    def mark(out, bounds, lo, hi, source: hl.constexpr):
        for row in hl.grid(out.size(0)):
            begin = bounds[0] if source == "loaded" else lo
            end = hi if source == "host" else bounds[1]
            for tile in hl.tile(begin, end, block_size=4):
                out[row, 1 + (tile.index & 3)] = row + 1

    bounds = torch.tensor([2**32, 2**32 + 4], dtype=torch.int64)
    out = torch.full((2, 6), -73, dtype=torch.int32)
    args = (out, bounds, 2**32, 2**32 + 4, bound_source)
    with cpu_render_target():
        source = cpu_bind(mark, args).to_code(helion.Config(block_sizes=[]))
    path = tmp_path / "nested_tile.py"
    path.write_text(source)
    load_generated_module(path).mark(*args, _launcher=interpret_triton_kernel)
    assert out.tolist() == [[-73, 1, 1, 1, 1, -73], [-73, 2, 2, 2, 2, -73]]


@skipUnlessBackends(["cute"])
def test_strided_grid_leaves_thread_axis_zero_for_free_lanes(tmp_path):
    @helion.kernel(backend="cute", static_shapes=True)
    def write(out):
        for row in hl.grid(0, 4, 2):
            out[row, hl.arange(4)] = 1

    out = torch.zeros(10, 4)
    with cpu_render_target():
        source = cpu_bind(write, (out,)).to_code(
            helion.Config(block_sizes=[], pid_type="flat")
        )
    path = tmp_path / "strided.py"
    path.write_text(source)
    launches = []
    load_generated_module(path).write(
        out, _launcher=lambda fn, grid, *args, block: launches.append((grid, block))
    )
    assert launches == [((2,), (4, 1, 1))]


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("bounds", ["host", "literal_start", "device"])
def test_nd_mask_uses_relative_offsets_for_a_shifted_dynamic_tile(tmp_path, bounds):
    @helion.kernel(backend="triton", static_shapes=False)
    def fill(out, origin, stop, literal: hl.constexpr):
        start = 2**63 - 6 if literal else origin
        for row, col in hl.tile([start, 0], [stop, 2]):
            out[(row.index.to(torch.int64) - (2**63 - 6)) % 8, col] = 1

    out = torch.zeros(8, 2, dtype=torch.int32)
    origin, stop = 2**63 - 6, 2**63 - 1
    device = bounds == "device"
    args = (
        out,
        torch.tensor(origin) if device else origin,
        torch.tensor(stop) if device else stop,
        bounds == "literal_start",
    )
    cfg = helion.Config(
        block_sizes=[4, 2], pid_type="persistent_blocked" if device else "flat"
    )
    with cpu_render_target():
        source = cpu_bind(fill, args).to_code(cfg)
    path = tmp_path / "shifted_nd.py"
    path.write_text(source)
    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        load_generated_module(path).fill(*args, _launcher=interpret_triton_kernel)
    assert out.tolist() == [[1, 1]] * 5 + [[0, 0]] * 3


@skipUnlessBackends(["triton"])
def test_flattened_explicit_block_sizes_fill_each_cartesian_element(tmp_path):
    @helion.kernel(backend="triton", static_shapes=True)
    def fill(out):
        for row, col in hl.tile([8, 8], block_size=[2, 2]):
            out[row, col] = 1

    out = torch.zeros(8, 8, dtype=torch.int32)
    with cpu_render_target():
        src = cpu_bind(fill, (out,)).to_code(
            helion.Config(block_sizes=[], flatten_loops=[True])
        )
    path = tmp_path / "flat_tiles.py"
    path.write_text(src)
    load_generated_module(path).fill(out, _launcher=interpret_triton_kernel)
    torch.testing.assert_close(out, torch.ones_like(out))


@skipUnlessBackends(["cute"])
def test_flattened_tile_rejects_padded_index_past_int64():
    @helion.kernel(backend="cute", static_shapes=True)
    def write(out):
        for tile in hl.tile(2**63 - 6, 2**63 - 1):
            out[(tile.index - (2**63 - 6)) % 8] = 1

    with (
        cpu_render_target(),
        pytest.raises(
            helion.exc.InvalidConfig, match="coordinate arithmetic exceeds Int64"
        ),
    ):
        cpu_bind(write, (torch.zeros(8),)).to_code(
            helion.Config(block_sizes=[4], num_threads=[2])
        )


@skipUnlessBackends(["cute"])
def test_empty_single_lane_grid_launches_no_blocks(tmp_path):
    @helion.kernel(backend="cute", static_shapes=False)
    def write(out, n):
        for tile in hl.tile(n):
            out[tile] = 1

    out = torch.zeros(512)
    with cpu_render_target():
        source = cpu_bind(write, (out, 128)).to_code(
            helion.Config(block_sizes=[128], num_threads=[32], pid_type="flat")
        )
    path = tmp_path / "single_axis.py"
    path.write_text(source)
    run = load_generated_module(path).write
    grids = []
    for extent in (128, -256, 129):
        run(out, extent, _launcher=lambda fn, grid, *op, **kw: grids.append(grid))
    assert grids == [(1,), (0,), (2,)]


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
def test_live_tensor_origin_runs_the_reached_coordinates(tmp_path, dtype):
    @helion.kernel(backend="triton", static_shapes=False)
    def copy(ValueError, lo, hi, stride):  # noqa: A002 - exercise the generated scope
        for i in hl.grid(lo, hi, stride):
            ValueError[i] = i

    out = torch.full((8,), -73)
    args = (out, torch.tensor(1, dtype=dtype), torch.tensor(6, dtype=dtype), 2)
    with cpu_render_target():
        source = cpu_bind(copy, args).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    path = tmp_path / "tensor_origin.py"
    path.write_text(source)

    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        run = load_generated_module(path).copy
        run(*args, _launcher=interpret_triton_kernel)
        assert out.tolist() == [-73, 1, -73, 3, -73, 5, -73, -73]
        out.fill_(-73)
        run(out, args[2], args[1], -2, _launcher=interpret_triton_kernel)
        assert out.tolist() == [-73, -73, 2, -73, 4, -73, 6, -73]

        with pytest.raises(ValueError, match="step|stride|arg 3"):
            run(
                out,
                args[1],
                args[2],
                0,
                _launcher=lambda *a, **kw: pytest.fail("launched with zero stride"),
            )


@skipUnlessBackends(["cute"])
def test_flat_host_grid_counts_elements_once_for_runtime_tile_width(tmp_path):
    @helion.kernel(backend="cute", static_shapes=False)
    def copy(x, out, width):
        for t in hl.tile(out.size(0), block_size=width):
            out[t] = x[t]

    x = torch.arange(16)
    with cpu_render_target():
        source = cpu_bind(copy, (x, x.clone(), 4)).to_code(
            helion.Config(block_sizes=[])
        )
    path = tmp_path / "runtime_tile.py"
    path.write_text(source)
    grids = []
    run = load_generated_module(path).copy
    for size, width in ((16, 4), (13, 4), (13, 2)):
        run(
            x[:size],
            x[:size],
            width,
            _launcher=lambda fn, grid, *op, **kw: grids.append(grid),
        )
    assert grids == [(4,), (4,), (7,)]


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("step", [2, -3])
def test_persistent_grid_with_wide_literal_and_int32_limit(step):
    @helion.kernel(backend="cute", static_shapes=False)
    def write(out, limit, stride: hl.constexpr):
        for i in hl.grid(2**63 - 1, limit, stride):
            out[i % out.size(0)] = i

    with cpu_render_target():
        source = cpu_bind(
            write, (torch.zeros(8), torch.tensor(-2, dtype=torch.int32), step)
        ).to_code(helion.Config(block_sizes=[], pid_type="persistent_blocked"))
    expression = _persistent_count(source)
    for limit in (-2, -(2**31), 2**31 - 1):
        scope = {
            "limit": [np.int32(limit)],
            "cutlass": SimpleNamespace(Int64=np.int64, Uint64=np.uint64),
        }
        with np.errstate(over="ignore"):
            assert eval(expression, scope) == len(range(2**63 - 1, limit, step))


@skipUnlessBackends(["cute"])
def test_last_tiles_exclusive_end_fits_its_coordinate_type():
    with cpu_render_target():
        source = cpu_bind(
            _crossing_tile_end, (torch.zeros(1, dtype=torch.int64),)
        ).to_code(helion.Config(block_sizes=[]))
    tree = ast.parse(source)
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    # Replay the emitted coordinates of the final lane of the last tile using
    # the selected widths. Widening only the final store is too late.
    scope = {
        "cutlass": SimpleNamespace(Int32=np.int32, Int64=np.int64),
        "cute": SimpleNamespace(
            arch=SimpleNamespace(
                block_idx=lambda: (0, 0, 0), thread_idx=lambda: (3, 0, 0)
            )
        ),
    }
    assignments = [n for n in [*tree.body, *fn.body] if isinstance(n, ast.Assign)]
    with np.errstate(over="ignore"):
        exec(compile(ast.Module(assignments, []), "<tile end>", "exec"), scope)
    assert int(scope["tile_end"]) == 2**31


@skipUnlessBackends(["cute"])
def test_empty_flattened_lane_grid_has_no_static_zero_divisor(tmp_path):
    x = torch.empty(64, 0)
    with cpu_render_target():
        source = cpu_bind(_empty_flattened_tiles, (x, x.clone())).to_code(
            helion.Config(block_sizes=[], flatten_loops=[True])
        )
    path = tmp_path / "empty_lanes.py"
    path.write_text(source)
    grids = []
    load_generated_module(path)._empty_flattened_tiles(
        x, x, _launcher=lambda kernel, grid, *args, **kwargs: grids.append(grid)
    )
    assert grids == [(0,)]
    assert not any(
        isinstance(n, ast.BinOp)
        and isinstance(n.op, (ast.FloorDiv, ast.Mod))
        and isinstance(n.right, ast.Constant)
        and n.right.value == 0
        for n in ast.walk(ast.parse(source))
    )


@skipUnlessBackends(["triton", "cute"])
def test_one_axis_list_grid_obeys_its_live_stride(tmp_path):
    backend = _get_backend()

    @helion.kernel(backend=backend, static_shapes=False)
    def copy(out, lo, hi, step):
        for (i,) in hl.grid([lo], [hi], [step]):
            out[i] = i

    out = torch.full((10,), -73)
    with cpu_render_target():
        source = cpu_bind(copy, (out, 0, 8, 2)).to_code(helion.Config(block_sizes=[]))
    path = tmp_path / "listed.py"
    path.write_text(source)
    run = load_generated_module(path).copy
    launches = []

    def launch(fn, grid, *args, **kwargs):
        launches.append((grid, kwargs.get("block")))
        if matchesBackends(["triton"]):
            interpret_triton_kernel(fn, grid, *args)

    for lo, hi, step in ((0, 8, 2), (8, 0, -3), (1, 8, 40)):
        run(out, lo, hi, step, _launcher=launch)
        if backend == "cute":
            assert launches[-1] == ((len(range(lo, hi, step)),), (1, 1, 1))
        else:
            expected = torch.full_like(out, -73)
            for i in range(lo, hi, step):
                expected[i] = i
            torch.testing.assert_close(out, expected)
            out.fill_(-73)


@skipUnlessBackends(["triton"])
def test_uint64_root_coordinates_stay_unsigned_until_a_bounded_use(
    tmp_path, monkeypatch
):
    from helion._testing.triton_codegen import interpret_triton_selection

    @helion.kernel(backend="triton", static_shapes=False)
    def crossing(lo, hi, out, loaded: hl.constexpr):
        start = lo if loaded else 2**63 - 1
        for i in hl.grid(start, hi, 2):
            out[i % 4] = i // 2

    @helion.kernel(backend="triton", static_shapes=False)
    def bounded(lo, out):
        for i in hl.grid(lo, 2):
            out[i] = (i - 1) // 3

    @helion.kernel(backend="triton", static_shapes=False)
    def arithmetic(lo, hi, out, reduced: hl.constexpr):
        for i in hl.grid(lo, hi):
            value = i % 7 if reduced else i
            out[i % 4] = (value - 4) // 3

    config = helion.Config(block_sizes=[], pid_type="persistent_blocked")
    limit = 2**63 - 1
    lo = torch.tensor(limit, dtype=torch.uint64)
    hi = torch.tensor(limit + 3, dtype=torch.uint64)
    zero = torch.tensor(0, dtype=torch.uint64)
    two = torch.tensor(2, dtype=torch.uint64)
    out = torch.full((4,), -73, dtype=torch.int64)
    monkeypatch.setattr(helion.runtime, "get_num_sm", lambda device: 1)
    cases = [
        (crossing, (lo, hi, out, False), [-73, 2**62, -73, limit // 2]),
        (crossing, (lo, hi, out, True), [-73, 2**62, -73, limit // 2]),
        (bounded, (zero, out), [-1, 0, -73, -73]),
        (arithmetic, (zero, two, out, True), [-2, -1, -73, -73]),
    ]
    for index, (kernel, args, expected) in enumerate(cases):
        with cpu_render_target():
            source = cpu_bind(kernel, args).to_code(config)
        out.fill_(-73)
        interpret_triton_selection(
            source, args, tmp_path / f"grid{index}.py", monkeypatch
        )
        assert out.tolist() == expected
    with (
        cpu_render_target(),
        pytest.raises(helion.exc.InvalidConfig, match="unbounded UInt64"),
    ):
        cpu_bind(arithmetic, (zero, two, out, False)).to_code(config)


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("loaded", [False, True])
def test_unsigned_exclusive_tile_edge_is_narrowed_after_division(tmp_path, loaded):
    backend = _get_backend()

    @helion.kernel(backend=backend, static_shapes=False)
    def write(out, lo, hi, loaded: hl.constexpr):
        stop = hi if loaded else 2**63
        for tile in hl.tile(lo, stop, block_size=4):
            out[tile.index % 8] = tile.end // 2

    stop, start = 2**63, 2**63 - 5
    bound = torch.tensor(start, dtype=torch.uint64)
    hi = torch.tensor(stop, dtype=torch.uint64)
    out = torch.full((8,), -1, dtype=torch.int64)
    with cpu_render_target():
        compiled = cpu_bind(write, (out, bound, hi, loaded))
        config = helion.Config(block_sizes=[], pid_type="persistent_blocked")
        if backend == "tileir":
            with pytest.raises(helion.exc.InvalidConfig, match="unbounded UInt64"):
                compiled.to_code(config)
            return
        source = compiled.to_code(config)
    if matchesBackends(["triton"]):
        path = tmp_path / "exclusive_edge.py"
        path.write_text(source)
        with patch.object(helion.runtime, "get_num_sm", return_value=1):
            load_generated_module(path).write(
                out, bound, hi, loaded, _launcher=interpret_triton_kernel
            )
    else:

        class SignedCarrier(np.int64):
            def ir_value(self):
                return self

        # CuTe constructs an unsigned high-half literal from its signed IR bits.
        with np.errstate(over="ignore"):
            for lane in range(4):
                simulate_independent_fragment(
                    source,
                    {
                        "lo": [np.int64(start)],
                        "hi": [np.uint64(stop).view(np.int64)],
                        "_NUM_SM": 1,
                    },
                    {"out": out},
                    1,
                    thread=(lane, 0, 0),
                    int32=np.int32,
                    int64=SignedCarrier,
                    uint64=np.uint64,
                )
    expected = torch.full_like(out, -1)
    for i in range(start, stop):
        expected[i % 8] = min(start + (1 + (i - start) // 4) * 4, stop) // 2
    torch.testing.assert_close(out, expected)


@skipUnlessBackends(["triton"])
def test_high_tile_mean_uses_bounded_extent_and_checks_only_reached_tiles(tmp_path):
    from triton.runtime.errors import InterpreterError

    @helion.kernel(backend="triton", static_shapes=False)
    def mean(x, out, lo, hi):
        for tile in hl.tile(lo, hi, block_size=4):
            i = tile.index % 8
            out[i] = x[i].mean()

    x = torch.arange(8, dtype=torch.float32) + 1
    out = torch.full_like(x, -1)

    def bound(n):
        return torch.tensor(n, dtype=torch.uint64)

    args = x, out, bound(2**63 - 5), bound(2**63)
    with cpu_render_target():
        source = cpu_bind(mean, args).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    path = tmp_path / "high_mean.py"
    path.write_text(source)
    module = load_generated_module(path)
    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        module.mean(*args, _launcher=interpret_triton_kernel)
        torch.testing.assert_close(
            out, torch.tensor([-1.0, -1.0, -1.0, 5.5, 5.5, 5.5, 5.5, 8.0])
        )
        module.mean(
            x,
            out,
            bound(2**63 + 2),
            bound(2**63 + 1),
            _launcher=interpret_triton_kernel,
        )
        with (
            patch.object(
                module.helion_triton_helpers,
                "device_error",
                side_effect=RuntimeError("unsupported coordinates"),
            ) as fail,
            pytest.raises(InterpreterError, match="unsupported coordinates"),
        ):
            module.mean(
                x,
                out,
                bound(2**63),
                bound(2**63 + 1),
                _launcher=interpret_triton_kernel,
            )
        fail.assert_called_once_with("tiled root coordinates exceed signed Int64")


@skipUnlessBackends(["cute"])
def test_persistent_uint64_root_preserves_its_coordinate_through_the_body():
    @helion.kernel(backend="cute", static_shapes=False)
    def from_literal(hi, out):
        for i in hl.grid(2**63 - 3, hi, 2):
            out[i % 4] = i // 2

    @helion.kernel(backend="cute", static_shapes=False)
    def from_tensors(lo, hi, out, step: hl.constexpr):
        for i in hl.grid(lo, hi, step):
            out[i % 4] = i // 2

    m = 2**63 - 1
    for kernel, begin, end, step in (
        (from_literal, m - 2, m + 1, 2),
        (from_tensors, m, m + 3, 2),
        (from_tensors, m + 2, m - 1, -2),
    ):
        bounds = {"hi": end} if kernel is from_literal else {"lo": begin, "hi": end}
        tensors = [torch.tensor(n, dtype=torch.uint64) for n in bounds.values()]
        out = torch.full((4,), -73)
        args = (*tensors, out) if kernel is from_literal else (*tensors, out, step)
        with cpu_render_target():
            source = cpu_bind(kernel, args).to_code(
                helion.Config(block_sizes=[], pid_type="persistent_blocked")
            )
        # UInt64 tensor storage is a signed 64-bit carrier on CuTe. Replay the
        # actual count, persistent loop, index arithmetic and protected stores.
        registers = {key: [np.uint64(n).view(np.int64)] for key, n in bounds.items()}
        with np.errstate(over="ignore"):
            for hi in (end, begin):
                registers["hi"] = [np.uint64(hi).view(np.int64)]
                expected = torch.full_like(out, -73)
                for i in range(begin, hi, step):
                    expected[i % 4] = i // 2
                out.fill_(-73)
                simulate_independent_fragment(
                    source,
                    {**registers, "_NUM_SM": 1},
                    {"out": out},
                    1,
                    int32=np.int32,
                    int64=np.int64,
                    uint64=np.uint64,
                )
                torch.testing.assert_close(out, expected)

    # A genuinely mixed signed/unsigned domain may span more than 64 bits.
    with (
        cpu_render_target(),
        pytest.raises(helion.exc.InvalidConfig, match="known nonnegative"),
    ):
        cpu_bind(from_tensors, (torch.tensor(-1), tensors[-1], out, 2)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )


@skipUnlessBackends(["cute"])
def test_uint64_grid_keeps_negative_intermediate_results_signed():
    @helion.kernel(backend="cute", static_shapes=False)
    def bounded(lo, out):
        for i in hl.grid(lo, 2):
            out[i % 4] = (i - 1) // 3

    @helion.kernel(backend="cute", static_shapes=False)
    def reduced(lo, hi, out):
        for i in hl.grid(lo, hi):
            out[i % 4] = (i % 7 - 4) // 3

    @helion.kernel(backend="cute", static_shapes=False)
    def unbounded(lo, hi, out):
        for i in hl.grid(lo, hi):
            out[i % 4] = (i - 1) // 3

    config = helion.Config(block_sizes=[], pid_type="persistent_blocked")
    lo = torch.tensor(0, dtype=torch.uint64)
    hi = torch.tensor(2, dtype=torch.uint64)
    out = torch.full((4,), -73)
    with cpu_render_target():
        bounded_src = cpu_bind(bounded, (lo, out)).to_code(config)
        reduced_src = cpu_bind(reduced, (lo, hi, out)).to_code(config)
        with pytest.raises(
            helion.exc.InvalidConfig, match="unbounded UInt64 grid coordinate"
        ):
            cpu_bind(unbounded, (lo, hi, out)).to_code(config)

    for source, stops, expected in (
        (bounded_src, {}, [-1, 0, -73, -73]),
        (reduced_src, {"hi": [np.int64(2)]}, [-2, -1, -73, -73]),
    ):
        out.fill_(-73)
        simulate_independent_fragment(
            source,
            {"lo": [np.int64(0)], **stops, "_NUM_SM": 1},
            {"out": out},
            1,
            int32=np.int32,
            int64=np.int64,
            uint64=np.uint64,
        )
        assert out.tolist() == expected


@skipUnlessBackends(["cute"])
def test_persistent_root_evaluates_host_range_operands_once(tmp_path):
    @helion.kernel(backend="cute", static_shapes=False)
    def from_hosts(lo, hi, out):
        for _ in hl.grid(lo, hi):
            out[0] = 1

    @helion.kernel(backend="cute", static_shapes=False)
    def from_tensors(lo, hi, n, out):
        for i in hl.grid(lo, hi, (n * 2**62) // 3):
            out[i % 8] = i

    out = torch.full((8,), -73)
    tensors = (torch.tensor(1), torch.tensor(6))
    for kernel, traced, cases in (
        (from_hosts, (2, 6, out), [((2**63 - 1, -(2**63), out), 0), ((2, 6, out), 4)]),
        (
            from_tensors,
            (*tensors, 4, out),
            [((*tensors, 4, out), 1), ((*tensors, -4, out), 0)],
        ),
    ):
        with cpu_render_target():
            source = cpu_bind(kernel, traced).to_code(
                helion.Config(block_sizes=[], pid_type="persistent_blocked")
            )
        path = tmp_path / (kernel.fn.__name__ + ".py")
        path.write_text(source)
        module = load_generated_module(path)
        run = getattr(module, kernel.fn.__name__)
        count = _persistent_count(source)
        for args, expected in cases:
            captured = []

            def capture(device, grid, *ops, records=captured, **kw):
                records.append((device, ops))

            with patch.object(helion.runtime, "get_num_sm", return_value=1):
                run(*args, _launcher=capture)
            ((device, ops),) = captured
            scope = dict(
                vars(module), cutlass=SimpleNamespace(Int64=np.int64, Uint64=np.uint64)
            )
            for name, value in zip(
                inspect.signature(device).parameters, ops, strict=True
            ):
                if isinstance(value, torch.Tensor) and value.ndim == 0:
                    scope[name] = [np.int64(value.item())]
                elif isinstance(value, int):
                    scope[name] = np.int64(value)
            with np.errstate(over="ignore", divide="raise", invalid="raise"):
                assert eval(count, scope) == expected


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("case", ["end", "begin", "shadow"])
def test_compound_root_bounds_use_the_python_value_in_the_body(case, tmp_path):
    @helion.kernel(backend="triton", static_shapes=False)
    def from_end(out, n):
        for i in hl.grid((n * 2**62) // (2**62 + 1)):
            out[i] = i + 1

    @helion.kernel(backend="triton", static_shapes=False)
    def from_begin(out, n):
        for i in hl.grid((n * 2**62) // (2**62 + 1), 5):
            out[i] = i + 1

    @helion.kernel(backend="triton", static_shapes=False)
    def shadow(out, len):  # noqa: A002 - a kernel argument may shadow a builtin
        for i in hl.grid(1, len):
            out[i] = i + 1

    kernel, visited = {
        "end": (from_end, range(3)),
        "begin": (from_begin, range(3, 5)),
        "shadow": (shadow, range(1, 4)),
    }[case]
    out = torch.full((8,), -73)
    with cpu_render_target():
        source = cpu_bind(kernel, (out, 4)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    path = tmp_path / (kernel.fn.__name__ + ".py")
    path.write_text(source)
    module = load_generated_module(path)

    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        getattr(module, kernel.fn.__name__)(out, 4, _launcher=interpret_triton_kernel)
    expected = torch.full_like(out, -73)
    for index in visited:
        expected[index] = index + 1
    torch.testing.assert_close(out, expected)


@skipUnlessBackends(["cute"])
def test_empty_cartesian_grid_never_narrows_an_unreachable_axis(tmp_path):
    @helion.kernel(backend="cute", static_shapes=False)
    def write(lo, hi, rows, out):
        for i, j in hl.grid([lo, 0], [hi, rows]):
            out[(i + j) % 8] = i

    out = torch.full((8,), -73)
    with cpu_render_target():
        source = cpu_bind(write, (2, 6, 2, out)).to_code(
            helion.Config(block_sizes=[], pid_type="persistent_blocked")
        )
    path = tmp_path / "cartesian.py"
    path.write_text(source)
    module = load_generated_module(path)

    def capture(fn, grid, *args, **kwargs):
        scope = dict(
            vars(module), cutlass=SimpleNamespace(Int32=np.int32, Int64=np.int64)
        )
        for name, value in zip(inspect.signature(fn).parameters, args, strict=True):
            if isinstance(value, int):
                scope[name] = np.int64(value)
        assert eval(_persistent_count(source), scope) == 0

    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        module.write(-(2**63), 2**63 - 1, 0, out, _launcher=capture)
        with pytest.raises(OverflowError, match="grid axis length"):
            module.write(-(2**63), 2**63 - 1, 1, out, _launcher=capture)


@skipUnlessBackends(["cute"])
def test_persistent_lane_loop_checks_its_raw_extent_before_launch(tmp_path):
    @helion.kernel(backend="cute", static_shapes=False)
    def write(lo, hi, out):
        for t in hl.tile(lo, hi):
            out[t.index % 8] = t.index

    out = torch.zeros(8, dtype=torch.int64)
    with cpu_render_target():
        source = cpu_bind(write, (3, 22, out)).to_code(
            helion.Config(
                block_sizes=[128], num_threads=[32], pid_type="persistent_blocked"
            )
        )
    path = tmp_path / "lane_extent.py"
    path.write_text(source)
    run = load_generated_module(path).write
    calls = []
    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        run(-(2**63) + 1, 0, out, _launcher=lambda *a, **kw: calls.append(a))
        with pytest.raises(OverflowError, match="grid argument"):
            run(-(2**63), 0, out, _launcher=lambda *a, **kw: calls.append(a))
    (args,) = calls
    assert 2**63 - 1 in [v for v in args if type(v) is int]


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("shifted", [False, True])
def test_flattened_lane_loop_preflights_signed_bounds(tmp_path, shifted):
    @helion.kernel(backend="cute", static_shapes=False)
    def edges(n, out, shifted: hl.constexpr):
        start, stop = (n, n + 5) if shifted else (0, n)
        for t in hl.tile(start, stop):
            out[t.index % 8] = t.end // 2

    out = torch.zeros(8, dtype=torch.int64)
    with cpu_render_target():
        source = cpu_bind(edges, (7, out, shifted)).to_code(
            helion.Config(block_sizes=[128], num_threads=[32])
        )
    path = tmp_path / "lane_edges.py"
    path.write_text(source)
    run = load_generated_module(path).edges
    calls = []
    n = 2**63 - 5 if shifted else 2**63
    run(n - 1, out, shifted, _launcher=lambda *a, **kw: calls.append(True))
    with pytest.raises(OverflowError, match="runtime root grid bound"):
        run(n, out, shifted, _launcher=lambda *a, **kw: calls.append(True))
    assert calls == [True]


@skipUnlessBackends(["cute"])
def test_flattened_lane_loop_uses_the_host_start(tmp_path):
    @helion.kernel(backend="cute", static_shapes=False)
    def shifted(out, n):
        for row in hl.tile((n * 2**62) // (2**62 + 1), 131):
            out[row] = row.index + 1

    out = torch.full((135,), -73)
    with cpu_render_target():
        source = cpu_bind(shifted, (out, 4)).to_code(
            helion.Config(block_sizes=[128], num_threads=[32])
        )
    path = tmp_path / "shifted_flat.py"
    path.write_text(source)
    run = load_generated_module(path).shifted

    captured = []

    def capture(fn, grid, *args, block):
        scalars = {
            name: np.int64(value)
            for name, value in zip(inspect.signature(fn).parameters, args, strict=True)
            if isinstance(value, int)
        }
        assert block == (32, 1, 1)
        with np.errstate(over="ignore"):
            captured.append(
                generated_output_address_coverage(
                    source, "out", grid[0], block[0], scalar_args=scalars
                )
            )

    for n in (4, 5):
        run(out, n, _launcher=capture)
        start = (n * 2**62) // (2**62 + 1)
        assert captured.pop() == dict.fromkeys(range(start, 131), 1)


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("matrix", [False, True])
def test_persistent_flattened_lane_loop_uses_the_host_extent(tmp_path, matrix):
    @helion.kernel(backend="cute", static_shapes=False)
    def write(out, n):
        for row in hl.tile(1, 128 + (n * 2**62) // (2**62 + 1)):
            out[row] = row.index

    @helion.kernel(backend="cute", static_shapes=False)
    def copy(data, out, n):
        for row, col in hl.tile([128 + (n * 2**62) // (2**62 + 1), 2]):
            out[row, col] = data[row, col]

    if matrix:
        data = torch.arange(270).reshape(135, 2)
        inputs = (data, torch.full_like(data, -73))
        kernel = copy
        config = helion.Config(
            block_sizes=[64, 2],
            num_threads=[16, 2],
            flatten_loops=[True],
            pid_type="persistent_blocked",
        )
    else:
        inputs = (torch.full((135,), -73),)
        kernel = write
        config = helion.Config(
            block_sizes=[128], num_threads=[32], pid_type="persistent_blocked"
        )
    with cpu_render_target():
        source = cpu_bind(kernel, (*inputs, 4)).to_code(config)
    path = tmp_path / "persistent_flat.py"
    path.write_text(source)
    module = load_generated_module(path)
    count = _persistent_count(source)

    def capture(fn, grid, *args, block):
        scope = {
            **vars(module),
            "cutlass": SimpleNamespace(Int64=np.int64),
            **{
                name: np.int64(value)
                for name, value in zip(
                    inspect.signature(fn).parameters, args, strict=True
                )
                if isinstance(value, int)
            },
        }
        with np.errstate(over="ignore"):
            assert eval(count, scope) == (3 if matrix else 2)

    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        for n in (4, 5):
            getattr(module, kernel.fn.__name__)(*inputs, n, _launcher=capture)


@skipUnlessBackends(["cute"])
def test_persistent_flattened_tile_clamps_each_axis_before_multiplying(tmp_path):
    @helion.kernel(backend="cute", static_shapes=False)
    def copied(data, out, height, max):  # noqa: A002 - kernel can shadow max
        for row, col in hl.tile([height - 10, max - 10]):
            out[row, col] = data[row, col]

    data = torch.arange(600).reshape(20, 30)
    out = torch.full_like(data, -73)
    with cpu_render_target():
        source = cpu_bind(copied, (data, out, 25, 20)).to_code(
            helion.Config(
                block_sizes=[64, 2],
                num_threads=[16, 2],
                flatten_loops=[True],
                pid_type="persistent_blocked",
            )
        )
    path = tmp_path / "clipped.py"
    path.write_text(source)
    module = load_generated_module(path)
    count = _persistent_count(source)

    def capture(fn, grid, *args, block):
        scope = dict(vars(module), cutlass=SimpleNamespace(Int64=np.int64))
        for name, value in zip(inspect.signature(fn).parameters, args, strict=True):
            if isinstance(value, int):
                scope[name] = np.int64(value)
        observed.append(int(eval(count, scope)))

    observed = []
    with patch.object(helion.runtime, "get_num_sm", return_value=1):
        for height, width in ((25, 20), (6, 7), (6, 12), (10, 20), (30, 30)):
            module.copied(data, out, height, width, _launcher=capture)
    assert observed == [2, 0, 0, 0, 4]


@skipUnlessBackends(["triton"])
def test_zero_step_check_is_not_shadowed_by_a_kernel_variable(tmp_path):
    # The check of a zero step raises ValueError through the module's import
    # of ``builtins``, whose alias is no variable of the kernel: a step called
    # ``_global_source0`` (that import's alias in a kernel that imports nothing
    # else) is refused with Python's error, not an AttributeError of the step.
    @helion.kernel(backend="triton", static_shapes=True)
    def stepped(x, _global_source0):
        out = torch.zeros_like(x)
        for i in hl.grid(0, x.size(0), _global_source0):
            out[i] = x[i] + 1
        return out

    x = torch.zeros(8)
    with cpu_render_target():
        bound = cpu_bind(stepped, (x, 2))
        source = bound.to_code(bound.config_spec.default_config())
    path = tmp_path / "stepped.py"
    path.write_text(source)
    run = load_generated_module(path).stepped
    launches = []
    run(x, 2, _launcher=lambda *args, **kwargs: launches.append(args))
    assert len(launches) == 1
    with pytest.raises(ValueError, match="arg 3 must not be zero"):
        run(x, 0, _launcher=lambda *a, **kw: pytest.fail("launched with zero step"))
