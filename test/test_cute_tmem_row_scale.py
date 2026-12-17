"""Verify the per-lane row-factor proof against CuTe's real register tilings."""

from __future__ import annotations

import pytest

pytest.importorskip("cutlass")
pytest.importorskip("cutlass.cute")
pytest.importorskip("cutlass._mlir")

import cutlass
from cutlass import cute
from cutlass._mlir import ir

from helion._compiler.cute.block_scaled_runtime import _registers_own_full_rows
from helion._testing.cute_codegen import forbid_cuda_work

pytestmark = pytest.mark.cpu_only


def test_row_scale_requires_same_row_for_every_register_of_every_lane() -> None:
    with forbid_cuda_work(), ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            width = 32
            atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float32)

            def copy(threads, values):
                return cute.make_tiled_copy_tv(atom, threads, values)

            whole_row = cute.make_layout((1, width))
            rows = copy(cute.make_layout((128, 1)), whole_row)
            mixed = copy(cute.make_layout((16, 8)), cute.make_layout((8, width // 8)))
            permuted = copy(
                cute.make_layout(((4, 32), 1), stride=((32, 1), 0)), whole_row
            )
            assert _registers_own_full_rows(rows, width)
            assert not _registers_own_full_rows(mixed, width)
            assert not _registers_own_full_rows(permuted, width)
            coords = cute.make_identity_tensor((128, width))
            # A check restricted to register zero of thread zero cannot
            # distinguish either unsuitable mapping from the supported one.
            for candidate in (mixed, permuted):
                assert candidate.get_slice(0).partition_D(coords)[0] == (0, 0)
            assert mixed.get_slice(0).partition_D(coords)[1][0] != 0
            assert any(
                permuted.get_slice(t).partition_D(coords)[0][0] != t for t in range(128)
            )
