from __future__ import annotations

from contextlib import nullcontext
import operator
import unittest
from unittest.mock import patch

import pytest
import torch
from torch.overrides import TorchFunctionMode

import helion
from helion import _compat
from helion._testing import DEVICE
from helion._testing import HALF_DTYPE
from helion._testing import RefEagerTestBase
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import matchesBackends
from helion._testing import skipIfMetal
from helion._testing import skipIfTileIR
from helion._testing import skipIfXPU
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessTensorDescriptor
import helion.language as hl


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not expose the static_ranges configuration slot")
def test_saved_static_range_keeps_its_single_write():
    @helion.kernel(
        backend="triton",
        static_shapes=True,
        index_dtype=torch.int32,
        config=helion.Config(block_sizes=[], static_ranges=[True]),
    )
    def write(out):
        for row in hl.grid(out.size(0)):
            for i in hl.grid(2**31 - 2, 2**31, 2):
                out[row, i & 3] = row + 1

    out = torch.full((2, 4), -73, dtype=torch.int32, device=DEVICE)
    write(out)
    assert out.tolist() == [[-73, -73, 1, -73], [-73, -73, 2, -73]]


@skipUnlessBackends(["cute"])
def test_ragged_dynamic_tile_end():
    @helion.kernel(
        backend="cute", static_shapes=False, config=helion.Config(block_sizes=[])
    )
    def write(out):
        for tile in hl.tile(out.size(0), block_size=4):
            out[tile] = tile.end

    out = torch.zeros(9, device=DEVICE, dtype=torch.int32)
    write(out)
    assert out.tolist() == [4] * 4 + [8] * 4 + [9]


@skipUnlessBackends(["cute"])
def test_flattened_tile_mask_across_int32():
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        config=helion.Config(block_sizes=[4], num_threads=[2]),
    )
    def write(out):
        for tile in hl.tile(2**31 - 6, 2**31 - 1):
            out[(tile.index.to(torch.int64) - (2**31 - 6)) % 8] = 1

    out = torch.zeros(8, device=DEVICE, dtype=torch.int32)
    write(out)
    assert out.tolist() == [1] * 5 + [0] * 3


@skipUnlessBackends(["cute"])
def test_explicit_tile_masks_padded_int64_lanes_by_their_relative_offsets():
    @helion.kernel(
        backend="cute", static_shapes=True, config=helion.Config(block_sizes=[])
    )
    def write(out):
        for tile in hl.tile(2**63 - 6, 2**63 - 1, block_size=4):
            out[(tile.index.to(torch.int64) - (2**63 - 6)) % 8] = 1

    out = torch.zeros(8, device=DEVICE, dtype=torch.int32)
    write(out)
    assert out.tolist() == [1] * 5 + [0] * 3


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("literal_start", [False, True])
def test_shifted_dynamic_tile_masks_wrapped_int64_lanes(literal_start):
    @helion.kernel(
        backend="cute",
        static_shapes=False,
        config=helion.Config(block_sizes=[4], num_threads=[2]),
    )
    def write(out, start, stop, literal: hl.constexpr):
        origin = 2**63 - 6 if literal else start
        for tile in hl.tile(origin, stop):
            out[(tile.index.to(torch.int64) - origin) % 8] = 1

    out = torch.zeros(8, device=DEVICE, dtype=torch.int32)
    write(out, 2**63 - 6, 2**63 - 1, literal_start)
    assert out.tolist() == [1] * 5 + [0] * 3


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("bound_type", ["uint32", "uint64", "int64", "python"])
def test_shifted_tile_with_unsigned_endpoint(bound_type):
    @helion.kernel(
        static_shapes=False,
        config=helion.Config(block_sizes=[], pid_type="persistent_blocked"),
    )
    def fill(out, bound, wide: hl.constexpr):
        if wide:
            start, stop = bound, 2**63
        else:
            start, stop = -1, bound
        for tile in hl.tile(start, stop, block_size=4):
            out[tile.index & 7] = tile.end // 2

    wide = bound_type != "uint32"
    start, stop = (2**63 - 5, 2**63) if wide else (-1, 4)
    bound = start
    if bound_type != "python":
        bound = torch.tensor(
            start if wide else stop,
            dtype=getattr(torch, bound_type),
            device=DEVICE,
        )
    out = torch.full((8,), -73, dtype=torch.int64, device=DEVICE)
    if wide and matchesBackends(["tileir"]):
        # TileIR's grid coordinates must fit signed Int64 before a division.
        with pytest.raises(helion.exc.InvalidConfig, match="unbounded UInt64"):
            fill(out, bound, wide)
        return
    fill(out, bound, wide)
    expected = [-73] * 8
    for base in range(start, stop, 4):
        end = min(base + 4, stop)
        for i in range(base, end):
            expected[i % 8] = end // 2
    assert out.tolist() == expected


@skipUnlessBackends(["cute"])
def test_nd_shifted_dynamic_tile_masks_wrapped_int64_lanes():
    @helion.kernel(
        backend="cute",
        static_shapes=False,
        config=helion.Config(block_sizes=[4, 2], num_threads=[2, 1]),
    )
    def write(out, origin):
        for row, col in hl.tile([origin, 0], [origin + 5, 2]):
            out[(row.index.to(torch.int64) - origin) % 8, col] = 1

    out = torch.zeros(8, 2, device=DEVICE, dtype=torch.int32)
    write(out, 2**63 - 6)
    assert out.tolist() == [[1, 1]] * 5 + [[0, 0]] * 3


def grid_2d_pytorch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    bi, bj, m, k = x.size()
    k2, n = y.size()
    assert k == k2, f"size mismatch {k} != {k2}"
    out = torch.empty(
        bi,
        bj,
        m,
        n,
        dtype=torch.promote_types(x.dtype, y.dtype),
        device=x.device,
    )
    for i in range(bi):
        for j in range(bj):
            out[i, j] = torch.mm(x[i, j], y)
    return out


def _host_arange_for_grid(
    start: float,
    stop: float,
    step: float,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    return torch.arange(start, stop, step, dtype=dtype, device=device)


class _RangePanel:
    class _Sequence:
        def __get__(self, instance, owner) -> torch.Tensor:
            return torch.arange(2**53, 2**53 + 3, dtype=torch.float32)

    positions = _Sequence()


def _empty_arange_after_index_check(n: int) -> int:
    operator.index(n)
    return torch.arange(2**53 + 1, 2**53, dtype=torch.float32).numel()


_GLOBAL_RANGE_START = 2**53
_GLOBAL_RANGE_STOP = _GLOBAL_RANGE_START + 3


def _range_with_global_bounds(device):
    return torch.arange(
        _GLOBAL_RANGE_START, _GLOBAL_RANGE_STOP, dtype=torch.float32, device=device
    )


def _range_with_default_bounds(device, start=2**53, stop=2**53 + 3):
    return torch.arange(start, stop, dtype=torch.float32, device=device)


class TestGrid(RefEagerTestBase, TestCase):
    @unittest.skipUnless(
        DEVICE is not None and DEVICE.type in ("cpu", "cuda", "xpu"),
        "uses executed host range metadata",
    )
    def test_read_a_range_extent_before_rebinding_its_name(self) -> None:
        @helion.kernel(config=helion.Config(block_sizes=[]), static_shapes=True)
        def write(x):
            positions = torch.arange(
                2**53, 2**53 + 4, dtype=torch.float32, device=x.device
            )
            out = torch.full((positions.numel(),), -73, dtype=x.dtype, device=x.device)
            positions = torch.arange(1, dtype=torch.float32, device=x.device)
            for t in hl.tile(out.size(0), block_size=1):
                out[t] = 17
            return out

        x = torch.empty(1, dtype=torch.int32, device=DEVICE)
        torch.testing.assert_close(write(x), x.new_full((4,), 17))

    @unittest.skipUnless(
        DEVICE is not None and DEVICE.type in ("cpu", "cuda", "xpu"),
        "uses executed host range metadata",
    )
    def test_a_selected_range_supplies_its_actual_extent(self) -> None:
        @helion.kernel(config=helion.Config(block_sizes=[]), static_shapes=True)
        def write(x, out, choose: hl.constexpr):
            """Read the selected range after a compile-time assignment."""
            p: torch.Tensor = torch.arange(3, dtype=torch.float32, device=x.device)
            if choose:
                p = torch.arange(2**53, 2**53 + 3, dtype=torch.float32, device=x.device)
            q = torch.arange(2**53, 2**53 + 2, dtype=torch.float32, device=x.device)
            for t in hl.tile((p if choose else q).numel(), block_size=1):
                out[t] = 17
            return out

        x = torch.empty(1, dtype=torch.int32, device=DEVICE)
        for choose, n in ((True, 4), (False, 2)):
            out = x.new_full((8,), -73)
            expected = out.clone()
            expected[:n] = 17
            torch.testing.assert_close(write(x, out, choose), expected)

    @unittest.skipUnless(
        DEVICE is not None and DEVICE.type in ("cpu", "cuda", "xpu"),
        "native CPU/CUDA/XPU arange size rules",
    )
    def test_a_captured_extent_survives_a_constexpr_scalar_assignment(self) -> None:
        @helion.kernel(config=helion.Config(block_sizes=[]), static_shapes=True)
        def mark(x, out, range_first: hl.constexpr, choose: hl.constexpr):
            a = torch.arange(3, device=x.device)
            p = torch.arange(2**53, 2**53 + 3, dtype=torch.float32, device=x.device)
            if range_first:
                n = p.numel()
                if choose:
                    n = a.numel()
            else:
                n = a.numel()
                if choose:
                    n = p.numel()
            saved = n + 1
            n = 0
            for t in hl.tile(saved - 1, block_size=1):
                out[t] = 17
            return out

        x = torch.ones(8, dtype=torch.int32, device=DEVICE)
        for range_first in (False, True):
            for choose in (False, True):
                out = torch.full_like(x, -73)
                expected = out.clone()
                expected[: 4 if range_first != choose else 3] = 17
                torch.testing.assert_close(mark(x, out, range_first, choose), expected)

    @unittest.skipUnless(
        DEVICE is not None and DEVICE.type in ("cpu", "cuda", "xpu"),
        "native CPU/CUDA/XPU arange size rules",
    )
    def test_a_constructed_shape_and_numeric_extent_keep_the_selected_value(
        self,
    ) -> None:
        @helion.kernel(config=helion.Config(block_sizes=[]), static_shapes=True)
        def write(x, out, choose: hl.constexpr):
            a = torch.arange(3, device=x.device)
            p = torch.arange(2**53, 2**53 + 3, dtype=torch.float32, device=x.device)
            dims = (a.numel(),)
            value = a.numel()
            if choose:
                dims = (p.numel(),)
                value = p.numel() * 1.0
            saved = dims[0] + 1
            dims = (0,)
            for t in hl.tile(saved - 1, block_size=1):
                out[t] = value
            return out

        x = torch.ones(1, device=DEVICE)
        for choose, n in ((True, 4), (False, 3)):
            out = x.new_full((8,), -73)
            expected = out.clone()
            expected[:n] = n
            torch.testing.assert_close(write(x, out, choose), expected)

    @unittest.skipUnless(
        DEVICE is not None and DEVICE.type in ("cpu", "cuda", "xpu"),
        "requires a real host range",
    )
    def test_a_selected_device_allocation_preserves_its_original_rank_scope(
        self,
    ) -> None:
        class TwoRows(TorchFunctionMode):
            def __torch_function__(self, fn, types, args=(), kwargs=None):
                if fn is torch.arange and args[:2] == (2**53 - 3, 2**53):
                    return fn(0, 6, **(kwargs or {})).reshape(2, 3)
                return fn(*args, **(kwargs or {}))

        @helion.kernel(config=helion.Config(block_sizes=[]), static_shapes=True)
        def write(x, out, use_shape: hl.constexpr):
            p = torch.arange(2**53 - 3, 2**53, dtype=torch.float32, device=x.device)
            if use_shape:
                y = torch.empty(p.shape, dtype=x.dtype, device=x.device)
            else:
                y = torch.empty((3,), dtype=x.dtype, device=x.device)
            n = p.numel()
            for t in hl.tile(8, block_size=8):
                out[t] = n - 3 * y[..., 0].numel()
                if not use_shape:
                    for y in hl.grid(1):
                        out[t] += y
            return out

        x = torch.ones(8, device=DEVICE)
        out = torch.full_like(x, -73)
        expected = torch.zeros_like(x)
        torch.testing.assert_close(write(x, out, True), expected)
        out.fill_(-73)
        with TwoRows():
            result = write(x, out, True)
        torch.testing.assert_close(result, expected)

    @unittest.skipUnless(
        DEVICE is not None and DEVICE.type in ("cpu", "cuda", "xpu"),
        "native CPU/CUDA/XPU arange size rules",
    )
    def test_a_selected_allocation_retains_its_constructed_range_extent(self) -> None:
        @helion.kernel(config=helion.Config(block_sizes=[]), static_shapes=True)
        def write(x, choose: hl.constexpr):
            y = torch.empty((3,), dtype=x.dtype, device=x.device)
            p = torch.arange(2**53, 2**53 + 3, dtype=torch.float32, device=x.device)
            if choose:
                y = torch.empty((p.numel(),), dtype=x.dtype, device=x.device)
            n = p.numel()
            m = y.size(0)
            for t in hl.tile(8, block_size=8):
                x[t] = n - m
            return x

        x = torch.zeros(8, dtype=torch.int32, device=DEVICE)
        for choose, value in ((True, 0), (False, 1)):
            x.fill_(-73)
            torch.testing.assert_close(write(x, choose), torch.full_like(x, value))

    @unittest.skipUnless(
        DEVICE is not None and DEVICE.type in ("cpu", "cuda", "xpu"),
        "native host range allocation",
    )
    def test_fixed_rank_choices_keep_the_range_bound(self) -> None:
        @helion.kernel(config=helion.Config(block_sizes=[]), static_shapes=True)
        def write(x, choose: hl.constexpr):
            p = torch.arange(2**53, 2**53 + 3, dtype=torch.float32, device=x.device)
            if choose:
                y = x
                dims = x.shape
            else:
                y = torch.full((8,), -73, dtype=x.dtype, device=x.device)
                dims = (8,)
            other = torch.full(dims, -73, dtype=x.dtype, device=x.device)
            for t in hl.tile(p.numel(), block_size=1):
                y[t] = 17
                other[t] = 23
            return y, other

        x = torch.full((8,), -73, dtype=torch.int32, device=DEVICE)
        for choose in (False, True):
            x.fill_(-73)
            y, other = write(x, choose)
            for result, value in ((y, 17), (other, 23)):
                expected = torch.full_like(x, -73)
                expected[:4] = value
                torch.testing.assert_close(result, expected)
            caller_expected = torch.full_like(x, -73)
            if choose:
                caller_expected[:4] = 17
            torch.testing.assert_close(x, caller_expected)

    @unittest.skipUnless(
        DEVICE is not None and DEVICE.type in ("cpu", "cuda", "xpu"),
        "native CPU/CUDA/XPU arange size rules",
    )
    def test_a_tuple_repetition_retains_the_original_shape_computation(self) -> None:
        @helion.kernel(config=helion.Config(block_sizes=[]), static_shapes=True)
        def mark(x):
            p = torch.arange(2**53, 2**53 + 3, dtype=torch.float32, device=x.device)
            y = torch.empty((2,) * p.numel(), dtype=x.dtype, device=x.device)
            count = p.numel()
            groups = y.numel() // 8
            for t in hl.tile(8, block_size=8):
                x[t] = count - groups
            return x

        x = torch.zeros(8, dtype=torch.int32, device=DEVICE)
        torch.testing.assert_close(mark(x), torch.full_like(x, 2))

    @unittest.skipUnless(
        DEVICE is not None and DEVICE.type in ("cpu", "cuda", "xpu"),
        "native CPU/CUDA/XPU arange size rules",
    )
    def test_a_range_dependent_host_assignment_keeps_its_executed_length(self) -> None:
        @helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[]))
        def write(x, out):
            p = torch.arange(2**53, 2**53 + 3, dtype=torch.float32, device=x.device)
            rows = p.numel()
            if rows == 4:
                rows = 3
            for t in hl.tile(rows, block_size=1):
                out[t] = 17
            return out

        x = torch.empty(1, device=DEVICE)
        out = torch.full((8,), -73, dtype=torch.int32, device=DEVICE)
        expected = torch.full_like(out, -73)
        expected[:3] = 17
        torch.testing.assert_close(write(x, out), expected, rtol=0, atol=0)

    @unittest.skipUnless(
        DEVICE is not None and DEVICE.type == "cuda", "uses a nested CUDA launch input"
    )
    def test_host_arange_uses_the_extent_of_the_emitted_factory(self) -> None:
        @helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[]))
        def mark(group, carrier, explicit: hl.constexpr):
            out = group[0]
            if explicit:
                positions = torch.arange(
                    2**53, 2**53 + 3, dtype=torch.float32, device=out.device
                )
            else:
                positions = torch.arange(2**53, 2**53 + 3, dtype=torch.float32)
            for row, col in hl.tile([positions.numel(), 128], block_size=[1, 128]):
                out[row, col] = 29
            return positions, out

        cpu, meta = torch.device("cpu"), torch.device("meta")
        # Reuse the same binding while the device of the secondary tensor changes.
        for device, explicit in (
            (cpu, False),
            (meta, False),
            (DEVICE, False),
            (meta, True),
        ):
            with self.subTest(device=device, explicit=explicit):
                backing = torch.full((8, 128), -91, dtype=torch.int32, device=DEVICE)
                carrier = torch.empty((1,), device=device)
                positions, result = mark((backing,), carrier, explicit)
                target = positions.device
                rows = torch.arange(
                    2**53, 2**53 + 3, dtype=torch.float32, device=target
                ).numel()
                self.assertEqual(positions.numel(), rows)
                expected = torch.full_like(backing, -91)
                expected[:rows] = 29
                torch.testing.assert_close(result, expected)

    @unittest.skipUnless(
        DEVICE is not None and DEVICE.type in ("cpu", "cuda", "xpu"),
        "checks the native host extent and contiguous layout",
    )
    def test_a_named_range_sizes_the_trailing_dimension(self) -> None:
        @helion.kernel(config=helion.Config(block_sizes=[]), static_shapes=True)
        def write(x):
            p = torch.arange(2**53, 2**53 + 3, dtype=torch.float32, device=x.device)
            out = torch.full((128, p.numel()), -73, dtype=x.dtype, device=x.device)
            for rows, cols in hl.tile(out.size(), block_size=[16, 2]):
                out[rows, cols] = 100 * rows.index[:, None] + cols.index[None, :]
            return out

        x = torch.arange(128, dtype=torch.int32, device=DEVICE)
        expected = 100 * x[:, None] + x[None, :4]
        torch.testing.assert_close(write(x), expected, rtol=0, atol=0)

    @unittest.skipUnless(
        DEVICE is not None and DEVICE.type == "cuda",
        "uses a real CUDA range under a caller mode",
    )
    def test_range_extent_uses_the_emitted_value_in_either_binding_order(self) -> None:
        class ShorterRange(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if (
                    func is torch.arange
                    and len(args) >= 2
                    and all(type(x) is int for x in args[:2])
                    and args[:2] == (2**53, 2**53 + 3)
                ):
                    return func(0, 6, **(kwargs or {})).reshape(2, 3)
                return func(*args, **(kwargs or {}))

        def write(x, out, spelling: hl.constexpr):
            if spelling == "defaults":
                p = _range_with_default_bounds(x.device)
            elif spelling == "globals":
                p = _range_with_global_bounds(x.device)
            else:
                p = torch.arange(2**53, 2**53 + 3, dtype=torch.float32, device=x.device)
            dims = p.shape
            if spelling == "direct":
                dims = p.shape
            shaped = torch.empty(dims, dtype=x.dtype, device=x.device)
            columns = p.shape[-1]
            for tile in hl.tile(shaped.numel(), block_size=1):
                out[tile] = columns
            return out

        x = torch.empty(1, device=DEVICE)
        out = torch.empty(8, dtype=torch.int32, device=DEVICE)
        for spelling in ("direct", "defaults", "globals"):
            for mode_first in (False, True):
                op = helion.kernel(
                    write, config=helion.Config(block_sizes=[]), static_shapes=True
                )
                for active in (mode_first, not mode_first, mode_first):
                    out.fill_(-73)
                    expected = torch.full_like(out, -73)
                    expected[: 6 if active else 4] = 3 if active else 4
                    with ShorterRange() if active else nullcontext():
                        actual = op(x, out, spelling)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @unittest.skipUnless(
        DEVICE is not None and DEVICE.type in ("cpu", "cuda", "xpu"),
        "native CPU/CUDA/XPU arange size rules",
    )
    def test_large_integer_endpoints_keep_the_host_arange_length(self):
        @helion.kernel(static_shapes=True)
        def select(x):
            positions = torch.arange(
                2**53, 2**53 + 3, dtype=torch.float32, device=x.device
            )
            out = torch.empty((positions.size(0), 128), dtype=x.dtype, device=x.device)
            for row, col in hl.tile(out.size(), block_size=[1, 128]):
                out[row, col] = (
                    hl.full([row, col], 7.0, dtype=x.dtype) + x[col][None, :]
                )
            return out

        x = torch.arange(128, dtype=torch.float32, device=DEVICE)
        expected_rows = torch.arange(
            2**53, 2**53 + 3, dtype=x.dtype, device=x.device
        ).numel()
        _, actual = code_and_output(select, (x,))
        self.assertEqual(tuple(actual.shape), (expected_rows, 128))
        torch.testing.assert_close(
            actual, (x + 7).expand(expected_rows, 128), rtol=0, atol=0
        )

    @unittest.skipUnless(
        DEVICE is not None and DEVICE.type in ("cpu", "cuda"),
        "native CPU/CUDA arange size rules",
    )
    # XPU raises on empty/reversed large-integer torch.arange bounds here.
    def test_host_arange_bounds_apply_inside_helpers_and_respect_meta(self) -> None:
        @helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[]))
        def mark(
            backing,
            start: hl.constexpr,
            stop: hl.constexpr,
            step: hl.constexpr,
            helper: hl.constexpr,
            meta: hl.constexpr,
            dtype: hl.constexpr,
        ):
            device = "meta" if meta else backing.device
            if helper:
                positions = _host_arange_for_grid(start, stop, step, device, dtype)
            else:
                positions = torch.arange(start, stop, step, dtype=dtype, device=device)
            for row, col in hl.tile(
                [positions.size(0), backing.size(1)], block_size=[1, 128]
            ):
                backing[row, col] = 19
            return backing

        n = 2**53
        # Each row exercises a distinct dtype, device or binary64 boundary in ATen.
        for start, stop, step, helper, meta, dtype in (
            (n, n + 3, 1, True, False, torch.float32),
            (n, n + 3, 1.0, False, False, torch.float32),
            (n, n + 3, 1, False, True, torch.float32),
            (n + 1, n, 1, False, False, torch.float32),
            (n, n + 1, -1, True, False, torch.float32),
            (n, n + 3, 0.75, True, False, torch.int32),
            (2**63 - 5, 2**63 - 1, 1, False, False, torch.int32),
            (False, n + 1, n, False, False, torch.float32),
            (2**63 - 1, float(2**63), -1, True, False, torch.int32),
            (n, n + 3, 1.0, True, False, torch.int64),
            (False, n + 1, n, True, False, torch.int64),
            (n + 1, n, 2, False, False, torch.int64),
            (0, 4, 2**63 - 1, False, False, torch.int64),
            (2**63 - 2, float(2**63), 1, False, False, torch.int64),
        ):
            with self.subTest(
                start=start, stop=stop, step=step, helper=helper, meta=meta
            ):
                backing = torch.full((6, 128), -7, dtype=torch.int32, device=DEVICE)
                rows = _host_arange_for_grid(
                    start, stop, step, "meta" if meta else backing.device, dtype
                ).numel()
                expected = torch.full_like(backing, -7)
                expected[:rows] = 19
                torch.testing.assert_close(
                    mark(backing, start, stop, step, helper, meta, dtype), expected
                )

        backing = torch.full((6, 128), -7, dtype=torch.int32, device=DEVICE)
        for start, stop, step in ((n + 2, n, 1), (n, n + 2, -1)):
            with self.assertRaisesRegex(
                RuntimeError, "upper bound and lower bound inconsistent"
            ):
                mark(backing, start, stop, step, True, False, torch.float32)
        self.assertTrue((backing == -7).all())

    @unittest.skipUnless(
        DEVICE is not None and DEVICE.type in ("cpu", "cuda"),
        "native CPU/CUDA arange size rules",
    )
    # XPU triggers ShapeSpecializingCall on the empty arange retry path.
    def test_host_arange_in_a_descriptor_and_shape_retry(self) -> None:
        @helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[]))
        def mark(out):
            rows = _RangePanel.positions.size(0)
            empty = _empty_arange_after_index_check(out.size(1))
            for row, col in hl.tile([rows, out.size(1)], block_size=[1, 128]):
                out[row, col] = 19 + empty
            return out

        backing = torch.full((6, 128), -7, dtype=torch.int32, device=DEVICE)
        expected = torch.full_like(backing, -7)
        expected[:4] = 19
        torch.testing.assert_close(mark(backing), expected)

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @patch.object(_compat, "_min_dot_size", lambda *args: (16, 16, 16))
    @skipIfXPU("Timeout on XPU")
    def test_grid_1d(self):
        @helion.kernel(static_shapes=True)
        def grid_1d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            b, m, k = x.size()
            k2, n = y.size()
            assert k == k2, f"size mismatch {k} != {k2}"
            out = torch.empty(
                b, m, n, dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
            )
            for i in hl.grid(b):
                for tile_m, tile_n in hl.tile([m, n]):
                    acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                    for tile_k in hl.tile(k):
                        acc = torch.addmm(acc, x[i, tile_m, tile_k], y[tile_k, tile_n])
                    out[i, tile_m, tile_n] = acc
            return out

        def grid_1d_pytorch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            b, m, k = x.size()
            k2, n = y.size()
            assert k == k2, f"size mismatch {k} != {k2}"
            out = torch.empty(
                b, m, n, dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
            )
            for i in range(b):
                out[i] = torch.mm(x[i], y)
            return out

        args = (
            torch.randn([8, 16, 32], device=DEVICE, dtype=HALF_DTYPE),
            torch.randn([32, 4], device=DEVICE, dtype=HALF_DTYPE),
        )
        code, result = code_and_output(grid_1d, args)
        torch.testing.assert_close(result, grid_1d_pytorch(args[0], args[1]))

        # test again with block_ptr indexing
        code, result = code_and_output(
            grid_1d, args, block_sizes=[16, 16, 16], indexing="tensor_descriptor"
        )
        torch.testing.assert_close(result, grid_1d_pytorch(args[0], args[1]))

    @skipUnlessTensorDescriptor("Tensor descriptor support is required")
    @skipIfXPU("XPU tensor descriptor path has accuracy issue for this grid test")
    def test_grid_2d_idx_list(self):
        @helion.kernel(static_shapes=True)
        def grid_2d_idx_list(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            bi, bj, m, k = x.size()
            k2, n = y.size()
            assert k == k2, f"size mismatch {k} != {k2}"
            out = torch.empty(
                bi,
                bj,
                m,
                n,
                dtype=torch.promote_types(x.dtype, y.dtype),
                device=x.device,
            )
            for i, j in hl.grid([bi, bj]):
                for tile_m, tile_n in hl.tile([m, n]):
                    acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                    for tile_k in hl.tile(k):
                        acc = torch.addmm(
                            acc, x[i, j, tile_m, tile_k], y[tile_k, tile_n]
                        )
                    out[i, j, tile_m, tile_n] = acc
            return out

        args = (
            torch.randn([3, 4, 64, 32], device=DEVICE, dtype=HALF_DTYPE),
            torch.randn([32, 16], device=DEVICE, dtype=HALF_DTYPE),
        )

        code, result = code_and_output(grid_2d_idx_list, args)
        torch.testing.assert_close(result, grid_2d_pytorch(args[0], args[1]))

        code, result = code_and_output(
            grid_2d_idx_list,
            args,
            block_sizes=[64, 16, 16],
            indexing="tensor_descriptor",
        )
        torch.testing.assert_close(result, grid_2d_pytorch(args[0], args[1]))

    @skipIfMetal("aten.addmm not yet registered for Metal backend")
    def test_grid_2d_idx_nested(self):
        @helion.kernel(static_shapes=True)
        def grid_2d_idx_nested(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            bi, bj, m, k = x.size()
            k2, n = y.size()
            assert k == k2, f"size mismatch {k} != {k2}"
            out = torch.empty(
                bi,
                bj,
                m,
                n,
                dtype=torch.promote_types(x.dtype, y.dtype),
                device=x.device,
            )
            for i in hl.grid(bi):
                for j in hl.grid(bj):
                    for tile_m, tile_n in hl.tile([m, n]):
                        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                        for tile_k in hl.tile(k):
                            acc = torch.addmm(
                                acc, x[i, j, tile_m, tile_k], y[tile_k, tile_n]
                            )
                        out[i, j, tile_m, tile_n] = acc
            return out

        args = (
            torch.randn([3, 4, 64, 32], device=DEVICE, dtype=HALF_DTYPE),
            torch.randn([32, 16], device=DEVICE, dtype=HALF_DTYPE),
        )
        # Pin the small (mma.sync) config this test used before the H100 matmul seed
        # heuristic began promoting a [64, 16, 16] default. That default tiles M in a
        # single 64-wide block, which Triton lowers to a Hopper WGMMA (wgmma.mma_async);
        # Triton miscompiles that WGMMA inside this nested-hl.grid sequential loop on sm90
        # (every loop iteration returns iteration 0's result). Pinning keeps this test
        # checking nested-grid correctness, decoupled from the matmul heuristic default.
        code, result = code_and_output(
            grid_2d_idx_nested, args, block_sizes=[16, 16, 16]
        )
        torch.testing.assert_close(result, grid_2d_pytorch(args[0], args[1]))

    @skipIfMetal("BUG: hl.grid begin/end broken with PerThreadNDTileStrategy on Metal")
    def test_grid_begin_end(self):
        @helion.kernel(autotune_effort="none")
        def grid_begin_end(x: torch.Tensor) -> torch.Tensor:
            n = x.size(0)
            out = torch.zeros_like(x)
            for i in hl.grid(2, n - 2):  # grid(begin, end)
                out[i] = x[i] * 2
            return out

        def grid_begin_end_pytorch(x: torch.Tensor) -> torch.Tensor:
            n = x.size(0)
            out = torch.zeros_like(x)
            for i in range(2, n - 2):
                out[i] = x[i] * 2
            return out

        x = torch.randn([16], device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(grid_begin_end, (x,))
        torch.testing.assert_close(result, grid_begin_end_pytorch(x))

    @skipIfMetal("BUG: hl.grid begin/end broken with PerThreadNDTileStrategy on Metal")
    def test_grid_begin_end_step(self):
        @helion.kernel(autotune_effort="none")
        def grid_begin_end_step(x: torch.Tensor) -> torch.Tensor:
            n = x.size(0)
            out = torch.zeros_like(x)
            for i in hl.grid(0, n, 2):  # grid(begin, end, step)
                out[i] = x[i] * 2
            return out

        def grid_begin_end_step_pytorch(x: torch.Tensor) -> torch.Tensor:
            n = x.size(0)
            out = torch.zeros_like(x)
            for i in range(0, n, 2):
                out[i] = x[i] * 2
            return out

        x = torch.randn([16], device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(grid_begin_end_step, (x,))
        torch.testing.assert_close(result, grid_begin_end_step_pytorch(x))

    @skipIfMetal("BUG: hl.grid begin/end broken with PerThreadNDTileStrategy on Metal")
    def test_grid_end_step_kwarg(self):
        @helion.kernel(autotune_effort="none")
        def grid_end_step_kwarg(x: torch.Tensor) -> torch.Tensor:
            n = x.size(0)
            out = torch.zeros_like(x)
            for i in hl.grid(n, step=2):  # grid(end, step=step)
                out[i] = x[i] * 2
            return out

        def grid_end_step_kwarg_pytorch(x: torch.Tensor) -> torch.Tensor:
            n = x.size(0)
            out = torch.zeros_like(x)
            for i in range(0, n, 2):
                out[i] = x[i] * 2
            return out

        x = torch.randn([16], device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(grid_end_step_kwarg, (x,))
        torch.testing.assert_close(result, grid_end_step_kwarg_pytorch(x))

    def test_grid_multidim_begin_end(self):
        @helion.kernel(autotune_effort="none")
        def grid_multidim_begin_end(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.zeros_like(x)
            for i, j in hl.grid(
                [1, 1], [m - 1, n - 1]
            ):  # multidimensional grid(begin, end)
                out[i, j] = x[i, j] * 2
            return out

        def grid_multidim_begin_end_pytorch(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.zeros_like(x)
            for i in range(1, m - 1):
                for j in range(1, n - 1):
                    out[i, j] = x[i, j] * 2
            return out

        x = torch.randn([8, 8], device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(grid_multidim_begin_end, (x,))
        torch.testing.assert_close(result, grid_multidim_begin_end_pytorch(x))

    def test_grid_multidim_begin_end_step(self):
        @helion.kernel(autotune_effort="none")
        def grid_multidim_begin_end_step(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.zeros_like(x)
            for i, j in hl.grid(
                [0, 0], [m, n], [2, 3]
            ):  # multidimensional grid(begin, end, step)
                out[i, j] = x[i, j] * 2
            return out

        def grid_multidim_begin_end_step_pytorch(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.zeros_like(x)
            for i in range(0, m, 2):
                for j in range(0, n, 3):
                    out[i, j] = x[i, j] * 2
            return out

        x = torch.randn([8, 9], device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(grid_multidim_begin_end_step, (x,))
        torch.testing.assert_close(result, grid_multidim_begin_end_step_pytorch(x))

    def test_tile_begin_end(self):
        @helion.kernel(autotune_effort="none")
        def tile_begin_end(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile in hl.tile(2, 10):  # tile(begin, end) - simple range [2, 10)
                out[tile] = x[tile] * 2
            return out

        def tile_begin_end_pytorch(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            # Tile should process all indices in range [2, 10) in chunks
            for i in range(2, 10):
                out[i] = x[i] * 2
            return out

        x = torch.randn([15], device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(tile_begin_end, (x,), block_size=4)
        torch.testing.assert_close(result, tile_begin_end_pytorch(x))

    def test_range_as_grid_basic(self):
        """Test that range() works as an alias for hl.grid() in device code."""

        @helion.kernel(autotune_effort="none")
        def range_kernel(x: torch.Tensor) -> torch.Tensor:
            batch = x.size(0)
            out = x.new_zeros(batch)
            for tile_batch in hl.tile(batch):
                for i in range(10):  # This should work now as alias for hl.grid(10)
                    out[tile_batch] += x[tile_batch] + i
            return out

        x = torch.randn(35, device=DEVICE)

        # Reference: sum over i of (x + i) = 10*x + sum(0..9) = 10*x + 45
        expected = 10 * x + 45

        code, result = code_and_output(range_kernel, (x,))
        torch.testing.assert_close(result, expected)

    def test_range_with_begin_end(self):
        """Test that range(begin, end) works as alias for hl.grid(begin, end)."""

        @helion.kernel(autotune_effort="none")
        def range_begin_end_kernel(x: torch.Tensor) -> torch.Tensor:
            batch = x.size(0)
            out = x.new_zeros(batch)
            for tile_batch in hl.tile(batch):
                for i in range(2, 7):  # range(begin, end)
                    out[tile_batch] += x[tile_batch] * i
            return out

        x = torch.randn(20, device=DEVICE)

        # Reference: x * sum(range(2, 7)) = x * sum(2,3,4,5,6) = x * 20
        expected = x * 20

        code, result = code_and_output(range_begin_end_kernel, (x,))
        torch.testing.assert_close(result, expected)

    def test_range_with_step(self):
        """Test that range(begin, end, step) works as alias for hl.grid(begin, end, step)."""

        @helion.kernel(autotune_effort="none")
        def range_step_kernel(x: torch.Tensor) -> torch.Tensor:
            batch = x.size(0)
            out = x.new_zeros(batch)
            for tile_batch in hl.tile(batch):
                for i in range(1, 10, 2):  # range(begin, end, step)
                    out[tile_batch] += x[tile_batch] / i
            return out

        x = torch.randn(6, device=DEVICE)

        # Reference: x * sum(1/i for i in range(1, 10, 2)) = x * sum(1/1, 1/3, 1/5, 1/7, 1/9)
        # = x * (1 + 1/3 + 1/5 + 1/7 + 1/9) = x * sum([1, 1/3, 1/5, 1/7, 1/9])
        reciprocal_sum = sum(1.0 / i for i in range(1, 10, 2))
        expected = x * reciprocal_sum

        code, result = code_and_output(range_step_kernel, (x,))
        torch.testing.assert_close(result, expected)

    def test_range_with_tensor_size(self):
        """Test that range(tensor.size(dim)) works with dynamic tensor dimensions."""

        @helion.kernel(autotune_effort="none")
        def range_tensor_size_kernel(x: torch.Tensor) -> torch.Tensor:
            batch = x.size(0)
            out = x.new_zeros(batch)
            for tile_batch in hl.tile(batch):
                for _ in range(x.size(1)):  # Use tensor dimension in range
                    out[tile_batch] += x[tile_batch, 0]  # Just use first column
            return out

        x = torch.randn(8, 5, device=DEVICE)  # 8 rows, 5 columns

        # Reference: Each row adds x[row, 0] for x.size(1) times = x[:, 0] * x.size(1)
        expected = x[:, 0] * x.size(1)

        code, result = code_and_output(range_tensor_size_kernel, (x,))
        torch.testing.assert_close(result, expected)


if __name__ == "__main__":
    unittest.main()
