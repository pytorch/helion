"""Two free ``hl.arange`` index tensors that run along one dim of the shape a
load's index tensors broadcast to: element ``j`` of that dim is read at
``b[j]`` and ``c[j]``, so the two ranges need one thread coordinate.  CuTe
gives a free range that the lane model does not follow a thread axis of its
own, and refuses the pair instead of reading ``x[.., b[j1], c[j2]]``."""

from __future__ import annotations

import re
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import skipIfRefEager
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_thread_model import execute_thread_program
from helion._testing.cute_thread_simulator import execute_pointwise_thread_program
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_ranges_of_one_dim(data: torch.Tensor) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 8, 4], device=data.device, dtype=data.dtype)
    for tile in hl.tile(m):
        rows = hl.arange(8).unsqueeze(1)
        first = hl.arange(4)
        second = hl.arange(4) + 0
        value = hl.load(data, [tile, rows, first, second])
        hl.store(out, [tile, slice(None), hl.arange(4)], value)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_ranges_of_one_dim_one_of_them_wide(data: torch.Tensor) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 8, 4], device=data.device, dtype=data.dtype)
    for tile in hl.tile(m):
        rows = hl.arange(8).unsqueeze(1)
        first = hl.arange(4).unsqueeze(0)
        second = hl.arange(4)
        value = hl.load(data, [tile, rows, first, second])
        hl.store(out, [tile, slice(None), hl.arange(4)], value)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_ranges_of_one_dim_through_slices(data: torch.Tensor) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 8, 4], device=data.device, dtype=data.dtype)
    for tile in hl.tile(m):
        rows = hl.arange(8).unsqueeze(1)
        first = hl.arange(4)
        second = hl.arange(4) + 0
        out[tile, :, :] = hl.load(data, [tile, rows, first, second])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _a_range_beside_an_index_of_one_element_along_its_dim(
    data: torch.Tensor,
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 8, 4], device=data.device, dtype=data.dtype)
    for tile in hl.tile(m):
        rows = hl.arange(8).unsqueeze(1).expand(8, 4)
        cols = hl.arange(4)
        value = hl.load(data, [tile, rows, cols, 2])
        hl.store(out, [tile, slice(None), hl.arange(4)], value)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_ranges_of_one_dim_in_a_device_loop(data: torch.Tensor) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 8, 4], device=data.device, dtype=data.dtype)
    for tile in hl.tile(m):
        for _ in hl.grid(1):
            rows = hl.arange(8).unsqueeze(1)
            first = hl.arange(4)
            second = hl.arange(4) + 0
            value = hl.load(data, [tile, rows, first, second])
            hl.store(out, [tile, slice(None), hl.arange(4)], value)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _a_range_beside_offsets_loaded_through_it(
    data: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 8, 4], device=data.device, dtype=data.dtype)
    for tile in hl.tile(m):
        rows = hl.arange(8).unsqueeze(1)
        cols = hl.arange(4)
        shifted_rows = rows + hl.load(offsets, [cols])
        value = hl.load(data, [tile, shifted_rows, cols])
        hl.store(out, [tile, slice(None), cols], value)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _a_range_beside_offsets_loaded_through_a_range_on_its_axis(
    data: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 8, 4], device=data.device, dtype=data.dtype)
    for tile in hl.tile(m):
        rows = hl.arange(8).unsqueeze(1)
        cols = hl.arange(4)
        weights = hl.load(offsets, [cols])
        shifted_rows = rows + hl.load(offsets, [hl.arange(4)])
        value = hl.load(data, [tile, shifted_rows, cols])
        hl.store(out, [tile, slice(None), cols], value + weights)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _a_range_beside_a_range_of_one_element(data: torch.Tensor) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 8, 4], device=data.device, dtype=data.dtype)
    for tile in hl.tile(m):
        rows = hl.arange(8).unsqueeze(1)
        first = hl.arange(4)
        second = hl.arange(1).expand(4)
        value = hl.load(data, [tile, rows, first, second])
        hl.store(out, [tile, slice(None), hl.arange(4)], value)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _a_fill_joined_with_a_value_loaded_through_a_range(
    x: torch.Tensor, src: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros([3, x.size(0)], device=x.device, dtype=x.dtype)
    for row in hl.tile(x.size(0)):
        acc = hl.zeros([3], dtype=x.dtype)
        acc = acc + src[hl.arange(3)]
        out[hl.arange(3), row] = acc[:, None] + x[row, 0][None, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _a_value_loaded_through_a_range_joined_with_a_fill(
    x: torch.Tensor, src: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros([3, x.size(0)], device=x.device, dtype=x.dtype)
    for row in hl.tile(x.size(0)):
        acc = src[hl.arange(3)] - hl.full([3], 2.0, dtype=x.dtype)
        out[hl.arange(3), row] = acc[:, None] + x[row, 0][None, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _a_value_made_of_fills_joined_with_a_value_loaded_through_a_range(
    x: torch.Tensor, src: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros([3, x.size(0)], device=x.device, dtype=x.dtype)
    for row in hl.tile(x.size(0)):
        base = hl.zeros([3], dtype=x.dtype) + hl.full([3], 2.0, dtype=x.dtype)
        acc = base + src[hl.arange(3)]
        out[hl.arange(3), row] = acc[:, None] + x[row, 0][None, :]
    return out


def _code(kernel: helion.Kernel, args: tuple[torch.Tensor, ...], block: int) -> str:
    with cpu_target():
        bound = cpu_bind(kernel, args)
        return bound.to_code(
            bound.config_spec.normalized_config(helion.Config(block_sizes=[block]))
        )


_OFFSETS = torch.tensor([0, 1, 0, 1])


@skipIfRefEager("generates code")
@pytest.mark.parametrize(
    "kernel",
    [
        _two_ranges_of_one_dim,
        _two_ranges_of_one_dim_one_of_them_wide,
        _two_ranges_of_one_dim_in_a_device_loop,
    ],
)
def test_two_free_ranges_along_one_broadcast_dim_are_refused(
    kernel: helion.Kernel,
) -> None:
    # Each range had a thread axis of its own (``thread_idx()[1]`` and
    # ``thread_idx()[2]`` under ``block=(8, 4, 4)``), and 240 of the 320
    # elements differed from eager at blocks of 1 and 2. A larger tile
    # also leaves the two index entries on a separate column dimension.
    data = torch.empty(10, 8, 4, 4)
    for block in (1, 2, 8):
        with pytest.raises(
            helion.exc.BackendUnsupported,
            match="run along one dim of the shape they broadcast to",
        ):
            _code(kernel, (data,), block)


@skipIfRefEager("generates code")
def test_two_ranges_of_one_dim_on_a_slices_coordinate_are_kept() -> None:
    # Stored through full slices, both ranges take the coordinate of the
    # slice of their length: one coordinate for both, and no synthetic axis.
    data = torch.arange(10.0 * 8 * 4 * 4).reshape(10, 8, 4, 4)
    expected = torch.diagonal(data, dim1=2, dim2=3)
    for block in (1, 2, 4):
        code = _code(_two_ranges_of_one_dim_through_slices, (data,), block)
        result, _ = execute_pointwise_thread_program(code, (data,))
        torch.testing.assert_close(result, expected)


@skipIfRefEager("generates code")
def test_an_index_of_one_element_along_the_dim_pairs_with_no_range() -> None:
    # ``rows`` is expanded along the last dim of the broadcast shape: one
    # element along it, so ``cols`` is the one range that runs along that dim
    # and the two are no pair.  The kernel compiles as before, and is right
    # at blocks of 1 and 2.
    data = torch.arange(10.0 * 8 * 4 * 4).reshape(10, 8, 4, 4)
    kernel = _a_range_beside_an_index_of_one_element_along_its_dim
    for block in (1, 2):
        code = _code(kernel, (data,), block)
        result, _ = execute_pointwise_thread_program(code, (data,))
        torch.testing.assert_close(result, data[:, :, :, 2])


@skipIfRefEager("generates code")
def test_an_index_that_varies_with_the_same_range_is_no_partner() -> None:
    # ``rows + offsets[cols]`` runs along the last dim of the broadcast shape
    # with ``cols`` itself, the range beside it: one coordinate, and the
    # kernel is right at blocks of 1 and 2, as before.
    data = torch.arange(10.0 * 9 * 4).reshape(10, 9, 4)
    expected = data[:, torch.arange(8)[:, None] + _OFFSETS, torch.arange(4)]
    kernel = _a_range_beside_offsets_loaded_through_it
    for block in (1, 2):
        code = _code(kernel, (data, _OFFSETS), block)
        result, _ = execute_pointwise_thread_program(code, (data, _OFFSETS))
        torch.testing.assert_close(result, expected)


@skipIfRefEager("generates code")
def test_a_range_that_reaches_the_index_through_a_value_is_no_partner() -> None:
    # The offsets are loaded through a second range, which is no index of
    # the load that ``cols`` indexes. Here the first accesses would also
    # agree on an axis by size. Keep this case alongside the one in which
    # the ranges meet only through the shifted row.
    data = torch.arange(10.0 * 9 * 4).reshape(10, 9, 4)
    expected = data[:, torch.arange(8)[:, None] + _OFFSETS, torch.arange(4)] + _OFFSETS
    kernel = _a_range_beside_offsets_loaded_through_a_range_on_its_axis
    for block in (1, 2):
        code = _code(kernel, (data, _OFFSETS), block)
        result, _ = execute_pointwise_thread_program(code, (data, _OFFSETS))
        torch.testing.assert_close(result, expected)


@skipIfRefEager("generates code")
@pytest.mark.parametrize(
    ("kernel", "shift"),
    [
        (_a_fill_joined_with_a_value_loaded_through_a_range, 0.0),
        (_a_value_loaded_through_a_range_joined_with_a_fill, -2.0),
        (_a_value_made_of_fills_joined_with_a_value_loaded_through_a_range, 2.0),
    ],
)
def test_ranges_that_meet_through_a_value_joined_with_a_fill_share_an_axis(
    kernel: helion.Kernel, shift: float
) -> None:
    # The store writes element ``j`` of the value at index ``j`` of its own
    # range, and the value has the load's range along that dim.  A fill, or
    # a value computed from fills alone, has one element along the dim on
    # every thread and no coordinate of its own, so the lane model keeps the
    # load's lane through the join and the store's range takes it.  Read as a
    # tile axis, the fill left the kernel without lanes: each range had a
    # thread axis of its own (``block=(8, 3, 3)``) and every element of
    # ``out`` was stored three times, with ``src[0]``, ``src[1]`` and
    # ``src[2]``.
    x = torch.arange(24.0).reshape(6, 4) * 100.0
    src = torch.arange(8.0) + 1.0
    expected = src[:3, None] + shift + x[None, :, 0]
    for block in (1, 2, 8):
        code = _code(kernel, (x, src), block)
        axes = set(
            re.findall(
                r"iota\w* = cutlass\.Int32\(cute\.arch\.thread_idx\(\)\[(\d)\]\)", code
            )
        )
        assert len(axes) == 1, code
        result, _ = execute_pointwise_thread_program(code, (x, src))
        torch.testing.assert_close(result, expected)


@skipIfRefEager("generates code")
def test_a_range_of_one_element_is_no_partner() -> None:
    # ``hl.arange(1).expand(4)`` holds 0 on every thread: a range of one
    # element takes no coordinate, so the range beside it has no partner.
    # The kernel compiles as before, and is right at blocks of 1 and 2.
    data = torch.arange(10.0 * 8 * 4 * 4).reshape(10, 8, 4, 4)
    kernel = _a_range_beside_a_range_of_one_element
    for block in (1, 2):
        code = _code(kernel, (data,), block)
        result, _ = execute_pointwise_thread_program(code, (data,))
        torch.testing.assert_close(result, data[:, :, :, 0])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _offsets_on_another_range(
    data: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    out = torch.empty((data.size(0), 8, 4), dtype=data.dtype, device=data.device)
    for tile in hl.tile(data.size(0)):
        rows = hl.arange(8).unsqueeze(1)
        cols = hl.arange(4)
        shifted = rows + offsets[hl.arange(4)]
        out[tile, :, cols] = data[tile, shifted, cols]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _carried_columns(x: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    out = torch.empty((3, x.size(0)), dtype=x.dtype, device=x.device)
    for row in hl.tile(x.size(0)):
        acc = hl.zeros([3], dtype=x.dtype)
        for _ in hl.grid(2):
            acc = acc + src[hl.arange(3)]
        out[hl.arange(3), row] = acc[:, None] + x[row, 0][None, :]
    return out


@skipIfRefEager("generates code")
def test_range_positions_meet_through_a_load_and_a_loop() -> None:
    data = torch.arange(360.0).view(10, 9, 4)
    expected = data[:, torch.arange(8)[:, None] + _OFFSETS, torch.arange(4)]
    x = torch.arange(24.0).view(6, 4)
    src = torch.arange(8.0) + 1
    for block in (1, 2, 4, 8):
        args = (data, _OFFSETS)
        code = _code(_offsets_on_another_range, args, block)
        actual, _ = execute_pointwise_thread_program(code, args)
        torch.testing.assert_close(actual, expected)
        code = _code(_carried_columns, (x, src), block)
        actual, _ = execute_pointwise_thread_program(code, (x, src))
        torch.testing.assert_close(actual, 2 * src[:3, None] + x[None, :, 0])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _expanded_row(
    src: torch.Tensor, idx: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    m = src.size(0)
    out = torch.zeros((m, m, 4), dtype=src.dtype, device=src.device)
    for tile in hl.tile(m):
        value = src[tile, 0][:, None].expand(tile.block_size, 4)
        if form == "id":
            hl.store(out, [idx[tile], tile.id, hl.arange(4)], value)
        elif form == "begin":
            hl.store(out, [idx[tile], tile.begin, hl.arange(4)], value)
        else:
            hl.store(out, [idx[tile], 1, hl.arange(4)], value)
    return out


@skipIfRefEager("generates code")
def test_expansion_over_a_range_does_not_follow_the_row_tile() -> None:
    x = torch.arange(1.0, 65.0).view(16, 4)
    rows = torch.arange(16).flip(0)
    # The scalar middle index must drop its dim in each form. Blocks
    # below, equal to and multiples of the range exercise every match.
    with cpu_target():
        for form in ("integer", "begin", "id"):
            args = (x, rows, form)
            bound = cpu_bind(_expanded_row, args)
            for block in (1, 2, 4, 8, 16):
                code = bound.to_code(helion.Config(block_sizes=[block]))
                actual, _ = execute_pointwise_thread_program(
                    code, args, expected_writes=64
                )
                expected = torch.zeros_like(actual)
                ids = torch.arange(16) // block
                at = {"integer": 1, "begin": ids * block, "id": ids}[form]
                expected[rows, at] = x[:, :1]
                torch.testing.assert_close(actual, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cartesian_fill(
    data: torch.Tensor, rows: torch.Tensor, plane: hl.constexpr
) -> torch.Tensor:
    m = data.size(0)
    if plane:
        out = torch.zeros((m, 2 * m, 3, 3), dtype=data.dtype, device=data.device)
    else:
        out = torch.zeros((m, 2 * m, 4), dtype=data.dtype, device=data.device)
    for tile in hl.tile(m):
        index = rows[tile]
        fill = hl.full([tile], 3.0, dtype=data.dtype)
        if plane:
            wide = fill[:, None, None].expand(index.size(0), 3, 1)
            hl.store(out, [index, tile.index, slice(None), hl.arange(3)], wide)
        else:
            wide = fill[:, None].expand(index.size(0), 4)
            hl.store(out, [index, tile.index, hl.arange(4)], wide)
    return out


@skipIfRefEager("generates code")
def test_range_beside_repeated_tile_and_equal_slice() -> None:
    # The tile's two positions are independent, as are the range and slice.
    with cpu_target():
        for plane, m in ((False, 10), (True, 11)):
            rows = torch.arange(m).flip(0)
            args = torch.empty(m), rows, plane
            bound = cpu_bind(_cartesian_fill, args)
            for block in (1, 4, 8, 16):
                code = bound.to_code(helion.Config(block_sizes=[block]))
                expected = torch.zeros((m, 2 * m, 3, 3) if plane else (m, 2 * m, 4))
                for start in range(0, m, block):
                    tile = slice(start, min(start + block, m))
                    expected[rows[tile], tile] = 3
                actual, _ = execute_pointwise_thread_program(
                    code, args, expected_writes=int(expected.count_nonzero())
                )
                torch.testing.assert_close(actual, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shared_fill_on_independent_ranges(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty((x.size(0), 4, 4), device=x.device, dtype=x.dtype)
    for tile in hl.tile(x.size(0)):
        r = hl.arange(4)
        c = hl.arange(4)
        bias = hl.zeros([4], dtype=x.dtype) + hl.full([4], 3.0, dtype=x.dtype)
        a = x[tile, r] + bias
        b = x[tile, c] + bias
        out[tile, r, c] = a[:, :, None] + b[:, None, :]
    return out


@skipIfRefEager("generates code")
def test_a_shared_fill_does_not_join_cartesian_ranges() -> None:
    x = torch.arange(24.0).reshape(6, 4)
    code = _code(_shared_fill_on_independent_ranges, (x,), 4)
    result, _ = execute_pointwise_thread_program(code, (x,))
    torch.testing.assert_close(result, x[:, :, None] + x[:, None, :] + 6)


@skipIfRefEager("generates code")
def test_one_free_position_can_keep_an_unused_grid_axis() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def diagonal(data: torch.Tensor) -> torch.Tensor:
        out = torch.empty((8, 4), dtype=data.dtype, device=data.device)
        for _ in hl.tile(4):
            rows = hl.arange(8).unsqueeze(1)
            first = hl.arange(4)
            second = hl.arange(4) + 0
            out[:, hl.arange(4)] = data[rows, first, second]
        return out

    data = torch.arange(128.0).view(8, 4, 4)
    code = _code(diagonal, (data,), 4)
    result, _ = execute_pointwise_thread_program(code, (data,))
    torch.testing.assert_close(result, data.diagonal(dim1=1, dim2=2))


def _check_writes(code: str, args: tuple[object, ...], expected: torch.Tensor) -> None:
    actual, writes, _ = execute_thread_program(code, args)
    torch.testing.assert_close(actual, expected)
    assert len(writes) == expected.numel() and all(
        len(values) == 1 for values in writes.values()
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_plane(x: torch.Tensor, m: hl.constexpr, n: hl.constexpr) -> torch.Tensor:
    out = torch.zeros((x.size(0), m, n), device=x.device, dtype=x.dtype)
    for i in hl.grid(x.size(0)):
        hl.store(out, [i, hl.arange(m), hl.arange(n)], x[i, :].sum())
    return out


@skipIfRefEager("generates code")
def test_two_ranges_cannot_both_use_the_reductions_lanes() -> None:
    x = torch.arange(1.0, 129.0).view(16, 8)
    # Equal or different lengths can both pad to eight. An exact-width
    # range needs that same block even if it comes after the padded one.
    with cpu_target():
        for m, n in ((5, 6), (5, 5), (5, 8), (8, 5)):
            args = (x, m, n)
            bound = cpu_bind(_sum_plane, args)
            code = bound.to_code(bound.config_spec.default_config())
            _check_writes(code, args, x.sum(-1)[:, None, None].expand(-1, m, n))
        # The second coordinate overflows the launch budget. Its serial
        # loop must enclose the reduction's two passes over the row.
        x = torch.arange(64.0).view(1, 64)
        args = (x, 34, 35)
        code = cpu_bind(_sum_plane, args).to_code(helion.Config(num_threads=[32]))
        _check_writes(code, args, x.sum().expand(1, 34, 35))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_columns(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((5, 5), device=x.device, dtype=x.dtype)
    for r in hl.tile(5):
        hl.store(out, [r, hl.arange(5)], x[r, :].sum(-1, keepdim=True))
    return out


@skipIfRefEager("generates code")
def test_padded_column_range_beside_a_tile_of_the_same_length() -> None:
    x = torch.arange(1.0, 41.0).view(5, 8)
    code = _code(_sum_columns, (x,), 8)
    _check_writes(code, (x,), x.sum(-1, keepdim=True).expand(-1, 5))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stack_sums(
    x: torch.Tensor, width: hl.constexpr, flag: torch.Tensor | None
) -> torch.Tensor:
    out = torch.zeros((x.size(0), width), device=x.device, dtype=x.dtype)
    for r in hl.tile(x.size(0)):
        s = x[r, :].sum(-1)
        if width == 3:
            members = torch.stack([s, s + 1, s + 2], dim=1)
        else:
            members = torch.stack([s, s + 1, s + 2, s + 3, s + 4], dim=1)
        cols = hl.arange(width)
        if flag is not None:
            if flag[0] > 0:
                cols = width - 1 - cols
        out[r, cols] = members
    return out


@skipIfRefEager("generates code")
def test_a_stack_and_its_column_take_the_same_reduction_lane() -> None:
    # The selector is lowered first. A separate axis wrote every member
    # to each column. Check the number of writers as well as the result.
    with cpu_target():
        for n, width, flag in (
            (4, 3, None),
            (8, 3, None),
            (8, 5, None),
            (8, 5, torch.ones(1)),
        ):
            x = torch.arange(7 * n, dtype=torch.float32).view(7, n)
            args = (x, width, flag)
            code = cpu_bind(_stack_sums, args).to_code(helion.Config(block_sizes=[8]))
            expected = x.sum(-1, keepdim=True) + torch.arange(width)
            # Reassigning cols must leave the selector and lane bound intact.
            _check_writes(code, args, expected if flag is None else expected.flip(1))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _conditional_range(
    x: torch.Tensor, rows: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros((16, 2, 4), device=x.device, dtype=x.dtype)
    for t in hl.tile(16):
        cols = hl.arange(4)
        if flag[0] > 0:
            cols = 3 - cols
        value = x[t, 0][:, None].expand(t.block_size, 4)
        hl.store(out, [rows[t], 1, cols], value)
    return out


@skipIfRefEager("generates code")
def test_range_returned_by_a_branch_is_independent_of_the_tile() -> None:
    x = torch.arange(1.0, 65.0).view(16, 4)
    rows = torch.arange(16).flip(0)
    flag = torch.zeros(1)
    args = (x, rows, flag)
    code = _code(_conditional_range, args, 4)
    expected = torch.zeros(16, 2, 4)
    expected[rows, 1] = x[:, :1]
    for taken in (0, 1):
        flag.fill_(taken)
        actual, _ = execute_pointwise_thread_program(code, args, expected_writes=64)
        torch.testing.assert_close(actual, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _reverse_columns(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        out[t, hl.arange(4)] = x[t, torch.abs(hl.arange(-3, 1))]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _while_columns(x: torch.Tensor, limit: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        v = x[t, hl.arange(4)]
        i = hl.full([], 0, dtype=torch.int32)
        while i < limit[0]:
            v = v + 1
            i = i + 1
        out[t, hl.arange(4)] = v
    return out


@skipIfRefEager("generates code")
def test_range_positions_follow_pointwise_indices_and_while_results() -> None:
    x = torch.arange(32.0).view(8, 4)
    for kernel, args, expected in (
        (_reverse_columns, (x,), x.flip(1)),
        (_while_columns, (x, torch.tensor([2])), x + 2),
    ):
        code = _code(kernel, args, 4)
        result, _ = execute_pointwise_thread_program(code, args)
        torch.testing.assert_close(result, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _packed_slice(x: torch.Tensor, mode: hl.constexpr) -> torch.Tensor:
    width = x.size(1) * 2
    shape = (x.size(0), width) if mode == "unpack" else x.shape
    out = torch.empty(shape, dtype=x.dtype, device=x.device)
    for i, j in hl.tile([x.size(0), width], block_size=[1, None]):
        start = j.begin // 2
        packed = x[i, start : start + j.block_size // 2]
        if mode == "unpack":
            out[i, j] = torch.stack((packed, -packed), dim=-1).reshape(
                i.block_size, j.block_size
            )
        elif mode == "offset":
            out[i, start + hl.arange(j.block_size // 2)] = packed
        elif mode == "range":
            out[i, hl.arange(j.block_size // 2) + start] = packed
        else:
            out[i, start : start + j.block_size // 2] = packed
    return out


@skipIfRefEager("generates code")
def test_packed_slice_uses_the_lane_of_the_unpacked_tile() -> None:
    # Two consecutive lanes read the same packed element, then select
    # different members. A separate axis gave each output four writers.
    x = torch.arange(1.0, 769.0).view(6, 128)[::2, ::2]
    with cpu_target():
        for mode in ("unpack", "offset", "range", "slice"):
            # A copy needs one lane per input, including when a range
            # spells the destination slice in either operand order.
            args = (x, mode)
            code = cpu_bind(_packed_slice, args).to_code(helion.Config(block_sizes=[8]))
            expected = (
                torch.stack((x, -x), dim=-1).flatten(1) if mode == "unpack" else x
            )
            _check_writes(code, args, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _update_pairs(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    for i, j in hl.tile([x.size(0), 128], block_size=[None, 128]):
        x[i, j] = x[i, j] + 1
        if flag[0] > 0:
            first = hl.arange(64)
            second = first + 64
        else:
            first = hl.arange(64) * 2
            second = first + 1
        left = x[i, first]
        right = x[i, second]
        x[i, first] = left - right
        x[i, second] = left + right
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _update_middle_pairs(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    for i, j in hl.tile([x.size(0), 128], block_size=[None, 128]):
        x[i, 1, j] = x[i, 1, j] + 1
        if flag[0] > 0:
            first = hl.arange(64)
            second = first + 64
        else:
            first = hl.arange(64) * 2
            second = first + 1
        left = x[i, 1, first]
        right = x[i, 1, second]
        x[i, 1, first] = left - right
        x[i, 1, second] = left + right
    return x


@skipIfRefEager("generates code")
def test_gather_after_a_tile_store_updates_each_pair_once() -> None:
    # Both halves and interleaved pairs read the preceding tile store.
    # A separate lane loop interleaves reads and writes across iterations.
    x = torch.arange(7 * 128, dtype=torch.float32).view(7, 128)
    flag = torch.ones(1)
    code = _code(_update_pairs, (x, flag), 4)
    for halves in (True, False):
        flag.fill_(halves)
        actual, writes, _ = execute_thread_program(code, (x.clone(), flag))
        if halves:
            a, b = (x + 1).chunk(2, dim=1)
            expected = torch.cat((a - b, a + b), dim=1)
        else:
            a, b = (x + 1)[:, ::2], (x + 1)[:, 1::2]
            expected = torch.stack((a - b, a + b), dim=2).flatten(1)
        torch.testing.assert_close(actual, expected)
        assert len(writes) == x.numel()
        assert all(len(values) == 2 for values in writes.values())


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shared_conditional_fill(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    out = torch.empty((x.size(0), 4, 4), device=x.device, dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        r = hl.arange(4)
        c = hl.arange(4)
        bias = hl.full([4], 3.0, dtype=x.dtype).clone()
        if flag[0] > 0:
            bias = bias + 1
        a = x[t, r] + bias
        b = x[t, c] + bias
        out[t, r, c] = a[:, :, None] + b[:, None, :]
    return out


@skipIfRefEager("generates code")
def test_copies_of_a_uniform_fill_keep_the_two_positions_separate() -> None:
    x = torch.arange(32.0).view(8, 4)
    args = x, torch.ones(1)
    code = _code(_shared_conditional_fill, args, 4)
    result, _ = execute_pointwise_thread_program(code, args)
    torch.testing.assert_close(result, x[:, :, None] + x[:, None, :] + 8)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _columns_returned_from_opposite_arms(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    out = torch.empty((x.size(0), 4, 4), device=x.device, dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        a = hl.zeros([t, 4], dtype=x.dtype)
        b = hl.zeros([t, 4], dtype=x.dtype)
        if flag[0] > 0:
            a = x[t, hl.arange(1, 5)]
        else:
            b = x[t, hl.arange(2, 6)]
        out[t, hl.arange(4), hl.arange(4)] = a[:, :, None] + b[:, None, :]
    return out


@skipIfRefEager("generates code")
def test_branch_results_are_live_together_at_a_cartesian_store() -> None:
    x = torch.arange(64.0).view(8, 8)
    flag = torch.ones(1)
    args = x, flag
    code = _code(_columns_returned_from_opposite_arms, args, 4)
    _check_writes(code, args, x[:, 1:5, None].expand(-1, -1, 4))
    flag.zero_()
    _check_writes(code, args, x[:, None, 2:6].expand(-1, 4, -1))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _selected_rows_of_a_product(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    out = torch.empty((q.size(0), 4, 2), device=q.device, dtype=q.dtype)
    for t in hl.tile(q.size(0)):
        a = q[t, hl.arange(1, 5), :]
        out[t, hl.arange(4), :] = hl.dot(a, k[t, :, :])
    return out


@skipIfRefEager("generates code")
def test_row_position_survives_a_scalar_contraction() -> None:
    q = torch.arange(8 * 6 * 8, dtype=torch.float32).view(8, 6, 8) % 11
    k = torch.arange(8 * 8 * 2, dtype=torch.float32).view(8, 8, 2) % 13
    # Exercise the scalar fallback. The fragment path plans its own coordinates.
    with patch(
        "helion._compiler.cute.computed_fragment.codegen_computed_fragment_root",
        return_value=False,
    ):
        for block in (1, 4):
            code = _code(_selected_rows_of_a_product, (q, k), block)
            actual, writes, _ = execute_thread_program(code, (q, k))
            torch.testing.assert_close(actual, q[:, 1:5] @ k)
            assert all(len(set(values)) == 1 for values in writes.values())


@skipIfRefEager("generates code")
def test_gather_after_a_tile_store_with_a_scalar_index() -> None:
    x = torch.arange(7 * 2 * 128, dtype=torch.float32).view(7, 2, 128)
    flag = torch.ones(1)
    code = _code(_update_middle_pairs, (x, flag), 4)
    for halves in (True, False):
        flag.fill_(halves)
        actual, writes, _ = execute_thread_program(code, (x.clone(), flag))
        row = x[:, 1] + 1
        expected = x.clone()
        if halves:
            a, b = row.chunk(2, dim=1)
            expected[:, 1] = torch.cat((a - b, a + b), dim=1)
        else:
            a, b = row[:, ::2], row[:, 1::2]
            expected[:, 1] = torch.stack((a - b, a + b), dim=2).flatten(1)
        torch.testing.assert_close(actual, expected)
        assert len(writes) == row.numel()
        assert all(len(values) == 2 for values in writes.values())


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_slice_plane(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((x.size(0), 4, 5), device=x.device, dtype=x.dtype)
    for i in hl.grid(x.size(0)):
        hl.store(out, [i, slice(None), hl.arange(5)], x[i, :].sum())
    return out


@skipIfRefEager("generates code")
def test_padded_range_beside_a_slice_sharing_the_reduction_axis() -> None:
    x = torch.arange(1.0, 129.0).view(16, 8)
    with cpu_target():
        bound = cpu_bind(_sum_slice_plane, (x,))
        code = bound.to_code(bound.config_spec.default_config())
        _check_writes(code, (x,), x.sum(-1)[:, None, None].expand(-1, 4, 5))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_stat(x: torch.Tensor, variance: hl.constexpr) -> torch.Tensor:
    out = torch.zeros((x.size(0), 4), device=x.device, dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        values = x[t, :, hl.arange(4)]
        if variance:
            out[t, hl.arange(4)] = values.var(dim=1, correction=0)
        else:
            out[t, hl.arange(4)] = values.mean(1)
    return out


@skipIfRefEager("generates code")
@pytest.mark.parametrize("variance", [False, True])
def test_range_through_a_multi_buffer_reduction(variance: bool) -> None:
    x = torch.arange(16 * 8 * 4, dtype=torch.float32).view(16, 8, 4)
    x = x * (torch.arange(4) + 1)
    args = (x, variance)
    with cpu_target():
        code = cpu_bind(_column_stat, args).to_code(helion.Config(block_sizes=[4]))
        expected = x.var(dim=1, correction=0) if variance else x.mean(1)
        actual, writes, _ = execute_thread_program(code, args)
        torch.testing.assert_close(actual, expected)
        # The reduction broadcasts its answer to each lane of the row.
        # All stores to one address must agree, including the first one.
        assert len(writes) == expected.numel()
        assert all(len(set(values)) == 1 for values in writes.values())
