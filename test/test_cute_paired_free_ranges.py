"""Two free ``hl.arange`` index tensors that run along one dim of the shape a
load's index tensors broadcast to: element ``j`` of that dim is read at
``b[j]`` and ``c[j]``, so the two ranges need one thread coordinate.  CuTe
gives a free range that the lane model does not follow a thread axis of its
own, and refuses the pair instead of reading ``x[.., b[j1], c[j2]]``."""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._testing import skipIfRefEager
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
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
    # elements differed from eager at blocks of 1 and 2.  (At a block whose
    # size is a multiple of the ranges' length, a range takes that block's
    # axis by its size before it comes here: KNOWN_GAPS.md,
    # cute-free-range-matched-to-a-tile-by-size.)
    data = torch.empty(10, 8, 4, 4)
    for block in (1, 2):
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
    # the load that ``cols`` indexes.  Its thread axis comes from its own
    # use, and here that is the axis of ``cols`` (both first index a tensor
    # of four elements at entry 0): the kernel is right at blocks of 1 and
    # 2, as before, and is not refused for the range it does not show.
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
