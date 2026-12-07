"""The mask of a store's full slice is that of the axis that addresses it,
for plain and stack-tensor stores: ``out[tile_z, :, tile_c]`` over a
reduction dim and a tile ``tile_c`` of the same extent, the rows rolled
eight at a time, used to take ``tile_c``'s mask for the slice and store the
rows past the extent into the next plane."""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_past_equal_extent(x: torch.Tensor, out: torch.Tensor) -> None:
    """``out[z, r, c] = x[z, r, c] - sum_r x``: the reduction dim r, a full
    slice ahead of the tile c in the store, has c's extent."""
    for tile_z, tile_c in hl.tile([out.size(0), out.size(2)]):
        row = x[tile_z, :, tile_c]
        out[tile_z, :, tile_c] = row - torch.sum(row, 1, keepdim=True)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stack_store_past_equal_extent(
    x: torch.Tensor, dev_ptrs: torch.Tensor, example: torch.Tensor
) -> None:
    """The same values stored into each tensor of a stack (pointer table)."""
    hl.specialize(dev_ptrs.size(0))
    for tile_z, tile_c in hl.tile([example.size(0), example.size(2)]):
        row = x[tile_z, :, tile_c]
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        tensors[tile_z, :, tile_c] = (row - torch.sum(row, 1, keepdim=True))[None]


def _config(bound: BoundKernel[object]) -> helion.Config:
    # Two columns per tile, the rows rolled eight at a time: the last trip's
    # lanes run past the 107 rows.
    config = dict(bound.config_spec.default_config())
    config["block_sizes"] = [1, 2]
    config["reduction_loops"] = [8]
    return helion.Config(**config)


def _store_guards(source: str) -> list[str]:
    """The tests of the ``if`` statements whose own body holds a store."""
    return [
        ast.unparse(node.test)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.If)
        and any(
            isinstance(child, ast.Expr)
            and isinstance(child.value, ast.Call)
            and isinstance(child.value.func, ast.Attribute)
            and child.value.func.attr == "store"
            for child in node.body
        )
    ]


def _assert_rows_mask_the_store(source: str) -> None:
    rows = re.findall(r"(mask_\d+) = rindex_\d+ < 107", source)
    guards = _store_guards(source)
    assert rows
    assert guards
    assert all(re.search(rf"\b{rows[-1]}\b", guard) for guard in guards), guards


def test_full_slice_store_takes_its_own_axis_mask() -> None:
    x = torch.randn(4, 107, 107)
    bound = cpu_bind(_store_past_equal_extent, (x, torch.empty_like(x)))
    _assert_rows_mask_the_store(bound.to_code(_config(bound)))


def test_stack_tensor_store_takes_its_own_axis_mask() -> None:
    x = torch.randn(4, 107, 107)
    ptrs = torch.zeros(2, dtype=torch.uint64)
    bound = cpu_bind(_stack_store_past_equal_extent, (x, ptrs, torch.empty_like(x)))
    _assert_rows_mask_the_store(bound.to_code(_config(bound)))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_full_slice_stores_of_equal_extents_match_eager() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 107, 107, device=DEVICE)
    expected = x - x.sum(1, keepdim=True)
    out = torch.zeros_like(x)
    bound = _store_past_equal_extent.bind((x, out))
    bound.set_config(_config(bound))
    bound(x, out)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-4)
    stack = [torch.zeros_like(x) for _ in range(2)]
    ptrs = torch.as_tensor(
        [t.data_ptr() for t in stack], device=DEVICE, dtype=torch.uint64
    )
    bound = _stack_store_past_equal_extent.bind((x, ptrs, stack[0]))
    bound.set_config(_config(bound))
    bound(x, ptrs, stack[0])
    for tensor in stack:
        torch.testing.assert_close(tensor, expected, rtol=1e-5, atol=1e-4)


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _copy_selected_source_slice(
    example: torch.Tensor,
    out: torch.Tensor,
    ptrs: torch.Tensor,
    add: hl.constexpr = False,
    selector: hl.constexpr = 0,
) -> torch.Tensor:
    for column in hl.tile(out.size(1), block_size=4):
        member = hl.stacktensor_like(example, ptrs[selector])
        value = member[1:4, column]
        if add:
            value = value + 1
        out[:, column] = value
    return out


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("add", [False, True])
def test_selected_member_slice_uses_the_destination_rows(add: bool) -> None:
    storage = torch.arange(30, device=DEVICE, dtype=torch.int32).view(10, 3)
    member = storage[:4]
    backing = torch.full_like(storage, -333)
    expected = backing.clone()
    expected[:3].copy_(member[1:4] + int(add))
    table = torch.tensor([member.data_ptr()], device=DEVICE, dtype=torch.uint64)
    _copy_selected_source_slice(member, backing[:3], table, add)
    torch.testing.assert_close(backing, expected)


@pytest.mark.parametrize(
    "add,dtype,selector",
    [(False, torch.int32, 0), (True, torch.int32, 0), (False, torch.uint64, 3)],
)
def test_selected_member_source_load_uses_its_partial_row_mask(
    add: bool, dtype: torch.dtype, selector: int
) -> None:
    bound = cpu_bind(
        _copy_selected_source_slice,
        (
            torch.empty(4, 3, dtype=dtype),
            torch.empty(3, 3, dtype=dtype),
            torch.ones(selector + 1, dtype=torch.uint64),
            add,
            selector,
        ),
    )
    source = bound.to_code(
        bound.config_spec.default_config(), output_origin_lines=False
    )
    ((row_mask, row_index),) = re.findall(
        r"^\s*(mask_\d+) = (indices_\d+) < 3$", source, re.MULTILINE
    )
    (member_load,) = (
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.IfExp)
        and isinstance(node.body, ast.Call)
        and isinstance(node.body.func, ast.Attribute)
        and node.body.func.attr == "load"
        and "cute.make_ptr" in ast.unparse(node.body)
    )
    assert row_index in {
        n.id for n in ast.walk(member_load.body) if isinstance(n, ast.Name)
    }
    assert row_mask in {
        n.id for n in ast.walk(member_load.test) if isinstance(n, ast.Name)
    }


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_to_literal_destination_part(example, table, out):
    for col in hl.tile(example.size(2), block_size=4):
        member = hl.stacktensor_like(example, table[1])
        out[:, 1:4, col] = member[:, :, col]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_to_runtime_destination_part(example, table, out):
    for row in hl.grid(2):
        member = hl.stacktensor_like(example, table[2])
        hl.store(out, [slice(None), slice(4 * row, 4 * row + 4)], member[:, :])
    return out


@pytest.mark.parametrize("runtime", [False, True])
def test_scalar_member_copy_preserves_destination_part_checks(runtime: bool) -> None:
    fn = (
        _copy_to_runtime_destination_part
        if runtime
        else _copy_to_literal_destination_part
    )
    shape = (2, 1) if runtime else (1, 3, 3)
    destination = torch.empty(2, 8)[:, :5] if runtime else torch.empty(1, 5, 3)
    args = (torch.empty(shape), torch.ones(3, dtype=torch.uint64), destination)
    with pytest.raises(helion.exc.BackendUnsupported, match="has no such index"):
        bound = cpu_bind(fn, args)
        bound.to_code(bound.config_spec.default_config(), output_origin_lines=False)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_member_row(example, ptrs, out, form: hl.constexpr):
    for col in hl.tile(out.size(1), block_size=4):
        member = hl.stacktensor_like(example, ptrs[1])
        if form == "leading output":
            hl.store(out, [None, slice(None), col], member[:, col])
        elif form == "leading member":
            out[:, col] = member[:, :, col]
        else:
            out[:, col] = member[:, col]
    return out


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("form", ["singleton", "leading output", "leading member"])
def test_selected_member_broadcasts_to_the_destination(form: str) -> None:
    rows = 1 if form == "singleton" else 2
    member = torch.arange(rows * 8, device=DEVICE, dtype=torch.int32).view(rows, 8)
    if form == "leading member":
        member = member.unsqueeze(0)
    other = member + 7
    table = torch.tensor(
        [other.data_ptr(), member.data_ptr()], device=DEVICE, dtype=torch.uint64
    )
    backing = torch.full((3, 8), -333, device=DEVICE, dtype=member.dtype)
    expected = backing.clone()
    expected[:2].copy_(member.reshape(rows, 8))
    _broadcast_member_row(other, table, backing[:2], form)
    torch.testing.assert_close(backing, expected, rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_selected_member_diagonal(example, ptrs, out):
    for tile in hl.tile(out.size(0), block_size=1):
        member = hl.stacktensor_like(example, ptrs[0])
        out[tile, tile] = member[tile, tile]
    return out


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_selected_member_retains_a_one_element_repeated_tile() -> None:
    member = torch.arange(4, device=DEVICE, dtype=torch.int32).reshape(2, 2)
    table = torch.tensor([member.data_ptr()], device=DEVICE, dtype=torch.uint64)
    out = torch.full_like(member, -333)
    expected = out.clone()
    expected.diagonal().copy_(member.diagonal())
    _copy_selected_member_diagonal(member, table, out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _exchange_a_repeated_member_axis(example, ptrs, out, width: hl.constexpr):
    for row, col in hl.tile([out.size(0), out.size(1)], block_size=[width, width]):
        member = hl.stacktensor_like(example, ptrs[0])
        out[row, col] = member[row, row]
    return out


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_rebound_exchange_requires_both_coordinates_to_be_written() -> None:
    member = torch.arange(17, 21, dtype=torch.int32, device=DEVICE).reshape(2, 2)
    ptrs = torch.tensor([member.data_ptr()], dtype=torch.uint64, device=DEVICE)
    backing = torch.full((3, 2), -777, dtype=member.dtype, device=DEVICE)
    expected = backing.clone()
    expected[:2] = member.diagonal()[:, None]
    _exchange_a_repeated_member_axis(member, ptrs, backing[:2], 1)
    torch.testing.assert_close(backing, expected)
    with pytest.raises(helion.exc.BackendUnsupported, match="independent coordinates"):
        _exchange_a_repeated_member_axis(member, ptrs, backing[:2], 2)
    torch.testing.assert_close(backing, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _member_with_resolved_slice_slots(example, ptrs, out):
    for tile in hl.tile(2, block_size=2):
        member = hl.stacktensor_like(example, ptrs[0])
        out[:, :] = member[tile, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _read_with_repeated_member_mask(mask, ptrs, values, out):
    for row, col in hl.tile([2, 2], block_size=[2, 2]):
        member = hl.stacktensor_like(mask, ptrs[0])
        out[row, col] = hl.load(values, [row, col], extra_mask=member[row, row])
    return out


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_rebound_uses_resolved_slots_for_selected_values_and_masks() -> None:
    source = torch.tensor([[11, 22], [33, 44]], device=DEVICE, dtype=torch.int32)
    mask = torch.tensor([[False, True], [True, False]], device=DEVICE)
    out = torch.full_like(source, -777)
    ptrs = torch.tensor([source.data_ptr()], dtype=torch.uint64, device=DEVICE)
    _member_with_resolved_slice_slots(source, ptrs, out)
    torch.testing.assert_close(out, source)
    mask_ptrs = torch.tensor([mask.data_ptr()], dtype=torch.uint64, device=DEVICE)
    with pytest.raises(helion.exc.BackendUnsupported, match="independent coordinates"):
        _read_with_repeated_member_mask(mask, mask_ptrs, source, out)
    torch.testing.assert_close(out, source)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _widen_literal_selected_slice(example, ptrs, out):
    for row in hl.tile(4, block_size=8):
        member = hl.stacktensor_like(example, ptrs[0])
        hl.store(out, [row, slice(None)], member[1:5].to(torch.int64))
    return out


def test_literal_unsigned_slice_keeps_the_checked_load_before_widening() -> None:
    bound = cpu_bind(
        _widen_literal_selected_slice,
        (
            torch.empty(5, dtype=torch.uint8),
            torch.ones(1, dtype=torch.uint64),
            torch.empty(4, 4, dtype=torch.int64),
        ),
    )
    source = bound.to_code(
        bound.config_spec.default_config(), output_origin_lines=False
    )
    assert any(
        isinstance(node, ast.IfExp)
        and "cute.make_ptr(cutlass.Uint8" in ast.unparse(node.body)
        for node in ast.walk(ast.parse(source))
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_tile_to_two_full_slots(example, ptrs, out, broadcast: hl.constexpr):
    for row, col in hl.tile([4, 4], block_size=[2, 2]):
        member = hl.stacktensor_like(example, ptrs[0])
        if broadcast:
            out[row.id, col.id, :, :] = member[row, :1]
        else:
            out[row.id, col.id, :, :] = member[row, col]
    return out


@pytest.mark.parametrize("broadcast", [False, True])
def test_full_destination_slots_require_independent_lane_coordinates(
    broadcast: bool,
) -> None:
    bound = cpu_bind(
        _store_tile_to_two_full_slots,
        (
            torch.empty(4, 4),
            torch.ones(1, dtype=torch.uint64),
            torch.empty(2, 2, 2, 2),
            broadcast,
        ),
    )
    with pytest.raises(helion.exc.BackendUnsupported, match="destination slots"):
        bound.to_code(bound.config_spec.default_config(), output_origin_lines=False)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_expanded_rows_in_independent_slots(x, out):
    for row, col in hl.tile([2, 2], block_size=[2, 2]):
        out[col, row] = x[row][:, None].expand(row.block_size, col.block_size)
    return out


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_an_expanded_source_retains_independent_store_slots() -> None:
    x = torch.tensor([31, 179], dtype=torch.int32, device=DEVICE)
    backing = x.new_full((3, 2), -777)
    expected = backing.clone()
    expected[:2] = x[:, None]
    _store_expanded_rows_in_independent_slots(x, backing[:2])
    torch.testing.assert_close(backing, expected)
