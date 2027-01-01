"""CuTe store coordinates and masks for equal-length slices.

The mask of a slice is that of the axis that addresses it, for plain and
stack-tensor accesses: ``out[tile_z, :, tile_c]`` over a reduction dim and a
tile ``tile_c`` of the same extent, the rows rolled eight at a time, used to
take ``tile_c``'s mask for the slice and store the rows past the extent into
the next plane.  So did a slice of part of a dim (``out[1:4, tile_c]``)."""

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
from helion._testing.cute_thread_model import execute_thread_program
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


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_and_add_parts(
    x: torch.Tensor, out: torch.Tensor, total: torch.Tensor, ptrs: torch.Tensor
) -> None:
    """Three rows of three columns, on four threads and in a tile of four."""
    hl.specialize(ptrs.size(0))
    for column in hl.tile(3, block_size=4):
        out[1:4, column] = x[:3, column]
        total[column] = x[1:4, column].sum(0)
        member = hl.stacktensor_like(out, ptrs[:])
        member[1:4, column] = x[:3, column][None]


def _parts(device: torch.device | str) -> tuple[torch.Tensor, ...]:
    x = torch.arange(1.0, 16.0, device=device).view(5, 3)
    return x, torch.full((6, 3), -7.0, device=device), torch.zeros(3, device=device)


def _access_guards(
    node: ast.AST, coordinate: str, guards: tuple[str, ...] = ()
) -> list[str]:
    """For each load and each store at an address that names ``coordinate``, the
    tests that it runs under."""
    found = []
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        address: ast.AST | None = None
        if node.func.attr in ("load", "store"):
            address = node.func.value
        elif node.func.attr == "__setitem__":
            address = node.args[0]
        if address and re.search(rf"\b{coordinate}\b", ast.unparse(address)):
            found.append(" and ".join(guards))
    inside = getattr(node, "body", None)
    under = inside if isinstance(inside, list) else [inside]
    for child in ast.iter_child_nodes(node):
        tested = isinstance(node, (ast.If, ast.IfExp)) and any(
            child is statement for statement in under
        )
        found += _access_guards(
            child, coordinate, (*guards, ast.unparse(node.test)) if tested else guards
        )
    return found


def _rows(bound: BoundKernel[object]) -> tuple[str, list[str]]:
    """The mask of the row coordinate below 3, and the guards of its accesses."""
    source = bound.to_code(bound.config_spec.default_config())
    ((mask, row),) = re.findall(r"(mask_\d+) = (indices_\d+) < 3\b", source)
    return mask, _access_guards(ast.parse(source), row)


def test_a_part_of_a_dim_takes_its_own_axis_mask() -> None:
    ptrs = torch.zeros(1, dtype=torch.uint64)
    mask, guards = _rows(cpu_bind(_store_and_add_parts, (*_parts("cpu"), ptrs)))
    # The rows of three loads and of two stores.
    assert len(guards) == 5
    assert all(re.search(rf"\b{mask}\b", guard) for guard in guards), guards


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_members(
    example: torch.Tensor, ptrs: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``out[i] = member_i``: three members of three elements."""
    for column in hl.tile(3, block_size=4):
        members = hl.stacktensor_like(example, ptrs[:])
        out[:, column] = members[column]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _repeat_columns(
    x: torch.Tensor, columns: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``out[i, columns[j], :3] = x[i, j]``: three rows and a tile of four."""
    for tile in hl.tile(3, block_size=4):
        column = x[:, tile]
        repeated = column[:, :, None].expand(-1, -1, column.size(1))
        hl.store(out, [slice(None), columns[tile], tile.index], repeated)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _spread_gathered_rows(
    table: torch.Tensor, rows: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``out[i, j] = table[rows[j]]``: three planes and a tile of four."""
    for tile in hl.tile(3, block_size=4):
        out[:, tile, :] = table[rows[None, tile], :]
    return out


def test_the_rows_of_copied_members_take_their_own_axis_mask() -> None:
    args = (torch.zeros(3), torch.zeros(3, dtype=torch.uint64), torch.zeros(3, 3))
    mask, guards = _rows(cpu_bind(_copy_members, args))
    # The pointers, and the rows that the members are stored in.
    assert len(guards) == 2
    assert all(re.search(rf"\b{mask}\b", guard) for guard in guards), guards


def test_the_rows_of_a_repeated_column_take_their_own_axis_mask() -> None:
    args = (torch.zeros(3, 3), torch.zeros(3, dtype=torch.int64), torch.zeros(3, 6, 5))
    mask, guards = _rows(cpu_bind(_repeat_columns, args))
    # A load and a store.
    assert len(guards) == 2
    assert all(re.search(rf"\b{mask}\b", guard) for guard in guards), guards


def test_the_planes_of_a_spread_row_take_their_own_axis_mask() -> None:
    args = (torch.zeros(5, 1), torch.zeros(3, dtype=torch.int64), torch.zeros(3, 3, 1))
    mask, guards = _rows(cpu_bind(_spread_gathered_rows, args))
    (guard,) = guards
    assert re.search(rf"\b{mask}\b", guard), guard


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_at_columns(out: torch.Tensor, columns: torch.Tensor) -> torch.Tensor:
    """Four rows, and four columns in a tile of eight."""
    for tile in hl.tile(4, block_size=8):
        out[1:5, columns[tile]] = 7.0
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_members_to_columns(
    out: torch.Tensor, columns: torch.Tensor, example: torch.Tensor, ptrs: torch.Tensor
) -> torch.Tensor:
    """The same rows and columns."""
    for tile in hl.tile(4, block_size=8):
        members = hl.stacktensor_like(example, ptrs[:])
        out[:, columns[tile]] = members[tile]
    return out


@pytest.mark.parametrize("rows", ["a part", "all"])
def test_an_index_behind_a_slice_keeps_its_bound(rows: str) -> None:
    """The mask of the tile that loads the index says nothing about its value."""
    args = (torch.zeros(5, 6), torch.zeros(4, dtype=torch.int64))
    if rows == "a part":
        bound = cpu_bind(_store_at_columns, args)
    else:
        members = (torch.zeros(4), torch.zeros(4, dtype=torch.uint64))
        bound = cpu_bind(_copy_members_to_columns, (args[0][1:], args[1], *members))
    source = bound.to_code(bound.config_spec.default_config())
    (mask,) = re.findall(r"(mask_\d+) = .*\boffsets_0 < 4\b", source)
    (guard,) = _store_guards(source)
    assert re.search(rf"\b{mask}\b", guard)
    assert re.search(r"cutlass\.Int32\(load\w*\) < 6", guard), guard


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_parts_of_equal_extents_match_eager() -> None:
    x, out, total = _parts(DEVICE)
    member, expected = out.clone(), out.clone()
    expected[1:4] = x[:3]
    ptrs = torch.tensor([member.data_ptr()], dtype=torch.uint64, device=DEVICE)
    _store_and_add_parts(x, out, total, ptrs)
    assert torch.equal(out, expected)
    assert torch.equal(member, expected)
    assert torch.equal(total, x[1:4].sum(0))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_members_and_columns_stay_inside_the_destination() -> None:
    def pointers(members: torch.Tensor) -> torch.Tensor:
        addresses = [member.data_ptr() for member in members]
        return torch.tensor(addresses, dtype=torch.uint64, device=DEVICE)

    storage = torch.full((6, 6), -7.0, device=DEVICE)
    members = torch.arange(9.0, device=DEVICE).view(3, 3)
    expected = storage.clone()
    expected.view(-1)[:9] = members.view(-1)
    out = storage.view(-1)[:9].view(3, 3)
    _copy_members(members[0], pointers(members), out)
    assert torch.equal(storage, expected)
    planes = torch.full((4, 6, 5), -7.0, device=DEVICE)
    expected = planes.clone()
    expected[:3, 1:4, :3] = members[:, :, None]
    _repeat_columns(members, torch.tensor([1, 2, 3], device=DEVICE), planes[:3])
    assert torch.equal(planes, expected)
    planes = torch.full((4, 3, 1), -7.0, device=DEVICE)
    expected = planes.clone()
    expected[:3] = members[[2, 0, 1], :1]
    _spread_gathered_rows(
        members[:, :1].clone(), torch.tensor([2, 0, 1], device=DEVICE), planes[:3]
    )
    assert torch.equal(planes, expected)
    # The last column is none of the destination's: its store is left out.
    columns = torch.tensor([1, 2, 3, 6], device=DEVICE)
    storage.fill_(-7.0)
    expected = storage.clone()
    expected[1:5, 1:4] = 7.0
    _store_at_columns(storage[:5], columns)
    assert torch.equal(storage, expected)
    members = torch.arange(16.0, device=DEVICE).view(4, 4)
    expected[1:5, 1:4] = members[:, :3]
    storage.fill_(-7.0)
    _copy_members_to_columns(storage[1:5], columns, members[0], pointers(members))
    assert torch.equal(storage, expected)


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
    rows = out.size(0)
    for row in hl.tile(rows, block_size=8):
        member = hl.stacktensor_like(example, ptrs[0])
        hl.store(out, [row, slice(None)], member[1 : 1 + rows].to(torch.int64))
    return out


def test_literal_unsigned_slice_keeps_the_checked_load_before_widening() -> None:
    """Three elements on four threads."""
    bound = cpu_bind(
        _widen_literal_selected_slice,
        (
            torch.empty(5, dtype=torch.uint8),
            torch.ones(1, dtype=torch.uint64),
            torch.empty(3, 3, dtype=torch.int64),
        ),
    )
    source = bound.to_code(
        bound.config_spec.default_config(), output_origin_lines=False
    )
    ((mask, _),) = re.findall(r"(mask_\d+) = (indices_\d+) < 3\b", source)
    assert any(
        isinstance(node, ast.IfExp)
        and "cute.make_ptr(cutlass.Uint8" in ast.unparse(node.body)
        and ast.unparse(node.test) == mask
        for node in ast.walk(ast.parse(source))
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_an_unsigned_slice_that_fills_its_axis_needs_no_mask() -> None:
    """A masked load of an unsigned element through a pointer does not compile, and
    the four elements took the mask of the tile's four rows."""
    example = torch.tensor([9, 200, 3, 255, 9], dtype=torch.uint8, device=DEVICE)
    backing = torch.full((5, 4), -777, dtype=torch.int64, device=DEVICE)
    expected = backing.clone()
    expected[:4] = example[1:]
    ptrs = torch.tensor([example.data_ptr()], dtype=torch.uint64, device=DEVICE)
    _widen_literal_selected_slice(example, ptrs, backing[:4])
    assert torch.equal(backing, expected)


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


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fill_slices(out: torch.Tensor) -> None:
    for a in hl.tile(out.size(0)):
        out[a, :, :] = 3.0


@pytest.mark.parametrize("columns", [64, 48])
def test_slice_fill_covers_each_element_once_across_threads(columns: int) -> None:
    out = torch.zeros(3, 64, columns)
    bound = cpu_bind(_fill_slices, (out,))
    source = bound.to_code(bound.config_spec.default_config())
    run = execute_thread_program(source, (out,))
    ((_, block),) = run.launches
    assert block[0] >= 32
    assert ("slice_lane" in source) == (columns == 64)
    assert torch.equal(out, torch.full_like(out, 3.0))
    assert len(run.stored) == out.numel()
    assert all(len(writes) == 1 for writes in run.stored.values())


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_at_sliced_columns(
    cols: torch.Tensor, x: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for row in hl.tile(out.size(1)):
        if form == "fill":
            hl.store(out, [slice(None), row.index[:, None], cols[:]], 1.0)
        elif form == "range":
            hl.store(
                out, [slice(None), row.index[:, None], hl.arange(cols.size(0))], 1.0
            )
        elif form == "gather":
            j = hl.arange(cols.size(0))
            hl.store(out, [slice(None), row, cols[j]], x[row, j])
        elif form == "columns":
            hl.store(
                out,
                [slice(None), row.index[:, None], cols[:]],
                x[row, :],
                extra_mask=x[row, :] > 3,
            )
        elif form == "mask":
            hl.store(
                out,
                [slice(None), row, cols[:]],
                x[row, :],
                extra_mask=x[row, :].T[:, :, None] > 3,
            )
        elif form == "trailing":
            out[cols[:], row, :] = 1.0
        elif form == "shared":
            values = x[row, :]
            hl.store(
                out,
                [slice(None), row, cols[:4]],
                values.T[:, :, None],
                extra_mask=values > 3,
            )
        elif form == "product":
            values = x[row, :]
            out[:, row, cols[:]] = values.T[:, :, None] * values.view(1, -1, 4)
        elif form == "comparison":
            values = x[row, :]
            planes = values.T[:, :, None]
            hl.store(
                out,
                [slice(None), row, cols[:]],
                planes,
                extra_mask=values.view(1, -1, 4) > planes,
            )
        elif form == "expanded":
            values = x[row, :]
            columns = values[None, :, :].expand(1, -1, 4)
            out[:, row, 3 - cols[:4]] = columns * values.T[:, :, None]
        elif form == "per_row":
            values = x[7 - row.index, :].T[:, :, None]
            hl.store(
                out,
                [slice(None), row.index[:, None], cols[row, :]],
                values + 1,
                extra_mask=values > 3,
            )
        elif form == "masked_load":
            values = hl.load(x, [row, slice(None)], extra_mask=x[row, :] > 3)
            out[:, row, cols[:]] = values.T[:, :, None]
        else:
            out[:, row, cols[:]] = x[row, :].T[:, :, None]


@pytest.mark.parametrize(
    ("form", "width", "static"),
    [
        # Range controls require a literal extent. For a loaded index,
        # check both a fixed size and a masked dynamic bucket for each
        # independent address, value and predicate path.
        ("range", 4, True),
        ("gather", 3, True),
        ("shared", 4, True),
        # Keep the plane symbolic and fix the column width in the view.
        # Two symbolic axes would use the shared-memory fragment emitter.
        ("product", 4, False),
        ("comparison", 4, False),
        ("expanded", 4, False),
        ("per_row", 3, False),
        ("masked_load", 3, False),
        *(
            (form, width, static)
            for form, width in (
                ("fill", 4),
                ("columns", 3),
                ("planes", 3),
                ("mask", 3),
                ("trailing", 5),
            )
            for static in (True, False)
        ),
    ],
)
def test_sliced_column_index_and_plane_have_independent_positions(
    form: str, width: int, static: bool
) -> None:
    # Every plane needs every column. A range already has its own coordinate,
    # even through a gather and with a padded width.
    cols = torch.arange(width, dtype=torch.int32).roll(1)
    x = torch.arange(1.0, 8 * width + 1).view(8, width)
    out = torch.zeros(width, 8, width)
    expected = out.clone()
    if form == "columns":
        expected[:, :, cols] = torch.where(x > 3, x, 0.0)
    elif form == "planes":
        expected[:, :, cols] = x.T[:, :, None]
    elif form == "mask":
        expected[:, :, cols] = torch.where(x.T[:, :, None] > 3, x, 0.0)
    elif form == "trailing":
        # The lane mask for the five table elements does not bound their
        # contents. Neither invalid index should reach the store.
        cols = torch.tensor([4, -1, 1, 5, 0], dtype=torch.int32)
        expected[[4, 1, 0]] = 1.0
    elif form == "gather":
        expected[:, :, cols] = x
    elif form == "shared":
        # One load is indexed by plane for the value and by column for
        # the mask. The extra table element is outside the index slice.
        expected[:, :, cols] = torch.where(x > 3, x.T[:, :, None], 0.0)
        cols = torch.cat((cols, cols[:1]))
    elif form == "product":
        expected[:, :, cols] = x.T[:, :, None] * x
    elif form == "expanded":
        # The expand fixes the symbolic block to four. The position of
        # the loaded index survives the partial slice and subtraction.
        expected[:, :, 3 - cols] = x.T[:, :, None] * x
    elif form == "comparison":
        planes = x.T[:, :, None]
        expected[:, :, cols] = torch.where(x > planes, planes, 0.0)
    elif form == "per_row":
        # Each row skips a different column of the destination.
        rows = torch.arange(x.size(0), dtype=torch.int32)[:, None]
        cols = (cols + rows) % (width + 1)
        out = torch.zeros(width, 8, width + 1)
        expected = out.clone()
        values = x.flip(0).T[:, :, None]
        expected[:, rows, cols] = torch.where(values > 3, values + 1, 0.0)
    elif form == "masked_load":
        expected[:] = torch.where(x > 3, x, 0.0).T[:, :, None]
    else:
        expected.fill_(1.0)
    args = (cols, x, out, form)
    kernel = (
        _store_at_sliced_columns
        if static
        else helion.kernel(
            _store_at_sliced_columns.fn,
            backend="cute",
            static_shapes=False,
            autotune_effort="none",
        )
    )
    bound = cpu_bind(kernel, args)
    run = execute_thread_program(
        bound.to_code(bound.config_spec.default_config()), args
    )
    torch.testing.assert_close(out, expected)
    expected_writes = (
        expected.numel() if form == "masked_load" else int(expected.count_nonzero())
    )
    assert len(run.stored) == expected_writes
    assert all(len(writes) == 1 for writes in run.stored.values())


@pytest.mark.parametrize("static", [True, False])
def test_plane_store_does_not_repeat_a_lane_reduction(static: bool) -> None:
    @helion.kernel(backend="cute", static_shapes=static, autotune_effort="none")
    def scatter(
        x: torch.Tensor,
        y: torch.Tensor,
        cols: torch.Tensor,
        out: torch.Tensor,
        totals: torch.Tensor,
    ) -> None:
        for row in hl.tile(x.size(0)):
            totals[row] = y[row, :].sum(-1)
            out[:, row, cols[:]] = x[row, :].T[:, :, None]

    x = torch.arange(1.0, 16.0).view(3, 5)
    y = x + 1
    cols = torch.arange(5, dtype=torch.int32).roll(1)
    out = x.new_zeros(5, 3, 5)
    totals = x.new_zeros(3)
    args = (x, y, cols, out, totals)
    bound = cpu_bind(scatter, args)
    # Give each reduction thread multiple lanes to fold.
    config = helion.Config(block_sizes=[1], num_threads=[1, 2])
    run = execute_thread_program(bound.to_code(config), args)
    torch.testing.assert_close(totals, y.sum(-1))
    torch.testing.assert_close(out, x.T[:, :, None].expand_as(out))
    assert len(run.stored) == out.numel() + totals.numel()
    assert all(len(writes) == 1 for writes in run.stored.values())


def test_plane_store_follows_a_host_computed_width_across_buckets() -> None:
    @helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
    def scatter(x: torch.Tensor) -> torch.Tensor:
        width = max(x.shape, (1, 2))[1]
        cols = torch.arange(width, dtype=torch.int32, device=x.device)
        values = x.new_ones((2, width))
        out = x.new_zeros((width, 2, width))
        for row in hl.tile(2, block_size=1):
            out[:, row, cols[:]] = values[row, :].T[:, :, None]
        return out

    bound = cpu_bind(scatter, (torch.empty(2, 3),))
    source = bound.to_code(bound.config_spec.default_config())
    # A computed extent may grow past the four lanes of the binding.
    for width in (6, 2):
        run = execute_thread_program(source, (torch.empty(2, width),))
        expected = torch.ones(width, 2, width)
        torch.testing.assert_close(run.result, expected)
        assert len(run.stored) == expected.numel()
        assert all(len(writes) == 1 for writes in run.stored.values())


def test_loaded_index_is_bounded_beside_unequal_slices() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def scatter(cols: torch.Tensor, out: torch.Tensor) -> None:
        for row in hl.tile(out.size(1)):
            out[:, row, :, cols[:]] = 1.0

    cols = torch.tensor([-1, 3, 2**32 + 2, 0])
    out = torch.zeros(4, 3, 5, 4)
    args = (cols, out)
    bound = cpu_bind(scatter, args)
    expected = out.clone()
    expected[:, :, :, [3, 0]] = 1.0
    run = execute_thread_program(
        bound.to_code(bound.config_spec.default_config()), args
    )
    torch.testing.assert_close(out, expected)
    assert len(run.stored) == int(expected.count_nonzero())
    assert all(len(writes) == 1 for writes in run.stored.values())


@pytest.mark.parametrize("when", ["before", "between", "after"])
def test_plane_store_keeps_the_loaded_value_across_a_write(when: str) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def scatter(
        x: torch.Tensor, cols: torch.Tensor, out: torch.Tensor, change: hl.constexpr
    ) -> None:
        for row in hl.tile(x.size(0)):
            if change == "before":
                x[row, :] = x[row, :] + 1
            values = x[row, :]
            if change == "between":
                x[row, :] = 0.0
            out[:, row, cols[:]] = values.T[:, :, None]
            if change == "after":
                x[row, :] = 0.0

    # Each lane loads one plane. Reading all planes from x for every
    # column would mix the rows observed by different serial lanes.
    x = torch.arange(1.0, 16.0).view(3, 5)
    out = x.new_zeros(5, 3, 5)
    args = (x, torch.arange(5).roll(1), out, when)
    expected = x + 1 if when == "before" else x.clone()
    bound = cpu_bind(scatter, args)
    config = helion.Config(block_sizes=[1], num_threads=[1, 2])
    run = execute_thread_program(bound.to_code(config), args)
    torch.testing.assert_close(out, expected.T[:, :, None].expand_as(out))
    torch.testing.assert_close(x, expected if when == "before" else torch.zeros_like(x))
    assert len(run.stored) == out.numel() + x.numel()
    assert all(len(writes) == 1 for writes in run.stored.values())


def test_plane_store_cannot_reread_an_alias_of_its_destination() -> None:
    out = torch.ones(4, 3, 4)
    args = (torch.arange(4), out[0], out, "planes")
    bound = cpu_bind(_store_at_sliced_columns, args)
    with pytest.raises(
        helion.exc.BackendUnsupported, match="needs independent coordinates"
    ):
        bound.to_code(bound.config_spec.default_config())


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _square_with_mask(x: torch.Tensor, out: torch.Tensor) -> None:
    for a in hl.tile(x.size(0)):
        hl.store(
            out,
            [a, slice(None), slice(None)],
            x[a, :][:, :, None],
            extra_mask=x[a, :][:, None, :] > 0,
        )


def test_value_and_mask_cannot_take_different_slices_of_one_lane() -> None:
    bound = cpu_bind(_square_with_mask, (torch.empty(3, 8), torch.empty(3, 8, 8)))
    with pytest.raises(
        helion.exc.BackendUnsupported, match="store to out.*dims 1 and 2"
    ):
        bound.to_code(bound.config_spec.default_config())


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _square_atomic(out: torch.Tensor) -> None:
    for a in hl.tile(out.size(0)):
        hl.atomic_add(out, [a, slice(None), slice(None)], 1.0)


def test_atomic_still_requires_two_coordinates_for_its_result() -> None:
    bound = cpu_bind(_square_atomic, (torch.empty(3, 8, 8),))
    with pytest.raises(helion.exc.BackendUnsupported, match="two axes.*atomic_add"):
        bound.to_code(bound.config_spec.default_config())


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split_into_square(x: torch.Tensor, out: torch.Tensor) -> None:
    for a in hl.tile(x.size(0)):
        _, odd = hl.split(x[a, :].reshape([a, 8, 2]))
        out[a, :, :] = odd[:, None, :]


def test_a_split_already_supplies_one_slice_coordinate() -> None:
    x = torch.arange(48.0).reshape(3, 16)
    out = torch.zeros(3, 8, 8)
    bound = cpu_bind(_split_into_square, (x, out))
    source = bound.to_code(bound.config_spec.default_config())
    assert "slice_lane" not in source
    execute_thread_program(source, (x, out))
    assert torch.equal(out, x[:, None, 1::2].expand_as(out))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_slices(
    x: torch.Tensor,
    y: torch.Tensor,
    fill: torch.Tensor,
    column: torch.Tensor,
    row: torch.Tensor,
    scalar: torch.Tensor,
    unit: torch.Tensor,
) -> None:
    for a in hl.tile(x.size(0)):
        fill[a, :, :] = 3.0
        column[a, :, :] = y[a, :][:, :, None]
        row[a, :, :] = y[a, :][:, None, :]
        scalar[a, :, :] = y[a, 0][:, None, None]
        unit[a, :, :] = x[a, :, 0:1]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_broadcast_values_fill_strided_square_slices() -> None:
    # The seventh lane ends before the block's padding. Check the gaps
    # between the columns as well as every destination.
    x = torch.arange(147.0, device=DEVICE).reshape(3, 7, 7)
    y = torch.arange(21.0, device=DEVICE).reshape(3, 7)
    values = (3.0, y[:, :, None], y[:, None, :], y[:, 0, None, None], x[:, :, :1])
    backing = [x.new_full((3, 7, 14), -1) for _ in values]
    _broadcast_slices(x, y, *(out[:, :, ::2] for out in backing))
    for actual, value in zip(backing, values, strict=True):
        expected = torch.full_like(actual, -1)
        expected[:, :, ::2] = value
        torch.testing.assert_close(actual, expected)


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _literal_expansion(y: torch.Tensor, out: torch.Tensor) -> None:
    for a in hl.tile(y.size(0)):
        out[a, :, :] = y[a, :].unsqueeze(-1).expand(-1, -1, 32) * 2


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_literal_expansion_fills_a_symbolic_square() -> None:
    y = torch.arange(96.0, device=DEVICE).reshape(3, 32)
    out = y.new_full((3, 32, 32), -1)
    _literal_expansion(y, out)
    torch.testing.assert_close(out, y.unsqueeze(-1).expand_as(out) * 2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _slices_around_indices(cols: torch.Tensor, out: torch.Tensor) -> None:
    for r, c in hl.tile([out.size(1), cols.size(0)]):
        out[:, r.index[:, None], None, cols[c][:, None]] = 7


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_first_and_implicit_last_slice_around_two_indices() -> None:
    out = torch.full((2, 2, 3, 2), -1.0, device=DEVICE)
    cols = torch.tensor([0, 1], device=DEVICE)
    expected = out.clone()
    # Separated index tensors in CuTe each contribute their own axis.
    expected[:, :, cols, :] = 7
    _slices_around_indices(cols, out)
    torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _masked_cube(x: torch.Tensor, out: torch.Tensor) -> None:
    for a in hl.tile(x.size(0)):
        hl.store(
            out,
            [a, slice(None), slice(None), slice(None)],
            4.0,
            extra_mask=x[a, :][:, None, :, None] > 0,
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_mask_keeps_the_middle_of_three_equal_slices() -> None:
    x = torch.arange(15.0, device=DEVICE).reshape(3, 5) % 3
    out = x.new_full((3, 5, 5, 5), -1)
    expected = torch.where(x[:, None, :, None] > 0, 4.0, out)
    _masked_cube(x, out)
    torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_reduction(x: torch.Tensor, out: torch.Tensor) -> None:
    for a in hl.tile(x.size(0)):
        out[a, :, :] = x[a, :].sum(-1)[:, None, None]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_slice_loops_after_a_reduction_over_several_lanes() -> None:
    x = torch.arange(96.0, device=DEVICE).reshape(3, 32)
    out = x.new_full((3, 32, 32), -1)
    bound = _broadcast_reduction.bind((x, out))
    bound.set_config(helion.Config(block_sizes=[1], num_threads=[1, 8]))
    bound(x, out)
    torch.testing.assert_close(out, x.sum(-1)[:, None, None].expand_as(out))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _slices_and_range(
    x: torch.Tensor,
    rows: torch.Tensor,
    parts: torch.Tensor,
    cube: torch.Tensor,
    planes: torch.Tensor,
) -> None:
    for t in hl.tile(x.size(0)):
        parts[t, 2:7, 1:11:2] = x[t, :][:, None, :]
        cube[t, :, hl.arange(4), :] = 3.0
        planes[rows[t], :, :] = 5.0


def test_partial_slices_and_slices_beside_occupied_coordinates() -> None:
    x = torch.arange(20.0).reshape(4, 5)
    rows = torch.arange(4).flip(0)
    parts = torch.full((4, 7, 11), -1.0)
    cube = torch.zeros(4, 4, 4, 4)
    planes = torch.zeros(4, 4, 4)
    args = (x, rows, parts, cube, planes)
    bound = cpu_bind(_slices_and_range, args)
    source = bound.to_code(bound.config_spec.default_config())
    expected = parts.clone()
    expected[:, 2:7, 1:11:2] = x[:, None, :]
    execute_thread_program(source, args)
    assert torch.equal(parts, expected)
    assert torch.equal(cube, torch.full_like(cube, 3.0))
    assert torch.equal(planes, torch.full_like(planes, 5.0))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_table_to_squares(
    example: torch.Tensor, pointers: torch.Tensor, out: torch.Tensor
) -> None:
    for a in hl.tile(example.size(0)):
        members = hl.stacktensor_like(example, pointers[:, :])
        out[:, :, a, :, :] = members[a, :, None]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_table_loop_keeps_its_coordinate_beside_repeated_member_slices() -> None:
    x = torch.arange(96.0, device=DEVICE).reshape(2, 2, 3, 8)
    pointers = torch.tensor(
        [member.data_ptr() for member in x.flatten(0, 1)],
        device=DEVICE,
        dtype=torch.uint64,
    ).reshape(2, 2)
    out = x.new_full((2, 2, 3, 8, 8), -1)
    _copy_table_to_squares(x[0, 0], pointers, out)
    torch.testing.assert_close(out, x.unsqueeze(-1).expand_as(out))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _indexed_planes(
    x: torch.Tensor, rows: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t in hl.tile(x.size(0)):
        if form == "row":
            out[rows[t], :, :] = x[t, :][:, None, :]
        elif form == "constant index":
            out[t.index * 0, :, :] = x[:, t][None, :, :]
        elif form == "offset":
            out[t.index + 1 - t.index, :, :] = x[:, t][None, :, :]
        elif form == "group":
            out[rows[t.index // 4], :, :] = x[:, t][None, :, :]
        elif form == "bounded":
            out[torch.where(t.index < 4, 0, t.index), :, :] = x[:, t][None, :, :]
        elif form == "free range":
            out[rows[hl.arange(t.block_size)], :, :] = x[:, t][None, :, :]
        else:
            out[rows[t], :, :] = x[:, t][None, :, :]


@pytest.mark.parametrize(
    "form",
    [
        "row",
        "constant index",
        "offset",
        "group",
        "bounded",
        "shared tile",
        "free range",
    ],
)
def test_slice_beside_a_tensor_index(form: str) -> None:
    x = torch.arange(16.0).reshape(4, 4)
    rows = torch.arange(4).flip(0)
    out = torch.full((4, 4, 4), -1.0)
    args = (x, rows, out, form)
    bound = cpu_bind(_indexed_planes, args)
    config = bound.config_spec.default_config()
    if form == "shared tile":
        # Each lane holds only the column of its own index.
        with pytest.raises(
            helion.exc.BackendUnsupported, match="store to out.*dims 1 and 2"
        ):
            bound.to_code(config)
        return
    expected = out.clone()
    if form == "row":
        expected[rows] = x[:, None, :]
    elif form == "free range":
        # The range has the tile's shape but takes its own thread axis.
        expected[rows] = x
    elif form == "group":
        expected[rows[0]] = x
    elif form == "offset":
        expected[1] = x
    else:
        expected[0] = x
    execute_thread_program(bound.to_code(config), args)
    torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _inactive_tile_beside_square(x: torch.Tensor, out: torch.Tensor) -> None:
    for a, _ in hl.tile([x.size(0), out.size(2)]):
        out[a, :, :] = x[a, :][:, None, :]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_slice_does_not_take_an_inactive_tiles_origin_as_its_column() -> None:
    x = torch.arange(12.0, device=DEVICE).reshape(3, 4)
    out = x.new_full((3, 4, 4), -1)
    _inactive_tile_beside_square(x, out)
    torch.testing.assert_close(out, x[:, None, :].expand_as(out))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _planes_at_tile_ends(
    first: torch.Tensor, last: torch.Tensor, seen: torch.Tensor, width: hl.constexpr
) -> None:
    for t in hl.tile(first.size(0), block_size=width):
        if width > 1:
            seen[t] = 1.0
        first[t.begin, :, :] = 3.0
        last[t.end - 1, :, :] = 5.0


@pytest.mark.parametrize("width", [1, 4])
def test_each_point_selects_a_whole_plane(width: int) -> None:
    # A bare tile attribute retains its block ID. Arithmetic can lose it.
    # In either case even an active tile covers only part of a column axis.
    first = torch.zeros(8, 8, 8)
    last = torch.zeros_like(first)
    seen = torch.zeros(8)
    args = (first, last, seen, width)
    bound = cpu_bind(_planes_at_tile_ends, args)
    execute_thread_program(bound.to_code(bound.config_spec.default_config()), args)
    expected = torch.zeros_like(first)
    expected[::width] = 3.0
    torch.testing.assert_close(first, expected)
    expected.zero_()
    expected[width - 1 :: width] = 5.0
    torch.testing.assert_close(last, expected)
    if width > 1:
        assert torch.equal(seen, torch.ones_like(seen))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _plane_after_rolled_sum(
    x: torch.Tensor, totals: torch.Tensor, out: torch.Tensor
) -> None:
    for t in hl.tile(x.size(0), block_size=1):
        totals[t] = x[t, :].sum(-1)
        out[t.end - 1, :, :] = x[t.begin, 0]


def test_rolled_sum_threads_share_the_plane_after_their_loop() -> None:
    x = torch.arange(64.0).reshape(8, 8)
    totals = torch.zeros(8)
    out = torch.full((8, 8, 8), -1.0)
    args = (x, totals, out)
    bound = cpu_bind(_plane_after_rolled_sum, args)
    config = bound.config_spec.default_config()
    config.config["reduction_loops"] = [2]
    code = bound.to_code(config)
    assert "rindex_lane" in code
    run = execute_thread_program(code, args)
    torch.testing.assert_close(totals, x.sum(-1))
    torch.testing.assert_close(out, x[:, 0, None, None].expand_as(out))
    # The threads must partition the stores, even for a uniform value.
    writes = [v for (base, _), v in run.stored.items() if base == out.data_ptr()]
    assert len(writes) == out.numel()
    assert all(len(v) == 1 for v in writes)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_sum_and_fill(
    x: torch.Tensor, scale: torch.Tensor, totals: torch.Tensor, out: torch.Tensor
) -> None:
    for t in hl.tile(x.size(0), block_size=4):
        v = scale[()]
        totals[t] = torch.sum(v * x[t, :], dim=-1)
        out[t, :] = v


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_and_fill_plane(
    x: torch.Tensor, scale: torch.Tensor, totals: torch.Tensor, out: torch.Tensor
) -> None:
    for t in hl.tile(x.size(0), block_size=1):
        v = scale[()]
        totals[t] = torch.sum(v * x[t, :], dim=-1)
        out[t.begin, :, :] = v


@pytest.mark.parametrize("plane", [False, True])
@pytest.mark.parametrize(("columns", "chunk"), [(33, 16), (48, 32), (100, 8), (7, 4)])
def test_one_value_fills_a_row_that_the_threads_do_not_divide(
    columns: int, chunk: int, plane: bool
) -> None:
    # A 0-d value has no dim of the row, so its store stands behind the loop of the
    # sum. The last of its lanes ends past the row:
    #     for synthetic_lane_1 in range(3):
    #         rindex_lane_1 = thread_idx()[0] + synthetic_lane_1 * 16
    #         rmask_lane_1 = rindex_lane_1 < 33
    # It was refused: "indexing dimension is not active in this scope".
    x = torch.arange(6.0 * columns).reshape(6, columns)
    out = torch.zeros(6, *[columns] * (1 + plane))
    args = x, torch.tensor(3.0), torch.zeros(6), out
    bound = cpu_bind(_sum_and_fill_plane if plane else _scaled_sum_and_fill, args)
    config = bound.config_spec.default_config()
    config.config["reduction_loops"] = [chunk]
    code = bound.to_code(config)
    assert re.search(rf"rmask_lane_(\d+) = rindex_lane_\1 < {columns}\b", code), code
    run = execute_thread_program(code, args)
    torch.testing.assert_close(args[2], 3 * x.sum(-1))
    torch.testing.assert_close(out, torch.full_like(out, 3.0))
    writes = [v for (base, _), v in run.stored.items() if base == out.data_ptr()]
    assert len(writes) == out.numel()
    assert all(len(v) == 1 for v in writes)


def _complete_tile(x: torch.Tensor, out: torch.Tensor) -> None:
    for a, b in hl.tile([out.size(0), out.size(2)], block_size=[1, 8]):
        out[a, :, :] = x[a, :, b]


@pytest.mark.parametrize("static", [True, False])
def test_complete_tile_supplies_the_column_coordinate(static: bool) -> None:
    x = torch.arange(192.0).reshape(3, 8, 8)
    out = torch.full_like(x, -1)
    kernel = helion.kernel(_complete_tile, backend="cute", static_shapes=static)
    bound = cpu_bind(kernel, (x, out))
    code = bound.to_code(bound.config_spec.default_config())
    assert "slice_lane" not in code
    run = execute_thread_program(code, (x, out))
    torch.testing.assert_close(out, x)
    assert all(len(writes) == 1 for writes in run.stored.values())


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _square_in_loop(
    x: torch.Tensor, out: torch.Tensor, masked: torch.Tensor, serial: torch.Tensor
) -> None:
    for a in hl.tile(out.size(0), block_size=1):
        for t in hl.tile(x.size(0), block_size=1):
            out[a, :, :] = x[t, 0][None, None, :]
            hl.store(
                masked,
                [a, slice(None), slice(None)],
                t.begin,
                extra_mask=x[t, 0][None, None, :] > 0,
            )
        for i in hl.grid(x.size(0)):
            serial[a, :, :] = x[i, 1]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_inner_iterations_write_all_columns_for_their_value_and_mask() -> None:
    x = torch.arange(16.0, device=DEVICE).reshape(8, 2)
    x[-1, 0] = -5
    out = x.new_full((2, 8, 8), -1)
    masked, serial = out.clone(), out.clone()
    _square_in_loop(x, out, masked, serial)
    torch.testing.assert_close(out, x[-1, 0].expand_as(out))
    torch.testing.assert_close(masked, torch.full_like(masked, 6))
    torch.testing.assert_close(serial, x[-1, 1].expand_as(serial))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _range_and_complete_tile(
    x: torch.Tensor, out: torch.Tensor, conflict: hl.constexpr
) -> None:
    for t in hl.tile(8, block_size=8):
        if conflict:
            out[hl.arange(8), :, :] = x[:, t][None, :, :]
        else:
            out[hl.arange(8), :, :] = x[t, 0][None, None, :]


@pytest.mark.parametrize("conflict", [True, False])
def test_range_needs_its_own_lane_beside_a_complete_tile(conflict: bool) -> None:
    x = torch.arange(64.0).reshape(8, 8)
    out = torch.full((8, 8, 8), -1.0)
    args = (x, out, conflict)
    bound = cpu_bind(_range_and_complete_tile, args)
    config = bound.config_spec.default_config()
    if conflict:
        with pytest.raises(
            helion.exc.BackendUnsupported, match="store to out.*dims 1 and 2"
        ):
            bound.to_code(config)
        return
    execute_thread_program(bound.to_code(config), args)
    torch.testing.assert_close(out, x[:, 0][None, None, :].expand_as(out))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fill_stack_member(example: torch.Tensor, pointers: torch.Tensor) -> None:
    for t in hl.tile(example.size(0)):
        members = hl.stacktensor_like(example, pointers[0])
        members[t, :, :] = 3.0


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_store_through_a_stack_pointer_fills_the_square() -> None:
    out = torch.zeros(3, 4, 4, device=DEVICE)
    pointers = torch.tensor([out.data_ptr()], dtype=torch.uint64, device=DEVICE)
    _fill_stack_member(out, pointers)
    torch.testing.assert_close(out, torch.full_like(out, 3.0))


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _store_to_indexed_members(
    x: torch.Tensor, pointers: torch.Tensor, select_one: hl.constexpr
) -> None:
    for t in hl.tile(x.size(0), block_size=4):
        indices = t.index // x.size(0) + 1 if select_one else t.index % 2
        members = hl.stacktensor_like(x, pointers[indices])
        members[:, :] = x[:, t][None, :, :]


def test_pointer_and_column_cannot_share_the_tile() -> None:
    args = (torch.empty(4, 4), torch.zeros(2, dtype=torch.uint64), False)
    bound = cpu_bind(_store_to_indexed_members, args)
    with pytest.raises(
        helion.exc.BackendUnsupported, match="store to stack tensor.*dims 0 and 1"
    ):
        bound.to_code(bound.config_spec.default_config())


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_repeated_pointer_leaves_the_tile_for_columns() -> None:
    x = torch.arange(16.0, device=DEVICE).reshape(4, 4)
    out = x.new_full((2, 4, 4), -1)
    expected = out.clone()
    expected[1] = x
    pointers = torch.tensor(
        [member.data_ptr() for member in out], dtype=torch.uint64, device=DEVICE
    )
    _store_to_indexed_members(x, pointers, True)
    torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _member_column(
    example: torch.Tensor, pointers: torch.Tensor, out: torch.Tensor, part: hl.constexpr
) -> None:
    for t in hl.tile(example.size(0)):
        if part:
            one = hl.stacktensor_like(example, pointers[0])
            out[t, 1:5, 2:6] = one[t, :, None]
        else:
            all_members = hl.stacktensor_like(example, pointers[:])
            out[:, t, :, :] = all_members[t, :, None]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("part", [True, False])
def test_stack_load_broadcasts_over_whole_and_partial_slices(part: bool) -> None:
    x = torch.arange(24.0, device=DEVICE).reshape(2, 3, 4)
    pointers = torch.tensor(
        [member.data_ptr() for member in x], dtype=torch.uint64, device=DEVICE
    )
    out = x.new_full((3, 6, 7) if part else (2, 3, 4, 4), -1)
    expected = out.clone()
    if part:
        expected[:, 1:5, 2:6] = x[0, :, :, None]
    else:
        expected[:] = x[:, :, :, None]
    _member_column(x[0], pointers, out, part)
    torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _expanded_tile_and_slices(
    x: torch.Tensor, rows: torch.Tensor, out: torch.Tensor
) -> None:
    for t in hl.tile(x.size(0), block_size=4):
        v = x[t, :]
        value = v[:, None, :, None].expand(-1, v.size(0), -1, -1)
        hl.store(out, [rows[t], t.index, slice(None), slice(None)], value)


def test_slice_loop_beside_an_expanded_tile() -> None:
    x = torch.arange(40.0).reshape(8, 5)
    rows = torch.arange(8).flip(0)
    out = torch.full((8, 8, 5, 5), -1.0)
    expected = out.clone()
    for start in (0, 4):
        tile = slice(start, start + 4)
        expected[rows[tile], tile] = x[tile, None, :, None]
    args = (x, rows, out)
    bound = cpu_bind(_expanded_tile_and_slices, args)
    code = bound.to_code(bound.config_spec.default_config())
    assert "for slice_lane" in code and "for bcast_lane" in code
    execute_thread_program(code, args)
    torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gather_and_broadcast(
    table: torch.Tensor, rows: torch.Tensor, out: torch.Tensor
) -> None:
    for t in hl.tile(rows.size(0)):
        out[t, :, :, :] = table[rows[t, :, None], :]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_repeated_slices_before_a_gathered_trailing_slice() -> None:
    table = torch.arange(7.0, device=DEVICE).reshape(7, 1)
    rows = (torch.arange(12, device=DEVICE).reshape(3, 4) * 3) % 7
    out = table.new_full((3, 4, 4, 1), -1)
    bound = _gather_and_broadcast.bind((table, rows, out))
    config = bound.config_spec.default_config()
    code = bound.to_code(config)
    assert "for slice_lane" in code and "for slice_idx" in code
    bound.compile_config(config)(table, rows, out)
    torch.testing.assert_close(out, table[rows[:, :, None]].expand_as(out))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stack_columns(x: torch.Tensor, dim: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for r in hl.tile(x.size(0)):
        columns = [x[r, x.size(1) - j - 1] for j in hl.static_range(x.size(1))]
        if dim == 0:
            out[r, :] = torch.stack(columns, dim=0).permute(1, 0)
        else:
            out[r, :] = torch.stack(columns, dim=dim)
    return out


@pytest.mark.parametrize(
    ("rows", "cols", "dim"),
    [(4, 4, 1), (8, 8, -1), (16, 16, 1), (4, 4, 0), (3, 4, 1), (32, 4, 1)],
)
def test_stack_selects_by_the_stored_column(rows: int, cols: int, dim: int) -> None:
    # Non-unit column stride keeps the loads scalar for the thread model.
    x = torch.arange(float(rows * cols)).view(cols, rows).T
    args = (x, dim)
    code = cpu_bind(_stack_columns, args).to_code()
    result, stored, _ = execute_thread_program(code, args)
    torch.testing.assert_close(result, x.flip(1))
    assert len(stored) == x.numel() and all(len(v) == 1 for v in stored.values())


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_stack_selects_by_the_stored_column_cuda() -> None:
    x = torch.arange(64.0, device=DEVICE).view(8, 8)
    torch.testing.assert_close(_stack_columns(x, 1), x.flip(1))


def test_stack_selects_by_the_position_of_an_index_range() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def reverse_columns(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for r in hl.tile(x.size(0)):
            # The range is emitted after the stack. Select the member by
            # its position before subtracting it from the last column.
            out[r, 3 - hl.arange(4)] = torch.stack(
                [x[r, 0], x[r, 1], x[r, 2], x[r, 3]], dim=1
            )
        return out

    x = torch.arange(16.0).view(4, 4).T
    code = cpu_bind(reverse_columns, (x,)).to_code()
    result, stored, _ = execute_thread_program(code, (x,))
    torch.testing.assert_close(result, x.flip(1))
    assert len(stored) == x.numel() and all(len(v) == 1 for v in stored.values())
