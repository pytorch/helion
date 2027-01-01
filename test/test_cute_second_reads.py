"""What CuTe compiles in a kernel that stores through a stack tensor under an
``extra_mask``, and in a kernel that scans unsigned elements across warps.

A store through a stack tensor (``hl.stacktensor_like``) under an
``extra_mask`` has no spelling but ``hl.store``, which took no stack tensor
before its fake unpacked the pair, and a scan of unsigned elements across
warps did not compile before the totals its warps exchange took their type
back.  No kernel with either compiled before, so a kernel with one of them
compiles in listed forms alone (the comment above ``_MASKED_STACK_STORE`` in
``helion/_compiler/cute/view_ops.py``), and anything else in it is refused by
its name.

The forms are those of the kernels the two were added for, and no more.
Kernels that move the elements of a row through one device address take the
store and the load through one address, a tile's index plus numbers, and
masks of no dim.  A kernel that scatters the rows of a tile through a table
of addresses that it loads over that tile takes the table, a mask with a
tile's dim or, by a view, a dim of one element, and an operand of no dim
beside one of a tile's.  A kernel that loads, scans and stores takes the
scan's list.  The store into a tensor without a mask is main's ordinary
store.

The kernel of the masked store:

- one device loop: no loop, branch, reduction or scan inside it, no second
  loop;
- ``hl.load`` of a tensor, under an ``extra_mask`` or without, and
  ``hl.store`` into one; under an ``extra_mask``, ``hl.load`` through a stack
  tensor of one device address and ``hl.store`` through a stack tensor of one
  device address or of a pointer table of one dim, a tile's; the members of a
  stack tensor have one dim, and its address comes from no load at a tensor
  of indices;
- a subscript with one position for each dim of its tensor, each known to
  stay inside its dim by numbers of the bind: a tile whose loop begins at
  zero or above and ends at most at the dim's length, a number that Python's
  indexing takes there, a scalar index as the trace hands it over (the begin
  of such a tile), or a tile's index plus numbers that cannot take it below
  zero or out of the index type; a store into a tensor takes no such index,
  and an access through a stack tensor no number and no scalar index;
- pointwise arithmetic, ``torch.where``, a number made a tensor (by
  ``torch.full``, or as an operand of ``torch.where``), a value bound to a
  second name, a tile's begin and index, inline assembly that the kernel
  declares pure, and a view that only inserts dims of one element;
- each dim of an operand is its result's tile's at that place, and each dim
  of an ``extra_mask`` its access's tile's or the number 1; both may have
  fewer dims; a stored value has the dims of its destination, tile for tile;
  a value and a mask are no host tensor as it is;
- no load through a stack tensor of unsigned elements, nor of the bytes of
  packed 4-bit floats, and no store into a tensor of a load through a stack
  tensor whose address is itself a load, as it is loaded.

The kernel of the scan: one device loop that loads tensors at tiles, scans
one tensor once and stores into tensors at tiles, each tile known to stay
inside its dim as above, with a combine function that is emitted as the
kernel wrote it.

A form that is off the list at the masked store's own access (its stack
tensor, its index, the dims of its value and of its mask, a loop or a branch
around it) is refused at the store, and one of the scan's own (the load it
scans, the store of what it returns, a tuple for its input) at the scan,
where the loop holds one scan; any other is refused with the way out, a
kernel of its own for the store or the scan.

A kernel without the two is asked nothing: the forms that are refused beside
a masked store compile beside a store through a stack tensor without a mask,
the one ``tensors[i] = v`` spells and ``hl.store`` now spells too, and a scan
of signed elements, or of unsigned elements inside one warp, stands beside
what it stood beside.

``test_the_forms_and_what_decides_them`` is the table of all of this: a row
is a form, a column a fact of the kernel that decides whether the form is
taken, and each cell renders one kernel on the CPU.
``test_without_a_mask_the_call_is_the_subscripts_kernel`` renders the forms
beside a store without a mask in both spellings.  The tests behind it are of
main's copy of a load through a pointer table into a tensor, which no kernel
of a masked store holds. They cover copies of one selected member, the
multi-entry behavior in ``KNOWN_GAPS.md`` and the refusals for incompatible
layouts, inserted axes and tables longer than the destination.
"""

from __future__ import annotations

import ast
import dataclasses
import re
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import Mock

import pytest
import torch

import helion
from helion import exc
from helion._compiler._inductor.template_buffer import inductor_call_facts
from helion._compiler.compile_environment import HELION_STATIC_DIMS_ATTR
from helion._compiler.cute.standalone import _input_specializations
from helion._compiler.cute.target_facts import TargetFacts
from helion._compiler.runtime_tensor_guards import (
    _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY,
)
from helion._testing import import_path
from helion._testing.cute_codegen import codegen_skip_reason
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import kernel_body
from helion._testing.cute_codegen import patch_target_facts
from helion._testing.cute_thread_model import execute_thread_program
from helion.autotuner.aot_compile import _standalone_call_key
from helion.autotuner.aot_compile import generate_standalone_file
from helion.autotuner.aot_structural_export import _export_classifiers
from helion.autotuner.aot_structural_export import _export_guard_key
from helion.autotuner.aot_structural_export import export_runtime_guards
import helion.language as hl
from helion.runtime.cute.standalone_launcher import _standalone_validate_aliases

if TYPE_CHECKING:
    from pathlib import Path

# Source checks, in the CPU lane: CUDA hidden and native compilation
# forbidden.
pytestmark = [pytest.mark.cpu_only, pytest.mark.cpu_render(TargetFacts())]

_KERNEL: dict[str, Any] = {
    "backend": "cute",
    "static_shapes": True,
    "autotune_effort": "none",
}


@helion.kernel(**_KERNEL)
def _split_saved(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    left = torch.empty_like(x[:, 0])
    right = torch.empty_like(left)
    for rows in hl.tile(x.size(0)):
        value = x[rows, :]
        y[rows, :] = 0.0
        left[rows], right[rows] = hl.split(value)
    return left, right


@helion.kernel(**_KERNEL)
def _sort_saved(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        value = x[rows, :]
        y[rows, :] = 0.0
        out[rows, :], _ = torch.sort(value, dim=-1)
    return out


@helion.kernel(**_KERNEL)
def _topk_saved(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x[:, :1])
    for rows in hl.tile(x.size(0)):
        value = x[rows, :]
        y[rows, :] = 0.0
        out[rows, :], _ = torch.topk(value, 1, dim=-1)
    return out


@helion.kernel(**_KERNEL)
def _scan_saved(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows, cols in hl.tile(x.shape):
        value = x[rows, cols]
        y[rows, cols] = 0.0
        out[rows, cols] = torch.cumsum(value, 1)
    return out


@helion.kernel(**_KERNEL)
def _reshape_saved(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, a, b = x.shape
    out = torch.empty([m, a * b], device=x.device, dtype=x.dtype)
    for rows in hl.tile(m):
        value = x[rows, :, :]
        y[rows, :, :] = 0.0
        out[rows, :] = value.reshape(rows, a * b)
    return out


@helion.kernel(**_KERNEL)
def _mm_saved(x: torch.Tensor, y: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        value = x[rows, :]
        y[rows, :] = 0.0
        out[rows, :] = value @ rhs[:, :]
    return out


def test_standalone_split_checks_each_call(tmp_path: Path) -> None:
    x = torch.arange(2048.0).reshape(1024, 2)
    y = x.clone()
    bound = cpu_bind(_split_saved, (x, y))
    config = helion.Config(block_sizes=[8], num_threads=[8, 2])
    assert "_cute_reread_input" not in bound.to_code(config)
    with (
        bound.env.without_storage_facts(),
        bound.env.without_per_call_facts(static_aot=True),
    ):
        code = bound.to_code(config)
    assert "split_smem" not in code
    for offset in (None, 0, 2):
        storage = torch.arange(2050.0)
        source = storage[:2048].view_as(x)
        dest = y if offset is None else storage[offset : offset + 2048].view_as(x)
        run = execute_thread_program(code, (source, dest), reverse_ctas=offset == 0)
        assert torch.equal(torch.stack(run.result, 1), x)
        assert torch.equal(dest, torch.zeros_like(dest))

    # Exercise the actual AOT file, including the renaming of helper globals.
    path = generate_standalone_file(
        "_split_saved",
        [code],
        "",
        tmp_path,
        dispatch_keys=[_standalone_call_key((x, y))],
    )
    exported = import_path(path)._split_saved
    launch = Mock()
    exported(x, y, _launcher=launch)
    assert launch.call_args.args[2] is x
    exported(x, x, _launcher=launch)
    copy, dest = launch.call_args.args[2:4]
    assert copy is not x and dest is x and torch.equal(copy, x)


def test_standalone_masked_split_needs_no_alias_check(tmp_path: Path) -> None:
    @helion.kernel(**_KERNEL)
    def masked_split(x, y, flags):
        out = torch.empty_like(x)
        for rows, cols in hl.tile(x.shape):
            y[rows, cols] = 0.0
            value = hl.load(x, [rows, cols], extra_mask=flags[rows, cols])
            left, right = hl.split(value.reshape([rows, cols.block_size // 2, 2]))
            out[rows, cols] = hl.join(right, left).reshape([rows, cols])
        return out

    x = torch.arange(128.0).view(4, 32)
    flags = x > 4
    bound = cpu_bind(masked_split, (x, x.clone(), flags))
    with bound.env.without_storage_facts():
        code = bound.to_code(helion.Config(block_sizes=[4, 32]))
    assert "split_smem" in code
    exported = import_path(
        generate_standalone_file("masked_split", [code], "", tmp_path)
    ).masked_split
    launch = Mock()
    exported(x, x, flags, _launcher=launch)
    assert sum(arg is x for arg in launch.call_args.args) == 2
    assert "_cute_reread_input" not in code


def test_standalone_sort_ignores_a_dead_store() -> None:
    @helion.kernel(**_KERNEL)
    def sort_then_store(x, y):
        out = torch.empty_like(x)
        for rows in hl.tile(x.size(0)):
            value = x[rows, :]
            y[rows, :] = 0.0
            out[rows, :], _ = torch.sort(value, dim=-1)
            if rows.block_size > 1:
                x[rows, :] = 0.0
        return out

    x = torch.arange(64.0).view(4, 16).flip(1)
    bound = cpu_bind(sort_then_store, (x, x.clone()))
    with bound.env.without_storage_facts():
        code = bound.to_code(helion.Config(block_sizes=[1], num_threads=[1, 16]))
    expected = x.sort(dim=1).values
    result = execute_thread_program(code, (x, x)).result
    assert torch.equal(result, expected)
    assert torch.equal(x, torch.zeros_like(x))


def test_standalone_split_reserves_the_names_of_the_alias_helpers(
    tmp_path: Path,
) -> None:
    @helion.kernel(**_KERNEL)
    def _cute_reread_apart(_cute_reread_input, _cute_reread_span):
        left = torch.empty_like(_cute_reread_input[:, 0])
        right = torch.empty_like(left)
        for rows in hl.tile(_cute_reread_input.size(0)):
            value = _cute_reread_input[rows, :]
            _cute_reread_span[rows, :] = 0.0
            left[rows], right[rows] = hl.split(value)
        return left, right

    data = torch.arange(64.0).reshape(16, 4)
    x, y = data[:, :2], data[:, 2:]
    bound = cpu_bind(_cute_reread_apart, (x, torch.empty_strided(x.shape, x.stride())))
    with bound.env.without_storage_facts():
        code = bound.to_code(helion.Config(block_sizes=[8], num_threads=[8, 2]))
    path = generate_standalone_file("_cute_reread_apart", [code], "", tmp_path)
    exported = import_path(path)._cute_reread_apart
    launch = Mock()
    exported(x, y, _launcher=launch)
    assert launch.call_args.args[2] is x
    exported(x, x, _launcher=launch)
    copy, dest = launch.call_args.args[2:4]
    assert copy is not x and dest is x and torch.equal(copy, x)


def test_standalone_snapshot_preserves_the_input_strides(tmp_path: Path) -> None:
    data = torch.arange(64.0).reshape(16, 4)
    x = data[:, 1:3]
    dest = torch.empty_strided(x.shape, x.stride())
    bound = cpu_bind(_split_saved, (x, dest))
    with bound.env.without_storage_facts():
        code = bound.to_code(helion.Config(block_sizes=[8], num_threads=[8, 2]))
    expected = x.clone()
    result = execute_thread_program(code, (x, x)).result
    assert torch.equal(torch.stack(result, 1), expected)
    assert torch.equal(x, torch.zeros_like(x))

    # Two interleaved views do not need a copy even though their address
    # spans overlap. The dynamic file shares the static file's check.
    path = generate_standalone_file("_split_saved", [code], "", tmp_path)
    # import_path caches by file stem. Use a different one from the static file.
    exported = import_path(
        path.rename(tmp_path / "dynamic_split_saved.py")
    )._split_saved
    left, right = data[:, :2], data[:, 2:]
    launch = Mock()
    exported(left, right, _launcher=launch)
    assert launch.call_args.args[2] is left
    exported(x, x, _launcher=launch)
    snapshot = launch.call_args.args[2]
    assert snapshot is not x and snapshot.stride() == x.stride()


@pytest.mark.parametrize(
    ("kernel", "shape", "config", "pattern"),
    [
        (
            _sort_saved,
            (4, 16),
            {"block_sizes": [1], "num_threads": [1, 16]},
            "sort_probe",
        ),
        (
            _topk_saved,
            (4, 16),
            {"block_sizes": [1], "num_threads": [1, 16]},
            "sort_probe",
        ),
        (
            _scan_saved,
            (4, 16),
            {"block_sizes": [1, 16], "num_threads": [1, 4]},
            "for scan_i",
        ),
        (_reshape_saved, (4, 4, 8), {"block_sizes": [1]}, "reread_"),
        (_mm_saved, (4, 16), {"block_sizes": [1]}, "for serial_k"),
    ],
)
def test_standalone_rereads_precede_an_aliased_store(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    config: dict[str, list[int]],
    pattern: str,
) -> None:
    x = torch.arange(torch.Size(shape).numel(), 0, -1, dtype=torch.float32).reshape(
        shape
    )
    extra = ()
    if kernel is _mm_saved:
        extra = (torch.eye(16),)
        expected = x.clone()
    elif kernel is _sort_saved:
        expected = x.sort(dim=-1).values
    elif kernel is _topk_saved:
        expected = x.topk(1, dim=-1).values
    elif kernel is _scan_saved:
        expected = x.cumsum(1)
    else:
        expected = x.flatten(1).clone()
    bound = cpu_bind(kernel, (x, x.clone(), *extra))
    with bound.env.without_storage_facts():
        code = bound.to_code(helion.Config.from_dict(config))
    assert pattern in code
    for reverse in (False, True):
        source = x.clone()
        run = execute_thread_program(
            code, (source, source, *extra), reverse_threads=reverse
        )
        assert torch.equal(run.result, expected)
        assert torch.equal(source, torch.zeros_like(source))


def test_unsigned_member_coordinate_widens_before_addressing_a_large_tensor() -> None:
    @helion.kernel(**_KERNEL, index_dtype=torch.int64)
    def increment(raw, ptr, counts):
        for i in hl.grid(1):
            offset = hl.stacktensor_like(raw, ptr[0])[i]
            hl.atomic_add(counts, [offset], 1)

    # A uint32 word with its high bit set can select a valid offset here.
    # Only the three tensor layouts are required to generate the kernel.
    with torch.device("meta"):
        args = (
            torch.empty(1, dtype=torch.uint32),
            torch.empty(1, dtype=torch.uint64),
            torch.empty(2**32, dtype=torch.int32),
        )
    bound = cpu_bind(increment, args)
    body = kernel_body(
        bound.to_code(bound.config_spec.default_config(), output_origin_lines=False)
    )
    word = re.search(r"(\w+) = cutlass\.Uint32\(offset\)", body)
    assert word is not None
    coordinate = f"cutlass.Int64({word[1]})"
    assert f"{coordinate} < cutlass.Int64({2**32})" in body
    assert any(
        coordinate in line and "cute.arch.atomic_add(" in line
        for line in body.splitlines()
    )


@helion.kernel(**_KERNEL)
def _masked_store_through_one_address(
    ptrs: torch.Tensor,
    template: torch.Tensor,
    ids: torch.Tensor,
    flag: torch.Tensor,
    form: hl.constexpr,
) -> None:
    # The member at the table's first address takes sevens at a tile under a
    # mask, or what ``form`` names in the store's place.
    for tile in hl.tile(template.size(0)):
        member = hl.stacktensor_like(template, ptrs[0])
        sevens = template[tile] * 0 + 7
        if form == "a mask of the tile's dim":
            hl.store(member, [tile], sevens, extra_mask=tile.index < 2)
        elif form == "a mask of no dim":
            hl.store(member, [tile], sevens, extra_mask=flag[0] != 0)
        elif form == "two":
            hl.store(member, [tile], sevens, extra_mask=tile.index < 2)
            hl.store(member, [tile], sevens + 1, extra_mask=tile.index >= 2)
        elif form == "a block size as the index":
            hl.store(member, [tile.block_size], template[0], extra_mask=flag[0] != 0)
        elif form == "a value of another rank":
            hl.store(member, [tile], sevens[None, :], extra_mask=flag[0] != 0)
        elif form == "a number as the value":
            hl.store(member, [tile], 7.0, extra_mask=flag[0] != 0)
        elif form == "a number as the index":
            hl.store(member, [0], template[0], extra_mask=flag[0] != 0)
        elif form == "a loaded tensor of indices as the index":
            hl.store(member, [ids[tile]], sevens, extra_mask=flag[0] != 0)
        elif form == "a slice as the index":
            hl.store(member, [slice(0, 2)], 7, extra_mask=flag[0] != 0)
        else:
            # The address as a table of one entry, by a view.
            entry = hl.stacktensor_like(template, ptrs[0][None])
            hl.store(entry, [tile], sevens[None, :], extra_mask=flag[0] != 0)


@helion.kernel(**_KERNEL)
def _masked_store_through_a_table_over_a_tile(
    ptrs: torch.Tensor,
    template: torch.Tensor,
    rows: torch.Tensor,
    keep: torch.Tensor,
    form: hl.constexpr,
) -> None:
    # Every entry of the table, loaded over the tile ``entry``, takes its row
    # of ``rows`` at the tile ``lane`` under a mask.
    for entry, lane in hl.tile([ptrs.size(0), template.size(0)]):
        members = hl.stacktensor_like(template, ptrs[entry])
        if form == "a mask with a value per element":
            hl.store(
                members, [lane], rows[entry, lane], extra_mask=keep[entry, lane] > 0
            )
        elif form == "a mask with a value per entry of the table":
            live = keep[entry, 0] > 0
            hl.store(members, [lane], rows[entry, lane], extra_mask=live[:, None])
        elif form == "a mask of the subscript's dim":
            hl.store(
                members, [lane], rows[entry, lane], extra_mask=lane.index < keep[0, 0]
            )
        else:
            # A load through the table beside the store: plus one, or stored
            # as it is loaded (the store that main takes by a lowering of its
            # own, the table's copy), under a mask and by the subscript.
            hl.store(members, [lane], rows[entry, lane], extra_mask=lane.index < 2)
            live = keep[entry, lane] > 0
            if form == "a load through the table beside it":
                rows[entry, lane] = hl.load(members, [lane], extra_mask=live) + 1
            elif form == "a table's rows as they are loaded, under a mask":
                rows[entry, lane] = hl.load(members, [lane], extra_mask=live)
            else:
                rows[entry, lane] = members[lane]


@helion.kernel(**_KERNEL)
def _masked_store_through_a_table_over_its_subscripts_tile(
    ptrs: torch.Tensor, template: torch.Tensor, square: torch.Tensor
) -> None:
    # The table and the subscript over one tile: a thread has one place in it.
    for tile in hl.tile(template.size(0)):
        members = hl.stacktensor_like(template, ptrs[tile])
        hl.store(members, [tile], square[tile, tile], extra_mask=tile.index < 2)


@helion.kernel(**_KERNEL)
def _a_square_of_one_tile(square: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # The load of the kernel above, two dims of one tile, in a kernel with no
    # stack tensor.
    for tile in hl.tile(square.size(0)):
        out[tile, tile] = square[tile, tile] + 1
    return out


@helion.kernel(**_KERNEL)
def _masked_store_through_a_table_of_two_dims(
    ptrs: torch.Tensor, template: torch.Tensor, rows: torch.Tensor
) -> None:
    # A table loaded over two tiles.
    for first, second, lane in hl.tile([ptrs.size(0), ptrs.size(1), template.size(0)]):
        members = hl.stacktensor_like(template, ptrs[first, second])
        hl.store(members, [lane], rows[first, second, lane], extra_mask=lane.index < 2)


@helion.kernel(**_KERNEL)
def _masked_store_through_members_of_two_dims(
    ptrs: torch.Tensor, example: torch.Tensor
) -> None:
    for row, lane in hl.tile([example.size(0), example.size(1)]):
        members = hl.stacktensor_like(example, ptrs[0])
        hl.store(members, [row, lane], example[row, lane], extra_mask=lane.index < 2)


@helion.kernel(**_KERNEL)
def _masked_store_through_members_of_no_dim(
    ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor, flag: torch.Tensor
) -> None:
    # Each entry of a table that is loaded over a tile is the address of one
    # element.
    for tile in hl.tile(x.size(0)):
        members = hl.stacktensor_like(example, ptrs[tile])
        hl.store(members, [], x[tile], extra_mask=flag[0] != 0)


@helion.kernel(**_KERNEL)
def _masked_store_through_a_table_as_it_is_loaded(
    ptrs: torch.Tensor,
    template: torch.Tensor,
    rows: torch.Tensor,
    keep: torch.Tensor,
    form: hl.constexpr,
) -> None:
    # The entries of the table as the kernel loads them: under an
    # ``extra_mask`` of its own, whose zeros the store's mask leaves out, or
    # at the tile's index plus a number, where the load's own bound gives a
    # zero that no mask of the kernel knows of.
    for entry, lane in hl.tile([rows.size(0), template.size(0)]):
        if form == "under an extra_mask of the kernel's":
            live = keep[entry, 0] > 0
            address = hl.load(ptrs, [entry], extra_mask=live)
            members = hl.stacktensor_like(template, address)
            there = live & (address != 0)
            hl.store(members, [lane], rows[entry, lane], extra_mask=there[:, None])
        else:
            members = hl.stacktensor_like(template, ptrs[entry.index + 1])
            hl.store(
                members, [lane], rows[entry, lane], extra_mask=keep[entry, lane] > 0
            )


@helion.kernel(**_KERNEL)
def _masked_store_through_a_table_the_kernel_computes(
    ptrs: torch.Tensor,
    template: torch.Tensor,
    rows: torch.Tensor,
    keep: torch.Tensor,
    ids: torch.Tensor,
    scratch: torch.Tensor,
    form: hl.constexpr,
) -> None:
    # A zero that a load at indices gives where its index lies behind its
    # tensor, on its way to an address: by the mask the table is loaded
    # under, or through a tensor that the kernel stores into, by that tensor
    # or by a view of it that the host code takes.
    view = scratch.view(-1)
    for entry, lane in hl.tile([rows.size(0), template.size(0)]):
        if form == "under an extra_mask from a load at indices":
            live = ids[entry.index + 1] > 0
            address = hl.load(ptrs, [entry], extra_mask=live)
            members = hl.stacktensor_like(template, address)
            there = live & (address != 0)
            hl.store(members, [lane], rows[entry, lane], extra_mask=there[:, None])
        elif form == "the store in front of the load":
            scratch[entry] = ptrs[entry.index + 1]
            members = hl.stacktensor_like(template, scratch[entry])
            hl.store(
                members, [lane], rows[entry, lane], extra_mask=keep[entry, lane] > 0
            )
        elif form == "the store into a view of it":
            view[entry] = ptrs[entry.index + 1]
            members = hl.stacktensor_like(template, scratch[entry])
            hl.store(
                members, [lane], rows[entry, lane], extra_mask=keep[entry, lane] > 0
            )
        elif form == "the load from a view of it":
            scratch[entry] = ptrs[entry.index + 1]
            members = hl.stacktensor_like(template, view[entry])
            hl.store(
                members, [lane], rows[entry, lane], extra_mask=keep[entry, lane] > 0
            )
        else:
            members = hl.stacktensor_like(template, scratch[entry])
            hl.store(
                members, [lane], rows[entry, lane], extra_mask=keep[entry, lane] > 0
            )
            scratch[entry] = ptrs[entry.index + 1]


@helion.kernel(**_KERNEL)
def _masked_store_through_a_table_of_another_argument(
    ptrs: torch.Tensor,
    template: torch.Tensor,
    rows: torch.Tensor,
    keep: torch.Tensor,
    written: torch.Tensor,
    read_back: torch.Tensor,
) -> None:
    # The same zero by two arguments: stored into one and loaded back from
    # the other, which are two tensors in the trace whatever memory the call
    # gives for them.
    for entry, lane in hl.tile([rows.size(0), template.size(0)]):
        written[entry] = ptrs[entry.index + 1]
        members = hl.stacktensor_like(template, read_back[entry])
        hl.store(members, [lane], rows[entry, lane], extra_mask=keep[entry, lane] > 0)


@helion.kernel(**_KERNEL)
def _masked_store_inside_a_loop(
    ptrs: torch.Tensor, x: torch.Tensor, flag: torch.Tensor
) -> None:
    for tile in hl.tile(x.size(0)):
        for _step in hl.grid(2):
            member = hl.stacktensor_like(x, ptrs[0])
            hl.store(member, [tile], x[tile], extra_mask=flag[0] != 0)


@helion.kernel(**_KERNEL)
def _masked_store_inside_a_branch(
    ptrs: torch.Tensor, x: torch.Tensor, flag: torch.Tensor
) -> None:
    # No name holds the stack tensor: one that a branch holds, made there or
    # in front of it, does not trace on main, by the subscript either.
    for tile in hl.tile(x.size(0)):
        if flag[0] != 0:
            hl.store(
                hl.stacktensor_like(x, ptrs[0]),
                [tile],
                x[tile],
                extra_mask=tile.index < 2,
            )


@helion.kernel(**_KERNEL)
def _a_host_tensor_as_it_is(
    x: torch.Tensor,
    out: torch.Tensor,
    ptrs: torch.Tensor,
    flag: torch.Tensor,
    form: hl.constexpr,
) -> torch.Tensor:
    # Host tensors as long as the loop's registered block size, given to a
    # store or to a load as they are, with no load in front of them.
    block = hl.register_block_size(x.size(0))
    buffer = torch.zeros(block, dtype=x.dtype, device=x.device)
    live = torch.ones(block, dtype=torch.bool, device=x.device)
    switch = torch.ones((), dtype=torch.int32, device=x.device)
    for tile in hl.tile(x.size(0), block_size=block):
        member = hl.stacktensor_like(x, ptrs[0])
        if form == "the stored value":
            hl.store(member, [tile], buffer, extra_mask=flag[0] != 0)
        elif form == "the stored value, by a second name":
            again = buffer
            hl.store(member, [tile], again, extra_mask=flag[0] != 0)
        elif form == "the store's extra_mask":
            hl.store(member, [tile], x[tile], extra_mask=live)
        elif form == "the extra_mask of a load":
            kept = hl.load(x, [tile], extra_mask=live)
            hl.store(member, [tile], kept, extra_mask=flag[0] != 0)
        elif form == "a second name in front of the tile's first use":
            # The trace reads the tile's size off the name, used or not.
            alive = live  # noqa: F841
            hl.store(member, [tile], x[tile], extra_mask=flag[0] != 0)
        elif form == "a second name compared for the store's extra_mask":
            # Of no dim: the comparison is pointwise and fits every access.
            again = switch
            hl.store(member, [tile], x[tile], extra_mask=again != 0)
        else:
            hl.store(member, [tile], x[tile], extra_mask=flag[0] != 0)
            hl.store(out, [tile], buffer)
    return out


def _store_at_a_built_index(
    ptrs: torch.Tensor,
    template: torch.Tensor,
    half: torch.Tensor,
    flag: torch.Tensor,
    index: hl.constexpr,
) -> None:
    # The member at the table's first address takes 7 at an index built from
    # a tile's own, over half the member.
    width = half.size(0)
    for tile in hl.tile(width):
        row = hl.stacktensor_like(template, ptrs[0])
        sevens = half[tile] * 0 + 7
        if index == "a tile's index":
            hl.store(row, [tile.index], sevens, extra_mask=flag[0] != 0)
        elif index == "plus a number":
            hl.store(row, [tile.index + 4], sevens, extra_mask=flag[0] != 0)
        elif index == "plus a size":
            hl.store(row, [tile.index + width], sevens, extra_mask=flag[0] != 0)
        elif index == "minus a number":
            hl.store(row, [tile.index - 1], sevens, extra_mask=flag[0] != 0)
        else:
            hl.store(
                row, [tile.index + tile.block_size], sevens, extra_mask=flag[0] != 0
            )


_masked_store_at_a_built_index = helion.kernel(_store_at_a_built_index, **_KERNEL)
_masked_store_at_a_built_index_of_any_shape = helion.kernel(
    _store_at_a_built_index, **{**_KERNEL, "static_shapes": False}
)


@helion.kernel(**_KERNEL)
def _masked_store_over_a_tile_from(
    ptrs: torch.Tensor,
    template: torch.Tensor,
    flag: torch.Tensor,
    begin: hl.constexpr,
    access: hl.constexpr,
) -> None:
    # A tile of four that begins at ``begin``.  The member at the table's
    # first address takes 7 under a mask at the tile's index plus two or at
    # the tile itself, or it takes at that index what the template holds at
    # the tile.
    for tile in hl.tile(begin, begin + 4):
        row = hl.stacktensor_like(template, ptrs[0])
        if access == "a load at the tile":
            hl.store(row, [tile.index + 2], template[tile], extra_mask=flag[0] != 0)
        else:
            sevens = tile.index.to(template.dtype) * 0 + 7
            if access == "the store at the tile":
                hl.store(row, [tile], sevens, extra_mask=flag[0] != 0)
            else:
                hl.store(row, [tile.index + 2], sevens, extra_mask=flag[0] != 0)


@helion.kernel(**_KERNEL)
def _masked_store_beside_a_tile_from_below_zero(
    ptrs: torch.Tensor,
    template: torch.Tensor,
    flags: torch.Tensor,
    out: torch.Tensor,
    form: hl.constexpr,
) -> None:
    # Two tiles, the first of four elements from four below zero.  The member
    # at the table's first address takes the template's elements at the
    # second tile: under a mask that ``flags`` holds at the first tile's
    # begin, or under a mask of no dim, beside a copy of ``flags`` at the
    # first tile.
    for first, second in hl.tile([-4, 0], [0, template.size(0)], block_size=[4, 8]):
        row = hl.stacktensor_like(template, ptrs[0])
        if form == "the tile's begin as a position":
            hl.store(
                row, [second], template[second], extra_mask=flags[first.begin] != 0
            )
        else:
            hl.store(row, [second], template[second], extra_mask=flags[0] != 0)
            out[first] = flags[first]


@helion.kernel(**_KERNEL)
def _a_position_behind_its_dim(
    x: torch.Tensor,
    short: torch.Tensor,
    ids: torch.Tensor,
    ptrs: torch.Tensor,
    flag: torch.Tensor,
    form: hl.constexpr,
) -> None:
    # One device loop over ``x``, which has twice the elements of ``short``.
    # The member at the table's first address takes at a tile, under a mask,
    # the elements of ``x`` plus what ``short`` holds at the position that
    # ``form`` names; or ``short`` is stored into at a tile; or the store
    # itself is what ``form`` names.
    for tile in hl.tile(x.size(0)):
        member = hl.stacktensor_like(x, ptrs[0])
        if form == "a tile":
            hl.store(member, [tile], x[tile] + short[tile], extra_mask=flag[0] != 0)
        elif form == "a tile's index":
            hl.store(
                member, [tile], x[tile] + short[tile.index], extra_mask=flag[0] != 0
            )
        elif form == "a tile's begin":
            hl.store(
                member, [tile], x[tile] + short[tile.begin], extra_mask=flag[0] != 0
            )
        elif form == "a number behind the end":
            hl.store(member, [tile], x[tile] + short[4], extra_mask=flag[0] != 0)
        elif form == "a number counted from the end":
            hl.store(member, [tile], x[tile] + short[-1], extra_mask=flag[0] != 0)
        elif form == "a number counted from before the begin":
            hl.store(member, [tile], x[tile] + short[-5], extra_mask=flag[0] != 0)
        elif form == "a store at a tile":
            hl.store(member, [tile], x[tile], extra_mask=flag[0] != 0)
            short[tile] = x[tile]
        elif form == "members shorter than the loop":
            shorter = hl.stacktensor_like(short, ptrs[0])
            hl.store(shorter, [tile], x[tile], extra_mask=flag[0] != 0)
        elif form == "a value as long as the tile's begin":
            sevens = torch.full((tile.begin,), 7, dtype=x.dtype, device=x.device)
            hl.store(member, [tile], sevens, extra_mask=flag[0] != 0)
        else:
            # The index, a tensor that the kernel loads whole.
            hl.store(member, [ids[:]], x[tile], extra_mask=flag[0] != 0)


def _store_at_a_shifted_index(
    ptrs: torch.Tensor,
    template: torch.Tensor,
    line: torch.Tensor,
    flag: torch.Tensor,
    shift: hl.constexpr,
) -> None:
    # The member at the table's first address takes 7 at a tile's index plus
    # ``shift``, over the elements of ``line``.
    for tile in hl.tile(line.size(0)):
        row = hl.stacktensor_like(template, ptrs[0])
        sevens = line[tile] * 0 + 7
        hl.store(row, [tile.index + shift], sevens, extra_mask=flag[0] != 0)


_masked_store_at_a_shifted_index_of_32_bits = helion.kernel(
    _store_at_a_shifted_index, **_KERNEL, index_dtype=torch.int32
)
_masked_store_at_a_shifted_index_of_8_bits = helion.kernel(
    _store_at_a_shifted_index, **_KERNEL, index_dtype=torch.int8
)
_masked_store_at_a_shifted_index_of_unsigned_32_bits = helion.kernel(
    _store_at_a_shifted_index, **_KERNEL, index_dtype=torch.uint32
)


@helion.kernel(**_KERNEL)
def _store_at_a_slice_as_it_is_written(
    ptrs: torch.Tensor,
    template: torch.Tensor,
    stepped: hl.constexpr,
    spelling: hl.constexpr,
) -> None:
    # Elements of the member at a slice that reaches the store as it is
    # written, without a mask: two at twice a grid index, by the call and by
    # a subscript that holds the slice object, or every second of four at
    # four times the index, by the call and by the subscript.
    for i in hl.grid(4):
        rows = hl.stacktensor_like(template, ptrs[0])
        if stepped:
            if spelling == "the call":
                hl.store(rows, [slice(4 * i, 4 * i + 4, 2)], 7)
            else:
                rows[4 * i : 4 * i + 4 : 2] = 7
        elif spelling == "the call":
            hl.store(rows, [slice(2 * i, 2 * i + 2)], 7)
        else:
            rows[slice(2 * i, 2 * i + 2)] = 7


def _a_form_beside_a_store(
    x: torch.Tensor,
    out: torch.Tensor,
    two_rows: torch.Tensor,
    one_row: torch.Tensor,
    ids: torch.Tensor,
    ptrs: torch.Tensor,
    flag: torch.Tensor,
    form: hl.constexpr,
    store: hl.constexpr,
) -> torch.Tensor:
    # One device loop over ``x``: a store of its tile, as it is loaded,
    # through the stack tensor of one address (under an ``extra_mask``, by
    # the call without one, or by the subscript), and behind it what ``form``
    # names.
    for tile in hl.tile(x.size(0)):
        member = hl.stacktensor_like(x, ptrs[0])
        if store == "under a mask":
            hl.store(member, [tile], x[tile], extra_mask=flag[0] != 0)
        elif store == "by the call":
            hl.store(member, [tile], x[tile])
        else:
            member[tile] = x[tile]
        if form == "a tile's begin in a value":
            out[tile] = x[tile] + tile.begin
        elif form == "a tile's end in a value":
            out[tile] = x[tile] + tile.end
        elif form == "a tile's id in a value":
            out[tile] = x[tile] + tile.id
        elif form == "a tile's count in a value":
            out[tile] = x[tile] + tile.count
        elif form == "a tile's block size in a value":
            out[tile] = x[tile] + tile.block_size
        elif form == "a load under an extra_mask":
            out[tile] = hl.load(x, [tile], extra_mask=flag[0] != 0)
        elif form == "a store under an extra_mask":
            hl.store(out, [tile], x[tile], extra_mask=flag[0] != 0)
        elif (
            form == "torch.where of floats" or form == "torch.where of 32-bit integers"
        ):
            out[tile] = torch.where(x[tile] > 0, x[tile], out[tile])
        elif form == "torch.where with a number for a tensor":
            out[tile] = torch.where(x[tile] > 0, x[tile], 0)
        elif (
            form == "a maximum of 64-bit integers"
            or form == "a maximum of 32-bit integers"
        ):
            out[tile] = torch.maximum(x[tile], out[tile])
        elif form == "a clamp of 32-bit integers":
            out[tile] = torch.clamp(x[tile], 0, 5)
        elif form == "a number made a tensor by torch.full_like":
            out[tile] = x[tile] + torch.full_like(x[tile], 3)
        elif form == "a value bound to a second name":
            first = x[tile]
            second = first
            out[tile] = second
        elif form == "sums, products, negations and bit operations of 64-bit integers":
            out[tile] = -(x[tile] * 2 - 1) + (((~x[tile] & 7) | 1) ^ x[tile])
        elif (
            form == "a load of 32-bit integers under an extra_mask of their comparison"
        ):
            out[tile] = hl.load(x, [tile], extra_mask=x[tile] > 0)
        elif form == "a tile's index plus a number in a value of 32-bit integers":
            out[tile] = tile.index + 1
        elif form == "a sum of 32-bit integers":
            out[tile] = x[tile] + 1
        elif form == "a product of 32-bit integers and their comparison":
            out[tile] = x[tile] * (x[tile] > 0)
        elif form == "a conversion to 32-bit integers":
            out[tile] = ids[tile].to(torch.int32)
        elif form == "a shift of 32-bit integers":
            out[tile] = x[tile] >> 1
        elif form == "a floor division of 32-bit integers":
            out[tile] = x[tile] // 2
        elif form == "inline assembly declared pure":
            out[tile] = hl.inline_asm_elementwise(
                "mov.f32 $0, $1;", "=f,f", [x[tile]], torch.float32, True, 1
            )
        elif form == "inline assembly declared pure that returns 32-bit integers":
            out[tile] = hl.inline_asm_elementwise(
                "mov.b32 $0, $1;", "=r,r", [x[tile]], torch.int32, True, 1
            )
        elif form == "inline assembly not declared pure":
            out[tile] = hl.inline_asm_elementwise(
                "mov.b32 $0, $1;", "=r,r", [x[tile]], torch.int32, False, 1
            )
        elif form == "a load and a store at a full slice":
            one_row[:, tile] = one_row[:, tile] + 1
        elif form == "a load at a tile's begin":
            out[tile] = x[tile] + x[tile.begin]
        elif form == "a store at a number":
            two_rows[0, tile] = x[tile]
        elif form == "a load at a tile's index plus a number":
            out[tile] = x[tile.index + 32]
        elif form == "a load at a tile's index minus a number":
            out[tile] = x[tile.index - 1]
        elif form == "a load through a stack tensor under an extra_mask":
            # (Stored as it is loaded, a load through a stack tensor whose
            # address is a load takes a lowering of its own.)
            out[tile] = hl.load(member, [tile], extra_mask=flag[0] != 0) + 1
        elif form == (
            "a load through a stack tensor under an extra_mask at a tile's index "
            "plus a number"
        ):
            out[tile] = hl.load(member, [tile.index + 32], extra_mask=flag[0] != 0) + 1
        elif form == (
            "a load through a stack tensor under an extra_mask at a tile's index "
            "minus a number"
        ):
            out[tile] = hl.load(member, [tile.index - 1], extra_mask=flag[0] != 0) + 1
        elif form == "a load through a stack tensor under an extra_mask at a number":
            out[tile] = x[tile] + hl.load(member, [0], extra_mask=flag[0] != 0)
        elif form == "a load through a stack tensor without a mask":
            out[tile] = member[tile] + 1
        elif form == "a second store through the stack tensor, without a mask":
            member[tile] = x[tile] + 1
        elif form == (
            "the store of a load through a stack tensor of a loaded address, as it "
            "is loaded"
        ):
            out[tile] = hl.load(member, [tile], extra_mask=flag[0] != 0)
        elif form == (
            "the store of a load through a stack tensor of a computed address, as "
            "it is loaded"
        ):
            other = hl.stacktensor_like(x, ids[0].to(torch.uint64))
            out[tile] = hl.load(other, [tile], extra_mask=flag[0] != 0)
        elif form == "a store at a tile's index plus a number":
            out[tile.index + 32] = x[tile]
        elif form == "a store at a tile's index minus a number":
            out[tile.index - 1] = x[tile]
        elif form == "a branch":
            if flag[0] != 0:
                out[tile] = x[tile]
        elif form == "a loop":
            for step in hl.grid(2):
                out[tile] = x[tile] + step
        elif form == "a while loop":
            steps = x[tile.begin]
            while steps > 0:
                steps = steps - 1
            out[tile] = x[tile] + steps
        elif form == "a sum over the tile":
            out[tile] = x[tile] + x[tile].sum()
        elif form == "a maximum over the tile":
            out[tile] = x[tile] + x[tile].amax()
        elif form == "a mean over the tile":
            out[tile] = x[tile] + x[tile].mean()
        elif form == "torch.sort":
            out[tile] = torch.sort(x[tile], dim=0).values
        elif form == "torch.topk":
            out[tile] = torch.topk(x[tile], 1, dim=0).values
        elif form == "torch.gather":
            out[tile] = torch.gather(x[tile], 0, ids[tile])
        elif form == "hl.associative_scan":
            out[tile] = hl.associative_scan(torch.add, x[tile], dim=0)
        elif form == "hl.full":
            out[tile] = x[tile] + hl.full([tile], 1, x.dtype)
        elif form == "hl.zeros":
            out[tile] = x[tile] + hl.zeros([tile], x.dtype)
        elif form == "hl.arange":
            out[tile] = x[tile] + hl.arange(tile.block_size)
        elif form == "torch.tensor":
            out[tile] = x[tile] + torch.tensor(3, dtype=x.dtype)
        elif form == "arithmetic on a scalar index":
            out[tile] = x[tile] + x[2 * tile.begin]
        elif form == "a subscript with None":
            one_row[:, tile] = hl.load(x, [None, tile])
        elif form == "a slice with bounds":
            out[0:2] = x[0:2]
        elif form == "a loaded tensor of indices":
            out[tile] = x[ids[tile]]
        elif form == "a product of a tile's index":
            out[tile] = x[tile.index * 2]
    return out


_a_form_beside_a_stack_store = helion.kernel(_a_form_beside_a_store, **_KERNEL)
_a_form_beside_a_stack_store_of_any_shape = helion.kernel(
    _a_form_beside_a_store, **{**_KERNEL, "static_shapes": False}
)


@helion.kernel(**_KERNEL)
def _two_device_loops(
    x: torch.Tensor,
    out: torch.Tensor,
    ptrs: torch.Tensor,
    flag: torch.Tensor,
    masked: hl.constexpr,
) -> torch.Tensor:
    # A store through a stack tensor in one device loop and a copy in a
    # second.
    for tile in hl.tile(x.size(0)):
        member = hl.stacktensor_like(x, ptrs[0])
        sevens = x[tile] * 0 + 7
        if masked:
            hl.store(member, [tile], sevens, extra_mask=flag[0] != 0)
        else:
            hl.store(member, [tile], sevens)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile]
    return out


@helion.kernel(**_KERNEL)
def _shifted_load_in_front_of_a_store(
    x: torch.Tensor,
    out: torch.Tensor,
    ptrs: torch.Tensor,
    flag: torch.Tensor,
    store: hl.constexpr,
) -> torch.Tensor:
    # A thread loads the element of ``x`` 32 lanes on, which another thread
    # of the tile then stores: through the stack tensor whose address is
    # ``x``'s, under a mask or without one, or into ``x`` itself.
    for tile in hl.tile(x.size(0)):
        rows = hl.stacktensor_like(x, ptrs[0])
        shifted = x[tile.index + 32]
        if store == "through a stack tensor under a mask":
            hl.store(rows, [tile], out[tile] * 0 + 7, extra_mask=flag[0] != 0)
        elif store == "through a stack tensor":
            rows[tile] = out[tile] * 0 + 7
        else:
            x[tile] = out[tile] * 0 + 7
        out[tile] = shifted
    return out


@helion.kernel(**_KERNEL)
def _shifted_load_behind_a_store(
    x: torch.Tensor,
    out: torch.Tensor,
    ptrs: torch.Tensor,
    flag: torch.Tensor,
    store: hl.constexpr,
) -> torch.Tensor:
    # The load of ``_shifted_load_in_front_of_a_store`` behind its store.
    for tile in hl.tile(x.size(0)):
        rows = hl.stacktensor_like(x, ptrs[0])
        if store == "through a stack tensor under a mask":
            hl.store(rows, [tile], out[tile] * 0 + 7, extra_mask=flag[0] != 0)
        elif store == "through a stack tensor":
            rows[tile] = out[tile] * 0 + 7
        else:
            x[tile] = out[tile] * 0 + 7
        out[tile] = x[tile.index + 32]
    return out


@helion.kernel(**_KERNEL)
def _two_stores_of_an_element(
    x: torch.Tensor,
    out: torch.Tensor,
    ptrs: torch.Tensor,
    flag: torch.Tensor,
    store: hl.constexpr,
) -> torch.Tensor:
    # A thread stores its element of ``x`` and then the element 32 lanes on,
    # which is another thread's: through the stack tensor whose address is
    # ``x``'s, under a mask or without one, or into ``x`` itself.
    for tile in hl.tile(x.size(0)):
        rows = hl.stacktensor_like(x, ptrs[0])
        sevens = out[tile] * 0 + 7
        x[tile] = sevens
        if store == "through a stack tensor under a mask":
            hl.store(rows, [tile.index + 32], sevens + 2, extra_mask=flag[0] != 0)
        elif store == "through a stack tensor":
            rows[tile.index + 32] = sevens + 2
        else:
            hl.store(x, [tile.index + 32], sevens + 2, extra_mask=flag[0] != 0)
    return out


@helion.kernel(**_KERNEL)
def _two_tiles_beside_a_stack_store(
    x: torch.Tensor,
    out: torch.Tensor,
    grid: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    form: hl.constexpr,
) -> torch.Tensor:
    # Two tiles of one loop, ``lanes`` over ``x`` and ``slot`` over ``out``,
    # and a masked store through the stack tensor at ``slot``: a mask over
    # one tile on an access at the other, and an operation on values of the
    # two.
    for lanes, slot in hl.tile([x.size(0), out.size(0)]):
        row = hl.stacktensor_like(template, ptrs[0])
        sevens = template[slot] * 0 + 7
        if form == "the masked store's mask over another tile":
            hl.store(row, [slot], sevens, extra_mask=x[lanes] != 0)
        else:
            hl.store(row, [slot], sevens, extra_mask=slot.index < 2)
        if form == "a load's mask over another tile":
            out[slot] = hl.load(out, [slot], extra_mask=x[lanes] != 0) + 1
        elif form == "a store's mask over another tile":
            hl.store(out, [slot], sevens, extra_mask=x[lanes] != 0)
        elif form == "a load's mask over its own tile":
            out[slot] = hl.load(out, [slot], extra_mask=slot.index < 2) + 1
        elif form == "a sum of values of two tiles":
            out[slot] = x[lanes] + out[slot]
        elif form == "a sum of values of two tiles, each a dim of one element":
            grid[lanes, slot] = x[lanes][:, None] + out[slot][None, :]
    return out


@helion.kernel(**_KERNEL)
def _spanning_store_beside_a_stack_store(
    x: torch.Tensor,
    out: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    value: hl.constexpr,
    masked: hl.constexpr,
) -> torch.Tensor:
    # Two tiles of one loop, and the config says how long each is: under
    # ``block_sizes=[2, 1]`` a value over ``lanes`` spans two lanes where a
    # destination at ``slot`` has one element.  The value is an ordinary
    # store's, or the store's through the stack tensor, whose name is then
    # assigned in two arms.
    for lanes, slot in hl.tile([x.size(0), out.size(0)]):
        row = hl.stacktensor_like(template, ptrs[0])
        sevens = template[slot] * 0 + 7
        if value == "an ordinary store's":
            out[slot] = x[lanes]
        else:
            sevens = x[lanes] * 0 + 7
        if masked:
            hl.store(row, [slot], sevens, extra_mask=slot.index < 2)
        else:
            hl.store(row, [slot], sevens)
    return out


@helion.kernel(**_KERNEL)
def _tile_at_a_number_beside_a_stack_store(
    x: torch.Tensor,
    out: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    masked: hl.constexpr,
) -> torch.Tensor:
    # A tile of ``x`` at a number: the subscript leaves the tile's dim no
    # position, and every lane stores into the one element.
    for tile in hl.tile(x.size(0)):
        hl.store(out, [0], x[tile])
        row = hl.stacktensor_like(template, ptrs[0])
        sevens = template[tile] * 0 + 7
        if masked:
            hl.store(row, [tile], sevens, extra_mask=tile.index < 2)
        else:
            hl.store(row, [tile], sevens)
    return out


@helion.kernel(**_KERNEL)
def _a_tile_at_a_member_of_one_element(
    x: torch.Tensor, one: torch.Tensor, ptrs: torch.Tensor, flag: torch.Tensor
) -> None:
    # The tile's elements under a mask into a member of one element, which
    # the tile's subscript addresses at 0 in every lane.
    for tile in hl.tile(x.size(0)):
        row = hl.stacktensor_like(one, ptrs[0])
        hl.store(row, [tile], x[tile], extra_mask=flag[0] != 0)


@helion.kernel(**_KERNEL)
def _stack_load_beside_a_stack_store(
    words: torch.Tensor,
    wide: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    flag: torch.Tensor,
    masked: hl.constexpr,
) -> torch.Tensor:
    # The load, converted to the type of ``wide``, and the second stack
    # tensor's store share a mask or are both unconditional.
    for tile in hl.tile(words.size(0)):
        stack = hl.stacktensor_like(words, ptrs[0])
        row = hl.stacktensor_like(template, ptrs[0])
        sevens = template[tile] * 0 + 7
        if masked:
            loaded = hl.load(stack, [tile], extra_mask=flag[0] != 0)
            wide[tile] = loaded.to(wide.dtype)
            hl.store(row, [tile], sevens, extra_mask=tile.index < 2)
        else:
            wide[tile] = stack[tile].to(wide.dtype)
            hl.store(row, [tile], sevens)
    return wide


def _keyword(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.add(left, right, alpha=0)


def _number(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.where(left * 4 == 0, right, left)


def _two_types(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.where(left == left.to(torch.int8), right, left)


def _through_uint64(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    difference = left.to(torch.uint64) - right.to(torch.uint64)
    return torch.where(difference > difference - difference, left, right)


def _maxima(
    left: tuple[torch.Tensor, torch.Tensor], right: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.maximum(left[0], right[0]), torch.maximum(left[1], right[1])


@helion.kernel(**_KERNEL)
def _scan_across_warps(
    x: torch.Tensor,
    keep: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    flags: torch.Tensor,
    form: hl.constexpr,
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if form == "a keyword":
            out[tile] = hl.associative_scan(_keyword, x[tile], dim=0)
        elif form == "a Python number":
            out[tile] = hl.associative_scan(_number, x[tile], dim=0)
        elif form == "two element types":
            out[tile] = hl.associative_scan(_two_types, x[tile], dim=0)
        elif form == "a value through uint64":
            out[tile] = hl.associative_scan(_through_uint64, x[tile], dim=0)
        elif form == "a maximum":
            out[tile] = hl.associative_scan(torch.maximum, x[tile], dim=0)
        elif form == "a load under a mask":
            value = hl.load(x, [tile], extra_mask=flags[tile])
            out[tile] = hl.associative_scan(torch.add, value, dim=0)
        elif form == "a load at the tile's index plus a number":
            out[tile] = hl.associative_scan(torch.add, x[tile.index + 1], dim=0)
        elif form == "a store at the tile's index plus a number":
            hl.store(
                out, [tile.index + 1], hl.associative_scan(torch.add, x[tile], dim=0)
            )
        elif form == "a load at the tile's index plus a number, by a full slice":
            out[tile] = hl.associative_scan(torch.add, x[tile.index + 1][:], dim=0)
        elif form == "a store at the tile's index plus a number, by a second name":
            totals = hl.associative_scan(torch.add, x[tile], dim=0)
            again = totals
            hl.store(out, [tile.index + 1], again)
        elif form == "a second load and store at the tile":
            out[tile] = hl.associative_scan(torch.add, x[tile], dim=0)
            keep[tile] = template[tile]
        elif form == "a load at a number":
            out[tile] = hl.associative_scan(torch.add, x[tile], dim=0)
            hl.store(keep, [0], template[0])
        elif form == "arithmetic on its values":
            out[tile] = hl.associative_scan(torch.add, x[tile], dim=0) + 1
        elif form == "in front of a masked stack store":
            out[tile] = hl.associative_scan(torch.add, x[tile], dim=0)
            row = hl.stacktensor_like(template, ptrs[0])
            hl.store(row, [tile], template[tile], extra_mask=tile.index < 2)
        elif form == "behind a masked stack store":
            row = hl.stacktensor_like(template, ptrs[0])
            hl.store(row, [tile], template[tile], extra_mask=tile.index < 2)
            out[tile] = hl.associative_scan(torch.add, x[tile], dim=0)
        elif form == "beside a stack store by the subscript":
            out[tile] = hl.associative_scan(torch.add, x[tile], dim=0)
            row = hl.stacktensor_like(template, ptrs[0])
            row[tile] = template[tile]
        elif form == "beside a branch":
            out[tile] = hl.associative_scan(torch.add, x[tile], dim=0)
            if keep[0] != 0:
                keep[tile] = template[tile]
        elif form == "beside torch.sort":
            out[tile] = hl.associative_scan(torch.add, x[tile], dim=0)
            keep[tile] = torch.sort(template[tile], dim=0).values
        elif form == "beside inline assembly declared pure":
            out[tile] = hl.associative_scan(torch.add, x[tile], dim=0)
            keep[tile] = hl.inline_asm_elementwise(
                "mov.b32 $0, $1;", "=r,r", [template[tile]], torch.int32, True, 1
            )
        else:
            out[tile] = hl.associative_scan(torch.add, x[tile], dim=0)
    return out


@helion.kernel(**_KERNEL)
def _maxima_across_warps(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out_x = torch.empty_like(x)
    out_y = torch.empty_like(y)
    for tile in hl.tile(x.size(0)):
        out_x[tile], out_y[tile] = hl.associative_scan(
            _maxima, (x[tile], y[tile]), dim=0
        )
    return out_x, out_y


@helion.kernel(**_KERNEL)
def _scan_beside_a_stack_load(
    x: torch.Tensor,
    words: torch.Tensor,
    wide: torch.Tensor,
    ptrs: torch.Tensor,
    form: hl.constexpr,
) -> torch.Tensor:
    # A scan across warps and a load through one address: the scan of the
    # load's own values, or of another tensor behind the load or in front of
    # it.
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        stack = hl.stacktensor_like(words, ptrs[0])
        if form == "the load's values":
            out[tile] = hl.associative_scan(torch.maximum, stack[tile], dim=0)
        elif form == "the scan behind the load":
            wide[tile] = (stack[tile] >> 1).to(torch.int64)
            out[tile] = hl.associative_scan(torch.maximum, x[tile], dim=0)
        else:
            out[tile] = hl.associative_scan(torch.maximum, x[tile], dim=0)
            wide[tile] = (stack[tile] >> 1).to(torch.int64)
    return out


@helion.kernel(**_KERNEL)
def _two_scans(
    x: torch.Tensor, y: torch.Tensor, first: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    # A scan of ``x`` along the rows, which fill four warps, and a scan of
    # ``y`` along the columns, whose four threads lie on a second thread
    # axis: the second takes the serial form.
    out = torch.empty_like(x)
    walked = torch.empty_like(y)
    for rows, columns in hl.tile([x.size(0), x.size(1)]):
        if first == "the scan across warps":
            out[rows, columns] = hl.associative_scan(torch.add, x[rows, columns], dim=0)
            walked[rows, columns] = hl.associative_scan(
                torch.add, y[rows, columns], dim=1
            )
        else:
            walked[rows, columns] = hl.associative_scan(
                torch.add, y[rows, columns], dim=1
            )
            out[rows, columns] = hl.associative_scan(torch.add, x[rows, columns], dim=0)
    return out, walked


def _scan_into_fn(
    x: torch.Tensor, out: torch.Tensor, walked: hl.constexpr
) -> torch.Tensor:
    # The scan of ``x`` stored into ``out``, over the elements of the one or
    # of the other.
    for tile in hl.tile(x.size(0) if walked == "the scanned tensor" else out.size(0)):
        out[tile] = hl.associative_scan(torch.add, x[tile], dim=0)
    return out


_scan_into = helion.kernel(_scan_into_fn, **_KERNEL)
_scan_into_of_any_shape = helion.kernel(
    _scan_into_fn, **{**_KERNEL, "static_shapes": False}
)


@helion.kernel(**_KERNEL)
def _scan_beside_a_host_tensor_as_it_is(
    x: torch.Tensor, keep: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    block = hl.register_block_size(x.size(0))
    buffer = torch.zeros(block, dtype=keep.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=block):
        out[tile] = hl.associative_scan(torch.add, x[tile], dim=0)
        hl.store(keep, [tile], buffer)
    return out


@helion.kernel(**_KERNEL)
def _a_scan_of_a_scan(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # A running maximum of unsigned elements, converted, and a second scan of
    # it whose combine function passes a keyword.
    for tile in hl.tile(x.size(0)):
        highest = hl.associative_scan(torch.maximum, x[tile], dim=0)
        out[tile] = hl.associative_scan(_keyword, highest.to(torch.int32), dim=0)
    return out


@helion.kernel(**_KERNEL)
def _scan_and_a_second_loop(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # A scan in one device loop and a copy in a second.
    out = torch.empty_like(x)
    copy = torch.empty_like(y)
    for tile in hl.tile(x.size(0)):
        out[tile] = hl.associative_scan(torch.add, x[tile], dim=0)
    for tile in hl.tile(y.size(0)):
        copy[tile] = y[tile]
    return out, copy


def _render(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    *,
    index64: bool = False,
    **overrides: Any,
) -> str:
    """The device kernel ``kernel`` renders for ``args``, without the
    comments that quote its source; with ``index64``, under 64-bit indices."""
    if index64:
        kernel = helion.kernel(kernel.fn, **_KERNEL, index_dtype=torch.int64)
    bound = cpu_bind(kernel, args)
    config = {**bound.config_spec.default_config().config, **overrides}
    return kernel_body(bound.to_code(helion.Config(**config)))


@dataclasses.dataclass(frozen=True)
class _Cell:
    """A cell of the table: the kernel that a form and a fact make, and what
    becomes of it.  ``refused`` is the text of the refusal; an admitted
    kernel's render matches ``holds``, does not match ``lacks`` and holds
    ``barriers`` barriers between its threads, where the cell names a count."""

    form: str
    fact: str
    kernel: Any
    args: tuple[object, ...]
    refused: str | None = None
    holds: str = r"cute\.make_ptr\("
    lacks: str | None = None
    config: dict[str, Any] = dataclasses.field(default_factory=dict)
    index64: bool = False
    error: type[Exception] = exc.BackendUnsupported
    barriers: int | None = None


_ONE_ENTRY = torch.zeros(1, dtype=torch.uint64)
_FOUR_ENTRIES = torch.zeros(4, dtype=torch.uint64)
_FLAG = torch.zeros(1, dtype=torch.int32)
_EIGHT_FLAGS = torch.zeros(8, dtype=torch.int32)
_FLOATS = torch.zeros(8, dtype=torch.float32)
_HALF = torch.zeros(4, dtype=torch.float32)
_LINE = torch.zeros(16, dtype=torch.float32)
_IDS = torch.zeros(8, dtype=torch.int64)
_BYTES = torch.zeros(1000, dtype=torch.uint8)
_WORDS = torch.zeros(1000, dtype=torch.int32)
_FLAGS = torch.zeros(1000, dtype=torch.bool)
_ONE_WORD = torch.zeros(1, dtype=torch.int64)
_TWO_WORDS = torch.zeros(2, dtype=torch.int64)
_FOUR_WORDS = torch.zeros(4, dtype=torch.int64)
_TWO_BY_FOUR = torch.zeros(2, 4, dtype=torch.int64)
_TWO_TILES = torch.zeros(256, dtype=torch.int64)
_TWO_TILES_OF_BYTES = torch.zeros(256, dtype=torch.uint8)
_TWO_TILES_WIDE = torch.zeros(256, dtype=torch.int64)
# 128 elements on 128 threads: four warps.
_FOUR_WARPS = {"block_sizes": [128], "num_threads": [128]}
# The rows of ``_two_scans`` on four warps, its columns on a second axis.
_FOUR_WARPS_OF_ROWS = {"block_sizes": [128, 4], "num_threads": [128, 4]}
_A_STORE = "a store through a stack tensor under an extra_mask"
_A_SCAN = "a scan of unsigned elements across warps"
_A_SIGNED_SCAN = "a scan of signed elements across warps"
_BESIDE_THE_STORE = "beside a masked store through a stack tensor"
_WITHOUT_A_MASK = "beside a store through a stack tensor without a mask"
_STORED = r"^ +if \w+:\n +\(cute\.make_ptr\(.+\)\.store\("
_UPPER_BOUND_ALONE = r"^ +if \w+ and .*cutlass\.Int(?:8|32|64)\(\w+\) < \d+\)?:\n"
_A_LOWER_BOUND = r"0 <= \w+ and "
# The entry of the table by a thread's place in the first tile, the element
# of the member by its place in the second.
_AN_ENTRY_AND_ITS_ELEMENT = (
    r"(?s)load = cutlass\.Uint64\(\(ptrs\.iterator \+ "
    r"cutlass\.Int(?:32|64)\(indices_0\).+"
    r"\(cute\.make_ptr\(cutlass\.Float32, cutlass\.Int64\(load\), [^\n]+ \+ "
    r"cutlass\.Int(?:32|64)\(indices_1\) \* cutlass\.Int(?:32|64)\(1\)\)\.store\("
)
_TOTAL_TAKES_ITS_TYPE = r"= cutlass\.Uint8\(scan_smem"


def _off_the_stores_list(form: str) -> str:
    """The refusal of ``form`` in the kernel of a masked store through a
    stack tensor."""
    return (
        rf"does not support: {re.escape(form)} in a kernel that stores through a "
        r"stack tensor under an extra_mask: such a kernel compiles only since "
        r"hl\.store takes a stack tensor, and only in the forms listed for it "
        r"\(.+\)\. Run the masked store in a kernel of its own"
    )


def _at_the_masked_store(form: str) -> str:
    """The refusal of ``form`` at the masked store's own access: what is
    refused is the store, and no other kernel takes it."""
    return (
        rf"does not support: {re.escape(form)} at the store through a stack "
        r"tensor under its extra_mask: such a store compiles only since "
        r"hl\.store takes a stack tensor, and only in the forms listed for its "
        r"kernel \([^()]+\)(?:\n|$)"
    )


def _off_the_scans_list(form: str) -> str:
    """The refusal of ``form`` in the kernel of a scan of unsigned elements
    across warps."""
    return (
        rf"does not support: {re.escape(form)} in a kernel that scans unsigned "
        r"elements across warps: such a kernel compiles only since the totals "
        r"of such a scan take their type, and only in the forms listed for it "
        r"\(.+\)\. Run the scan in a kernel of its own"
    )


def _at_the_scan(form: str) -> str:
    """The refusal of ``form`` at the scan's own access, a load that it scans
    or the store of what it returns: what is refused is the scan, and no
    other kernel takes it."""
    return (
        rf"does not support: {re.escape(form)} at the scan of unsigned elements "
        r"across warps: such a scan compiles only since the totals of such a "
        r"scan take their type, and only in the forms listed for its kernel "
        r"\([^()]+\)(?:\n|$)"
    )


def _one_address(form: str, template: torch.Tensor = _FLOATS) -> tuple[object, ...]:
    return (_ONE_ENTRY, template, _IDS, _FLAG, form)


def _over_a_tile(form: str) -> tuple[object, ...]:
    """The arguments of ``_masked_store_through_a_table_over_a_tile``: four
    entries, members of eight elements."""
    return (
        _FOUR_ENTRIES,
        _FLOATS,
        torch.zeros(4, 8),
        torch.zeros(4, 8, dtype=torch.int32),
        form,
    )


def _computed(form: str) -> tuple[object, ...]:
    """The arguments of ``_masked_store_through_a_table_the_kernel_computes``:
    four entries, members of eight elements, eight ids and a scratch table."""
    return (
        _FOUR_ENTRIES,
        _FLOATS,
        torch.zeros(4, 8),
        torch.zeros(4, 8, dtype=torch.int32),
        torch.zeros(8, dtype=torch.int64),
        torch.zeros(4, dtype=torch.uint64),
        form,
    )


def _by_two_arguments(memory: str) -> tuple[object, ...]:
    """The arguments of ``_masked_store_through_a_table_of_another_argument``:
    four entries, members of eight elements, and for the table that is stored
    and the table that is loaded what ``memory`` says."""
    one = torch.zeros(4, dtype=torch.uint64)
    tables = {
        "two tensors": (one, torch.zeros(4, dtype=torch.uint64)),
        "two views of one tensor": (one.view(-1), one.view(-1)),
        "one tensor": (one, one),
    }[memory]
    return (
        _FOUR_ENTRIES,
        _FLOATS,
        torch.zeros(4, 8),
        torch.zeros(4, 8, dtype=torch.int32),
        *tables,
    )


def _beside(
    form: str, store: str = "under a mask", elements: int = 256
) -> tuple[object, ...]:
    """The arguments of ``_a_form_beside_a_stack_store`` for ``form``: two
    tiles of 128 elements unless a cell gives another length, of 64-bit
    integers unless the form names another type."""
    dtype = _ELEMENTS.get(form, torch.int64)
    return (
        torch.zeros(elements, dtype=dtype),
        torch.zeros(elements, dtype=dtype),
        torch.zeros(2, elements, dtype=dtype),
        torch.zeros(1, elements, dtype=dtype),
        torch.zeros(elements, dtype=torch.int64),
        _ONE_ENTRY,
        _FLAG,
        form,
        store,
    )


def _scan(form: str, x: torch.Tensor = _BYTES) -> tuple[object, ...]:
    return (x, _WORDS, _WORDS, _ONE_ENTRY, _FLAGS, form)


_A_STACK_LOAD = "a load through a stack tensor under an extra_mask"
_A_LOADED_ADDRESS_STACK_LOAD = (
    "the store of a load through a stack tensor of a loaded address, as it is loaded"
)
_A_COMPUTED_STACK_LOAD = (
    "the store of a load through a stack tensor of a computed address, as it is loaded"
)
# The forms of ``_a_form_beside_a_stack_store`` that the list holds, and the
# ones it does not, with the name each is refused by.
_LISTED = (
    "a tile's begin in a value",
    "a tile's block size in a value",
    "a load under an extra_mask",
    "a store under an extra_mask",
    "torch.where of floats",
    "torch.where with a number for a tensor",
    "a maximum of 64-bit integers",
    "sums, products, negations and bit operations of 64-bit integers",
    "a number made a tensor by torch.full_like",
    "a value bound to a second name",
    "inline assembly declared pure",
    "a load at a tile's begin",
    "a store at a number",
    "a load at a tile's index plus a number",
    _A_STACK_LOAD,
    f"{_A_STACK_LOAD} at a tile's index plus a number",
    _A_COMPUTED_STACK_LOAD,
    # The list asks nothing of an element type: 32-bit signed integers are
    # computed like the others, in extrema and selects too.
    "a sum of 32-bit integers",
    "a product of 32-bit integers and their comparison",
    "torch.where of 32-bit integers",
    "a maximum of 32-bit integers",
    "a clamp of 32-bit integers",
    "a shift of 32-bit integers",
    "a floor division of 32-bit integers",
    "inline assembly declared pure that returns 32-bit integers",
    "a conversion to 32-bit integers",
    "a load of 32-bit integers under an extra_mask of their comparison",
    "a tile's index plus a number in a value of 32-bit integers",
)
_A_SLICE_OR_NONE = (
    "a subscript with a slice or None, or with fewer positions than its tensor has dims"
)
_A_TILE_FROM_BELOW_ZERO = "a tile that is not known to begin at zero or above"
_A_TILE_PAST_ITS_DIM = "a tile that is not known to end inside its dim"
_AT_A_DIM_OF_ONE_ELEMENT = (
    "a tile, or a tile's index plus numbers, at a dim of one element"
)
_AN_ADDRESS_ON_A_LOAD_AT_INDICES = (
    "a stack tensor whose address depends on a load at a tensor of indices"
)
_AN_ADDRESS_FROM_A_STORED_TENSOR = (
    "a stack tensor whose address is loaded from a tensor that is not proven "
    "disjoint from the tensors the kernel stores into"
)
_AN_ADDRESS_FROM_ANOTHER_ARGUMENT_WITHOUT_STORAGE_FACTS = (
    "a stack tensor whose address is loaded from another argument than the "
    "tensors the kernel stores into, in code for a module that asks no call "
    "whether the two share memory (the ahead-of-time cache's standalone "
    "module without a structural policy; the bound kernel's own calls are "
    "asked, and so are those of a dependency-free export and of the cache's "
    "module under a structural policy)"
)
_A_HOST_TENSOR_AS_IT_IS = (
    "a host tensor given as it is, without a load, for a stored value or an extra_mask"
)
_A_HOST_TENSOR_BY_A_SECOND_NAME = (
    "a host tensor bound to a second name inside the device loop"
)
_A_SCALAR_OFF_ITS_DIM = (
    "a number or a scalar index that is not known to stay inside its dim"
)
_AN_INDEXED_STORE_INTO_A_TENSOR = (
    "a store at a tensor of indices that goes through no stack tensor"
)
_AN_UNPROVEN_SHIFT = (
    "a tile's index with a shift that may take it below zero or out of the index type"
)
_NO_MASK_ON_A_STACK_TENSOR = "an access through a stack tensor without an extra_mask"
_MEMBERS_NOT_OF_ONE_DIM = "a stack tensor whose members do not have exactly one dim"
_NO_TILES_INDEX = "a tensor of indices that is no tile's index shifted by scalars"
_A_VALUE_OFF_ITS_DESTINATION = "a stored value whose dims are not its destination's"
_OFF_THE_SCANS_ACCESSES = (
    "a load or a store under an extra_mask, or at another position than a tile"
)
_A_TUPLE_FOR_A_SCAN = "a tuple of tensors for a scan's input"
_UNLISTED = {
    "a branch": "a branch in device code",
    "a loop": "a loop inside the device loop",
    "a while loop": "a while loop in device code",
    "a sum over the tile": "torch.sum",
    "a maximum over the tile": "torch.amax",
    "a mean over the tile": "torch.mean",
    "torch.sort": "torch.sort",
    "torch.topk": "torch.topk",
    "torch.gather": "torch.gather",
    "hl.associative_scan": "hl.associative_scan",
    "hl.full": "hl.full",
    "hl.zeros": "hl.full",
    "hl.arange": "prims.iota",
    "inline assembly not declared pure": (
        "inline assembly that the kernel does not declare pure"
    ),
    "torch.tensor": "torch.tensor",
    "a tile's end in a value": "hl.tile_end",
    "a tile's id in a value": "hl.tile_id",
    "a tile's count in a value": "hl.tile_count",
    "arithmetic on a scalar index": "operator.mul",
    "a subscript with None": _A_SLICE_OR_NONE,
    "a slice with bounds": _A_SLICE_OR_NONE,
    "a load and a store at a full slice": _A_SLICE_OR_NONE,
    "a loaded tensor of indices": _NO_TILES_INDEX,
    "a product of a tile's index": _NO_TILES_INDEX,
    # An access asks ``index < size`` alone of a tensor of indices
    # (KNOWN_GAPS.md, index-tensor-out-of-bounds): a shift that may leave the
    # index below zero is refused.
    "a load at a tile's index minus a number": _AN_UNPROVEN_SHIFT,
    f"{_A_STACK_LOAD} at a tile's index minus a number": _AN_UNPROVEN_SHIFT,
    # A store into a tensor takes no tensor of indices, whatever the shift.
    "a store at a tile's index plus a number": _AN_INDEXED_STORE_INTO_A_TENSOR,
    "a store at a tile's index minus a number": _AN_INDEXED_STORE_INTO_A_TENSOR,
    # Through a stack tensor: under a mask, at a tile or a tile's index.
    "a load through a stack tensor without a mask": _NO_MASK_ON_A_STACK_TENSOR,
    "a second store through the stack tensor, without a mask": (
        _NO_MASK_ON_A_STACK_TENSOR
    ),
    f"{_A_STACK_LOAD} at a number": (
        "an access through a stack tensor at a number or a scalar index"
    ),
    # Main takes the store of such a load by a lowering of its own
    # (``_codegen_cute_store_stack_load``), which no kernel the store was
    # added for takes.
    _A_LOADED_ADDRESS_STACK_LOAD: (
        "a store into a tensor of a load through a stack tensor whose address is "
        "itself a load, as it is loaded"
    ),
}
# The element type of the forms that are not of 64-bit integers.
_ELEMENTS = {
    "torch.where of floats": torch.float32,
    "inline assembly declared pure": torch.float32,
    "a mean over the tile": torch.float32,
    **dict.fromkeys(
        (
            "a sum of 32-bit integers",
            "a product of 32-bit integers and their comparison",
            "torch.where of 32-bit integers",
            "a maximum of 32-bit integers",
            "a clamp of 32-bit integers",
            "a shift of 32-bit integers",
            "a floor division of 32-bit integers",
            "inline assembly declared pure that returns 32-bit integers",
            "a conversion to 32-bit integers",
            "a load of 32-bit integers under an extra_mask of their comparison",
            "a tile's index plus a number in a value of 32-bit integers",
        ),
        torch.int32,
    ),
}

_CELLS = [
    # ---- A store through a stack tensor under an extra_mask, in the forms
    # it is taken in: members of one dim at a tile, through one device
    # address (the kernels that move a row through its address).  The thread
    # that holds the element stores it under its value of the mask, or under
    # the one value of a mask of no dim, the form of those kernels' masks.
    _Cell(
        _A_STORE,
        "one device address, a mask of the tile's dim",
        _masked_store_through_one_address,
        _one_address("a mask of the tile's dim"),
        holds=_STORED,
    ),
    _Cell(
        _A_STORE,
        "one device address, a mask of no dim",
        _masked_store_through_one_address,
        _one_address("a mask of no dim"),
        holds=_STORED,
    ),
    _Cell(
        _A_STORE,
        "a second one",
        _masked_store_through_one_address,
        _one_address("two"),
        holds=r"(?s)\)\.store\(.+\)\.store\(",
    ),
    # A store joins nothing: an unsigned element is stored as its bits.
    _Cell(
        _A_STORE,
        "unsigned elements",
        _masked_store_through_one_address,
        _one_address("a mask of the tile's dim", torch.zeros(8, dtype=torch.uint8)),
        holds=r"\)\.store\(cutlass\.Uint8\(",
    ),
    # The address is 64 bits whatever the index type; the offset follows it.
    _Cell(
        _A_STORE,
        "64-bit indices",
        _masked_store_through_one_address,
        _one_address("a mask of the tile's dim"),
        holds=r"\+ cutlass\.Int64\(indices_\d+\) \* cutlass\.Int64\(1\)\)\.store\(",
        index64=True,
    ),
    # Or through a pointer table that the kernel loads over a tile (the
    # kernel that scatters a tile's rows through their addresses): a thread
    # takes its entry by its place in that tile.  A mask has a value per
    # element, per entry (a view gives it a dim of one element at the
    # subscript's place) or per element of the subscript, there by a
    # comparison with an operand of no dim.
    *[
        _Cell(
            _A_STORE,
            f"a pointer table over a tile, {form}",
            _masked_store_through_a_table_over_a_tile,
            _over_a_tile(form),
            holds=_AN_ENTRY_AND_ITS_ELEMENT,
        )
        for form in (
            "a mask with a value per element",
            "a mask with a value per entry of the table",
            "a mask of the subscript's dim",
        )
    ],
    # ---- Its index a tile's index plus numbers.  The index is the
    # pointer's offset, and the store asks ``index < size`` alone of it, so
    # the index is taken in a closed form alone, in which no lane is below
    # zero: the index of a tile that begins at zero or at a literal above it
    # (the tile itself, of which neither bound is asked), alone or plus
    # numbers of zero or more, where the tile's loop ends at a number of the
    # bind and its last index plus the numbers fits a signed index type.
    _Cell(
        _A_STORE,
        "its index a tile's index",
        _masked_store_at_a_built_index,
        (_ONE_ENTRY, _FLOATS, _HALF, _FLAG, "a tile's index"),
        holds=_STORED,
    ),
    _Cell(
        _A_STORE,
        "its index a tile's index plus a number",
        _masked_store_at_a_built_index,
        (_ONE_ENTRY, _FLOATS, _HALF, _FLAG, "plus a number"),
        holds=_UPPER_BOUND_ALONE,
        lacks=_A_LOWER_BOUND,
    ),
    # A tensor's size is a number under static shapes.
    _Cell(
        _A_STORE,
        "its index a tile's index plus a tensor's size",
        _masked_store_at_a_built_index,
        (_ONE_ENTRY, _FLOATS, _HALF, _FLAG, "plus a size"),
        holds=_UPPER_BOUND_ALONE,
        lacks=_A_LOWER_BOUND,
    ),
    _Cell(
        _A_STORE,
        "its index a tile's index plus a number, the tile from a number above zero",
        _masked_store_over_a_tile_from,
        (_ONE_ENTRY, _FLOATS, _FLAG, 2, "the store at the tile's index plus two"),
        holds=_UPPER_BOUND_ALONE,
        lacks=_A_LOWER_BOUND,
    ),
    # The last lane of 16 plus the number is the largest index of the type.
    _Cell(
        _A_STORE,
        "32-bit indices, its index a tile's index plus a number that the last lane "
        "fits",
        _masked_store_at_a_shifted_index_of_32_bits,
        (_ONE_ENTRY, _LINE, _LINE, _FLAG, 2147483632),
        holds=_UPPER_BOUND_ALONE,
        lacks=_A_LOWER_BOUND,
    ),
    _Cell(
        _A_STORE,
        "8-bit indices, its index a tile's index plus a number that the last lane fits",
        _masked_store_at_a_shifted_index_of_8_bits,
        (_ONE_ENTRY, _LINE, _LINE, _FLAG, 112),
        holds=_UPPER_BOUND_ALONE,
        lacks=_A_LOWER_BOUND,
    ),
    # Any other index is refused, at the store that holds it.  A sum that
    # the last lane does not fit wraps below zero; an unsigned index type is
    # held in the signed type of its width; a size that is a symbol says
    # nothing of the sum; a tile that begins below zero holds negative lanes;
    # and a difference and a sum with a block size are not in the form.
    *[
        _Cell(
            _A_STORE,
            fact,
            kernel,
            (_ONE_ENTRY, _LINE, _LINE, _FLAG, shift),
            refused=_at_the_masked_store(_AN_UNPROVEN_SHIFT),
        )
        for fact, kernel, shift in (
            (
                (
                    "32-bit indices, its index a tile's index plus a number that "
                    "the last lane does not fit"
                ),
                _masked_store_at_a_shifted_index_of_32_bits,
                2147483633,
            ),
            (
                (
                    "32-bit indices, its index a tile's index plus the largest "
                    "number of the index type"
                ),
                _masked_store_at_a_shifted_index_of_32_bits,
                2147483647,
            ),
            (
                (
                    "8-bit indices, its index a tile's index plus a number that "
                    "the last lane does not fit"
                ),
                _masked_store_at_a_shifted_index_of_8_bits,
                113,
            ),
            (
                "unsigned 32-bit indices, its index a tile's index plus a number",
                _masked_store_at_a_shifted_index_of_unsigned_32_bits,
                4,
            ),
        )
    ],
    _Cell(
        _A_STORE,
        "its index a tile's index plus a tensor's size, under dynamic shapes",
        _masked_store_at_a_built_index_of_any_shape,
        (_ONE_ENTRY, _FLOATS, _HALF, _FLAG, "plus a size"),
        refused=_at_the_masked_store(_AN_UNPROVEN_SHIFT),
    ),
    _Cell(
        _A_STORE,
        "its index a tile's index plus a number, the tile from below zero",
        _masked_store_over_a_tile_from,
        (_ONE_ENTRY, _FLOATS, _FLAG, -4, "the store at the tile's index plus two"),
        refused=_at_the_masked_store(_AN_UNPROVEN_SHIFT),
    ),
    *[
        _Cell(
            _A_STORE,
            f"its index a tile's index {index}",
            _masked_store_at_a_built_index,
            (_ONE_ENTRY, _FLOATS, _HALF, _FLAG, index),
            refused=_at_the_masked_store(_AN_UNPROVEN_SHIFT),
        )
        for index in ("minus a number", "plus its block size")
    ],
    # A tile is a position where it is known to begin at zero or above: no
    # bound is asked of a tile, and ``[tile.index]`` alone is traced to it.
    # From below zero it is refused at every access of the kernel, the masked
    # store's own and a load's, and so is its begin, a scalar index that goes
    # into the address as it is.
    _Cell(
        _A_STORE,
        "at a tile from below zero",
        _masked_store_over_a_tile_from,
        (_ONE_ENTRY, _FLOATS, _FLAG, -4, "the store at the tile"),
        refused=_at_the_masked_store(_A_TILE_FROM_BELOW_ZERO),
    ),
    _Cell(
        "a load at a tile from below zero",
        _BESIDE_THE_STORE,
        _masked_store_beside_a_tile_from_below_zero,
        (_ONE_ENTRY, _FLOATS, _EIGHT_FLAGS, _EIGHT_FLAGS.clone(), "a load at the tile"),
        refused=_off_the_stores_list(_A_TILE_FROM_BELOW_ZERO),
    ),
    _Cell(
        "a load at the begin of a tile from below zero, for the store's mask",
        _BESIDE_THE_STORE,
        _masked_store_beside_a_tile_from_below_zero,
        (
            _ONE_ENTRY,
            _FLOATS,
            _EIGHT_FLAGS,
            _EIGHT_FLAGS.clone(),
            "the tile's begin as a position",
        ),
        refused=_off_the_stores_list(_A_SCALAR_OFF_ITS_DIM),
    ),
    _Cell(
        "a load at a tile from a number above zero",
        _BESIDE_THE_STORE,
        _masked_store_over_a_tile_from,
        (_ONE_ENTRY, _FLOATS, _FLAG, 2, "a load at the tile"),
    ),
    # A value of another rank is refused before lowering.
    _Cell(
        _A_STORE,
        "a value of another rank than the stack's",
        _masked_store_through_one_address,
        _one_address("a value of another rank"),
        refused=r"Expected ndim=1, but got ndim=2",
        error=exc.RankMismatch,
    ),
    # Everything else by the list, at the store that holds it: a pointer
    # table that is no load over a tile, of two dims or of an entry that a
    # view makes a table; members of two dims; a number as the value or as
    # the index; a tensor of indices that the kernel loads; a slice.
    *[
        _Cell(
            _A_STORE,
            fact,
            _masked_store_through_one_address,
            _one_address(form),
            refused=_at_the_masked_store(name),
        )
        for fact, form, name in (
            (
                "one address viewed as a table of one entry",
                "one entry by a view",
                "a pointer table with a dim that is no tile's",
            ),
            (
                "a number as its value",
                "a number as the value",
                "a stored value that is no tensor",
            ),
            (
                "a tile's block size as the index",
                "a block size as the index",
                "an access through a stack tensor at a number or a scalar index",
            ),
            (
                "a number as its index",
                "a number as the index",
                "an access through a stack tensor at a number or a scalar index",
            ),
            (
                "its index a tensor of indices that the kernel loads",
                "a loaded tensor of indices as the index",
                _NO_TILES_INDEX,
            ),
            ("its index a slice", "a slice as the index", _A_SLICE_OR_NONE),
        )
    ],
    _Cell(
        _A_STORE,
        "a pointer table over the subscript's tile",
        _masked_store_through_a_table_over_its_subscripts_tile,
        (torch.zeros(8, dtype=torch.uint64), _FLOATS, torch.zeros(8, 8)),
        refused=_at_the_masked_store("an access two of whose dims are one tile's"),
    ),
    # The same load in a kernel with no store through a stack tensor is asked
    # nothing: the list is not read there, and the kernel is main's.
    _Cell(
        "a load two of whose dims are one tile's",
        "in a kernel with no stack tensor",
        _a_square_of_one_tile,
        (torch.zeros(8, 8), torch.zeros(8, 8)),
        holds=r"\(square\.iterator \+ .+\)\.load\(\)",
    ),
    _Cell(
        _A_STORE,
        "a pointer table over two tiles",
        _masked_store_through_a_table_of_two_dims,
        (torch.zeros(3, 5, dtype=torch.uint64), _FLOATS, torch.zeros(3, 5, 8)),
        refused=_at_the_masked_store(
            "a store through a pointer table of more than one dim"
        ),
    ),
    _Cell(
        _A_STORE,
        "members of two dims",
        _masked_store_through_members_of_two_dims,
        (_ONE_ENTRY, torch.zeros(2, 8)),
        refused=_at_the_masked_store(_MEMBERS_NOT_OF_ONE_DIM),
    ),
    _Cell(
        _A_STORE,
        "members of no dim",
        _masked_store_through_members_of_no_dim,
        (torch.zeros(8, dtype=torch.uint64), torch.zeros(()), _FLOATS, _FLAG),
        refused=_at_the_masked_store(_MEMBERS_NOT_OF_ONE_DIM),
    ),
    # The table as the kernel loads it.  Under an ``extra_mask`` of its own
    # the load gives the zero the kernel asks for, and the store's mask
    # leaves it out.  At the tile's index plus a number the load's own bound
    # gives a zero to an entry behind the table, which the store would take
    # for an address.
    _Cell(
        _A_STORE,
        "a pointer table loaded under an extra_mask of the kernel's",
        _masked_store_through_a_table_as_it_is_loaded,
        _over_a_tile("under an extra_mask of the kernel's"),
        holds=_STORED,
    ),
    _Cell(
        _A_STORE,
        "a pointer table loaded at its tile's index plus a number",
        _masked_store_through_a_table_as_it_is_loaded,
        _over_a_tile("at the tile's index plus a number"),
        refused=_at_the_masked_store(_AN_ADDRESS_ON_A_LOAD_AT_INDICES),
    ),
    # The zero of such a load reaches an address by the mask the table is
    # loaded under, too: the address is zero where the mask is false, and the
    # mask is false where the index lay behind its tensor.
    _Cell(
        _A_STORE,
        "a pointer table loaded under an extra_mask from a load at indices",
        _masked_store_through_a_table_the_kernel_computes,
        _computed("under an extra_mask from a load at indices"),
        refused=_at_the_masked_store(_AN_ADDRESS_ON_A_LOAD_AT_INDICES),
    ),
    # What the kernel has stored into a tensor is not read off the graphs:
    # the zero of a load at indices, stored and loaded back at the tile.  A
    # view that the kernel's host code takes is its tensor's storage.
    *[
        _Cell(
            _A_STORE,
            f"a pointer table loaded from a tensor that the kernel stores into, {order}",
            _masked_store_through_a_table_the_kernel_computes,
            _computed(order),
            refused=_at_the_masked_store(_AN_ADDRESS_FROM_A_STORED_TENSOR),
        )
        for order in (
            "the store in front of the load",
            "the store behind the load",
            "the store into a view of it",
            "the load from a view of it",
        )
    ],
    # Two arguments are two tensors in the trace whatever the call gives for
    # them.  CuTe keys a kernel that stores into an argument by which of the
    # call's tensors share memory, and the table is taken where that bind
    # proves the two disjoint.
    _Cell(
        _A_STORE,
        "a pointer table stored into one argument and loaded from another, "
        "of two tensors",
        _masked_store_through_a_table_of_another_argument,
        _by_two_arguments("two tensors"),
        holds=_STORED,
    ),
    *[
        _Cell(
            _A_STORE,
            f"a pointer table stored into one argument and loaded from another, of {memory}",
            _masked_store_through_a_table_of_another_argument,
            _by_two_arguments(memory),
            refused=_at_the_masked_store(_AN_ADDRESS_FROM_A_STORED_TENSOR),
        )
        for memory in ("two views of one tensor", "one tensor")
    ],
    # A loop around the store goes with the store into a kernel of its own.
    _Cell(
        _A_STORE,
        "inside a loop of the device loop",
        _masked_store_inside_a_loop,
        (_ONE_ENTRY, _FLOATS, _FLAG),
        refused=_at_the_masked_store("a loop inside the device loop"),
    ),
    # And so does a branch around it.
    _Cell(
        _A_STORE,
        "inside a branch of the device loop",
        _masked_store_inside_a_branch,
        (_ONE_ENTRY, _FLOATS, _FLAG),
        refused=_at_the_masked_store("a branch in device code"),
    ),
    # ``hl.store`` and ``hl.load`` take a host tensor for a value or a mask
    # without the question an operand is asked, and the render names a
    # tensor that the device kernel is not given.
    *[
        _Cell(
            _A_STORE,
            f"a host tensor as it is for {form}",
            _a_host_tensor_as_it_is,
            (_FLOATS, _FLOATS.clone(), _ONE_ENTRY, _FLAG, form),
            refused=_at_the_masked_store(_A_HOST_TENSOR_AS_IT_IS),
        )
        for form in (
            "the stored value",
            "the stored value, by a second name",
            "the store's extra_mask",
        )
    ],
    *[
        _Cell(
            f"a host tensor as it is for {form}",
            _BESIDE_THE_STORE,
            _a_host_tensor_as_it_is,
            (_FLOATS, _FLOATS.clone(), _ONE_ENTRY, _FLAG, form),
            refused=_off_the_stores_list(_A_HOST_TENSOR_AS_IT_IS),
        )
        for form in ("the extra_mask of a load", "the value of a store into a tensor")
    ],
    # A second name of a host tensor stays in the graph where the trace reads
    # a tile's size off it, or computes from it: main's check of a host
    # tensor's users sees the name alone, and the render would name the
    # tensor, which the device kernel is not given.
    *[
        _Cell(
            f"a host tensor bound to {form}",
            _BESIDE_THE_STORE,
            _a_host_tensor_as_it_is,
            (_FLOATS, _FLOATS.clone(), _ONE_ENTRY, _FLAG, form),
            refused=_off_the_stores_list(_A_HOST_TENSOR_BY_A_SECOND_NAME),
        )
        for form in (
            "a second name in front of the tile's first use",
            "a second name compared for the store's extra_mask",
        )
    ],
    # A load through a stack tensor takes one device address.
    _Cell(
        "a load through a pointer table",
        _BESIDE_THE_STORE,
        _masked_store_through_a_table_over_a_tile,
        _over_a_tile("a load through the table beside it"),
        refused=_off_the_stores_list("a load through a pointer table"),
    ),
    # So is the store of such a load as it is loaded, which main takes by a
    # lowering of its own (the table's copy): under a mask by the table, and
    # by the subscript by its lack of a mask, which is asked first.
    *[
        _Cell(
            f"a table's rows as they are loaded, {how}",
            _BESIDE_THE_STORE,
            _masked_store_through_a_table_over_a_tile,
            _over_a_tile(f"a table's rows as they are loaded, {how}"),
            refused=_off_the_stores_list(name),
        )
        for how, name in (
            ("under a mask", "a load through a pointer table"),
            ("by the subscript", _NO_MASK_ON_A_STACK_TENSOR),
        )
    ],
    # ---- What the kernel of a masked store holds beside it: the forms of
    # the list, each in one device loop with the store.
    *[
        _Cell(form, _BESIDE_THE_STORE, _a_form_beside_a_stack_store, _beside(form))
        for form in _LISTED
    ],
    # Anything else is refused by its name.
    *[
        _Cell(
            form,
            _BESIDE_THE_STORE,
            _a_form_beside_a_stack_store,
            _beside(form),
            refused=_off_the_stores_list(name),
        )
        for form, name in _UNLISTED.items()
    ],
    # A position is known to stay inside its dim by numbers of the bind,
    # and a dim's length is one as a Python int.  Under dynamic shapes it is
    # a ``SymInt``: the masked store at a tile is off the list, with whatever
    # stands beside it.
    _Cell(
        _A_STORE,
        "at a tile, under dynamic shapes",
        _a_form_beside_a_stack_store_of_any_shape,
        _beside("a tile's begin in a value"),
        refused=_at_the_masked_store(_A_TILE_PAST_ITS_DIM),
    ),
    # A tile is masked by the end of its own loop, and a number or a scalar
    # index by nothing: at a tensor with fewer elements than the loop walks
    # they are refused, and so is a tile's index alone, which is traced to
    # its tile.  A number counted from the end is the element Python's
    # indexing takes.
    *[
        _Cell(
            f"a load at {position} of a tensor with half the loop's elements",
            _BESIDE_THE_STORE,
            _a_position_behind_its_dim,
            (_FLOATS, _HALF, _IDS, _ONE_ENTRY, _FLAG, position),
            refused=_off_the_stores_list(name),
        )
        for position, name in (
            ("a tile", _A_TILE_PAST_ITS_DIM),
            ("a tile's index", _A_TILE_PAST_ITS_DIM),
            ("a tile's begin", _A_SCALAR_OFF_ITS_DIM),
            ("a number behind the end", _A_SCALAR_OFF_ITS_DIM),
            ("a number counted from before the begin", _A_SCALAR_OFF_ITS_DIM),
        )
    ],
    _Cell(
        "a store at a tile into a tensor with half the loop's elements",
        _BESIDE_THE_STORE,
        _a_position_behind_its_dim,
        (_FLOATS, _HALF, _IDS, _ONE_ENTRY, _FLAG, "a store at a tile"),
        refused=_off_the_stores_list(_A_TILE_PAST_ITS_DIM),
    ),
    _Cell(
        "a load at a number counted from the end",
        _BESIDE_THE_STORE,
        _a_position_behind_its_dim,
        (_FLOATS, _HALF, _IDS, _ONE_ENTRY, _FLAG, "a number counted from the end"),
        holds=r"\(short\.iterator \+ cutlass\.Int(?:32|64)\(3\) \* [^\n]+\)\.load\(\)",
    ),
    # The same at the masked store itself: members with fewer elements than
    # the loop walks.  A value as long as a tile's begin is no value of the
    # tile's dim, and an index that the kernel loads whole is refused at the
    # store, wherever its load stands.
    *[
        _Cell(
            _A_STORE,
            fact,
            _a_position_behind_its_dim,
            (_FLOATS, _HALF, _IDS, _ONE_ENTRY, _FLAG, form),
            refused=_at_the_masked_store(name),
        )
        for fact, form, name in (
            (
                "members with half the loop's elements",
                "members shorter than the loop",
                _A_TILE_PAST_ITS_DIM,
            ),
            (
                "a value as long as the tile's begin",
                "a value as long as the tile's begin",
                _A_VALUE_OFF_ITS_DESTINATION,
            ),
            (
                "its index a tensor of indices that the kernel loads whole",
                "an index loaded whole",
                _NO_TILES_INDEX,
            ),
        )
    ],
    # What a load checks of a tile's index plus a number (KNOWN_GAPS.md,
    # index-tensor-out-of-bounds): ``index < size`` where it runs, under the
    # mask of a last tile that is not whole too.
    *[
        _Cell(
            form,
            f"over a last tile that is not whole, {_BESIDE_THE_STORE}",
            _a_form_beside_a_stack_store,
            _beside(form, elements=250),
            holds=r"mask_0 and cutlass\.Int(?:32|64)\(v_\d+\) < 250\)",
        )
        for form in (
            "a load at a tile's index plus a number",
            f"{_A_STACK_LOAD} at a tile's index plus a number",
        )
    ],
    # A store through a stack tensor in a kernel of two device loops stops
    # where the loops are scheduled, with a mask or without: the list is not
    # asked.  Should the scheduler take it one day, this cell fails, and the
    # list has to refuse the second loop.
    _Cell(
        "a second device loop",
        _BESIDE_THE_STORE,
        _two_device_loops,
        (_TWO_TILES, _TWO_TILES.clone(), _ONE_ENTRY, _FLAG, True),
        refused="a memory operation's allocation identity is unavailable",
        error=exc.CrossLoopSchedulingError,
    ),
    # A load at a tile's index shifted by a number reads elements that other
    # threads hold.  The barrier pass orders it against a store of the tensor
    # it loads, and against no store through a stack tensor, whose addresses
    # are read on the device: where one of them is the tensor's, the kernel
    # breaks the precondition of ``hl.store`` (memory that a kernel stores
    # through a stack tensor is not memory that it loads or stores through
    # another tensor), and the cells hold these kernels as they render.
    # Behind the store the load is ordered whichever the store is: a store
    # through device addresses may reach any storage, and main's walk puts a
    # barrier in front of the first load behind one.  A second store of the
    # element is ordered as the load in front is: against the store into the
    # tensor alone.
    *[
        _Cell(
            form,
            f"{store}, on four warps",
            kernel,
            (_TWO_TILES, _TWO_TILES.clone(), _ONE_ENTRY, _FLAG, store),
            holds=holds,
            barriers=barriers,
            config=_FOUR_WARPS,
        )
        for form, kernel, holds, counts in (
            (
                "a load of another thread's element in front of a store of it",
                _shifted_load_in_front_of_a_store,
                r"\(x\.iterator \+ .+\)\.load\(\)",
                (0, 0, 1),
            ),
            (
                "a load of another thread's element behind a store of it",
                _shifted_load_behind_a_store,
                r"\(x\.iterator \+ .+\)\.load\(\)",
                (1, 1, 1),
            ),
            (
                "a store of another thread's element behind a store of it",
                _two_stores_of_an_element,
                r"\(x\.iterator \+ .+\)\.store\(",
                (0, 0, 1),
            ),
        )
        for store, barriers in zip(
            (
                "through a stack tensor under a mask",
                "through a stack tensor",
                "into the tensor itself",
            ),
            counts,
            strict=True,
        )
    ],
    # ---- The dims of a mask: its access's.  A mask over another tile is
    # refused on the masked store, on a load and on a store beside it.
    _Cell(
        "a mask over another tile than its access's",
        "the masked store's own",
        _two_tiles_beside_a_stack_store,
        (
            _TWO_WORDS,
            _FOUR_WORDS,
            _TWO_BY_FOUR,
            _FOUR_WORDS,
            _ONE_ENTRY,
            "the masked store's mask over another tile",
        ),
        refused=_at_the_masked_store(
            "an extra_mask with a dim that is not its access's"
        ),
    ),
    *[
        _Cell(
            "a mask over another tile than its access's",
            fact,
            _two_tiles_beside_a_stack_store,
            (_TWO_WORDS, _FOUR_WORDS, _TWO_BY_FOUR, _FOUR_WORDS, _ONE_ENTRY, form),
            refused=_off_the_stores_list(
                "an extra_mask with a dim that is not its access's"
            ),
        )
        for fact, form in (
            (f"a load's, {_BESIDE_THE_STORE}", "a load's mask over another tile"),
            (f"a store's, {_BESIDE_THE_STORE}", "a store's mask over another tile"),
        )
    ],
    _Cell(
        "a mask over the tile of its access",
        f"a load's, {_BESIDE_THE_STORE}",
        _two_tiles_beside_a_stack_store,
        (
            _TWO_WORDS,
            _FOUR_WORDS,
            _TWO_BY_FOUR,
            _FOUR_WORDS,
            _ONE_ENTRY,
            "a load's mask over its own tile",
        ),
    ),
    # ---- A dim is its tile's alone, whatever its length.  The trace holds
    # the block sizes of two tiles equal from where values of the two meet:
    # in the broadcast of a sum, and at the join of two arms that assign one
    # name.  The kernel would compute the value once in each lane of the one
    # tile and store it along the other (``block_sizes=[2, 1]``: two lanes
    # into one element).  Refused under every config as an operand that is
    # not its result's dim and as a stored value that is not its
    # destination's; an operand takes no dim of one element at the other
    # tile's place either.
    *[
        _Cell(
            "values over two tiles",
            fact,
            _two_tiles_beside_a_stack_store,
            (_TWO_WORDS, _FOUR_WORDS, _TWO_BY_FOUR, _FOUR_WORDS, _ONE_ENTRY, form),
            refused=_off_the_stores_list(
                "an operand with a dim that is not its result's"
            ),
        )
        for fact, form in (
            ("summed", "a sum of values of two tiles"),
            (
                "summed, each with a dim of one element at the other's place",
                "a sum of values of two tiles, each a dim of one element",
            ),
        )
    ],
    _Cell(
        "values over two tiles",
        "one name assigned in two arms, stored through the stack tensor under its mask",
        _spanning_store_beside_a_stack_store,
        (_TWO_WORDS, _FOUR_WORDS, _FOUR_WORDS, _ONE_ENTRY, "its own", True),
        refused=_at_the_masked_store(_A_VALUE_OFF_ITS_DESTINATION),
        config={"block_sizes": [2, 1]},
    ),
    # ---- The dims of a stored value: its destination's.  A value over
    # another tile than its destination's is refused beside a masked store,
    # and stands beside a store without a mask as it did.
    _Cell(
        "a value over another tile than its destination's",
        _BESIDE_THE_STORE,
        _spanning_store_beside_a_stack_store,
        (_TWO_WORDS, _FOUR_WORDS, _FOUR_WORDS, _ONE_ENTRY, "an ordinary store's", True),
        refused=_off_the_stores_list(_A_VALUE_OFF_ITS_DESTINATION),
        config={"block_sizes": [2, 1]},
    ),
    _Cell(
        "a value over another tile than its destination's",
        _WITHOUT_A_MASK,
        _spanning_store_beside_a_stack_store,
        (
            _TWO_WORDS,
            _FOUR_WORDS,
            _FOUR_WORDS,
            _ONE_ENTRY,
            "an ordinary store's",
            False,
        ),
        config={"block_sizes": [2, 1]},
    ),
    # A number indexes the destination's dim away: the value's tile has no
    # position there.
    _Cell(
        "a value of a tile at a number",
        _BESIDE_THE_STORE,
        _tile_at_a_number_beside_a_stack_store,
        (_TWO_WORDS, _FOUR_WORDS, _TWO_WORDS, _ONE_ENTRY, True),
        refused=_off_the_stores_list(_A_VALUE_OFF_ITS_DESTINATION),
    ),
    _Cell(
        "a value of a tile at a number",
        _WITHOUT_A_MASK,
        _tile_at_a_number_beside_a_stack_store,
        (_TWO_WORDS, _FOUR_WORDS, _TWO_WORDS, _ONE_ENTRY, False),
    ),
    # A tile addresses a dim of one element at 0 in every lane.
    _Cell(
        _A_STORE,
        "at a tile, into a member of one element",
        _a_tile_at_a_member_of_one_element,
        (_TWO_WORDS, _ONE_WORD, _ONE_ENTRY, _FLAG),
        refused=_at_the_masked_store(_AT_A_DIM_OF_ONE_ELEMENT),
    ),
    # Unsigned integers and packed float4 bytes stay outside the masked
    # store's supported forms. Numerical consumers recover an unsigned
    # member value before converting or comparing it.
    *[
        cell
        for elements, dtype, wide in (
            ("unsigned elements", torch.uint8, torch.int64),
            ("packed 4-bit floats", torch.float4_e2m1fn_x2, torch.float4_e2m1fn_x2),
        )
        for cell in (
            _Cell(
                f"a load of {elements} through a stack tensor",
                _BESIDE_THE_STORE,
                _stack_load_beside_a_stack_store,
                (
                    torch.zeros(8, dtype=dtype),
                    torch.zeros(8, dtype=wide),
                    _FLOATS,
                    _ONE_ENTRY,
                    _FLAG,
                    True,
                ),
                refused=_off_the_stores_list(
                    "a load through a stack tensor of elements that generated "
                    "code holds as unsigned integers"
                ),
            ),
            _Cell(
                f"a load of {elements} through a stack tensor",
                _WITHOUT_A_MASK,
                _stack_load_beside_a_stack_store,
                (
                    torch.zeros(8, dtype=dtype),
                    torch.zeros(8, dtype=wide),
                    _FLOATS,
                    _ONE_ENTRY,
                    _FLAG,
                    False,
                ),
                holds=r"cute\.make_ptr\(cutlass\.Uint8",
            ),
        )
    ],
    _Cell(
        "a load of signed elements through a stack tensor",
        _BESIDE_THE_STORE,
        _stack_load_beside_a_stack_store,
        (
            torch.zeros(8, dtype=torch.int8),
            torch.zeros(8, dtype=torch.int64),
            _FLOATS,
            _ONE_ENTRY,
            _FLAG,
            True,
        ),
        holds=r"cute\.make_ptr\(cutlass\.Int8",
    ),
    # ---- A scan of unsigned elements across warps.  It compiles only since
    # the totals its warps exchange take their type back.
    _Cell(
        _A_SCAN,
        "a sum",
        _scan_across_warps,
        _scan("a sum"),
        holds=_TOTAL_TAKES_ITS_TYPE,
        config=_FOUR_WARPS,
    ),
    _Cell(
        _A_SCAN,
        "a maximum",
        _scan_across_warps,
        _scan("a maximum"),
        holds=_TOTAL_TAKES_ITS_TYPE,
        config=_FOUR_WARPS,
    ),
    # The totals are indexed by the warp, whatever the index type.
    _Cell(
        _A_SCAN,
        "64-bit indices",
        _scan_across_warps,
        _scan("a sum"),
        holds=_TOTAL_TAKES_ITS_TYPE,
        config=_FOUR_WARPS,
        index64=True,
    ),
    _Cell(
        _A_SCAN,
        "32-bit elements",
        _scan_across_warps,
        _scan("a sum", torch.zeros(1000, dtype=torch.uint32)),
        holds=r"= cutlass\.Uint32\(scan_smem",
        config=_FOUR_WARPS,
    ),
    # Its device loop loads tensors at tiles, scans once and stores into
    # tensors at tiles: a second load and store beside the scan's.
    _Cell(
        _A_SCAN,
        "a second load and store at the tile",
        _scan_across_warps,
        _scan("a second load and store at the tile"),
        holds=_TOTAL_TAKES_ITS_TYPE,
        config=_FOUR_WARPS,
    ),
    # What the combine function passes to its calls does not matter
    # (``torch.add(a, b, alpha=0)`` is emitted with its keyword), but its
    # ``torch.where`` is no form of the kernel's list.
    _Cell(
        _A_SCAN,
        "a keyword of the combine function",
        _scan_across_warps,
        _scan("a keyword"),
        holds=_TOTAL_TAKES_ITS_TYPE,
        config=_FOUR_WARPS,
    ),
    *[
        _Cell(
            _A_SCAN,
            fact,
            _scan_across_warps,
            _scan(form),
            refused=r"torch\.where in a kernel that scans unsigned elements across "
            r"warps",
            config=_FOUR_WARPS,
        )
        for fact, form in (
            ("a Python number in the combine function", "a Python number"),
            (
                "operands of two element types in the combine function",
                "two element types",
            ),
            (
                "a value through torch.uint64 in the combine function",
                "a value through uint64",
            ),
        )
    ],
    # Anything else in its kernel is refused by its name: a scan of several
    # streams (at the scan, whose input they are), an ``extra_mask`` or a
    # number at a load or a store, arithmetic in the device loop, a second
    # scan.
    *[
        _Cell(
            _A_SCAN,
            f"a stream of 32-bit {kind} beside it in one scan",
            _maxima_across_warps,
            (_BYTES, words),
            refused=_at_the_scan(_A_TUPLE_FOR_A_SCAN),
            config=_FOUR_WARPS,
        )
        for kind, words in (("integers", _WORDS), ("floats", torch.zeros(1000)))
    ],
    *[
        _Cell(
            _A_SCAN,
            fact,
            _scan_across_warps,
            _scan(form),
            refused=_off_the_scans_list(name),
            config=_FOUR_WARPS,
        )
        for fact, form, name in (
            (
                "a load at a number beside it",
                "a load at a number",
                _OFF_THE_SCANS_ACCESSES,
            ),
            ("arithmetic on its values", "arithmetic on its values", "torch.add"),
            ("beside torch.sort", "beside torch.sort", "torch.sort"),
            # No assembly stands beside the scan, declared pure or not.
            (
                "beside inline assembly declared pure",
                "beside inline assembly declared pure",
                "inline assembly",
            ),
        )
    ],
    # The scan's own accesses, the load that it scans and the store of what
    # it returns, go with it into a kernel of its own: a form of them is
    # refused at the scan, without that way out.  A mask at its load; a tile
    # behind the end of the tensor it scans or of the one it stores into;
    # and, under dynamic shapes, every tile, whose dim's length is no number.
    _Cell(
        _A_SCAN,
        "its load under an extra_mask",
        _scan_across_warps,
        _scan("a load under a mask"),
        refused=_at_the_scan(_OFF_THE_SCANS_ACCESSES),
        config=_FOUR_WARPS,
    ),
    *[
        _Cell(
            _A_SCAN,
            f"its {access} at the tile's index plus a number",
            _scan_across_warps,
            _scan(f"a {access} at the tile's index plus a number"),
            refused=_at_the_scan(_OFF_THE_SCANS_ACCESSES),
            config=_FOUR_WARPS,
        )
        for access in ("load", "store")
    ],
    # They are the scan's through a view or a second name between, too.
    *[
        _Cell(
            _A_SCAN,
            f"its {access}",
            _scan_across_warps,
            _scan(f"a {access}"),
            refused=_at_the_scan(_OFF_THE_SCANS_ACCESSES),
            config=_FOUR_WARPS,
        )
        for access in (
            "load at the tile's index plus a number, by a full slice",
            "store at the tile's index plus a number, by a second name",
        )
    ],
    *[
        _Cell(
            _A_SCAN,
            fact,
            kernel,
            (
                torch.zeros(scanned, dtype=torch.uint8),
                torch.zeros(stored, dtype=torch.uint8),
                walked,
            ),
            refused=_at_the_scan(_A_TILE_PAST_ITS_DIM),
            config=_FOUR_WARPS,
        )
        for fact, kernel, scanned, stored, walked in (
            (
                "its store into a tensor with half the loop's elements",
                _scan_into,
                1000,
                500,
                "the scanned tensor",
            ),
            (
                "its load of a tensor with half the loop's elements",
                _scan_into,
                500,
                1000,
                "the destination",
            ),
            (
                "its load at a tile, under dynamic shapes",
                _scan_into_of_any_shape,
                1000,
                1000,
                "the scanned tensor",
            ),
        )
    ],
    _Cell(
        _A_SCAN,
        "beside a store of a host tensor as it is",
        _scan_beside_a_host_tensor_as_it_is,
        (_BYTES, _WORDS),
        refused=_off_the_scans_list(_A_HOST_TENSOR_AS_IT_IS),
        config=_FOUR_WARPS,
    ),
    # A tile at a tensor with fewer elements than the loop walks, as beside
    # the masked store.
    _Cell(
        _A_SCAN,
        "beside a load at the tile of a tensor with half the loop's elements",
        _scan_across_warps,
        (
            _BYTES,
            _WORDS,
            torch.zeros(500, dtype=torch.int32),
            _ONE_ENTRY,
            _FLAGS,
            "a second load and store at the tile",
        ),
        refused=_off_the_scans_list(_A_TILE_PAST_ITS_DIM),
        config=_FOUR_WARPS,
    ),
    # A scan of its converted values is a second scan and arithmetic in the
    # device loop: the first of the two that the loop holds names the
    # refusal, before the second scan's combine function is asked anything.
    _Cell(
        _A_SCAN,
        "a second scan of its converted values, a keyword in that combine function",
        _a_scan_of_a_scan,
        (_BYTES, _WORDS),
        refused=_off_the_scans_list("prims.convert_element_type"),
        config=_FOUR_WARPS,
    ),
    *[
        _Cell(
            _A_SCAN,
            fact,
            _two_scans,
            (
                torch.zeros(1000, 4, dtype=torch.uint8),
                torch.zeros(1000, 4, dtype=torch.int64),
                first,
            ),
            refused=_off_the_scans_list("a second scan"),
            config=_FOUR_WARPS_OF_ROWS,
        )
        for fact, first in (
            ("in front of a second scan", "the scan across warps"),
            ("behind a second scan", "the serial scan"),
        )
    ],
    # Whose a load is is told where the loop holds one scan: beside a second
    # one, a kernel of its own for the scan is the first step.
    _Cell(
        _A_SCAN,
        "behind a second scan whose load is of a shorter tensor",
        _two_scans,
        (
            torch.zeros(1000, 4, dtype=torch.uint8),
            torch.zeros(500, 4, dtype=torch.int64),
            "the serial scan",
        ),
        refused=_off_the_scans_list(_A_TILE_PAST_ITS_DIM),
        config=_FOUR_WARPS_OF_ROWS,
    ),
    _Cell(
        _A_SCAN,
        "a second device loop",
        _scan_and_a_second_loop,
        (_BYTES, _WORDS),
        refused=_off_the_scans_list("a second device loop"),
        config={"block_sizes": [128, 128], "num_threads": [128, 128]},
    ),
    # The restricted warp-scan form rejects any access through a stack tensor.
    # Whichever of the scan and a masked store through a stack tensor is
    # lowered first refuses the other.
    _Cell(
        _A_SCAN,
        "in front of a masked store through a stack tensor",
        _scan_across_warps,
        _scan("in front of a masked stack store"),
        refused=_off_the_scans_list("an access through a stack tensor"),
        config=_FOUR_WARPS,
    ),
    _Cell(
        _A_SCAN,
        "behind a masked store through a stack tensor",
        _scan_across_warps,
        _scan("behind a masked stack store"),
        refused=_off_the_stores_list("hl.associative_scan"),
        config=_FOUR_WARPS,
    ),
    _Cell(
        _A_SCAN,
        _WITHOUT_A_MASK,
        _scan_across_warps,
        _scan("beside a stack store by the subscript"),
        refused=_off_the_scans_list("an access through a stack tensor"),
        config=_FOUR_WARPS,
    ),
    *[
        _Cell(
            _A_SCAN,
            fact,
            _scan_beside_a_stack_load,
            (_TWO_TILES_OF_BYTES, words, _TWO_TILES_WIDE, _ONE_ENTRY, form),
            refused=_off_the_scans_list("an access through a stack tensor"),
            config=_FOUR_WARPS,
        )
        for fact, form, words in (
            (
                "of the values of a load through a stack tensor",
                "the load's values",
                _TWO_TILES_OF_BYTES,
            ),
            (
                "behind a load of unsigned elements through a stack tensor",
                "the scan behind the load",
                _TWO_TILES_OF_BYTES,
            ),
            (
                "in front of a load of unsigned elements through a stack tensor",
                "the scan in front of the load",
                _TWO_TILES_OF_BYTES,
            ),
            (
                "behind a load of signed elements through a stack tensor",
                "the scan behind the load",
                torch.zeros(256, dtype=torch.int8),
            ),
        )
    ],
    # ---- What compiled before still does: a scan of signed elements across
    # warps, and one of unsigned elements inside one warp, which exchanges
    # nothing, with the same combine functions and beside the same forms.
    *[
        cell
        for fact, form in (
            ("a keyword of the combine function", "a keyword"),
            ("a Python number in the combine function", "a Python number"),
            (
                "operands of two element types in the combine function",
                "two element types",
            ),
            (
                "a value through torch.uint64 in the combine function",
                "a value through uint64",
            ),
            ("its load under an extra_mask", "a load under a mask"),
            ("arithmetic on its values", "arithmetic on its values"),
            ("beside a branch", "beside a branch"),
            (_WITHOUT_A_MASK, "beside a stack store by the subscript"),
        )
        for cell in (
            _Cell(
                _A_SIGNED_SCAN,
                fact,
                _scan_across_warps,
                _scan(form, _WORDS),
                holds="scan_smem",
                config=_FOUR_WARPS,
            ),
            _Cell(
                "a scan of unsigned elements inside one warp",
                fact,
                _scan_across_warps,
                _scan(form),
                holds="scan_peer",
                lacks="scan_smem",
                config={"block_sizes": [32], "num_threads": [32]},
            ),
        )
    ],
    *[
        _Cell(
            _A_SIGNED_SCAN,
            fact,
            _two_scans,
            (
                torch.zeros(1000, 4, dtype=torch.int8),
                torch.zeros(1000, 4, dtype=torch.int32),
                first,
            ),
            holds="scan_smem",
            config=_FOUR_WARPS_OF_ROWS,
        )
        for fact, first in (
            ("in front of a second scan", "the scan across warps"),
            ("behind a second scan", "the serial scan"),
        )
    ],
    _Cell(
        _A_SIGNED_SCAN,
        "a second device loop",
        _scan_and_a_second_loop,
        (_WORDS, _WORDS),
        holds="scan_smem",
        config={"block_sizes": [128, 128], "num_threads": [128, 128]},
    ),
]


# One axis, the cells of the table: a form, a fact that decides whether it is
# taken, and the kernel the two make.  A fact without a cell in a row does
# not bear on the form.
@pytest.mark.parametrize(
    "cell", _CELLS, ids=[f"{cell.form} - {cell.fact}" for cell in _CELLS]
)
def test_the_forms_and_what_decides_them(cell: _Cell) -> None:
    if cell.refused is not None:
        with pytest.raises(cell.error, match=cell.refused):
            _render(cell.kernel, cell.args, index64=cell.index64, **cell.config)
        return
    code = _render(cell.kernel, cell.args, index64=cell.index64, **cell.config)
    assert re.search(cell.holds, code, re.MULTILINE)
    assert cell.lacks is None or not re.search(cell.lacks, code, re.MULTILINE)
    if cell.barriers is not None:
        assert code.count("cute.arch.sync_threads()") == cell.barriers


def test_no_two_cells_are_one() -> None:
    names = [(cell.form, cell.fact) for cell in _CELLS]
    assert len(set(names)) == len(names)


def test_a_call_that_gives_two_tables_one_memory_binds_again() -> None:
    """The rule of the table's tensors reads a fact of the bind, and the
    cells bind each call by itself.  By the kernel's own bind: CuTe keys a
    kernel that stores into an argument by which of the call's tensors share
    memory, so the kernel bound for two tensors is not the kernel of a call
    that gives one tensor for both tables.  That call binds again and is
    refused, and a later call with two tensors has its kernel back."""
    if reason := codegen_skip_reason("cute"):
        pytest.skip(reason)
    kernel = helion.kernel(
        _masked_store_through_a_table_of_another_argument.fn, **_KERNEL
    )
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        apart = kernel.bind(_by_two_arguments("two tensors"))
        shared = kernel.bind(_by_two_arguments("one tensor"))
        assert shared is not apart
        assert kernel.bind(_by_two_arguments("two tensors")) is apart
        code = kernel_body(apart.to_code(apart.config_spec.default_config()))
        assert re.search(_STORED, code, re.MULTILINE)
        with pytest.raises(
            exc.BackendUnsupported,
            match=_at_the_masked_store(_AN_ADDRESS_FROM_A_STORED_TENSOR),
        ):
            shared.to_code(shared.config_spec.default_config())


def test_a_module_that_asks_no_call_takes_no_table_of_another_argument() -> None:
    """The rule of the table's tensors rests on a fact of each call: which
    of its tensors share memory.  The bind's dispatch holds each call to it.
    The ahead-of-time cache's standalone module without a structural policy
    asks no call: it selects by the call's key, and by that two views of one
    tensor are two tensors (their standalone call keys are equal).  So the
    kernel bound for two tensors generates no code for that module
    (``CompileEnvironment.without_storage_facts``): the table is refused
    there by a name that says so.  The bind's own code holds the masked
    store as before.  The kernel bound for a call that gives one tensor for
    both tables keeps the bind's refusal in such code too."""
    kernel = _masked_store_through_a_table_of_another_argument
    two_tensors = _by_two_arguments("two tensors")
    assert _standalone_call_key(two_tensors) == _standalone_call_key(
        _by_two_arguments("two views of one tensor")
    )
    bound = cpu_bind(kernel, two_tensors)
    config = bound.config_spec.default_config()
    refused = _at_the_masked_store(
        _AN_ADDRESS_FROM_ANOTHER_ARGUMENT_WITHOUT_STORAGE_FACTS
    )
    own = kernel_body(bound.to_code(config))
    assert re.search(_STORED, own, re.MULTILINE)
    with (
        bound.env.without_storage_facts(),
        pytest.raises(exc.BackendUnsupported, match=refused),
    ):
        bound.to_code(config)
    assert kernel_body(bound.to_code(config)) == own
    shared = cpu_bind(kernel, _by_two_arguments("one tensor"))
    with (
        shared.env.without_storage_facts(),
        pytest.raises(
            exc.BackendUnsupported,
            match=_at_the_masked_store(_AN_ADDRESS_FROM_A_STORED_TENSOR),
        ),
    ):
        shared.to_code(shared.config_spec.default_config())


def test_the_modules_that_ask_each_call_for_shared_memory_stop_a_shared_table() -> None:
    """Two modules are generated outside the bind's dispatch with the rule
    of the table's tensors in force, because each asks every call which of
    its tensors share memory, by the bind's own storage facts.  The
    dependency-free export writes a statement in front of its launch that
    validates them (``_standalone_validate_aliases``), and the ahead-of-time
    cache's module under a structural policy exports their guard and selects
    a variant by its key (``export_runtime_guards``).  For the kernel bound
    for two tensors, each check as its module runs it: two tensors pass, and
    two views of one tensor and one tensor given twice are stopped."""
    two_tensors = _by_two_arguments("two tensors")
    shared = [
        _by_two_arguments(memory)
        for memory in ("two views of one tensor", "one tensor")
    ]
    bound = cpu_bind(_masked_store_through_a_table_of_another_argument, two_tensors)
    names = list(bound.kernel.signature.parameters)
    _residues, statements = _input_specializations(bound)
    (validation,) = (
        statement.value
        for statement in statements
        if isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and ast.unparse(statement.value.func) == "_standalone_validate_aliases"
    )
    sources, facts = validation.args
    assert isinstance(sources, ast.Tuple)
    assert [ast.unparse(source) for source in sources.elts] == names

    def validate(args: tuple[object, ...]) -> None:
        tensors = [arg for arg in args if isinstance(arg, torch.Tensor)]
        assert len(tensors) == len(names)
        _standalone_validate_aliases(tensors, ast.literal_eval(facts))

    validate(two_tensors)
    for args in shared:
        with pytest.raises(ValueError, match="aliasing"):
            validate(args)
    guards, key = export_runtime_guards(bound, two_tensors)
    assert _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY in [guard[0] for guard in guards]
    classifiers = _export_classifiers(guards)
    assert _export_guard_key(two_tensors, guards, classifiers) == key
    for args in shared:
        assert _export_guard_key(args, guards, classifiers) != key


# A kernel without a masked store through a stack tensor is asked nothing.
# One case a form of the loop above, listed or not, beside a store through a
# stack tensor without a mask, and one a slice that the call passes as it is
# written: ``hl.store`` renders the kernel of the subscript, which compiled
# before.  (The two stores of a load through a stack tensor as it is loaded
# are left to the tests of main's lowering of them.)
_SPELLINGS = [
    *[
        (
            form,
            _a_form_beside_a_stack_store,
            _beside(form, "by the call"),
            _beside(form, "by the subscript"),
        )
        for form in (*_LISTED, *_UNLISTED)
        if form not in (_A_LOADED_ADDRESS_STACK_LOAD, _A_COMPUTED_STACK_LOAD)
    ],
    *[
        (
            name,
            _store_at_a_slice_as_it_is_written,
            (_ONE_ENTRY, _LINE, stepped, "the call"),
            (_ONE_ENTRY, _LINE, stepped, "the subscript"),
        )
        for name, stepped in (
            ("a slice at twice a grid index", False),
            ("a stepped slice at four times a grid index", True),
        )
    ],
]


@pytest.mark.parametrize(
    ("kernel", "by_the_call", "by_the_subscript"),
    [case[1:] for case in _SPELLINGS],
    ids=[case[0] for case in _SPELLINGS],
)
def test_without_a_mask_the_call_is_the_subscripts_kernel(
    kernel: Any, by_the_call: tuple[object, ...], by_the_subscript: tuple[object, ...]
) -> None:
    code = _render(kernel, by_the_call)
    assert "cute.make_ptr(" in code
    assert code == _render(kernel, by_the_subscript)


# ---- Main's copy of a load through a pointer table into a tensor (``out[:,
# :, tile] = tensors[tile]``).  No kernel of a masked store holds one: three
# refusals of the list keep it from the copy, in four cells above.  "A load
# through a pointer table" refuses the cells of that name and "a table's rows
# as they are loaded, under a mask"; "an access through a stack tensor
# without an extra_mask" refuses "a table's rows as they are loaded, by the
# subscript"; and the third is the cell "the store of a load through a stack
# tensor of a loaded address, as it is loaded".  The copy
# uses the destination coordinates when a single member and the selected
# output have the same shape. The remaining cases include inserted axes,
# incompatible extents, and multi-entry copies. KNOWN_GAPS.md documents
# their existing refusals and replay behavior.


def _a_whole_table_into(
    dev_ptrs: torch.Tensor, example: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:, :])
        out[:, :, tile] = tensors[tile]
    return out


def _a_whole_table_at_one_dim_more(
    dev_ptrs: torch.Tensor, example: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:, :])
        hl.store(out, [slice(None), slice(None), slice(None), tile], tensors[tile])
    return out


def _one_entry_into(
    dev_ptrs: torch.Tensor, example: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(example.size(-1), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[1])
        out[:, tile] = tensors[:, tile]
    return out


def _the_third_entry_into(
    dev_ptrs: torch.Tensor, example: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(example.size(-1), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[2])
        out[:, tile] = tensors[:, tile]
    return out


def _the_last_entry_into(
    dev_ptrs: torch.Tensor, example: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(example.size(-1), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[-1])
        out[:, tile] = tensors[:, tile]
    return out


def _two_full_member_axes(
    dev_ptrs: torch.Tensor, example: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for col in hl.tile(example.size(-1), block_size=4):
        members = hl.stacktensor_like(example, dev_ptrs[2])
        out[:, :, col] = members[:, :, col]
    return out


def _a_copy_at_an_inserted_axis(
    dev_ptrs: torch.Tensor,
    example: torch.Tensor,
    out: torch.Tensor,
    form: hl.constexpr,
) -> torch.Tensor:
    for tile in hl.tile(example.size(-1), block_size=4):
        if form == "in front of the whole of a table":
            tensors = hl.stacktensor_like(example, dev_ptrs[:])
            hl.store(out, [None, slice(None), tile], tensors[tile])
        elif form == "in front of a full dim, one entry":
            tensors = hl.stacktensor_like(example, dev_ptrs[1])
            hl.store(out, [None, slice(None), tile], tensors[:, tile])
        elif form == "behind a full dim, one entry":
            tensors = hl.stacktensor_like(example, dev_ptrs[1])
            hl.store(out, [slice(None), None, tile], tensors[:, tile])
        elif form == "beside an inserted axis of the table":
            tensors = hl.stacktensor_like(example, dev_ptrs[None, 1])
            out[None, :, tile] = tensors[:, tile]
        else:
            tensors = hl.stacktensor_like(example, dev_ptrs[:, :])
            hl.store(out, [slice(None), None, tile], tensors[tile])
    return out


def _render_copy(
    copy: Any,
    table: tuple[int, ...],
    members: tuple[int, ...],
    out: tuple[int, ...],
    static: bool = True,
    form: str | None = None,
) -> str:
    """The device kernel of ``copy`` for a table of ``table`` addresses of
    members of ``members`` and a destination of ``out``; ``form`` is the
    kernel's last argument where it takes one."""
    kernel = helion.kernel(copy, **{**_KERNEL, "static_shapes": static})
    args: tuple[object, ...] = (
        torch.zeros(table, dtype=torch.uint64),
        torch.zeros(members),
        torch.zeros(out),
    )
    return _render(kernel, args if form is None else (*args, form))


def _render_copy_without_dispatch_guards(
    copy: Any, table: tuple[int, ...], members: tuple[int, ...], out: tuple[int, ...]
) -> str:
    """As ``_render_copy`` under static shapes, rendered without the
    binding's dispatch guards, as Inductor renders a kernel into a
    dynamic-shape graph (``CompileEnvironment.without_dispatch_guards``)."""
    bound = cpu_bind(
        helion.kernel(copy, **_KERNEL),
        (
            torch.zeros(table, dtype=torch.uint64),
            torch.zeros(members),
            torch.zeros(out),
        ),
    )
    with bound.env.without_dispatch_guards():
        return kernel_body(bound.to_code(bound.config_spec.default_config()))


_THE_TABLES_LOOP = r"for stack_dim\w* in range\((\w+)\):"
_THE_STORES_FIRST_INDEX = (
    r"cutlass\.Int\d+\((\w+)\) \* cutlass\.Int\d+\(out\.layout\.stride\[0\]\)"
)
_A_MASK_THAT_NEVER_HOLDS = r"mask_\w+ = indices_\w+ < 0"


def _the_stores_condition(code: str, store: str) -> str:
    """The line of ``code`` that defines the mask under which ``store``, a
    line of it, stands: the ``if`` directly above the store names it."""
    lines = [line.strip() for line in code.splitlines()]
    above = re.fullmatch(r"if (\w+):", lines[lines.index(store.strip()) - 1])
    assert above is not None
    (definition,) = (line for line in lines if line.startswith(f"{above[1]} = "))
    return definition


# The copy of a whole table of two dims is a loop over the table's second
# dim with the loop's step for the destination's second index.  The table's
# second extent is compared with the destination's in one case alone
# (``test_a_table_longer_than_the_destinations_second_dim_is_refused``); in
# every other the loop is written whatever the destination's second extent.
# Under the sizes of a call it runs over both entries of a 1 x 2 table into
# ``[1, 1, 4]``, shapes that PyTorch refuses (the second step stores four
# elements behind the destination).  Under static shapes it runs over the
# one column of a 2 x 1 table into ``[2, 2, 4]``, which PyTorch broadcasts,
# over the two of a 1 x 2 table into ``[1, 2, 4]``, and over the one entry
# of a 1 x 1 table into ``[1, 0, 4]``, a destination without elements: that
# store stands under the mask of the dim without elements, which never
# holds, and that is why it is left as it was.
@pytest.mark.parametrize(
    ("table", "out", "static", "extent"),
    [
        ((1, 2), (1, 1, 4), False, "dev_ptrs_size_1"),
        ((2, 1), (2, 2, 4), True, "1"),
        ((1, 2), (1, 2, 4), True, "2"),
        ((1, 1), (1, 0, 4), True, "1"),
    ],
)
def test_the_copy_of_a_whole_table_loops_to_the_tables_second_extent(
    table: tuple[int, int], out: tuple[int, ...], static: bool, extent: str
) -> None:
    code = _render_copy(_a_whole_table_into, table, (4,), out, static)
    assert re.findall(_THE_TABLES_LOOP, code) == [extent]
    (store,) = (line for line in code.splitlines() if "(out.iterator" in line)
    assert re.search(
        r"cutlass\.Int\d+\(stack_dim\w*\) \* cutlass\.Int\d+\(out\.layout\.stride\[1\]\)",
        store,
    )
    if 0 in out:
        assert re.fullmatch(
            _A_MASK_THAT_NEVER_HOLDS, _the_stores_condition(code, store)
        )


def test_a_table_longer_than_the_destinations_second_dim_is_refused() -> None:
    """A 1 x 2 table into ``[1, 1, 4]`` under static shapes.  The value has
    the dims of its selection, so the table's second extent meets the
    destination's second; both are numbers of the kernel, and PyTorch
    refuses the shapes.  The loop's second step would store four elements
    behind the destination: the copy is refused, and so is the one into
    ``[1, 0, 4]``.  Two copies of a 1 x 2 table over a second dim of one are
    written as they were.  One is rendered without the binding's dispatch
    guards, as Inductor renders a kernel into a dynamic-shape graph: a
    number of the trace is no size of every call there.  The other's value
    has a dim fewer than its selection (``[1, 2, 4]`` into ``[1, 1, 2, 4]``,
    which ``hl.store`` aligns from the right and PyTorch stores): the
    table's second extent does not meet the destination's second."""
    for out in ((1, 1, 4), (1, 0, 4)):
        with pytest.raises(
            exc.ShapeMismatch,
            match=f"pointer table dim 1 of extent 2 and destination dim 1 of extent {out[1]}",
        ):
            _render_copy(_a_whole_table_into, (1, 2), (4,), out)
    unguarded = _render_copy_without_dispatch_guards(
        _a_whole_table_into, (1, 2), (4,), (1, 1, 4)
    )
    assert re.findall(_THE_TABLES_LOOP, unguarded) == ["2"]
    aligned = _render_copy(_a_whole_table_at_one_dim_more, (1, 2), (4,), (1, 1, 2, 4))
    assert re.findall(_THE_TABLES_LOOP, aligned) == ["2"]


def test_static_logical_extents_must_match_before_a_store_exchange() -> None:
    """Three entries and four destination rows can both launch four lanes."""
    with pytest.raises(exc.ShapeMismatch, match="logical extent 3.*logical extent 4"):
        _render_copy(_a_whole_table_into, (1, 3), (4,), (1, 4, 4))
    code = _render_copy_without_dispatch_guards(
        _a_whole_table_into, (1, 3), (4,), (1, 4, 4)
    )
    assert "for stack_dim" not in code
    # The destination's one store takes the value that the exchange read
    # back from shared memory, where the thread that loaded it staged it.
    lines = [line.strip() for line in code.splitlines()]
    (store,) = (line for line in lines if line.startswith("(out.iterator"))
    (value,) = re.findall(r"\.store\(cutlass\.Float32\((\w+)\)\)$", store)
    (read_back,) = (line for line in lines if line.startswith(f"{value} = "))
    assert read_back.startswith(f"{value} = cutlass.Float32(rebind_smem[")
    (staged,) = (line for line in lines if line.startswith("rebind_smem["))
    assert re.fullmatch(r"rebind_smem\[.*\] = load\w*", staged)


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize(
    "copy", [_one_entry_into, _the_third_entry_into, _the_last_entry_into]
)
def test_copy_of_one_table_entry_preserves_the_destination_row(
    copy: Any, static: bool
) -> None:
    """A scalar table selector selects a member. Each row of its [2, 8]
    value goes to the corresponding destination row, also for a negative
    index or an index beyond the number of destination rows."""
    code = _render_copy(copy, (3,), (2, 8), (2, 8), static)
    (store,) = (line for line in code.splitlines() if "(out.iterator" in line)
    (row,) = re.findall(_THE_STORES_FIRST_INDEX, store)
    assert re.fullmatch(r"indices_\d+", row)


def test_a_selected_member_cannot_store_two_axes_on_the_same_thread_coordinate() -> (
    None
):
    with pytest.raises(exc.BackendUnsupported, match="independent coordinates"):
        _render_copy(_two_full_member_axes, (3,), (2, 2, 8), (2, 2, 8))


@pytest.mark.parametrize(("out", "static"), [((1, 8), False), ((0, 8), True)])
def test_incompatible_single_member_copy_keeps_its_coordinate_or_empty_mask(
    out: tuple[int, ...], static: bool
) -> None:
    code = _render_copy(_one_entry_into, (3,), (2, 8), out, static)
    (store,) = (line for line in code.splitlines() if "(out.iterator" in line)
    # The store pairs its entries with the value's dims: the destination's
    # rows take their own index (0 for a destination of one row), not the
    # table's number 1.
    (row,) = re.findall(_THE_STORES_FIRST_INDEX, store)
    assert re.fullmatch("0" if out[0] == 1 else r"indices_\d+", row)
    if 0 in out:
        assert re.fullmatch(
            _A_MASK_THAT_NEVER_HOLDS, _the_stores_condition(code, store)
        )


def test_incompatible_member_copy_past_the_destination_is_refused() -> None:
    """The two member rows do not fit into one. Under static dispatch
    guards the existing refusal applies. The unguarded render stores at the
    destination's own row, 0, not at the table's number 1 behind it."""
    with pytest.raises(
        exc.BackendUnsupported,
        match="gives dim 0 of the destination, of extent 1, the index 1",
    ):
        _render_copy(_one_entry_into, (3,), (2, 8), (1, 8))
    code = _render_copy_without_dispatch_guards(_one_entry_into, (3,), (2, 8), (1, 8))
    (store,) = (line for line in code.splitlines() if "(out.iterator" in line)
    assert re.findall(_THE_STORES_FIRST_INDEX, store) == ["0"]


def test_one_member_row_uses_destination_row_zero_for_any_stride() -> None:
    table, member = torch.zeros(3, dtype=torch.uint64), torch.zeros(1, 8)
    kernel = helion.kernel(_one_entry_into, **_KERNEL)
    for dest in (
        torch.zeros(8).expand(3, 8)[1:2],
        torch.zeros(8).as_strided((1, 8), (0, 1)),
        torch.zeros(8).expand(1, 8),
    ):
        code = _render(kernel, (table, member, dest))
        (store,) = (line for line in code.splitlines() if "(out.iterator" in line)
        assert re.findall(_THE_STORES_FIRST_INDEX, store) == ["0"]


@pytest.mark.parametrize(
    ("copy", "table", "members", "out", "error", "words"),
    [
        (
            _one_entry_into,
            (3,),
            (2, 8),
            (1, 8),
            exc.BackendUnsupported,
            "gives dim 0 of the destination, of extent 1, the index 1",
        ),
        (
            _a_whole_table_into,
            (1, 2),
            (4,),
            (1, 1, 4),
            exc.ShapeMismatch,
            "pointer table dim 1 of extent 2 and destination dim 1 of extent 1",
        ),
    ],
)
def test_a_dim_that_a_compiled_graph_keeps_static_is_a_number_of_the_trace(
    copy: Any,
    table: tuple[int, ...],
    members: tuple[int, ...],
    out: tuple[int, ...],
    error: type[Exception],
    words: str,
) -> None:
    """Under dynamic shapes an argument's extent is a symbol of the trace
    but at a dim that a ``torch.compile`` graph keeps static: the lowering of
    a kernel into the graph marks those dims on its examples
    (``HELION_STATIC_DIMS_ATTR``), the bind keeps them numbers, and Inductor
    renders the kernel with the binding's dispatch guards in force unless
    the graph has a symbolic size or stride (``inductor_call_facts``).  With
    every dim marked, as for a graph whose sizes are all numbers, the two
    refusals judge a kernel without static shapes as they judge one with
    them: the copy through ``dev_ptrs[1]`` into one row and the 1 x 2 table
    into ``[1, 1, 4]`` are refused.  Rendered as for a graph with a symbolic
    size or stride, without the guards, neither is refused: the copy through
    ``dev_ptrs[1]`` stores at the destination's own row, 0, and the table's
    loop runs over both entries."""
    args = (
        torch.zeros(table, dtype=torch.uint64),
        torch.zeros(members),
        torch.zeros(out),
    )
    for tensor in args:
        setattr(tensor, HELION_STATIC_DIMS_ATTR, frozenset(range(tensor.dim())))
    bound = cpu_bind(helion.kernel(copy, **{**_KERNEL, "static_shapes": False}), args)
    assert all(isinstance(size, int) for size in bound.fake_args[2].shape)
    config = bound.config_spec.default_config()
    with (
        inductor_call_facts(bound, symbolic_input_layouts=False),
        pytest.raises(error, match=words),
    ):
        bound.to_code(config)
    with inductor_call_facts(bound, symbolic_input_layouts=True):
        code = kernel_body(bound.to_code(config))
    if copy is _one_entry_into:
        (store,) = (line for line in code.splitlines() if "(out.iterator" in line)
        assert re.findall(_THE_STORES_FIRST_INDEX, store) == ["0"]
    else:
        assert re.findall(_THE_TABLES_LOOP, code) == ["2"]


# The positional pointer-table copy refuses an inserted destination axis.
# The compatible scalar-member case takes the ordinary store instead. Its
# leading unit axis is covered by the native broadcast test.
@pytest.mark.parametrize(
    ("form", "table", "members", "out", "static"),
    [
        ("in front of the whole of a table", (3,), (8,), (3, 8), True),
        ("behind a full dim, one entry", (3,), (2, 8), (2, 8), True),
        ("behind a full dim, one entry", (3,), (2, 8), (2, 8), False),
        ("beside an inserted axis of the table", (3,), (2, 8), (2, 8), True),
        ("behind a full dim of a table of two dims", (3, 1), (8,), (1, 8), True),
    ],
)
def test_an_inserted_axis_of_the_destinations_subscript_is_refused_by_name(
    form: str,
    table: tuple[int, ...],
    members: tuple[int, ...],
    out: tuple[int, ...],
    static: bool,
) -> None:
    words = (
        r"an inserted axis \(None\) in the destination's subscript of a store "
        "of a load through a pointer table"
    )
    with pytest.raises(exc.BackendUnsupported, match=words):
        _render_copy(_a_copy_at_an_inserted_axis, table, members, out, static, form)


def test_static_store_with_an_inserted_axis_rejects_unequal_logical_rows() -> None:
    form = "in front of a full dim, one entry"
    with pytest.raises(exc.ShapeMismatch, match="logical extent 3.*logical extent 4"):
        _render_copy(_a_copy_at_an_inserted_axis, (3,), (3, 8), (4, 8), True, form)


def test_raw_copy_and_private_numeric_output_preserve_an_independent_dot():
    @helion.kernel(
        backend="cute", static_shapes=True, autotune_effort="none", fast_math=False
    )
    def kernel(raw, ptr, external, x, y, out, private: hl.constexpr):
        if private:
            copied = torch.empty_like(raw, dtype=torch.int64)
        else:
            copied = external
        for t in hl.tile(raw.numel(), block_size=32):
            member = hl.stacktensor_like(raw, ptr[0])[t]
            if private:
                copied[t] = member.long()
            else:
                copied[t] = member
        hl.barrier()
        for m, n in hl.tile([x.size(0), y.size(1)], block_size=[16, 16]):
            acc = hl.zeros([m, n], torch.float32)
            for k in hl.tile(x.size(1), block_size=32):
                acc = hl.dot((x[m, k] + 1.0) * 2.0, y[k, n], acc=acc)
            out[m, n] = acc
        return out, copied

    x = torch.ones(16, 31)
    raw = torch.zeros(32, dtype=torch.uint8)
    ptr = torch.tensor([65536], dtype=torch.uint64)
    out = torch.zeros(16, 16)
    for private in (False, True):
        bound = cpu_bind(
            kernel, (raw, ptr, raw.clone(), x, x.T.contiguous(), out, private)
        )
        code = bound.to_code(helion.Config(), output_origin_lines=False)
        body = ast.parse(code)
        products = [
            node.value
            for node in ast.walk(body)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id.startswith("dot_product")
                for target in node.targets
            )
        ]
        assert products
        assert not any(
            isinstance(part, ast.Name) and part.id.startswith("_mask_to")
            for value in products
            for part in ast.walk(value)
        )
