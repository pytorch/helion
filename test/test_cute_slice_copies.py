"""The copy of a slice of a vector in one loop: the store reads the source itself, so
the load must have found the same elements."""

from __future__ import annotations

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
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(static_shapes=True, autotune_effort="none")
def _copy(x: torch.Tensor, out: torch.Tensor) -> None:
    for _ in hl.grid(1):
        out[1:5] = x[2:6]


@helion.kernel(static_shapes=True, autotune_effort="none")
def _copy_what_a_store_left(x: torch.Tensor, out: torch.Tensor) -> None:
    for _ in hl.grid(1):
        x[2:6] = 3.0
        out[1:5] = x[2:6]


@helion.kernel(static_shapes=True, autotune_effort="none")
def _copy_under_a_mask(x: torch.Tensor, out: torch.Tensor) -> None:
    """The mask is that of the load: the other elements become zero."""
    for _ in hl.grid(1):
        out[1:5] = hl.load(x, [slice(2, 6)], extra_mask=x[:4] > 2)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _repeat_one_element(x: torch.Tensor, out: torch.Tensor) -> None:
    for _ in hl.grid(1):
        out[1:5] = x[2:3]


@helion.kernel(static_shapes=True, autotune_effort="none")
def _copy_and_repeat_one_element(x: torch.Tensor, out: torch.Tensor) -> None:
    for _ in hl.grid(1):
        value = x[2:3]
        out[5:6] = value
        out[1:5] = value


@helion.kernel(static_shapes=True, autotune_effort="none")
def _exchange(x: torch.Tensor, out: torch.Tensor) -> None:
    for _ in hl.grid(1):
        value = x[2:6]
        x[2:6] = out[1:5]
        out[1:5] = value


@helion.kernel(static_shapes=True, autotune_effort="none")
def _shift(x: torch.Tensor, out: torch.Tensor) -> None:
    for _ in hl.grid(1):
        out[1:5] = x[2:6]
        x[2:6] = x[1:5]


def _expected(
    kernel: Callable[..., None], x: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """What the statements leave when each loads before it stores."""
    before, x, out = x, x.clone(), out.clone()
    if kernel is _copy_what_a_store_left:
        x[2:6] = 3.0
    elif kernel is _exchange:
        x[2:6] = out[1:5]
        out[1:5] = before[2:6]
        return x, out
    elif kernel is _shift:
        x[2:6] = before[1:5]
        out[1:5] = before[2:6]
        return x, out
    if kernel is _copy_under_a_mask:
        out[1:5] = torch.where(x[:4] > 2, x[2:6], 0.0)
    elif kernel in (_copy, _copy_what_a_store_left):
        out[1:5] = x[2:6]
    else:
        out[1:5] = x[2]
    if kernel is _copy_and_repeat_one_element:
        out[5] = x[2]
    return x, out


def _placeholders(code: str) -> int:
    """The loads that stand for a value which the store reads itself."""
    return len(re.findall(r"^ +\w+ = cutlass\.Float32\(0\)$", code, re.MULTILINE))


@pytest.mark.parametrize(
    ("kernel", "copies", "placeholders"),
    [
        (_copy, 1, 1),
        (_copy_what_a_store_left, 1, 1),
        (_copy_under_a_mask, 0, 0),
        (_repeat_one_element, 0, 0),
        # The store of one element reads it itself, the other one does not.
        (_copy_and_repeat_one_element, 1, 0),
        # The value that the overwritten source had is held in registers.
        (_exchange, 0, 1),
        (_shift, 1, 1),
    ],
)
def test_a_store_reads_the_source_only_as_it_was_loaded(
    kernel: Callable[..., None], copies: int, placeholders: int
) -> None:
    bound = cpu_bind(kernel, (torch.zeros(8), torch.zeros(8)))
    code = bound.to_code(bound.config_spec.default_config())
    assert code.count("cutlass.Float32(x[cutlass") == copies, code
    assert _placeholders(code) == placeholders, code


@helion.kernel(static_shapes=True, autotune_effort="none")
def _copy_around_a_store(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for _ in hl.grid(1):
        value = x[1:5]
        y[1:5] = 3.0
        out[1:5] = value


def test_a_module_that_checks_no_call_holds_what_it_loaded() -> None:
    """Its caller may give ``x`` and ``y`` one memory, which a kernel's own launch
    would bind again."""
    bound = cpu_bind(_copy_around_a_store, [torch.zeros(8) for _ in range(3)])
    config = bound.config_spec.default_config()
    assert _placeholders(bound.to_code(config)) == 1
    with bound.env.without_storage_facts():
        assert _placeholders(bound.to_code(config)) == 0


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "kernel",
    [
        _copy,
        _copy_what_a_store_left,
        _copy_under_a_mask,
        _repeat_one_element,
        _copy_and_repeat_one_element,
        _exchange,
        _shift,
    ],
)
def test_copied_slices_match_eager(kernel: Callable[..., None]) -> None:
    x = torch.arange(1.0, 9.0, device=DEVICE)
    out = torch.full_like(x, -7.0)
    want = _expected(kernel, x, out)
    kernel(x, out)
    assert torch.equal(x, want[0])
    assert torch.equal(out, want[1])


@helion.kernel(static_shapes=False, autotune_effort="none")
def _copy_the_last(x: torch.Tensor) -> torch.Tensor:
    """A bound that is computed from the size of ``x``."""
    out = torch.zeros([2], device=x.device)
    for _ in hl.grid(1):
        out[0:1] = x[-1:]
        out[1:2] = 5.0
    return out


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_slice_with_a_computed_bound_matches_eager() -> None:
    x = torch.arange(1.0, 9.0, device=DEVICE)
    assert _copy_the_last(x).tolist() == [8.0, 5.0]


@helion.kernel(static_shapes=True, autotune_effort="none")
def _copy_pairs(x: torch.Tensor, out: torch.Tensor, form: hl.constexpr) -> None:
    """Two elements for each index of the tile, which no one value stands for."""
    for tile in hl.tile(x.size(0) // 2):
        pairs = hl.arange(tile.begin * 2, tile.begin * 2 + tile.block_size * 2)
        x[tile] = 3.0
        if form == "masked":
            value = hl.load(x, [pairs], extra_mask=x[0] > 5)
        else:
            value = x[pairs]
        if form == "prefetched":
            hl.prefetch(x, [tile])
            x[pairs] = value
        if form == "written":
            x[pairs] = 4.0
        out[pairs] = value


@helion.kernel(static_shapes=True, autotune_effort="none")
def _copy_pairs_around_a_loop(
    x: torch.Tensor, out: torch.Tensor, y: torch.Tensor, written: hl.constexpr
) -> None:
    for tile in hl.tile(x.size(0) // 2):
        pairs = hl.arange(tile.begin * 2, tile.begin * 2 + tile.block_size * 2)
        x[tile] = 3.0
        value = x[pairs]
        for column in range(1, y.size(1)):
            y[tile, 0] += y[tile, column]
            if written:
                x[tile] = 4.0
        out[pairs] = value


def _bound_pairs(form: str, device: str) -> tuple[BoundKernel[None], list[object]]:
    """The two vectors are views of one allocation."""
    memory = torch.arange(32.0, device=device)
    args: list[object] = [memory[:16], memory[16:]]
    kernel = _copy_pairs
    if form in ("a loop", "a writing loop"):
        kernel = _copy_pairs_around_a_loop
        args += [torch.arange(24.0, device=device).view(8, 3), form == "a writing loop"]
    else:
        args.append(form)
    if device == "cpu":
        return cpu_bind(kernel, args), args
    return kernel.bind(args), args


@pytest.mark.parametrize(
    ("form", "refusal"),
    [
        ("prefetched", None),
        ("a loop", None),
        ("written", "source may be written between"),
        ("a writing loop", "source may be written between"),
        ("masked", "an extra_mask on the load"),
    ],
)
def test_a_range_of_a_tile_is_copied_only_as_it_was_loaded(
    form: str, refusal: str | None
) -> None:
    """Such a range has no other lowering than the copy at the store."""
    bound, _ = _bound_pairs(form, "cpu")
    config = helion.Config(block_sizes=[8], num_threads=[8])
    if refusal is None:
        code = bound.to_code(config)
        copies = 2 if form == "prefetched" else 1
        assert code.count("cutlass.Float32(x[cutlass") == copies, code
        assert _placeholders(code) == 1, code
    else:
        with pytest.raises(helion.exc.BackendUnsupported, match=refusal):
            bound.to_code(config)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("form", ["prefetched", "a loop"])
def test_copied_ranges_match_eager(form: str) -> None:
    bound, args = _bound_pairs(form, str(DEVICE))
    # One tile has all that ``x[tile] = 3.0`` stores.
    config = helion.Config(block_sizes=[8], num_threads=[8])
    bound.compile_config(config)(*args)
    x, out, *rest = args
    assert x.tolist() == [*[3.0] * 8, *range(8, 16)]
    assert torch.equal(out, x)
    if form == "a loop":
        assert torch.equal(rest[0][:, 0], torch.arange(3.0, 75.0, 9.0, device=DEVICE))


@helion.kernel(static_shapes=True, autotune_effort="none")
def _copy_fours(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(x.size(0) // 4):
        fours = hl.arange(tile.begin * 4, tile.begin * 4 + tile.block_size * 4)
        out[fours] = x[fours]


def test_a_thread_holds_a_range_only_where_it_may_store_what_it_has_yet_to_read() -> (
    None
):
    memory = torch.zeros(8)
    config = helion.Config(block_sizes=[1], num_threads=[1])
    apart = cpu_bind(_copy_fours, (memory[:4], torch.zeros(4))).to_code(config)
    assert "make_rmem_tensor" not in apart
    shared = cpu_bind(_copy_fours, (memory[:4], memory[1:5])).to_code(config)
    assert shared.count("cute.make_rmem_tensor((4,), cutlass.Float32)") == 1, shared


@helion.kernel(static_shapes=True, autotune_effort="none")
def _copy_pairs_beside_columns(
    x: torch.Tensor, out: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> None:
    for rows, columns in hl.tile([x.size(0) // 2, y.size(1)]):
        pairs = hl.arange(rows.begin * 2, rows.begin * 2 + rows.block_size * 2)
        out[pairs] = x[pairs]
        z[rows, columns] = y[rows, columns]


def _pairs_beside_columns(device: str) -> list[torch.Tensor]:
    memory = torch.arange(32.0, device=device)
    y = torch.arange(256.0, device=device).view(8, 32)
    return [memory[:16], memory[16:], y, torch.zeros_like(y)]


def test_a_copy_through_registers_is_not_repeated_for_each_column() -> None:
    bound = cpu_bind(_copy_pairs_beside_columns, _pairs_beside_columns("cpu"))
    code = bound.to_code(helion.Config(block_sizes=[8, 32], num_threads=[4, 8]))
    array, rows, copy, columns = (
        code.index(text)
        for text in (
            "affine_held = cute.make_rmem_tensor((2,), cutlass.Float32)",
            "for lane_0 in range(2):",
            "affine_held[affine_lane] = ",
            "for lane_1 in range(4):",
        )
    )
    assert array < rows < copy < columns, code
    assert "affine_held" not in code[columns:], code


@helion.kernel(static_shapes=True, autotune_effort="none")
def _copy_pairs_in_a_loop(x: torch.Tensor, out: torch.Tensor) -> None:
    for _ in hl.grid(1):
        for tile in hl.tile(x.size(0) // 2):
            pairs = hl.arange(tile.begin * 2, tile.begin * 2 + tile.block_size * 2)
            out[pairs] = x[pairs]


def test_the_tiles_of_a_loop_are_copied_through_the_same_registers() -> None:
    memory = torch.arange(32.0)
    bound = cpu_bind(_copy_pairs_in_a_loop, (memory[:16], memory[16:]))
    code = bound.to_code(helion.Config(block_sizes=[4], num_threads=[4]))
    array = "affine_held = cute.make_rmem_tensor((2,), cutlass.Float32)"
    assert code.count(array) == 1, code
    assert code.index(array) < code.index("for tile_offset_1 in "), code
    assert code.index("for tile_offset_1 in ") < code.index("affine_held["), code


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("threads", [[4, 8], [8, 8]])
def test_ranges_copied_beside_columns_match_eager(threads: list[int]) -> None:
    args = _pairs_beside_columns(str(DEVICE))
    config = helion.Config(block_sizes=[8, 32], num_threads=threads)
    _copy_pairs_beside_columns.bind(args).compile_config(config)(*args)
    x, out, y, z = args
    assert x.tolist() == list(range(16))
    assert torch.equal(out, x)
    assert torch.equal(z, y)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_partial_tile_copies_only_its_own_ranges() -> None:
    # Three ranges in tiles of two, and four elements behind the last one.
    memory = torch.arange(28.0, device=DEVICE)
    want = torch.cat([memory[:12], memory[:12], memory[24:]])
    args = (memory[:12], memory[12:24])
    config = helion.Config(block_sizes=[2], num_threads=[2])
    bound = _copy_fours.bind(args)
    assert "make_rmem_tensor" in bound.to_code(config)
    bound.compile_config(config)(*args)
    assert torch.equal(memory, want)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.uint8, torch.bool, torch.float8_e4m3fn]
)
def test_a_range_is_copied_between_overlapping_views(dtype: torch.dtype) -> None:
    memory = torch.tensor([1.0, 0.0, 3.0, 2.0, 0.0], device=DEVICE).to(dtype)
    want = memory[[0, 0, 1, 2, 3]]
    args = (memory[:4], memory[1:])
    config = helion.Config(block_sizes=[1], num_threads=[1])
    _copy_fours.bind(args).compile_config(config)(*args)
    assert torch.equal(memory.view(torch.uint8), want.view(torch.uint8))


@helion.kernel(static_shapes=True, autotune_effort="none")
def _gather_and_clear(
    ids: torch.Tensor, table: torch.Tensor, out: torch.Tensor
) -> None:
    for tile in hl.tile(ids.size(0)):
        value = table[ids[tile], :]
        table[tile, 0] = 0.0
        out[tile, :] = value


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gathered_rows_are_those_that_were_loaded() -> None:
    ids = torch.arange(7, -1, -1, device=DEVICE)
    table = torch.arange(1.0, 9.0, device=DEVICE).view(8, 1)
    out = torch.zeros(8, 1, device=DEVICE)
    want = table[ids]
    bound = _gather_and_clear.bind((ids, table, out))
    config = helion.Config(block_sizes=[8], num_threads=[8])
    bound.compile_config(config)(ids, table, out)
    assert torch.equal(out, want)
    assert table.count_nonzero() == 0
