"""A block whose stores would all be masked off ends at once (``idle_blocks``)."""

from __future__ import annotations

import ast
import difflib
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any

import pytest
import torch

pytest.importorskip("cutlass")

import helion
from helion._compiler.cute.idle_blocks import may_end_idle_blocks
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

# (The tests that launch are marked ``cuda`` as well.)
pytestmark = [skipUnlessBackends(["cute"]), pytest.mark.cpu_only]

LISTS, LONGEST, BLOCK = 7, 40, 16


# Each kernel stores ``x`` to the places that its mask names; beside it the mask of
# element ``i`` of list ``c``, as plain numbers.
@helion.kernel(backend="cute", static_shapes=True)
def below_the_count(
    starts: torch.Tensor, skipped: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        c = c_tile.begin
        mine = i.index < starts[c + 1] - starts[c]
        hl.store(out, [c, i], x[i], extra_mask=mine)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def before_the_next_list(
    starts: torch.Tensor, skipped: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        c = c_tile.begin
        mine = starts[c + 1] > starts[c] + i.index
        hl.store(out, [c, i], x[i], extra_mask=mine)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def behind_the_padding(
    starts: torch.Tensor, skipped: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        c = c_tile.begin
        mine = i.index >= skipped[c]
        hl.store(out, [c, i], x[i], extra_mask=mine)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def in_lists_that_skip_nothing(
    starts: torch.Tensor, skipped: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        c = c_tile.begin
        mine = (i.index < starts[c + 1] - starts[c]) & (skipped[c] <= 0)
        hl.store(out, [c, i], x[i] * 2, extra_mask=mine)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def at_either_end(
    starts: torch.Tensor, skipped: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        c = c_tile.begin
        low, high = i.index < starts[c + 1] - starts[c], i.index >= skipped[c]
        hl.store(out, [c, i], x[i], extra_mask=low | high)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def even_places_below_the_count(
    starts: torch.Tensor, skipped: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        c = c_tile.begin
        mine = (i.index < starts[c + 1] - starts[c]) & (i.index % 2 == 0)
        hl.store(out, [c, i], x[i], extra_mask=mine)
    return out


# (An argument that the kernel's own statements do not read is gone when the test comes.)
@helion.kernel(backend="cute", static_shapes=False)
def below_the_count_at_any_size(
    starts: torch.Tensor, skipped: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        c = c_tile.begin
        mine = i.index < starts[c + 1] - starts[c]
        hl.store(out, [c, i], x[i], extra_mask=mine)
    return out


MASKS: dict[Any, Callable[[int, int, int], bool]] = {
    below_the_count: lambda i, count, skip: i < count,
    below_the_count_at_any_size: lambda i, count, skip: i < count,
    before_the_next_list: lambda i, count, skip: i < count,
    behind_the_padding: lambda i, count, skip: i >= skip,
    in_lists_that_skip_nothing: lambda i, count, skip: i < count and skip <= 0,
    at_either_end: lambda i, count, skip: i < count or i >= skip,
    even_places_below_the_count: lambda i, count, skip: i < count and i % 2 == 0,
}


class _Ended(Exception):
    pass


def _int32(value: int) -> int:
    return (value + 2**31) % 2**32 - 2**31


class _Pointer:
    def __init__(self, data: list[int], at: int = 0) -> None:
        self.data, self.at = data, at

    def __add__(self, elements: int) -> _Pointer:
        return _Pointer(self.data, self.at + elements)

    def load(self) -> int:
        assert 0 <= self.at < len(self.data)
        return self.data[self.at]


def _program(code: str) -> tuple[list[ast.stmt], list[ast.stmt]]:
    """The module's constants, and the program's statements up to the test."""
    module = ast.parse(code).body
    constants = [
        node
        for node in module
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
    ]
    program = next(
        node
        for node in module
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    ends = [
        index
        for index, statement in enumerate(program.body)
        if "_cute_end_block" in ast.unparse(statement)
    ]
    return constants, program.body[: ends[0] + 1] if ends else []


def _ends(
    code: str, starts: list[int], skipped: list[int], blocks: int, thread: int
) -> Iterator[bool]:
    """Whether a thread of each block of the launch ends at the test.  (A tensor without
    dims is read like the first element of one that has some.)"""
    constants, header = _program(code)
    assert header

    def end() -> None:
        raise _Ended

    def tensor(data: list[int]) -> SimpleNamespace:
        return SimpleNamespace(
            iterator=_Pointer(data), layout=SimpleNamespace(stride=[1])
        )

    for block in range(blocks):
        names = {
            "cutlass": SimpleNamespace(Int32=_int32, Int64=int),
            "cute": SimpleNamespace(
                arch=SimpleNamespace(
                    block_idx=lambda block=block: (block, 0, 0),
                    thread_idx=lambda: (thread, 0, 0),
                )
            ),
            "starts": tensor(starts),
            "skipped": tensor(skipped),
            "out_size_0": LISTS,
            "_cute_end_block": end,
        }
        try:
            exec(
                compile(ast.Module([*constants, *header], []), "<program>", "exec"),
                names,
            )
        except _Ended:
            yield True
        else:
            yield False


def _of_every_thread(
    code: str,
    starts: torch.Tensor,
    skipped: torch.Tensor,
    blocks: int,
    threads: int = BLOCK,
) -> list[bool]:
    first, last = (
        list(_ends(code, starts.tolist(), skipped.tolist(), blocks, thread))
        for thread in (0, threads - 1)
    )
    assert first == last
    return first


def _lists() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """How long each list is, how much of it is skipped, and where it starts."""
    generator = torch.Generator().manual_seed(0)
    counts = torch.randint(0, LONGEST + 1, (LISTS,), generator=generator)
    counts[0], counts[1] = 0, LONGEST
    skipped = torch.randint(-1, LONGEST + 1, (LISTS,), generator=generator)
    skipped[1:3] = torch.tensor([0, -1])
    return counts, skipped, torch.cat([counts.new_zeros(1), counts.cumsum(0)])


@pytest.mark.parametrize("kernel", MASKS, ids=lambda kernel: kernel.name)
def test_a_block_ends_only_where_it_stores_nothing(kernel: Any) -> None:
    counts, skipped, starts = _lists()
    args = (
        starts,
        skipped.int(),
        torch.empty(LONGEST),
        torch.empty(LISTS, LONGEST),
    )
    bound = cpu_bind(kernel, args)
    config = helion.Config(block_sizes=[BLOCK], num_threads=[BLOCK])
    code = bound.to_code(bound.config_spec.normalized_config(config))
    tiles = -(-LONGEST // BLOCK)
    kept = MASKS[kernel]
    ended = 0
    ends_at = _of_every_thread(code, starts, skipped, LISTS * tiles)
    for block, ends in enumerate(ends_at):
        c, tile = block % LISTS, block // LISTS
        stores = any(
            kept(i, int(counts[c]), int(skipped[c]))
            for i in range(tile * BLOCK, min((tile + 1) * BLOCK, LONGEST))
        )
        # (No condition of these is one that a block leaves open.)
        assert ends == (not stores), (c, tile)
        ended += ends
    assert 0 < ended < LISTS * tiles


@helion.kernel(backend="cute", static_shapes=True)
def _behind_the_first(
    skipped: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for i in hl.tile(out.size(0)):
        hl.store(out, [i], x[i] * 2, extra_mask=i.index >= skipped[0])
    return out


@pytest.mark.parametrize("threads", [BLOCK, BLOCK // 4])
def test_a_tile_of_one_axis_has_one_first_index(threads: int) -> None:
    """The threads of such a loop compute their elements from one flat index."""
    skipped = torch.tensor([2 * BLOCK])
    size = 4 * BLOCK
    args = skipped, torch.empty(size), torch.empty(size)
    bound = cpu_bind(_behind_the_first, args)
    config = helion.Config(block_sizes=[BLOCK], num_threads=[threads])
    code = bound.to_code(bound.config_spec.normalized_config(config))
    ends = _of_every_thread(code, skipped, skipped, 4, threads)
    assert ends == [True, True, False, False]


@helion.kernel(backend="cute", static_shapes=True)
def _rows_behind_the_first(
    skipped: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for i, j in hl.tile(out.shape):
        mine = (i.index >= skipped[0])[:, None]
        hl.store(out, [i, j], x[i, j] * 2, extra_mask=mine)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _norms_below_the_count(
    count: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for r in hl.tile(x.size(0)):
        total = hl.zeros([r], dtype=torch.float32)
        for c in hl.tile(x.size(1)):
            part = x[r, c].to(torch.float32)
            total = total + (part * part).sum(-1)
        hl.store(out, [r], total, extra_mask=r.index < count[0])
    return out


@pytest.mark.parametrize("held", ["a stretch of rows", "two lists", "half a row"])
def test_a_block_without_a_tile_of_its_own_goes_on(held: str) -> None:
    index = torch.empty(9, dtype=torch.int64)
    kernel: Any
    if held == "a stretch of rows":
        # A flattened tile of several axes: every thread has a row of its own.
        kernel, args = (
            _rows_behind_the_first,
            (index, torch.empty(64, 96), torch.empty(64, 96)),
        )
        one = {"block_sizes": [8, 32], "flatten_loops": [False]}
        config = {"block_sizes": [8, 32], "flatten_loops": [True]}
    elif held == "two lists":
        kernel, args = (
            below_the_count,
            (index, index, torch.empty(LONGEST), torch.empty(8, LONGEST)),
        )
        one = {"block_sizes": [BLOCK], "num_threads": [BLOCK]}
        config = {**one, "cute_tiles_per_block": 2}
    else:
        rows = torch.empty((8, 2048), dtype=torch.bfloat16)
        kernel, args = _norms_below_the_count, (index, rows, torch.empty(8))
        one = {
            "block_sizes": [1, 2048],
            "num_threads": [1, 128],
            "cute_vector_widths": [1, 4],
            "cute_lane_layouts": ["blocked", "strided"],
        }
        config = {**one, "cute_cluster_n": 2}
    # (The blocks of a cluster size what they exchange by the device's shared memory.)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        codes = [
            bound.to_code(spec.normalized_config(helion.Config(**options)))
            for options in (one, config)
        ]
    assert ["_cute_end_block()" in code for code in codes] == [True, False]
    assert ("_helion_cute_cluster_shape" in codes[1]) == (held == "half a row")


@pytest.mark.parametrize("width", [torch.int32, torch.int64], ids=str)
def test_a_bound_is_read_in_the_width_of_the_comparison(width: torch.dtype) -> None:
    """A tensor without dims takes the index's width: 2**32 is 0 beside an int32 one."""
    kernel = helion.kernel(
        behind_the_padding.fn, backend="cute", static_shapes=True, index_dtype=width
    )
    skipped = torch.full((LISTS,), 2**32)
    skipped[1] = 2**32 + BLOCK
    args = torch.empty(LISTS + 1), skipped, torch.empty(LONGEST), torch.empty(7, 40)
    bound = cpu_bind(kernel, args)
    config = helion.Config(block_sizes=[BLOCK], num_threads=[BLOCK])
    code = bound.to_code(bound.config_spec.normalized_config(config))
    ends = _of_every_thread(code, skipped, skipped, 3 * LISTS)
    if width == torch.int64:
        assert all(ends)
    else:
        assert [block for block, end in enumerate(ends) if end] == [1]


@helion.kernel(backend="cute", static_shapes=True)
def _in_lists_below_an_argument(
    skipped: torch.Tensor, below: int, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        c = c_tile.begin
        mine = (i.index < 16) & (skipped[c] < below)
        hl.store(out, [c, i], x[i], extra_mask=mine)
    return out


def test_an_element_beside_an_argument_is_left_open() -> None:
    """The kernel compares an int32 element with an argument in 64 bits."""
    skipped = torch.zeros(LISTS, dtype=torch.int32)
    args = skipped, 2**32, torch.empty(LONGEST), torch.empty(LISTS, LONGEST)
    bound = cpu_bind(_in_lists_below_an_argument, args)
    config = helion.Config(block_sizes=[BLOCK], num_threads=[BLOCK])
    code = bound.to_code(bound.config_spec.normalized_config(config))
    ends = _of_every_thread(code, skipped, skipped, 3 * LISTS)
    assert ends == [False] * LISTS + [True] * 2 * LISTS


@helion.kernel(backend="cute", static_shapes=True)
def _below_one_count(
    skipped: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        mine = i.index < hl.load(skipped, [])
        hl.store(out, [c_tile.begin, i], x[i], extra_mask=mine)
    return out


def test_a_count_may_have_no_dims() -> None:
    count = torch.tensor(BLOCK + 1)
    args = count, torch.empty(LONGEST), torch.empty(LISTS, LONGEST)
    bound = cpu_bind(_below_one_count, args)
    config = helion.Config(block_sizes=[BLOCK], num_threads=[BLOCK])
    code = bound.to_code(bound.config_spec.normalized_config(config))
    ends = _of_every_thread(code, count[None], count[None], 3 * LISTS)
    assert ends == [False] * 2 * LISTS + [True] * LISTS


@pytest.mark.parametrize("static", [True, False])
def test_the_only_element_is_read_at_any_index(static: bool) -> None:
    kernel = helion.kernel(behind_the_padding.fn, backend="cute", static_shapes=static)
    skipped = torch.tensor([BLOCK + 1])
    args = skipped, skipped, torch.empty(LONGEST), torch.empty(LISTS, LONGEST)
    bound = cpu_bind(kernel, args)
    config = helion.Config(block_sizes=[BLOCK], num_threads=[BLOCK])
    code = bound.to_code(bound.config_spec.normalized_config(config))
    ends = _of_every_thread(code, skipped, skipped, 3 * LISTS)
    assert ends == [True] * LISTS + [False] * 2 * LISTS


@helion.kernel(backend="cute", static_shapes=True)
def _masked_again_and_again(
    starts: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        mine = i.index < starts[c_tile.begin]
        for _ in hl.static_range(40):
            mine = mine & mine
        hl.store(out, [c_tile.begin, i], x[i], extra_mask=mine)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _masked_by_many(
    starts: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        mine = i.index < starts[c_tile.begin]
        for n in hl.static_range(205):
            mine = mine & (x[i] != n)
        hl.store(out, [c_tile.begin, i], x[i], extra_mask=mine)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _at_a_place_doubled_again_and_again(
    starts: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        place = i.index + i.index
        for _ in hl.static_range(40):
            place = place + place
        mine = place < starts[c_tile.begin]
        hl.store(out, [c_tile.begin, i], x[i], extra_mask=mine)
    return out


def test_a_mask_too_long_to_read_leaves_a_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whichever part of the mask is the one that stays unread."""
    counts, skipped, starts = _lists()
    args = starts, skipped, torch.empty(LONGEST), torch.empty(LISTS, LONGEST)
    config = helion.Config(block_sizes=[BLOCK], num_threads=[BLOCK])
    tested = []
    for longest in range(16):
        monkeypatch.setattr("helion._compiler.cute.idle_blocks._LONGEST_MASK", longest)
        kernel = helion.kernel(before_the_next_list.fn, backend="cute")
        bound = cpu_bind(kernel, args)
        code = bound.to_code(bound.config_spec.normalized_config(config))
        tested.append("_cute_end_block()" in code)
        if tested[-1]:
            _of_every_thread(code, starts, skipped, 3 * LISTS)
    assert not tested[0] and tested[-1] and sorted(tested) == tested


def test_a_long_mask_is_read_once_or_not_at_all() -> None:
    args = (
        torch.empty(LISTS, dtype=torch.int64),
        torch.empty(LONGEST),
        torch.empty(LISTS, LONGEST),
    )
    bound = cpu_bind(_masked_again_and_again, args)
    _, header = _program(bound.to_code(bound.config_spec.default_config()))
    assert header and not any(" and " in ast.unparse(line) for line in header)
    for kernel in (_masked_by_many, _at_a_place_doubled_again_and_again):
        assert not cpu_bind(kernel, args).config_spec.cute_idle_block_sites


@helion.kernel(backend="cute", static_shapes=True)
def counted(
    starts: torch.Tensor, skipped: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        c = c_tile.begin
        hl.store(out, [c, i], x[i], extra_mask=i.index < starts[c + 1] - starts[c])
        hl.atomic_add(skipped, [c], 1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def stored_beside_all(
    starts: torch.Tensor, skipped: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        c = c_tile.begin
        mine = i.index < starts[c + 1] - starts[c]
        hl.store(out, [c, i], x[i], extra_mask=mine)
        x[i] = 1.0
    return out


@helion.kernel(backend="cute", static_shapes=True)
def by_its_own_output(
    starts: torch.Tensor, skipped: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        c = c_tile.begin
        mine = i.index < starts[c]
        hl.store(out, [c, i], x[i], extra_mask=mine)
        hl.store(starts, [c + i.index], i.index + 0, extra_mask=mine)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def by_a_tensor_out_of_a_stack(
    starts: torch.Tensor, skipped: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        c = c_tile.begin
        mine = i.index < hl.stacktensor_like(starts, skipped[0])[c]
        hl.store(out, [c, i], x[i], extra_mask=mine)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def by_a_mask_of_its_elements(
    starts: torch.Tensor, skipped: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        hl.store(out, [c_tile.begin, i], x[i], extra_mask=x[i] > 0)
    return out


@pytest.mark.parametrize(
    "kernel",
    [
        counted,
        stored_beside_all,
        by_its_own_output,
        by_a_tensor_out_of_a_stack,
        by_a_mask_of_its_elements,
    ],
    ids=lambda kernel: kernel.name,
)
def test_a_block_with_another_effect_or_an_open_mask_goes_on(kernel: Any) -> None:
    counts, skipped, starts = _lists()
    if kernel is by_a_tensor_out_of_a_stack:
        skipped = skipped.to(torch.uint64)
    args = starts, skipped, torch.empty(LONGEST), torch.empty(LISTS, LONGEST)
    bound = cpu_bind(kernel, args)
    code = bound.to_code(bound.config_spec.default_config())
    assert "_cute_end_block" not in code


@helion.kernel(backend="cute", static_shapes=True)
def _row_sums(starts: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        c = c_tile.begin
        mine = i.index < starts[c + 1] - starts[c]
        hl.store(out, [c, i], x[i, :].sum(-1), extra_mask=mine)
    return out


def test_a_sum_that_the_config_splits_is_no_effect() -> None:
    counts, skipped, starts = _lists()
    bound = cpu_bind(
        _row_sums, (starts, torch.empty(LONGEST, 256), torch.empty(LISTS, LONGEST))
    )
    config = helion.Config(
        block_sizes=[BLOCK], num_threads=[BLOCK], reduction_loops=[32]
    )
    code = bound.to_code(bound.config_spec.normalized_config(config))
    assert "_cute_end_block()" in code and "for roffset_" in code


@pytest.mark.parametrize("pdl", [False, True])
def test_the_program_is_the_one_without_the_test_and_the_test(pdl: bool) -> None:
    counts, skipped, starts = _lists()
    args = starts, skipped, torch.empty(LONGEST), torch.empty(LISTS, LONGEST)
    bound = cpu_bind(below_the_count, args)
    spec = bound.config_spec

    def program(ends: bool) -> list[str]:
        config = helion.Config(
            block_sizes=[BLOCK],
            num_threads=[BLOCK],
            cute_pdl=pdl,
            cute_end_idle_blocks=ends,
        )
        code = bound.to_code(spec.normalized_config(config))
        return ast.unparse(ast.parse(code)).splitlines()

    whole = program(True)
    changes = [
        line
        for line in difflib.ndiff(program(False), whole)
        if not line.startswith(("  ", "? "))
    ]
    assert all(line.startswith("+ ") for line in changes)
    assert sum("_cute_end_block()" in line for line in changes) == 1
    # A launch that starts before the one ahead of it has finished waits for it before
    # it reads how long a list is.
    waits = [n for n, line in enumerate(whole) if "griddepcontrol_wait" in line]
    reads = [n for n, line in enumerate(whole) if ".load()" in line]
    assert len(waits) == pdl and all(wait < min(reads) for wait in waits)


@helion.kernel(backend="cute", static_shapes=True)
def _sums_into_zeros(starts: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    lists = starts.size(0) - 1
    out = torch.zeros([lists, x.size(0)], device=x.device)
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        c = c_tile.begin
        mine = i.index < starts[c + 1] - starts[c]
        hl.store(out, [c, i], x[i, :].sum(-1), extra_mask=mine)
    return out


@pytest.mark.parametrize("lists", [LISTS, 8000])
def test_a_block_waits_for_the_launch_ahead_before_it_ends(lists: int) -> None:
    """Else this launch may be over before the fill ahead of it, for which the launch
    behind this one then does not wait."""
    args = torch.empty(lists + 1, dtype=torch.int64), torch.empty(LONGEST, 256)
    bound = cpu_bind(_sums_into_zeros, args)
    config = helion.Config(
        block_sizes=[BLOCK], num_threads=[BLOCK], reduction_loops=[32], cute_pdl=True
    )
    code = bound.to_code(bound.config_spec.normalized_config(config))
    _, header = _program(code)
    text = [ast.unparse(statement) for statement in header]
    wait = text.index("cute.arch.griddepcontrol_wait()")
    assert text[-1].endswith("_cute_end_block()")
    assert not any(".load()" in line for line in text[:wait])
    assert any(".load()" in line for line in text[wait:])
    # The last blocks of a launch that the GPU cannot hold at once let the next start.
    assert any(line.startswith("if pdl_cta >= ") for line in text) == (lists > LISTS)
    # The program without the test waits where it first touches the zeros.
    assert code.count("griddepcontrol_wait()") == 3


def test_the_option_is_on_where_a_block_can_tell() -> None:
    key = "cute_end_idle_blocks"
    counts, skipped, starts = _lists()
    args = starts, skipped, torch.empty(LONGEST), torch.empty(LISTS, LONGEST)
    spec = cpu_bind(below_the_count, args).config_spec
    assert key in spec._flat_fields()
    assert spec.default_config().config.get(key, True) is True
    # The first seeds of a search are timed with it off as well.
    (group,) = [group for group in spec.compiler_coverage_groups if group.key == key]
    assert {witness.value for witness in group.witnesses} == {False}
    spec = cpu_bind(by_a_mask_of_its_elements, args).config_spec
    assert key not in spec._flat_fields()
    # (A config that was tuned where it is offered stays valid.)
    config = spec.normalized_config(helion.Config(block_sizes=[BLOCK], **{key: True}))
    assert key not in config.config
    # A block that takes its tiles from a queue has more than one, and one of a product
    # whose columns are split over several blocks owes these a part of its sums.
    split = "cute_mma_dag_cluster"
    for config in ({}, {split: 1}, {"pid_type": "xyz"}):
        assert may_end_idle_blocks(config)
    for config in ({key: False}, {split: 2}, {"pid_type": "persistent_interleaved"}):
        assert not may_end_idle_blocks(config)


@pytest.mark.cuda
@pytest.mark.parametrize("kernel", MASKS, ids=lambda kernel: kernel.name)
def test_the_lists_are_stored_whole(kernel: Any) -> None:
    counts, skipped, starts = (part.to(DEVICE) for part in _lists())
    x = torch.arange(1.0, LONGEST + 1, device=DEVICE)
    out = torch.full((LISTS, LONGEST), -1.0, device=DEVICE)
    args = (starts, skipped.int(), x, out)
    bound = kernel.bind(args)
    config = helion.Config(block_sizes=[BLOCK], num_threads=[BLOCK])
    bound.compile_config(bound.config_spec.normalized_config(config))(*args)
    value = x * 2 if kernel is in_lists_that_skip_nothing else x
    want = [
        [
            float(value[i]) if MASKS[kernel](i, int(count), int(skip)) else -1.0
            for i in range(LONGEST)
        ]
        for count, skip in zip(counts, skipped, strict=True)
    ]
    assert out.tolist() == want


@pytest.mark.cuda
@pytest.mark.parametrize("kernel", [behind_the_padding, _behind_the_first])
def test_a_wide_bound_and_a_flat_tile_store_what_they_did(kernel: Any) -> None:
    skipped = torch.tensor([2**32 + BLOCK + 1, 2**32, 0, 5, 16, 39, 40], device=DEVICE)
    x = torch.arange(1.0, LONGEST + 1, device=DEVICE)
    shape = (LONGEST,) if kernel is _behind_the_first else (LISTS, LONGEST)
    made = []
    for ends in (True, False):
        out = torch.full(shape, -1.0, device=DEVICE)
        args = (skipped, x, out)
        if kernel is behind_the_padding:
            args = (skipped, *args)
        bound = kernel._bind_isolated(args)
        config = helion.Config(
            block_sizes=[BLOCK], num_threads=[BLOCK], cute_end_idle_blocks=ends
        )
        config = bound.config_spec.normalized_config(config)
        assert ("_cute_end_block()" in bound.to_code(config)) == ends
        bound.compile_config(config)(*args)
        made.append(out)
    assert torch.equal(*made)
    first = made[0].flatten()[:LONGEST]
    assert first.isfinite().all() and int((first != -1).sum()) == LONGEST - BLOCK - 1


@helion.kernel(backend="cute", static_shapes=True)
def _nearest(
    q: torch.Tensor, v: torch.Tensor, starts: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The largest product of each query with the vectors, by lists of queries."""
    for c_tile, i in hl.tile([starts.size(0) - 1, 64], block_size=[1, None]):
        c = c_tile.begin
        mine = i.index < starts[c + 1] - starts[c]
        at = starts[c] + i.index
        rows = hl.load(q, [at, slice(None)], extra_mask=mine[:, None])
        z = hl.dot(rows, v[:, :].T, out_dtype=torch.float32)
        hl.store(out, [at], z.amax(-1), extra_mask=mine)
    return out


@pytest.mark.cuda
def test_a_tensor_core_program_ends_its_idle_blocks() -> None:
    counts = torch.tensor([0, 64, 3, 17, 16, 0, 33], device=DEVICE)
    starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    rows = int(starts[-1])
    generator = torch.Generator(DEVICE).manual_seed(0)
    q, v = (
        torch.randn(n, 64, generator=generator, device=DEVICE, dtype=torch.bfloat16)
        for n in (rows, 64)
    )
    out = torch.full((rows,), float("nan"), device=DEVICE)
    bound = _nearest.bind((q, v, starts, out))
    config = bound.config_spec.normalized_config(
        helion.Config(block_sizes=[16], cute_mma_dag="warp", cute_mma_dag_warps=1)
    )
    code = bound.to_code(config)
    assert "_cute_end_block()" in code and "mma_bf16" in code
    bound.compile_config(config)(q, v, starts, out)
    want = (q.float() @ v.float().T).amax(-1)
    torch.testing.assert_close(out, want, rtol=1e-2, atol=1e-2)


@helion.kernel(backend="cute", static_shapes=True)
def _products(
    x: torch.Tensor, y: torch.Tensor, counts: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Products of which each has a number of rows of its own."""
    for b_tile, m, n in hl.tile(out.shape, block_size=[1, None, None]):
        b = b_tile.begin
        z = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(2)):
            z = hl.dot(x[b, m, k], y[b, k, n], acc=z)
        hl.store(out, [b, m, n], z, extra_mask=(m.index < counts[b])[:, None])
    return out


def test_a_block_that_took_tensor_memory_gives_it_back() -> None:
    """Such a program allocates ahead of its tile's offsets and frees at its end."""
    args = (
        torch.empty(5, 256, 128, dtype=torch.bfloat16),
        torch.empty(5, 128, 64, dtype=torch.bfloat16),
        torch.empty(5, dtype=torch.int64),
        torch.empty(5, 256, 64),
    )
    bound = cpu_bind(_products, args, capability=(10, 0))
    spec = bound.config_spec
    seen = set()
    # (One tile in the schedules of either kind of tensor-core instruction.)
    for seed in spec.compiler_seed_configs[:4]:
        code = bound.to_code(spec.normalized_config(seed))
        allocates = "tmem_allocator.allocate(" in code
        assert ("_cute_end_block()" in code) == (not allocates)
        seen.add(allocates)
    assert seen == {False, True}


@pytest.mark.cuda
def test_a_sum_over_steps_of_a_product_ends_its_idle_blocks() -> None:
    generator = torch.Generator(DEVICE).manual_seed(0)
    x, y = (
        torch.randn(size, generator=generator, device=DEVICE, dtype=torch.bfloat16)
        for size in ((5, 256, 128), (5, 128, 64))
    )
    counts = torch.tensor([0, 256, 3, 64, 65], device=DEVICE)
    out = torch.full((5, 256, 64), -1.0, device=DEVICE)
    bound = _products.bind((x, y, counts, out))
    # (The first seed multiplies on the tensor cores with threads that share tiles.)
    config = bound.config_spec.normalized_config(
        bound.config_spec.compiler_seed_configs[0]
    )
    code = bound.to_code(config)
    assert "_cute_end_block()" in code
    bound.compile_config(config)(x, y, counts, out)
    want = x.float() @ y.float()
    kept = torch.arange(256, device=DEVICE)[None, :, None] < counts[:, None, None]
    want = torch.where(kept, want, -1.0)
    torch.testing.assert_close(out, want, rtol=1e-2, atol=1e-2)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _two_loops(
    starts: torch.Tensor, x: torch.Tensor, rows: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    made = torch.empty([rows.size(0) + 1, rows.size(1)], device=rows.device)
    for r, d in hl.tile(rows.shape):
        made[r, d] = rows[r, d] + 1
    for c_tile, i in hl.tile(out.shape, block_size=[1, None]):
        c = c_tile.begin
        hl.store(out, [c, i], x[i], extra_mask=i.index < starts[c + 1] - starts[c])
    made[-1, :] = 0
    return made


@pytest.mark.cuda
@pytest.mark.parametrize("fill", ["in the program", "behind the launch"])
def test_a_block_with_a_share_of_a_fill_goes_on(
    fill: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every block of the launch fills a part of the last row, idle or not."""
    if fill == "behind the launch":
        monkeypatch.setattr(
            "helion._compiler.cute.host_remainder_fills.append_device_remainder_fills",
            lambda *args: [],
        )
    counts, _, starts = (part.to(DEVICE) for part in _lists())
    x = torch.arange(1.0, LONGEST + 1, device=DEVICE)
    rows = torch.rand(LISTS, LONGEST, device=DEVICE)
    out = torch.full((LISTS, LONGEST), -1.0, device=DEVICE)
    args = starts, x, rows, out
    bound = _two_loops._bind_isolated(args)
    config = bound.config_spec.normalized_config(
        helion.Config(block_sizes=[4, BLOCK, BLOCK])
    )
    code = bound.to_code(config)
    assert ("_cute_remainder_fill" in code) == (fill == "in the program")
    assert ("_cute_end_block()" in code) == (fill == "behind the launch")
    made = bound.compile_config(config)(*args)
    assert torch.equal(made, torch.cat([rows + 1, torch.zeros_like(rows[:1])]))
    kept = torch.arange(LONGEST, device=DEVICE) < counts[:, None]
    assert torch.equal(out, torch.where(kept, x, -1.0))
