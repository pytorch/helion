"""Stores and atomics along a rolled dim of values that do not have the dim.

``p[r, :] = v.expand(-1, 24)`` is no use of the row's dim: a kernel that does
nothing else along the row gets no ``reduction_loops`` slot for it.  Beside a use
that rolls, it gets a loop of its own.  Without one it covered the first chunk of the
row only.  Where it is not known that a loop can run it, the dim keeps its slot, pinned
persistent, so that saved configs load.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler._inductor.template_buffer import _record_view_aliases
from helion._compiler.device_ir import DeviceIR
from helion._compiler.triton.backend import TritonBackend
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.triton_codegen import interpret_triton_selection
from helion.autotuner import PowerOfTwoFragment
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

pytestmark = [
    pytest.mark.cpu_only,
    # The tests run the generated code, which HELION_INTERPRET=1 bypasses.
    skipIfRefEagerMark("requires compiler IR"),
    skipUnlessBackends(["triton"]),
]


@pytest.fixture
def rows_that_no_tile_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rows that the interpreter runs fast are too short for two of them to roll."""
    monkeypatch.setattr(DeviceIR, "_no_tile_holds_the_rows", lambda device_ir: True)


def _numbers(*shape: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-8, 9, shape, generator=generator).to(torch.float32)


def _assert_runs_as_eager(
    fn: Callable[..., None],
    args: tuple[object, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    static_shapes: bool = True,
    *,
    other_args: tuple[object, ...] | None = None,
    **config: object,
) -> BoundKernel[object]:
    """Run the code of ``fn`` for its default config with ``config`` on the CPU."""
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(fn, static_shapes=static_shapes, autotune_effort="none"),
            copy.deepcopy(args),
        )
        values = {**bound.config_spec.default_config().config, **config}
        code = bound.to_code(helion.Config.from_dict(values))
    eager = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)
    for inputs in (args,) if other_args is None else (args, other_args):
        # Copy the whole tuple so views of one tensor stay that.
        expected, actual = copy.deepcopy(inputs), copy.deepcopy(inputs)
        eager(*expected)
        interpret_triton_selection(code, actual, tmp_path / "kernel.py", monkeypatch)
        for got, want in zip(actual, expected, strict=True):
            if isinstance(got, torch.Tensor):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
    return bound


def _pins(bound: BoundKernel[object]) -> list[bool]:
    return [slot.pinned for slot in bound.config_spec.reduction_loops]


def _store(x: torch.Tensor, s: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        p[r, :] = x[r, 0][:, None].expand(-1, x.size(1))


def _add(x: torch.Tensor, s: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        value = x[r, 0][:, None].expand(-1, x.size(1))
        hl.atomic_add(p, [r, slice(None)], value)


def _store_in_a_second_loop(x: torch.Tensor, s: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
    for r in hl.tile(x.size(0)):
        p[r, :] = x[r, 0][:, None].expand(-1, x.size(1))


@pytest.mark.parametrize("fn", [_store, _add, _store_in_a_second_loop])
def test_a_row_of_one_value_is_written_in_every_chunk(
    fn: Callable[..., None], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Three chunks of 8 cover the 24 columns.  Outside a loop the store covered the
    # first 8 only.
    args = (_numbers(5, 24), torch.zeros(5, 24), _numbers(5, 24, seed=1))
    bound = _assert_runs_as_eager(fn, args, tmp_path, monkeypatch, reduction_loops=[8])
    assert [slot.pinned for slot in bound.config_spec.reduction_loops] == [False]


def _row_sums_along_the_rows(x: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        p[r, :] = x[r, :].sum(-1, keepdim=True).expand(-1, x.size(1))


def test_the_default_config_writes_a_long_row_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The default rolls the row in chunks of 32768 columns, and only the first one
    # was written.
    args = (_numbers(2, 40000), torch.zeros(2, 40000))
    bound = _assert_runs_as_eager(_row_sums_along_the_rows, args, tmp_path, monkeypatch)
    assert bound.config_spec.default_config().config["reduction_loops"] != [None]


def _fill_between_two_uses(
    ahead: torch.Tensor,
    p: torch.Tensor,
    behind: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
) -> None:
    for r in hl.tile(p.size(0)):
        value = ahead[r, 0]
        s[r, :] = ahead[r, :] * 2
        p[r, :] = value[:, None].expand(-1, p.size(1))
        t[r, :] = behind[r, :] * 2


def test_a_store_covers_the_row_between_the_uses_around_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Three views of one buffer, each a column behind the last.  In one loop with
    # the use ahead of it, the store's first chunk would reach the first column that
    # the use reads in its second; in one with the use behind it, that use's first
    # chunk would read the first column that the store writes in its second.
    buffer = _numbers(3, 22)
    s, t = torch.zeros(3, 20), torch.zeros(3, 20)
    after = buffer.clone()
    after[:, 1:21] = buffer[:, :1]
    expected = after, buffer[:, :20] * 2, after[:, 2:] * 2
    args = (buffer[:, :20], buffer[:, 1:21], buffer[:, 2:], s, t)
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(_fill_between_two_uses, static_shapes=True), args
        )
        code = bound.to_code(helion.Config(block_sizes=[1], reduction_loops=[8]))
    interpret_triton_selection(code, args, tmp_path / "kernel.py", monkeypatch)
    torch.testing.assert_close((buffer, s, t), expected, rtol=0, atol=0)


def _add_in_the_other_branch(
    x: torch.Tensor, s: torch.Tensor, p: torch.Tensor, first: torch.Tensor, double: int
) -> None:
    for r in hl.tile(x.size(0)):
        if double > 0:
            s[r, :] = x[r, :] * 2
        else:
            for _step in hl.grid(3):
                value = x[r, 0][:, None].expand(-1, x.size(1))
                hl.atomic_add(p, [r, slice(None)], value)


def _add_in_a_while_loop_of_the_other_branch(
    x: torch.Tensor, s: torch.Tensor, p: torch.Tensor, first: torch.Tensor, double: int
) -> None:
    for r in hl.tile(x.size(0)):
        value = x[r, 0][:, None].expand(-1, x.size(1))
        if double > 0:
            s[r, :] = x[r, :] * 2
        else:
            step = first[0]
            while step < 3:
                hl.atomic_add(p, [r, slice(None)], value)
                step = step + 1


@pytest.mark.parametrize(
    "fn", [_add_in_the_other_branch, _add_in_a_while_loop_of_the_other_branch]
)
def test_a_branch_inside_the_rows_loop_adds_its_chunk(
    fn: Callable[..., None], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The ``if`` runs in the loop over the row, for the doubles need it.  There the
    # atomic covers the loop's chunk and gets no loop of its own, which would add
    # to every column once per chunk.
    first = torch.zeros(1, dtype=torch.int32)
    args = (_numbers(5, 24), torch.zeros(5, 24), _numbers(5, 24, seed=1), first, 0)
    bound = _assert_runs_as_eager(fn, args, tmp_path, monkeypatch, reduction_loops=[8])
    assert [slot.pinned for slot in bound.config_spec.reduction_loops] == [False]


def _reduce_a_capture_or_add(
    x: torch.Tensor, z: torch.Tensor, p: torch.Tensor, stacked: hl.constexpr
) -> None:
    for r in hl.tile(x.size(0)):
        row = x[r, :]
        if x[0, 0] > 99:
            total = row.sum(-1)
        else:
            total = x[r, 0]
            if stacked:
                value = torch.stack([total, total + 1, total + 2, total + 3], dim=1)
            else:
                value = total[:, None].expand(-1, x.size(1))
            hl.atomic_add(p, [r, slice(None)], value)
        z[r] = total


@pytest.mark.parametrize("stacked", [False, True])
def test_a_broadcast_atomic_beside_a_captured_sum(
    stacked: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Moving the load into the arm that reduces it leaves the other arm
    # outside the sweep. Its atomic needs a loop of its own, unless each
    # trip would add the same members of a stack.
    columns, chunk = (4, 2) if stacked else (24, 8)
    x = _numbers(5, columns).abs() + 1
    rest = (torch.zeros(5), _numbers(5, columns, seed=1), stacked)
    bound = _assert_runs_as_eager(
        _reduce_a_capture_or_add,
        (x, *rest),
        tmp_path,
        monkeypatch,
        other_args=(x + 100, *rest),
        reduction_loops=[chunk],
    )
    assert _pins(bound) == [stacked]


def test_a_store_alongside_a_captured_sum_can_overlap_the_next_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def kernel(
        x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, z: torch.Tensor
    ) -> None:
        for r in hl.tile(x.size(0)):
            row = x[r, :]
            if x[0, 0] > 0:
                total = row.sum(-1)
                dst[r, :] = src[r, :] * 2
            else:
                total = x[r, 0]
            z[r] = total

    # The captured load is disjoint from the write, but the store itself
    # would overwrite a column before the next chunk of src reads it.
    buf = _numbers(5, 25)
    args = (torch.ones(5, 24), buf[:, :24], buf[:, 1:], torch.zeros(5))
    bound = _assert_runs_as_eager(
        kernel, args, tmp_path, monkeypatch, reduction_loops=[8]
    )
    assert _pins(bound) == [True]


def _store_the_places_of_a_sort(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        value = x[r, 0][:, None].expand(-1, 4)
        p[r, :] = torch.sort(value, 1).indices.to(torch.float32)


def _store_a_stack(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        p[r, :] = torch.stack([x[r, 3], x[r, 2], x[r, 1], x[r, 0]], dim=-1)


def _add_a_range(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        hl.atomic_add(p, [r, slice(None)], x[r, 0][:, None] + hl.arange(4))


def _store_a_value_that_a_loop_carries(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        value = x[r, 0][:, None].expand(-1, x.size(1))
        for step in hl.grid(3):
            value = value + y[r, step][:, None]
        s[r, :] = x[r, :] * 2
        p[r, :] = value


def _store_under_a_mask_of_the_row(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        value = x[r, 0][:, None].expand(-1, x.size(1))
        hl.store(p, [r, slice(None)], value, extra_mask=x[r, :] > 0)


def _add_at_loaded_places(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        value = x[r, 0][:, None].expand(-1, x.size(1))
        hl.atomic_add(p, [0, x[r, :].to(torch.int32)], value)


def _read_what_the_row_held(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        value = x[r, 0][:, None].expand(-1, x.size(1))
        s[r, :] = hl.atomic_add(p, [r, slice(None)], value) + x[r, :]


def _store_beside_another_rows_loop(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        p[r, :] = y[r, :].sum(-1, keepdim=True).expand(-1, x.size(1))
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2


def _add_in_a_loop_beside_another_rows_loop(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
    for r in hl.tile(x.size(0)):
        value = y[r, :].sum(-1, keepdim=True).expand(-1, x.size(1))
        for _step in hl.grid(2):
            hl.atomic_add(p, [r, slice(None)], value)


@pytest.mark.parametrize(
    ("fn", "pinned"),
    [
        # Each trip would store the first 2 of 4 different values.
        (_store_the_places_of_a_sort, [True]),
        (_store_a_stack, [True]),
        (_add_a_range, [True]),
        # It is one value, but the graph shows a result of a loop.
        (_store_a_value_that_a_loop_carries, [True]),
        # Another loop computes the mask, the places or the sum.
        (_store_under_a_mask_of_the_row, [True]),
        (_add_at_loaded_places, [True]),
        (_read_what_the_row_held, [True]),
        # The loop over ``y``'s row has made the graph one that the loops over
        # ``x``'s do not know.
        (_store_beside_another_rows_loop, [False, True]),
        # The same for a store in the body of a loop: what ``y``'s loop changes is the
        # graph that runs the body.
        (_add_in_a_loop_beside_another_rows_loop, [True, False]),
    ],
)
def test_a_store_that_no_loop_is_known_to_run_keeps_the_dim_persistent(
    fn: Callable[..., None],
    pinned: list[bool],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows, columns = 5, 4
    args = (
        _numbers(rows, columns).abs() % columns,
        _numbers(rows, 24, seed=2).abs() % columns,
        torch.zeros(rows, columns),
        _numbers(rows, columns, seed=1),
    )
    bound = _assert_runs_as_eager(
        fn, args, tmp_path, monkeypatch, reduction_loops=[2] * len(pinned)
    )
    slots = bound.config_spec.reduction_loops
    assert [slot.pinned for slot in slots] == pinned


def _sum_places_of_a_sort(x: torch.Tensor, s: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        row = x[r, 0][:, None].expand(-1, 4)
        p[r, 0] = torch.sort(row, dim=1).indices.sum(1).to(torch.float32)


def _count_at_places_of_a_sort(
    x: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        first = x[r, 0]
        row = torch.stack([first + 3, first + 1, first + 2, first], dim=1)
        hl.atomic_add(p, [0, torch.sort(row, dim=1).indices], x[r, :])


@pytest.mark.parametrize("fn", [_sum_places_of_a_sort, _count_at_places_of_a_sort])
def test_a_loop_takes_no_places_of_a_sort_ahead_of_it(
    fn: Callable[..., None], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each trip took the first 2 of the 4 places.
    args = (_numbers(5, 4), torch.zeros(5, 4), torch.zeros(5, 4))
    bound = _assert_runs_as_eager(fn, args, tmp_path, monkeypatch, reduction_loops=[2])
    assert [slot.pinned for slot in bound.config_spec.reduction_loops] == [True]


def test_the_wider_of_two_rows_keeps_its_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A persistent row of more than 2**20 elements does not compile.
    args = (_numbers(5, 24), _numbers(5, 4), torch.zeros(5, 24), torch.zeros(5, 24))
    bound = _assert_runs_as_eager(
        _store_beside_another_rows_loop,
        args,
        tmp_path,
        monkeypatch,
        reduction_loops=[2, 8],
    )
    slots = bound.config_spec.reduction_loops
    assert [(slot.size_hint, slot.pinned) for slot in slots] == [(4, True), (24, False)]


def _store_a_sum_along_another_row(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        value = x[r, :].amax(-1, keepdim=True)
        p[r, :] = value.expand(-1, y.size(1))
        s[r, :] = x[r, :] - value
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _store_a_row_along_another_row(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        row = x[r, :] * 2
        s[r, :] = row
        p[r, :, :] = row[:, :, None].expand(-1, -1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _store_in_a_loop_over_another_row(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        for _ in range(3):
            s[r, :] = s[r, :] + x[r, :]
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _store_in_both_arms(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        if x[0, 0] > 0:
            s[r, :] = x[r, :] * 2
        else:
            s[r, :] = x[r, :] * 3
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _every_operation(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        row = torch.where(x[r, :] > 0, x[r, :], 1.0)
        row = row.unsqueeze(1).squeeze(1).t().square().t().view_as(x[r, :])
        row = row * hl.arange(x[r, :].size(1))
        row = row[None, :, :].expand(2, -1, -1).sum(0)
        if x[0, 0] > 99:
            row = row * 2
        else:
            row = row + 1
        for _ in range(2):
            row = row + 1
        s[r, :] = row - row.sum(-1, keepdim=True)
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _hand_a_row_to_a_branch(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        row = x[r, :] + 1
        if x[0, 0] > 0:
            s[r, :] = row
        else:
            s[r, :] = -row
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


@pytest.mark.usefixtures("rows_that_no_tile_holds")
# ``loops``: a store can miss the loop over its row where both rows have chunks, and also
# where only one of them has.  ``fn``: each is another place where a row's loop can stand.
@pytest.mark.parametrize("loops", [[2, 8], [2, None], [None, 8]])
@pytest.mark.parametrize(
    "fn",
    [
        _store_beside_another_rows_loop,
        _store_a_sum_along_another_row,
        _store_a_row_along_another_row,
        _store_in_a_loop_over_another_row,
        _store_in_both_arms,
        _hand_a_row_to_a_branch,
        _every_operation,
    ],
)
def test_two_rows_roll_beside_each_other(
    fn: Callable[..., None],
    loops: list[int | None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each store needs the loop over its own row, also inside a loop over the other one.
    shape = (5, 4, 24) if fn is _store_a_row_along_another_row else (5, 24)
    if fn is _store_beside_another_rows_loop:
        # (Its store goes along the narrower row, and the wider one has the first slot.)
        shape, loops = (5, 4), loops[::-1]
    args = (_numbers(5, 4), _numbers(5, 24, seed=1), torch.zeros(5, 4))
    bound = _assert_runs_as_eager(
        fn, (*args, torch.zeros(shape)), tmp_path, monkeypatch, reduction_loops=loops
    )
    assert _pins(bound) == [False, False]
    spec = bound.config_spec
    config = helion.Config.from_dict(
        {**spec.default_config().config, "reduction_loops": loops}
    )
    assert spec.normalized_config(config).reduction_loops == loops


@pytest.mark.usefixtures("rows_that_no_tile_holds")
def test_a_wider_row_rolls_for_the_store_of_another_rows_sum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # (The other way round than above: the store goes along the wider row.)
    args = (_numbers(5, 24), _numbers(5, 4, seed=1), torch.zeros(5, 24))
    bound = _assert_runs_as_eager(
        _store_beside_another_rows_loop,
        (*args, torch.zeros(5, 24)),
        tmp_path,
        monkeypatch,
        reduction_loops=[2, 8],
    )
    assert _pins(bound) == [False, False]


def _store_by_places(
    x: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    p: torch.Tensor,
    places: torch.Tensor,
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, places[:]] = x[r, 3 - places[:]] + 1
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _store_by_places_in_an_arm(
    x: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    p: torch.Tensor,
    places: torch.Tensor,
) -> None:
    for r in hl.tile(x.size(0)):
        if x[0, 0] < 99:
            s[r, places[:]] = x[r, :] + 1
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


@pytest.mark.usefixtures("rows_that_no_tile_holds")
@pytest.mark.parametrize("fn", [_store_by_places, _store_by_places_in_an_arm])
def test_a_row_rolls_if_no_other_access_reaches_its_places(
    fn: Callable[..., None], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = (_numbers(5, 4), _numbers(5, 24, seed=1), torch.zeros(5, 4))
    bound = _assert_runs_as_eager(
        fn,
        (*args, torch.zeros(5, 24), torch.tensor([2, 0, 3, 1])),
        tmp_path,
        monkeypatch,
        reduction_loops=[2, 8],
    )
    assert _pins(bound) == [False, False]


def _branch_that_adds_in_the_other_arm(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, z: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        if x[0, 0] > 99:
            s[r, :] = x[r, :] * 2
        else:
            hl.atomic_add(z, [r], x[r, 0])
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _sum_in_an_arm(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, z: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        if x[0, 0] > 99:
            total = x[r, 0]
        else:
            total = x[r, :].sum(-1)
        z[r] = total
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _update_in_place(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, z: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        first = x[r, 0] + 0.0
        first += 1
        s[r, :] = x[r, :] * 2
        z[r] = first
        p[r, :] = first[:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _sum_beside_a_store(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, z: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        z[r] = x[r, :].sum(-1)
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _reduce_a_stack_that_a_loop_changed(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, z: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        first = x[r, 0]
        row = torch.stack([first, first + 1, first + 2, first + 3], dim=1)
        for _ in range(3):
            row = row + 1
        z[r] = row.sum(-1)
        p[r, :] = first[:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _move_to_places(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, z: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, z[:]] = s[r, 3 - z[:]] + x[r, :]
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _store_to_other_places_in_each_trip(
    x: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    p: torch.Tensor,
    z: torch.Tensor,
    q: torch.Tensor,
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :]
        for trip in range(2):
            q[r, z[trip, :]] = x[r, :] + trip
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _store_to_other_places_in_an_arm_of_each_trip(
    x: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    p: torch.Tensor,
    z: torch.Tensor,
    q: torch.Tensor,
    flag: bool = True,
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :]
        for trip in range(2):
            if flag:
                q[r, z[trip, :]] = x[r, :] + trip
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _store_along_the_other_dim(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, z: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        z[r, 0, :] = x[r, :]
        s[r, :] = z[r, :, 3]
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _store_a_row_that_overlaps_the_one_it_reads(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, z: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        z[r, 1, :] = z[r, 0, :] + x[r, :]
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _store_at_a_coordinate_that_the_row_changes(
    c: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    p: torch.Tensor,
    z: torch.Tensor,
    q: torch.Tensor,
) -> None:
    i = c[0, 0, 3]
    for r in hl.tile(s.size(0)):
        c[r, 0, :] = c[r, 0, :] - 1
        q[r, i, :] = s[r, :] + 1
        p[r, :] = s[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _store_over_its_own_coordinate(
    c: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    p: torch.Tensor,
    z: torch.Tensor,
    q: torch.Tensor,
) -> None:
    i = c[0, 2, 0]
    for r in hl.tile(s.size(0)):
        s[r, :] = s[r, :] + 1
        c[r, i, :] = z[r][:, None].expand(-1, c.size(2))
        p[r, :] = s[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _load_again_behind_a_store_to_the_coordinate(
    c: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    p: torch.Tensor,
    z: torch.Tensor,
    q: torch.Tensor,
) -> None:
    i = c[0, 0, 0]
    for r in hl.tile(s.size(0)):
        row = q[r, i, :]
        total = row.sum(-1)
        c[r, 0, 0] = z[r]
        s[r, :] = row - total[:, None]
        p[r, :] = total[:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _change_a_coordinate_of_another_statement(
    c: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    p: torch.Tensor,
    z: torch.Tensor,
    q: torch.Tensor,
) -> None:
    i = c[0, 0, 0]
    for r in hl.tile(s.size(0)):
        s[r, 0] = q[r, i, 1]
        c[r, 0, :] = c[r, 0, :] - 1
        p[r, :] = z[r][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _sum_that_a_loop_binds(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, z: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :]
        last, n = x[r, 0], x[0, 0] * 0
        while n < 2:
            last = x[r, :].sum(-1)
            n = n + 1
        z[r] = last
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _row_that_both_arms_compute(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, z: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        if x[0, 0] > 99:
            row = x[r, :] * 2
        else:
            row = x[r, :] + 1
        s[r, :] = row
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _sum_along_a_number_as_long_as_the_row(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, z: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :, None].expand(-1, -1, 4).sum(-1)
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


@pytest.mark.usefixtures("rows_that_no_tile_holds")
@pytest.mark.parametrize(
    ("fn", "shared"),
    [
        # The check still excludes loops that return a reduction.
        (_sum_that_a_loop_binds, False),
        (_update_in_place, False),
        (_reduce_a_stack_that_a_loop_changed, False),
        # The 4 in the text would have the same 2 lanes as the chunk of the row.
        (_sum_along_a_number_as_long_as_the_row, False),
        # A chunk would load what an earlier one has moved, or a later one not stored yet.
        (_move_to_places, False),
        (_store_along_the_other_dim, False),
        # ``z[r, 1, 1]`` is ``z[r, 0, 2]``, of the next chunk.
        (_store_a_row_that_overlaps_the_one_it_reads, False),
        # The second trip of one chunk would come ahead of the first trip of the next.
        (_store_to_other_places_in_each_trip, False),
        (_store_to_other_places_in_an_arm_of_each_trip, False),
        # Rolled, this does not compile.
        (_row_that_both_arms_compute, False),
        # ``x`` and ``s`` are two views of one tensor, a column apart: the first chunk of
        # the store would change what the second chunk of the sum loads.
        (_sum_beside_a_store, True),
    ],
)
def test_a_row_stays_whole_beside_another_one_if_its_loop_may_differ(
    fn: Callable[..., None],
    shared: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, s = _numbers(5, 4), torch.zeros(5, 4)
    if shared:
        both = _numbers(5, 5)
        x, s = both[:, 1:], both[:, :4]
    z = torch.zeros(5)
    if fn is _move_to_places:
        z = torch.tensor([2, 0, 3, 1])
    elif fn in (
        _store_to_other_places_in_each_trip,
        _store_to_other_places_in_an_arm_of_each_trip,
    ):
        z = torch.tensor([[2, 0, 3, 1], [1, 3, 0, 2]])
    elif fn is _store_along_the_other_dim:
        z = torch.zeros(5, 4, 4)
    elif fn is _store_a_row_that_overlaps_the_one_it_reads:
        z = torch.zeros(5, 5).unfold(1, 4, 1)
    rest = (_numbers(5, 24, seed=1), s, torch.zeros(5, 24), z)
    if z.ndim == 2:
        rest = (*rest, torch.zeros(5, 4))
    bound = _assert_runs_as_eager(
        fn, (x, *rest), tmp_path, monkeypatch, reduction_loops=[2, 8]
    )
    assert _pins(bound) == [True, False]


def _store_one_value_along_both_dims(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, q: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
        q[r, :, :] = x[r, 1][:, None, None].expand(-1, 4, 1)
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _swap_one_value_for_another(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, q: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
        old = (x[r, 1] * 0)[:, None].expand(-1, 4)
        new = (x[r, 1] + 9)[:, None].expand(-1, 4)
        hl.atomic_cas(q, [r, slice(None), 0], old, new)
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _mask_by_one_value(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, q: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        mask = (x[r, 1] > 0)[:, None].expand(-1, 4)
        s[r, :] = hl.load(x, [r, slice(None)], extra_mask=mask)
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
        hl.store(q, [r, slice(None), 0], x[r, :] + 9, extra_mask=mask)
        hl.atomic_add(q, [r, slice(None), 1], x[r, :] + 9, extra_mask=mask)
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _store_a_view_of_one_value(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, q: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
        one = x[r, 1][:, None].expand(-1, 4)
        q[r, :, :] = one[:, :, None].expand(-1, -1, 7)
        hl.atomic_add(q, [r, slice(None), slice(None)], one.reshape(-1, 4, 1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _store_one_value_in_another_shape(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, q: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
        q[r, :2, :2] = x[r, 1][:, None].expand(-1, 4).reshape(-1, 2, 2)
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _count_at_one_place(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, q: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        place = x[0, 0].abs().to(torch.int64).clamp(max=3).expand(4)
        s[r, :] = x[r, :] * 2
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
        hl.atomic_add(q, [r, place, 2], 1.0)
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _store_a_stack_along_both_dims(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, q: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
        a, b = x[r, 0][:, None], x[r, 1][:, None]
        q[r, :, :] = torch.stack([a, b, a + b, a - b], 1)
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


@pytest.mark.usefixtures("rows_that_no_tile_holds")
@pytest.mark.parametrize(
    ("fn", "pinned"),
    [
        (_store_one_value_along_both_dims, False),
        (_swap_one_value_for_another, False),
        (_mask_by_one_value, False),
        (_count_at_one_place, False),
        (_store_a_view_of_one_value, False),
        # Each chunk of 2 would store the same members of the stack.
        (_store_a_stack_along_both_dims, True),
        # The 2 x 2 would get the 2 lanes of a chunk.
        (_store_one_value_in_another_shape, True),
    ],
)
def test_a_row_rolls_beside_one_value_as_long_as_it(
    fn: Callable[..., None],
    pinned: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = (_numbers(5, 4), _numbers(5, 24, seed=1), torch.zeros(5, 4))
    bound = _assert_runs_as_eager(
        fn,
        (*args, torch.zeros(5, 24), torch.zeros(5, 4, 7)),
        tmp_path,
        monkeypatch,
        reduction_loops=[2, 8],
    )
    assert _pins(bound) == [pinned, False]


def _count_one_value_as_long_as_the_row(
    x: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    p: torch.Tensor,
    counts: torch.Tensor,
    label: torch.Tensor,
) -> None:
    for r in hl.grid(x.size(0)):
        s[r, :] = x[r, :] * 2
        counts[r, :] = hl.histogram(label[r].expand(4), 8)
        p[r, :] = x[r, 0].expand(y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _add_at_stacked_places(
    x: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    p: torch.Tensor,
    counts: torch.Tensor,
    label: torch.Tensor,
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        places = torch.stack([label[0], label[1], label[2], label[3]])
        hl.atomic_add(counts, [r, places], 1)
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


def _check_a_row_stays_whole_beside_a_count(
    fn: Callable[..., None], counted: int
) -> None:
    label = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
    shapes = ((5, 4), (5, 24), (5, 4), (5, 24))
    counts = torch.zeros(5, 8, dtype=torch.int32)
    args = (*map(torch.ones, shapes), counts, label)
    helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(*args)
    assert counts.max() == counted
    with cpu_render_target():
        bound = cpu_bind(helion.kernel(fn, static_shapes=True), args)
    pins = {slot.size_hint: slot.pinned for slot in bound.config_spec.reduction_loops}
    assert pins[4] and not pins[24]


@pytest.mark.usefixtures("rows_that_no_tile_holds")
@skipIfTileIR("hl.histogram does not lower on TileIR")
def test_a_row_stays_whole_beside_a_count_of_one_value_as_long_as_it() -> None:
    # Beside chunks of 2 the 4 in the text has 2 lanes, and the count is 2 for 4.
    _check_a_row_stays_whole_beside_a_count(_count_one_value_as_long_as_the_row, 4)


@pytest.mark.usefixtures("rows_that_no_tile_holds")
def test_a_row_stays_whole_beside_an_atomic_at_stacked_places() -> None:
    # Each of the two chunks would add at all four places.
    _check_a_row_stays_whole_beside_a_count(_add_at_stacked_places, 1)


def _sums_beside_a_wider_row(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    length = hl.specialize(b.size(1))
    for r in hl.tile(a.size(0)):
        o[r, :] = a[r, :, :].sum(-1)
        p[r, :] = b[r, 0][:, None].expand(-1, length)
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _sums_in_blocks_of_two(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0), block_size=2):
        o[r, :] = a[r, :, :].sum(-1)
        p[r, :] = b[r, 0][:, None].expand(-1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _sums_in_an_arm(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        if b[0, 0] > 0:
            o[r, :] = a[r, :, :].sum(-1)
        p[r, :] = b[r, 0][:, None].expand(-1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _sums_in_blocks_of_more_than_one(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        if r.block_size > 1:
            o[r, :] = a[r, :, :].sum(-1)
        else:
            o[r, :] = a[r, :, 0]
        p[r, :] = b[r, 0][:, None].expand(-1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _only_the_length_of_a_row(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        o[r, :] = o[r, :] + a[r, :, :].size(2)
        p[r, :] = b[r, 0][:, None].expand(-1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _product_of_two_rows(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        o[r, :] = (a[r, :, 0][:, :, None] * a[r, 0, :][:, None, :]).sum(-1)
        p[r, :] = b[r, 0][:, None].expand(-1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _sums_over_the_block(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        o[r, :] = a[r, :, :].sum(0).sum(-1)[None, :].expand(r.block_size, -1)
        p[r, :] = b[r, 0][:, None].expand(-1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _sums_in_a_loop(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        row = a[r, :, :]
        for _ in range(2):
            o[r, :] = o[r, :] + row.sum(-1)
        p[r, :] = b[r, 0][:, None].expand(-1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _hand_a_sum_to_a_branch(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        row = a[r, :, :].sum(-1)
        if b[0, 0] > 0:
            o[r, :] = row
        else:
            o[r, :] = -row
        p[r, :] = b[r, 0][:, None].expand(-1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _sums_beside_an_atomic(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        o[r, :] = a[r, :, :].sum(-1)
        hl.atomic_add(p, [r, slice(None)], b[r, 0][:, None].expand(-1, b.size(1)))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _sums_in_a_loop_downwards(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        for _ in range(2, 0, -1):
            o[r, :] = o[r, :] + a[r, :, :].sum(-1)
        p[r, :] = b[r, 0][:, None].expand(-1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _sums_in_a_loop_without_a_trip(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        for _ in range(0, 2, -1):
            o[r, :] = a[r, :, :].sum(-1)
        o[r, :] = o[r, :] + 1
        p[r, :] = b[r, 0][:, None].expand(-1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _store_a_constant(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        o[r, :] = o[r, :] + 1
        a[r, :, :] = 1.0
        p[r, :] = b[r, 0][:, None].expand(-1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _sums_in_blocks_of_a_helper(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    rows = hl.register_tunable("rows", PowerOfTwoFragment(2, 8))
    for r in hl.tile(a.size(0), block_size=helion.next_power_of_2(rows)):
        o[r, :] = a[r, :, :].sum(-1)
        p[r, :] = b[r, 0][:, None].expand(-1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _sums_of_a_few_columns(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    columns = hl.register_tunable("columns", PowerOfTwoFragment(2, 8))
    for r in hl.tile(a.size(0)):
        o[r, :] = a[r, :, :columns].sum(-1)
        p[r, :] = b[r, 0][:, None].expand(-1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _length_of_a_row_in_a_loop(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        for _ in range(2):
            o[r, :] = o[r, :] + a[r, :, :].size(2)
        p[r, :] = b[r, 0][:, None].expand(-1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _product_with_the_wider_row(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        o[r, :] = (a[r, 0, :][:, None, :] * o[r, :, None]).sum(-1)
        p[r, :] = b[r, 0][:, None].expand(-1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _store_a_product(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        a[r, :, :] = o[r, :][:, :, None] * hl.arange(a.size(2))[None, None, :]
        p[r, :] = b[r, 0][:, None].expand(-1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _expand_along_the_wider_row(
    a: torch.Tensor, b: torch.Tensor, o: torch.Tensor, p: torch.Tensor, s: torch.Tensor
) -> None:
    for r in hl.tile(a.size(0)):
        a[r, :, :] = o[r, :, None].expand(-1, -1, b.size(1))
    for r in hl.tile(b.size(0)):
        s[r, :] = b[r, :] * 2


def _bind_with_a_row_of(
    fn: Callable[..., None], rows: int, columns: int, **settings: object
) -> BoundKernel[object]:
    """``fn`` with ``a`` of 8 x ``rows`` x ``columns`` beside a row that is twice as long."""
    shapes = (
        (8, rows, columns),
        (8, rows * 2),
        (8, rows),
        (8, rows * 2),
        (8, rows * 2),
    )
    with cpu_render_target():
        return cpu_bind(
            helion.kernel(fn, **settings),
            tuple(map(torch.empty, shapes)),
        )


# A tile has at most 2**20 elements.  Each kernel is another way for one to be in the code,
# or not to be there, and the sizes are those where the answer changes.
@pytest.mark.parametrize(
    ("fn", "rows", "columns", "pinned"),
    [
        (_sums_beside_a_wider_row, 512, 2048, True),
        (_sums_beside_a_wider_row, 512, 2049, False),
        (_sums_in_blocks_of_two, 512, 1000, True),
        (_sums_in_blocks_of_two, 512, 1025, False),
        (_sums_in_an_arm, 512, 4096, False),
        # In blocks of 1 the code has no sum.
        (_sums_in_blocks_of_more_than_one, 512, 4096, True),
        (_only_the_length_of_a_row, 512, 4096, True),
        (_product_of_two_rows, 512, 2048, True),
        (_product_of_two_rows, 512, 4096, False),
        (_sums_over_the_block, 512, 2048, True),
        (_sums_in_a_loop, 512, 4096, False),
        (_sums_beside_an_atomic, 512, 4096, False),
        (_hand_a_sum_to_a_branch, 512, 4096, False),
        (_sums_in_a_loop_downwards, 512, 4096, False),
        # Any size of two or more, which the config gives with the tunable.
        (_sums_in_blocks_of_a_helper, 512, 2048, True),
        (_sums_in_blocks_of_a_helper, 512, 2049, False),
        (_sums_of_a_few_columns, 512, 4096, True),
        (_length_of_a_row_in_a_loop, 512, 4096, True),
        # Triton does not compile such a loop with ``static_ranges=[True]``.
        (_sums_in_a_loop_without_a_trip, 512, 4096, True),
        # A store has an address for each element, also where all get one value.
        (_store_a_constant, 512, 2048, True),
        (_store_a_constant, 512, 2049, False),
        # The literal 4096 is the wider row, which can have a chunk.
        (_expand_along_the_wider_row, 2048, 4096, True),
        # ``epilogue_subtile=4`` stores it in four pieces.
        (_store_a_product, 512, 8192, True),
        (_store_a_product, 512, 8193, False),
    ],
)
def test_two_rows_roll_if_no_tile_holds_them(
    fn: Callable[..., None], rows: int, columns: int, pinned: bool
) -> None:
    bound = _bind_with_a_row_of(fn, rows, columns, static_shapes=True)
    spec = bound.config_spec
    sizes = [loop.size_hint for loop in spec.reduction_loops]
    assert sizes == [rows, rows * 2]
    assert _pins(bound) == [pinned, False]
    config = helion.Config(
        block_sizes=[1] * len(spec.block_sizes), reduction_loops=[8, None]
    )
    loops = spec.normalized_config(config).reduction_loops
    assert loops == [None if pinned else 8, None]
    # The key of a launch says which tensors overlap only where both rows roll.
    assert bool(bound.env.runtime_input_specializations) == (not pinned)
    with cpu_render_target():
        bound.to_code(config)


@pytest.mark.parametrize("rows", [512, 2**18])
def test_a_row_in_chunks_makes_room_for_a_whole_one(rows: int) -> None:
    # A tile of 512 x 2**20 is too large, and one of 2**18 x 8 as well.  But the wider row
    # can go by chunks of two.
    kernel = helion.kernel(_product_with_the_wider_row, static_shapes=True)
    shapes = ((8, 1, 2**20), (8, rows * 2), (8, rows), (8, rows * 2), (8, rows * 2))
    with cpu_render_target():
        bound = cpu_bind(kernel, tuple(map(torch.empty, shapes)))
    sizes = [loop.size_hint for loop in bound.config_spec.reduction_loops]
    assert sizes == [2**20, rows * 2]
    assert _pins(bound) == [False, True]


def test_two_rows_stay_as_they_were_without_a_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(TritonBackend, "max_tensor_numel", None)
    fn = _sums_beside_a_wider_row
    bound = _bind_with_a_row_of(fn, 512, 4096, static_shapes=True)
    assert _pins(bound) == [True, False]


def test_two_rows_stay_as_they_were_with_dynamic_shapes() -> None:
    # The same binding serves a call with 8 columns, where the row fits in a tile.
    fn = _sums_beside_a_wider_row
    bound = _bind_with_a_row_of(fn, 512, 4096, static_shapes=False)
    assert _pins(bound) == [True, False]
    assert not bound.env.runtime_input_specializations


def test_a_row_in_chunks_has_no_pieces(capfd: pytest.CaptureFixture[str]) -> None:
    fn = _sums_beside_a_wider_row
    bound = _bind_with_a_row_of(fn, 512, 4096, static_shapes=True)
    config = {"block_sizes": [1, 1], "reduction_loops": [8, None]}
    with cpu_render_target():
        code = bound.to_code(helion.Config.from_dict(config))
        capfd.readouterr()
        pieces = helion.Config.from_dict({**config, "epilogue_subtile": 2})
        assert bound.to_code(pieces) == code
    assert "ConfigRequestDropped" in capfd.readouterr().err


def test_an_export_refuses_a_row_that_rolls_beside_another_one() -> None:
    # It asks no call whether two tensors overlap.  In chunks, a call with ``buf[:, :512]``
    # and ``buf[:, 1:]`` would read what an earlier chunk has stored.
    fn = _sums_beside_a_wider_row
    bound = _bind_with_a_row_of(fn, 512, 4096, static_shapes=True)
    config = helion.Config(block_sizes=[1, 1], reduction_loops=[8, None])
    whole = helion.Config(block_sizes=[1, 1], reduction_loops=[None, 8])
    with cpu_render_target():
        bound.to_code(config)
        with bound.env.without_per_call_facts():
            bound.to_code(whole)
            with pytest.raises(
                helion.exc.BackendUnsupported, match="beside a wider one"
            ):
                bound.to_code(config)


def _normalize_beside_a_wider_row(
    src: torch.Tensor,
    y: torch.Tensor,
    dst: torch.Tensor,
    p: torch.Tensor,
    s: torch.Tensor,
) -> None:
    for r in hl.tile(src.size(0)):
        row = src[r, :] - src[r, :].amax(-1, keepdim=True)
        dst[r, :] = row / src[r, :].sum(-1, keepdim=True)
        p[r, :] = y[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        s[r, :] = y[r, :] * 2


@pytest.mark.usefixtures("rows_that_no_tile_holds")
def test_a_row_stays_whole_where_a_graph_may_pass_overlapping_inputs() -> None:
    # Inductor binds the kernel to example tensors, each with memory of its own.
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(_normalize_beside_a_wider_row, static_shapes=True),
            tuple(torch.zeros(5, length) for length in (4, 24, 4, 24, 24)),
        )
        assert _pins(bound) == [False, False]
        assert bound.config_spec.reduction_fusion_available
        _record_view_aliases(bound, [("dst", "src")])
    assert _pins(bound) == [True, False]
    # The two reductions that it could fuse have no loops any more.
    assert not bound.config_spec.reduction_fusion_available


@pytest.mark.usefixtures("rows_that_no_tile_holds")
@pytest.mark.parametrize(
    ("fn", "pinned"),
    [
        # Each chunk loads ``i`` again: the second one would store to another row.
        (_store_at_a_coordinate_that_the_row_changes, True),
        (_store_over_its_own_coordinate, True),
        # The loop behind the store loads ``q[r, i, :]`` once more.
        (_load_again_behind_a_store_to_the_coordinate, True),
        (_change_a_coordinate_of_another_statement, False),
    ],
)
def test_a_row_stays_whole_if_its_loop_loads_a_coordinate_that_changes(
    fn: Callable[..., None],
    pinned: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    c = torch.full((1, 3, 4), 2)
    args = (c, _numbers(1, 24), _numbers(1, 4, seed=1), torch.zeros(1, 24))
    bound = _assert_runs_as_eager(
        fn,
        (*args, torch.ones(1, dtype=torch.int64), _numbers(1, 3, 4, seed=2)),
        tmp_path,
        monkeypatch,
        reduction_loops=[2, 8],
    )
    assert _pins(bound) == [pinned, False]


def _add_along_a_row_that_overlaps_itself(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor, z: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        z[r, 1, :] = z[r, 0, :] + y[r, :]


@pytest.mark.usefixtures("rows_that_no_tile_holds")
def test_a_wider_row_stays_whole_if_its_loop_may_compute_something_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A chunk would read what the one before it has stored.
    args = (_numbers(5, 4), _numbers(5, 24, seed=1), torch.zeros(5, 4))
    bound = _assert_runs_as_eager(
        _add_along_a_row_that_overlaps_itself,
        (*args, torch.zeros(5, 24), torch.zeros(5, 25).unfold(1, 24, 1)),
        tmp_path,
        monkeypatch,
        reduction_loops=[2, 8],
    )
    assert _pins(bound) == [False, True]


def _swap_the_sizes(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        tile = x[r, :, :]
        s[r, :, :] = tile.view(tile.size(0), tile.size(2), tile.size(1)) * 2
        p[r, :] = x[r, 0, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


@pytest.mark.usefixtures("rows_that_no_tile_holds")
def test_a_row_that_a_view_regroups_stays_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A chunk of 2 of the 4 rows of ``x`` is no chunk of the 4 columns of ``s``.
    args = (_numbers(5, 4, 8), _numbers(5, 24), torch.zeros(5, 8, 4))
    bound = _assert_runs_as_eager(
        _swap_the_sizes,
        (*args, torch.zeros(5, 24)),
        tmp_path,
        monkeypatch,
        reduction_loops=[2, 8],
    )
    assert _pins(bound) == [True, False]


def _sum_beside_a_branch_that_adds(
    x: torch.Tensor,
    y: torch.Tensor,
    out: torch.Tensor,
    p: torch.Tensor,
    s: torch.Tensor,
    z: torch.Tensor,
) -> None:
    for r in hl.tile(x.size(0)):
        if x[0, 0, 0] < 99:
            out[r, :] = x[r, :, :].sum(-1)
        else:
            hl.atomic_add(z, [r], x[r, 0, 0])
        p[r, :] = y[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        s[r, :] = y[r, :] * 2


@pytest.mark.usefixtures("rows_that_no_tile_holds")
@pytest.mark.parametrize(
    "fn",
    [
        _branch_that_adds_in_the_other_arm,
        _sum_in_an_arm,
        _sum_beside_a_branch_that_adds,
    ],
)
def test_a_branch_completes_its_sweep_beside_another_row(
    fn: Callable[..., None], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Both predicates run the same code. The sum must see every chunk
    # and the scalar atomic must add just once per row.
    y = _numbers(5, 24, seed=1)
    rest = (y, torch.zeros(5, 4), torch.zeros_like(y))
    if fn is _sum_beside_a_branch_that_adds:
        x = _numbers(5, 4, 16)
        rest = (*rest, torch.zeros_like(y))
    else:
        x = _numbers(5, 4)
    x = x.abs() + 1
    z = torch.zeros(5)
    bound = _assert_runs_as_eager(
        fn,
        (x, *rest, z),
        tmp_path,
        monkeypatch,
        other_args=(x + 100, *rest, z),
        reduction_loops=[2, 8],
    )
    assert _pins(bound) == [False, False]


@pytest.mark.usefixtures("rows_that_no_tile_holds")
def test_a_branch_keeps_overlapping_chunks_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Even with a sweep inside the branch, its first store must not
    # change what the second chunk loads.
    buf = _numbers(5, 5) + 120
    args = (buf[:, :4], _numbers(5, 24), buf[:, 1:], torch.zeros(5, 24), torch.zeros(5))
    bound = _assert_runs_as_eager(
        _branch_that_adds_in_the_other_arm,
        args,
        tmp_path,
        monkeypatch,
        reduction_loops=[2, 8],
    )
    assert _pins(bound) == [True, False]


def _sum_beside_an_update_in_place(
    x: torch.Tensor,
    y: torch.Tensor,
    out: torch.Tensor,
    p: torch.Tensor,
    s: torch.Tensor,
    z: torch.Tensor,
) -> None:
    for r in hl.tile(x.size(0)):
        first = y[r, 1] + 0.0
        first += 1
        z[r] = first
        out[r, :] = x[r, :, :].sum(-1)
        p[r, :] = y[r, 0][:, None].expand(-1, y.size(1))
    for r in hl.tile(y.size(0)):
        s[r, :] = y[r, :] * 2


@pytest.mark.parametrize(
    ("fn", "pinned"),
    [(_sum_beside_a_branch_that_adds, False), (_sum_beside_an_update_in_place, True)],
)
def test_a_large_row_beside_a_branch_or_an_update(
    fn: Callable[..., None], pinned: bool
) -> None:
    # KNOWN_GAPS.md, narrower-row-stays-whole-in-tiles-that-are-too-large
    shapes = ((8, 512, 4096), (8, 1024), (8, 512), (8, 1024), (8, 1024), (8,))
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(fn, static_shapes=True),
            tuple(torch.empty(shape) for shape in shapes),
        )
        config = helion.Config(block_sizes=[1, 1], reduction_loops=[8, 8])
        loops = bound.config_spec.normalized_config(config).reduction_loops
        assert loops == [None if pinned else 8, 8]
        if not pinned:
            bound.to_code(config)


def _store_beside_stacked_tensors(
    x: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    p: torch.Tensor,
    pointers: torch.Tensor,
) -> None:
    for r in hl.tile(x.size(0)):
        stacked = hl.stacktensor_like(x, pointers[:])
        s[r, :] = x[r, :] + stacked[r, :].sum(0)
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))
    # (Nobody knows what the pointers reach, so the second loop has to wait.)
    hl.barrier()
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2


@pytest.mark.usefixtures("rows_that_no_tile_holds")
def test_a_row_of_stacked_tensors_stays_whole_beside_another_one() -> None:
    args = (torch.empty(5, 4), torch.empty(5, 24), torch.empty(5, 4))
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(_store_beside_stacked_tensors, static_shapes=True),
            (*args, torch.empty(5, 24), torch.zeros(3, dtype=torch.uint64)),
        )
    pins = {slot.size_hint: slot.pinned for slot in bound.config_spec.reduction_loops}
    assert pins[4] and not pins[24]


def _double_another_row(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        value = x[r, 0][:, None].expand(-1, x.size(1))
        hl.store(p, [r, slice(None)], value, extra_mask=x[r, :] > 0)
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] - y[r, :].sum(-1, keepdim=True)


def test_a_plain_loop_over_another_row_still_rolls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = (_numbers(5, 4), _numbers(5, 24), torch.zeros(1), torch.zeros(5, 4))
    bound = _assert_runs_as_eager(
        _double_another_row, args, tmp_path, monkeypatch, reduction_loops=[2, 8]
    )
    slots = bound.config_spec.reduction_loops
    assert [slot.pinned for slot in slots] == [True, False]


def _square_beside_a_wider_row(
    y: torch.Tensor, x: torch.Tensor, s: torch.Tensor, p: torch.Tensor, q: torch.Tensor
) -> None:
    for r in hl.tile(y.size(0)):
        y[r, :] = y[r, :] * 2
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        q[r, :, :] = x[r, 0][:, None, None].expand(-1, x.size(1), x.size(1))
        p[r, :] = x[r, 0][:, None].expand(-1, y.size(1))


@pytest.mark.usefixtures("rows_that_no_tile_holds")
def test_a_row_that_no_loop_can_run_stays_whole_beside_a_wider_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = (_numbers(5, 24), _numbers(5, 4, seed=1), torch.zeros(5, 4))
    bound = _assert_runs_as_eager(
        _square_beside_a_wider_row,
        (*args, torch.zeros(5, 24), torch.zeros(5, 4, 4)),
        tmp_path,
        monkeypatch,
        reduction_loops=[8, 2],
    )
    assert _pins(bound) == [False, True]


def _fill_a_square(x: torch.Tensor, s: torch.Tensor, q: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        q[r, :, :] = x[r, 0][:, None, None].expand(-1, x.size(1), x.size(1))


def test_a_square_along_the_dim_keeps_it_persistent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One loop would walk both dims together and write the square's diagonal.
    args = (_numbers(5, 16), torch.zeros(5, 16), torch.zeros(5, 16, 16))
    bound = _assert_runs_as_eager(
        _fill_a_square, args, tmp_path, monkeypatch, reduction_loops=[8]
    )
    assert [slot.pinned for slot in bound.config_spec.reduction_loops] == [True]


def _store_of_literal_length(x: torch.Tensor, s: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        p[r, :] = x[r, 0][:, None].expand(-1, 16)


def test_a_literal_length_beside_a_symbolic_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Triton's tile of the value has 16 elements in the store's loop as well, which
    # is no chunk of 8.
    args = (_numbers(5, 16), torch.zeros(5, 16), torch.zeros(5, 16))
    bound = _assert_runs_as_eager(
        _store_of_literal_length,
        args,
        tmp_path,
        monkeypatch,
        static_shapes=False,
        reduction_loops=[8],
    )
    assert [slot.pinned for slot in bound.config_spec.reduction_loops] == [True]


def _store_alone(x: torch.Tensor, s: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        p[r, :] = x[r, 0][:, None].expand(-1, x.size(1))


@pytest.mark.parametrize(
    ("fn", "loops", "accesses"),
    [
        (_store_alone, 0, 2),
        # Two loads and two stores, and one of each in the row's loop.
        (_store, 1, 6),
    ],
)
def test_a_store_along_the_row_takes_no_config_entry(
    fn: Callable[..., None], loops: int, accesses: int
) -> None:
    row = torch.zeros(5, 20)
    with cpu_render_target():
        spec = cpu_bind(
            helion.kernel(fn, static_shapes=True), (row, row.clone(), row.clone())
        ).config_spec
    assert len(spec.reduction_loops) == loops
    assert spec.indexing.length == accesses
