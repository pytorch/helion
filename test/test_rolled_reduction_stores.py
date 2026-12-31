"""Stores and atomics along a rolled dim of values that do not have the dim.

``p[r, :] = v.expand(-1, 24)`` is no use of the row's dim: a kernel that does
nothing else along the row gets no ``reduction_loops`` slot for it.  Beside a use
that rolls, it gets a loop of its own.  Without one it covered the first chunk of the
row only.  Where it is not known that a loop can run it, the dim keeps its slot, pinned
persistent, so that saved configs load.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.triton_codegen import interpret_triton_selection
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


def _numbers(*shape: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-8, 9, shape, generator=generator).to(torch.float32)


def _assert_runs_as_eager(
    fn: Callable[..., None],
    args: tuple[object, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    static_shapes: bool = True,
    **config: object,
) -> BoundKernel[object]:
    """Run the code of ``fn`` for its default config with ``config`` on the CPU."""

    def copies() -> tuple[object, ...]:
        return tuple(
            arg.clone() if isinstance(arg, torch.Tensor) else arg for arg in args
        )

    expected, actual = copies(), copies()
    helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(*expected)
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(fn, static_shapes=static_shapes, autotune_effort="none"),
            copies(),
        )
        values = {**bound.config_spec.default_config().config, **config}
        code = bound.to_code(helion.Config.from_dict(values))
    interpret_triton_selection(code, actual, tmp_path / "kernel.py", monkeypatch)
    for got, want in zip(actual, expected, strict=True):
        if isinstance(got, torch.Tensor):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
    return bound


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
