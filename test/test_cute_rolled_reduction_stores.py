"""CuTe: stores and atomics along a rolled dim of values that do not have the dim.

They get no loop of their own (``test_rolled_reduction_stores.py`` has the backends where
they do).  A plain store covers the row by the lanes of its threads.  For an atomic, or
a ``torch.stack`` along the row, the dim keeps its ``reduction_loops`` slot, pinned
persistent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_thread_model import execute_thread_program
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [
    pytest.mark.cpu_only,
    # The tests run the generated code, which HELION_INTERPRET=1 bypasses.
    skipIfRefEagerMark("requires compiler IR"),
]


def _store(x: torch.Tensor, s: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        p[r, :] = x[r, 0][:, None].expand(-1, x.size(1))


def _add_behind_another_store(
    x: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        p[r, :] = x[r, 0][:, None].expand(-1, x.size(1))
        value = x[r, 1][:, None].expand(-1, x.size(1))
        hl.atomic_add(s, [r, slice(None)], value)


def _add_a_remainder(x: torch.Tensor, s: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        value = torch.fmod(x[r, 0][:, None].expand(-1, x.size(1)) - 9, 3)
        hl.atomic_add(p, [r, slice(None)], value)


def _add_the_row_sum(x: torch.Tensor, s: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        value = x[r, :].sum(-1, keepdim=True).expand(-1, x.size(1))
        hl.atomic_add(p, [r, slice(None)], value)


def _store_beside_a_captured_sum(
    x: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        row = x[r, :]
        if x[0, 0] > 0:
            total = row.sum(-1)
        else:
            total = x[r, 0]
            p[r, :] = total[:, None].expand(-1, x.size(1))
        s[r, 0] = total


def _store_a_stack(x: torch.Tensor, s: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        p[r, :] = torch.stack([x[r, 3], x[r, 2], x[r, 1], x[r, 0]] * 4, dim=1)


def _store_the_mean_of_a_stack(
    x: torch.Tensor, s: torch.Tensor, p: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        members = torch.stack([x[r, 3], x[r, 2], x[r, 1], x[r, 0]] * 4, dim=1)
        p[r, :] = members.unsqueeze(1).mean(2).expand(-1, x.size(1))


def _sum_a_stack(x: torch.Tensor, s: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        members = torch.stack([x[r, 3], x[r, 2], x[r, 1], x[r, 0]] * 4, dim=1)
        p[r, 0] = members.unsqueeze(1).sum(2).squeeze(1)


@pytest.mark.parametrize(
    ("fn", "pinned"),
    [
        (_store, False),
        # One lane of each thread added, not all.
        (_add_behind_another_store, True),
        (_add_the_row_sum, True),
        (_add_a_remainder, True),
        # The store's lane loop would also repeat the other arm's sweep.
        (_store_beside_a_captured_sum, True),
        # Every column got the first member.
        (_store_a_stack, True),
        # Each trip added the same members.
        (_store_the_mean_of_a_stack, True),
        (_sum_a_stack, True),
    ],
)
def test_a_row_of_one_value_is_written_whole(
    fn: Callable[..., None], pinned: bool
) -> None:
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(-8, 9, (3, 16), generator=generator).to(torch.float32)
    expected, actual = (
        (x.clone(), torch.zeros(3, 16), torch.zeros(3, 16)) for _ in range(2)
    )
    helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(*expected)
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(
                fn, backend="cute", static_shapes=True, autotune_effort="none"
            ),
            actual,
        )
        values = {**bound.config_spec.default_config().config, "reduction_loops": [8]}
        code = bound.to_code(helion.Config.from_dict(values))
    assert [slot.pinned for slot in bound.config_spec.reduction_loops] == [pinned]
    execute_thread_program(code, actual)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def _store_a_stack_in_a_loop(x: torch.Tensor, s: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        s[r, :] = x[r, :] * 2
        value = torch.stack([x[r, 3], x[r, 2], x[r, 1], x[r, 0]] * 4, dim=1)
        for _step in hl.grid(2):
            p[r, :] = value


def test_a_stack_from_ahead_of_a_loop_keeps_the_dim_persistent() -> None:
    # CuTe lowers no stack that a loop reads yet, so there is no code to run.
    row = torch.zeros(3, 16)
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(
                _store_a_stack_in_a_loop,
                backend="cute",
                static_shapes=True,
                autotune_effort="none",
            ),
            (row, row.clone(), row.clone()),
        )
    assert [slot.pinned for slot in bound.config_spec.reduction_loops] == [True]


def _remainders(x: torch.Tensor, y: torch.Tensor, p: torch.Tensor) -> None:
    for i in hl.tile(x.size(0)):
        p[i] = torch.fmod(x[i], y[i])


def _run_remainders(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    args = (x, y, torch.zeros_like(x))
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(
                _remainders, backend="cute", static_shapes=True, autotune_effort="none"
            ),
            args,
        )
        code = bound.to_code(bound.config_spec.default_config())
    execute_thread_program(code, args)
    return args[2]


def test_the_thread_model_takes_remainders_as_the_device() -> None:
    inf, nan = float("inf"), float("nan")
    x = torch.tensor([-7.0, 7.0, -6.0, inf, -inf, 5.0, 5.0, nan])
    y = torch.tensor([3.0, -3.0, 3.0, 3.0, 3.0, inf, 0.0, 3.0])
    torch.testing.assert_close(
        _run_remainders(x, y), torch.fmod(x, y), rtol=0, atol=0, equal_nan=True
    )
    same_signs = torch.tensor([7, -7, -6, 6]), torch.tensor([3, -3, 3, -3])
    assert _run_remainders(*same_signs).tolist() == [1, -1, 0, 0]
    with pytest.raises(AssertionError, match="-7 % 3 of integers"):
        _run_remainders(torch.tensor([-7]), torch.tensor([3]))
