"""A lane reduction's split runs each store in the first pass that has its
inputs, unless a later pass needs a value the store would add to it."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def store_and_mean(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n, m = x.shape
    out = torch.empty_like(x)
    mean = torch.empty(m, dtype=torch.float32, device=x.device)
    for cols in hl.tile(m):
        acc = hl.zeros([cols], dtype=torch.float32)
        for rows in hl.tile(n):
            v = torch.exp(x[rows, cols].float())
            out[rows, cols] = v.to(x.dtype)
            acc = acc + v.sum(0)
        mean[cols] = acc / n
    return out, mean


@helion.kernel(backend="metal", static_shapes=True)
def centered(x: torch.Tensor) -> torch.Tensor:
    n, m = x.shape
    out = torch.empty_like(x)
    for cols in hl.tile(m):
        for rows in hl.tile(n):
            v = torch.exp(x[rows, cols].float())
            out[rows, cols] = (v - v.sum(0)[None, :]).to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def softmax_columns(x: torch.Tensor) -> torch.Tensor:
    n, m = x.shape
    out = torch.empty_like(x)
    for cols in hl.tile(m):
        for rows in hl.tile(n):
            v = x[rows, cols].float()
            e = torch.exp(v - v.amax(0)[None, :])
            out[rows, cols] = (e / e.sum(0)[None, :]).to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def softmax_and_exponentials(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n, m = x.shape
    out = torch.empty_like(x)
    exps = torch.empty_like(x)
    for cols in hl.tile(m):
        for rows in hl.tile(n):
            v = x[rows, cols].float()
            e = torch.exp(v - v.amax(0)[None, :])
            exps[rows, cols] = e.to(x.dtype)
            out[rows, cols] = (e / e.sum(0)[None, :]).to(x.dtype)
    return out, exps


@helion.kernel(backend="metal", static_shapes=True)
def chain_shared_with_a_later_store(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    n, m = x.shape
    exps = torch.empty_like(x)
    scaled = torch.empty_like(x)
    for cols in hl.tile(m):
        for rows in hl.tile(n):
            e = torch.exp(x[rows, cols].float())
            s = y[rows, cols].float().sum(0)
            exps[rows, cols] = e.to(x.dtype)
            scaled[rows, cols] = (e * s[None, :]).to(x.dtype)
    return exps, scaled


@helion.kernel(backend="metal", static_shapes=True)
def chain_shared_with_an_unread_cast(
    x: torch.Tensor, y: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    n, m = x.shape
    exps = torch.empty_like(x)
    scaled = torch.empty_like(x)
    for cols in hl.tile(m):
        for rows in hl.tile(n):
            e = torch.exp(x[rows, cols].float())
            s = y[rows, cols].float().sum(0)
            exps[rows, cols] = e.to(x.dtype)
            # w has one element: its index drops the cast, which nothing reads.
            index = e.to(torch.int32)
            scaled[rows, cols] = (hl.load(w, [index]) * s[None, :]).to(x.dtype)
    return exps, scaled


@helion.kernel(backend="metal", static_shapes=True)
def stores_that_wait_in_turn(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, m = x.shape
    first = torch.empty_like(x)
    second = torch.empty_like(x)
    third = torch.empty_like(x)
    for cols in hl.tile(m):
        for rows in hl.tile(n):
            u = torch.exp(x[rows, cols].float())
            v = torch.sqrt(y[rows, cols].float())
            r = z[rows, cols].float().sum(0)
            first[rows, cols] = u.to(x.dtype)
            second[rows, cols] = (u + v).to(x.dtype)
            third[rows, cols] = (v * r[None, :]).to(x.dtype)
    return first, second, third


# Threads on the columns, each walking its rows in a private lane loop.
_COLS = helion.Config(block_sizes=[32, 16], num_threads=[32, 1], num_warps=1)


def _x() -> torch.Tensor:
    return torch.empty(64, 96, dtype=torch.bfloat16)


def _body(msl: str) -> str:
    """The kernel's own code, without the helpers before it."""
    return msl[msl.index("kernel void") :]


def _passes(msl: str) -> list[str]:
    """Per lane loop, its code up to the next lane loop."""
    return _body(msl).split("for (int lane_")[1:]


def _passes_storing(msl: str, tensor: str) -> list[int]:
    return [index for index, code in enumerate(_passes(msl)) if f"{tensor}[" in code]


def test_store_beside_reduction_computes_its_value_once() -> None:
    msl = render_msl(store_and_mean, (_x(),), _COLS)
    assert _body(msl).count("exp(") == 1
    assert len(_passes(msl)) == 1
    assert "_lanes[" not in msl  # no lane array keeps loads for a later pass


def test_store_of_reduction_result_stays_in_a_later_pass() -> None:
    msl = render_msl(centered, (_x(),), _COLS)
    # The sum's pass, then the store's, which needs the sum.
    assert len(_passes(msl)) == 2
    assert _passes_storing(msl, "out") == [1]


def test_softmax_store_waits_for_both_folds() -> None:
    msl = render_msl(softmax_columns, (_x(),), _COLS)
    # max, sum of exp, store: the store reads both results.
    assert len(_passes(msl)) == 3
    assert _passes_storing(msl, "out") == [2]


def test_store_between_dependent_reductions_runs_in_the_middle_pass() -> None:
    msl = render_msl(softmax_and_exponentials, (_x(),), _COLS)
    # The exponentials need only the max: they are stored in the sum's pass,
    # which computes them anyway.
    assert len(_passes(msl)) == 3
    assert _passes_storing(msl, "exps") == [1]
    assert _passes_storing(msl, "out") == [2]


def test_store_sharing_its_chain_with_a_later_store_waits() -> None:
    msl = render_msl(chain_shared_with_a_later_store, (_x(), _x()), _COLS)
    # In the sum's pass the first store would compute exp a second time per
    # element, and keep x's loads for the store pass in a lane array.
    assert _body(msl).count("exp(") == 1
    assert _passes_storing(msl, "exps") == _passes_storing(msl, "scaled") == [1]
    assert "_lanes[" not in msl


def test_store_sharing_its_chain_with_an_unread_assignment_waits() -> None:
    args = (_x(), _x(), torch.empty(1, dtype=torch.bfloat16))
    msl = render_msl(chain_shared_with_an_unread_cast, args, _COLS)
    # The final pass runs the unread cast, and the exp it reads.
    assert _body(msl).count("exp(") == 1
    assert _passes_storing(msl, "exps") == [1]
    assert "_lanes[" not in msl


def test_a_store_that_waits_can_make_another_wait() -> None:
    msl = render_msl(stores_that_wait_in_turn, (_x(), _x(), _x()), _COLS)
    # third waits for the sum; second shares v with it, and first u with
    # second, so all three run in the final pass.
    assert _body(msl).count("exp(") == 1
    stored = [_passes_storing(msl, tensor) for tensor in ("first", "second", "third")]
    assert stored == [[1], [1], [1]]
    assert "_lanes[" not in msl
