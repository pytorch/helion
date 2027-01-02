"""Costly values that many elements read are computed once (``producer_cache``)."""

from __future__ import annotations

import ast

import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_fragment_simulator import simulate_independent_fragment
import helion.language as hl

pytestmark = pytest.mark.cpu_only

KEY = "cute_fragment_producer_cache"


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def weighted(part: torch.Tensor, score: torch.Tensor, out: torch.Tensor):
    """A weight for each row, in a loop and behind it."""
    batch, splits, rows, columns = part.shape
    for b in hl.grid(batch):
        n = hl.arange(rows)
        acc = hl.zeros([rows, columns], dtype=torch.float32)
        for s in range(splits):
            acc = acc + part[b, s, n, :] * torch.tanh(score[b, s, n])[:, None]
        until = torch.where(n[:, None] >= n[None, :], 1.0, 0.0)
        last = torch.tanh(score[b, 0, n] * 0.5)
        out[b, :, :] = hl.dot(until, acc) * last[:, None]


def weighted_reference(part, score):
    acc = (part * score.tanh()[..., None]).sum(1)
    return acc.cumsum(1) * (score[:, 0] * 0.5).tanh()[..., None]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def paired(part: torch.Tensor, score: torch.Tensor, out: torch.Tensor):
    """A product that two sums read: storing it costs more than making it twice."""
    batch, splits, rows, columns = part.shape
    for b in hl.grid(batch):
        n = hl.arange(rows)
        acc = hl.zeros([rows], dtype=torch.float32)
        for s in range(splits):
            acc = acc + score[b, s, n]
        value = torch.tanh(part[b, 0, n, :] * acc[:, None])
        until = torch.where(n[:, None] >= n[None, :], 1.0, 0.0)
        out[b, :, :] = hl.dot(until, value) + value.sum(-1)[:, None]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def conditional(part: torch.Tensor, score: torch.Tensor, out: torch.Tensor):
    """A part of the kernel under a condition: nothing may wait for all threads there."""
    batch, splits, rows, columns = part.shape
    for b in hl.grid(batch):
        n = hl.arange(rows)
        acc = hl.zeros([rows, columns], dtype=torch.float32)
        for s in range(splits):
            if score[b, s, 0] > 0:
                acc = acc + part[b, s, n, :] * torch.tanh(score[b, s, n])[:, None]
        until = torch.where(n[:, None] >= n[None, :], 1.0, 0.0)
        out[b, :, :] = hl.dot(until, acc)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def two_sums(part: torch.Tensor, score: torch.Tensor, out: torch.Tensor):
    """A weight that two sums of a loop spread over the columns."""
    batch, splits, rows, columns = part.shape
    for b in hl.grid(batch):
        n = hl.arange(rows)
        first = hl.zeros([columns], dtype=torch.float32)
        second = hl.zeros([columns], dtype=torch.float32)
        for s in range(splits):
            weight = torch.tanh(score[b, s, n][:, None])
            value = part[b, s, n, :]
            first = first + (value * weight).sum(0)
            second = second + (value.abs() * weight).amax(0)
        out[b, :, :] = torch.cumsum(first - second, 0)[None, :]


def two_sums_reference(part, score):
    weight = score.tanh()[..., None]
    first = (part * weight).sum((1, 2))
    second = (part.abs() * weight).amax(2).sum(1)
    return (first - second).cumsum(-1)[:, None, :].expand(-1, part.size(2), -1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def two_carries(part: torch.Tensor, score: torch.Tensor, out: torch.Tensor):
    """A value that two carries of its own shape read."""
    batch, splits, rows, columns = part.shape
    for b in hl.grid(batch):
        n = hl.arange(rows)
        first = hl.zeros([rows, columns], dtype=torch.float32)
        second = hl.full([rows, columns], 1.0, dtype=torch.float32)
        for s in range(splits):
            value = torch.tanh(part[b, s, n, :])
            first, second = first + value, second * value
        until = torch.where(n[:, None] >= n[None, :], 1.0, 0.0)
        out[b, :, :] = hl.dot(until, first) + second


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def narrow(part: torch.Tensor, score: torch.Tensor, out: torch.Tensor):
    """A weight that four columns read: the width of their tile is no choice."""
    batch, splits, rows, columns = part.shape
    for b in hl.grid(batch):
        n = hl.arange(rows)
        for c in hl.tile(columns, block_size=4):
            value = part[b, 0, n, c] * torch.tanh(score[b, 0, n])[:, None]
            out[b, :, c] = torch.cumsum(value, 0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def counted(part: torch.Tensor, score: torch.Tensor, out: torch.Tensor):
    """A loop whose extent is a value of the kernel."""
    batch, splits, rows, columns = part.shape
    for b in hl.grid(batch):
        n = hl.arange(rows)
        state = torch.cumsum(score[b, 0, n], 0)
        bound = (score[b, 0, n] > -100.0).to(torch.int32).sum()
        for t in hl.tile(bound, block_size=4):
            state = torch.cumsum(state + torch.tanh(score[b, 1, t]).sum(), 0)
        out[b, :, :] = state[:, None]


def inputs():
    generator = torch.Generator().manual_seed(0)
    part = torch.randn(2, 3, 8, 32, generator=generator)
    score = torch.randn(2, 3, 8, generator=generator)
    return part, score, torch.full((2, 8, 32), float("nan"))


def walks(code: str) -> list[int]:
    """The elements of each phase that computes a ``tanh``."""
    return [
        ast.literal_eval(node.iter.args[1])
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For)
        and isinstance(node.iter, ast.Call)
        and ast.unparse(node.target).startswith("fragment_index")
        and "cute.math.tanh" in ast.unparse(node)
    ]


@pytest.mark.parametrize(
    ("kernel", "reference", "before", "after"),
    [
        (weighted, weighted_reference, [256, 256], [8, 8]),
        (two_sums, two_sums_reference, [32, 32], [8]),
    ],
)
def test_the_weight_of_a_row_is_computed_once(kernel, reference, before, after):
    part, score, out = inputs()
    with cpu_target():
        bound = cpu_bind(kernel, (part, score, out))
        spec = bound.config_spec
        assert spec.cute_fragment_producer_cache_root_ids
        base = spec.default_config().config | {"cute_fragment_register_lanes": 0}
        plain, shared = (
            bound.to_code(helion.Config.from_dict(base | {KEY: on}))
            for on in (False, True)
        )
    assert sorted(walks(plain)) == before
    assert sorted(walks(shared)) == after
    simulate_independent_fragment(
        shared, {"part": part, "score": score}, {"out": out}, 2
    )
    torch.testing.assert_close(out, reference(part, score))


@pytest.mark.parametrize("kernel", [paired, conditional, two_carries, narrow, counted])
def test_the_kernels_that_keep_their_values(kernel):
    with cpu_target():
        bound = cpu_bind(kernel, inputs())
        assert bound.config_spec.cute_fragment_thread_root_ids
        assert not bound.config_spec.cute_fragment_producer_cache_root_ids
