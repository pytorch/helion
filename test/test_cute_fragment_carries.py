"""How a loop of a computed fragment writes its values back (``assign_carries``).

The rendered kernels run on the CPU, a phase at a time and its elements in order: a
value that is written over an element which another element still reads comes out
wrong there."""

from __future__ import annotations

import ast
import re

import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_fragment_simulator import simulate_independent_fragment
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def merged(part: torch.Tensor, score: torch.Tensor, out: torch.Tensor):
    """Weighted parts: each value reads its own elements and other carries."""
    batch, splits, rows, columns = part.shape
    for b in hl.grid(batch):
        n = hl.arange(rows)
        top = score[b, 0, n]
        total = hl.zeros([rows], dtype=torch.float32)
        acc = hl.zeros([rows, columns], dtype=torch.float32)
        for s in range(splits):
            new = torch.maximum(top, score[b, s, n])
            old, weight = top / new, score[b, s, n] / new
            acc = acc * old[:, None] + part[b, s, n, :] * weight[:, None]
            total = total * old + weight
            top = new
        until = torch.where(n[:, None] >= n[None, :], 1.0, 0.0)
        out[b, :, :] = hl.dot(until, acc / total[:, None]) + top[:, None]


def merged_reference(part, score):
    weights = score / score.sum(1, keepdim=True)
    value = (part * weights[..., None]).sum(1)
    return value.cumsum(1) + score.amax(1)[..., None]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def exchanged(x: torch.Tensor, y: torch.Tensor, steps: hl.constexpr, out: torch.Tensor):
    """Two carries that read each other."""
    for b in hl.grid(x.size(0)):
        n = hl.arange(8)
        first, second = x[b, n, :], y[b, n, :]
        for _ in range(steps):
            first, second = second * 0.5, first + second
        out[b, :, :] = first - second


def exchanged_reference(x, y, steps):
    for _ in range(steps):
        x, y = y * 0.5, x + y
    return x - y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def turned(x: torch.Tensor, steps: hl.constexpr, out: torch.Tensor):
    """Other elements of the carry itself: its rows as columns."""
    for b in hl.grid(x.size(0)):
        n = hl.arange(8)
        value = x[b, n, :]
        for _ in range(steps):
            value = value.transpose(0, 1) * 0.5 + x[b, n, :]
        out[b, :, :] = value


def turned_reference(x, steps):
    value = x
    for _ in range(steps):
        value = value.transpose(1, 2) * 0.5 + x
    return value


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def ring(x: torch.Tensor, y: torch.Tensor, steps: hl.constexpr, out: torch.Tensor):
    """Three carries that read each other."""
    for b in hl.grid(x.size(0)):
        n = hl.arange(8)
        first, second, third = x[b, n, :], y[b, n, :], x[b, n, :] * y[b, n, :]
        for _ in range(steps):
            first, second, third = second + third, first - third, first + 2 * second
        out[b, :, :] = first - second * third


def ring_reference(x, y, steps):
    z = x * y
    for _ in range(steps):
        x, y, z = y + z, x - z, x + 2 * y
    return x - y * z


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def scaled(x: torch.Tensor, y: torch.Tensor, steps: hl.constexpr, out: torch.Tensor):
    """Two carries that read each other and a third, which reads neither."""
    for b in hl.grid(x.size(0)):
        n = hl.arange(8)
        scale, first, second = y[b, n, 0], x[b, n, :], y[b, n, :]
        for _ in range(steps):
            first, second = scale[:, None] * second, first + second
            scale = scale * 0.5
        out[b, :, :] = first - second


def scaled_reference(x, y, steps):
    scale = y[:, :, :1]
    for _ in range(steps):
        x, y, scale = scale * y, x + y, scale * 0.5
    return x - y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def running(x: torch.Tensor, steps: hl.constexpr, out: torch.Tensor):
    """A carry without axes."""
    for b in hl.grid(x.size(0)):
        n = hl.arange(8)
        value = hl.zeros([], dtype=torch.float32)
        for s in range(steps):
            value = value * 0.5 + x[b, s, 0]
        until = torch.where(n[:, None] >= n[None, :], 1.0, 0.0)
        out[b, :, :] = hl.dot(until, x[b, n, :]) + value


def running_reference(x, steps):
    value = torch.zeros(x.size(0))
    for s in range(steps):
        value = value * 0.5 + x[:, s, 0]
    return x.cumsum(1) + value[:, None, None]


def plus_first(value: torch.Tensor) -> torch.Tensor:
    return value + torch.select(value, 0, 0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def shifted(x: torch.Tensor, steps: hl.constexpr, out: torch.Tensor):
    """One element of the carry in every element of its new value."""
    for b in hl.grid(x.size(0)):
        value = x[b, :]
        for _ in range(steps):
            value = plus_first(value)
        out[b, :] = value


def shifted_reference(x, steps):
    for _ in range(steps):
        x = x + x[:, :1]
    return x


def rendered(kernel, args, config=None):
    with cpu_target():
        bound = cpu_bind(kernel, args)
        base = bound.config_spec.default_config()
        return bound.to_code(helion.Config.from_dict(base.config | (config or {})))


def copies(code: str) -> int:
    """The phases of the kernel's loop that move an array to another as it is."""
    (loop,) = (
        ast.unparse(node)
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For)
        and ast.unparse(node.target).startswith("fragment_tile")
    )
    return len(re.findall(r"\] = cutlass\.Float32\(fragment_buffer\w*\[", loop))


def test_a_sum_over_parts_is_written_in_place():
    generator = torch.Generator().manual_seed(0)
    part = torch.randn(2, 5, 8, 32, generator=generator)
    score = torch.rand(2, 5, 8, generator=generator) + 0.5
    out = torch.full((2, 8, 32), float("nan"))
    staged = {"cute_fragment_register_lanes": 0}
    code = rendered(merged, (part, score, out), staged)
    assert copies(code) == 0
    simulate_independent_fragment(code, {"part": part, "score": score}, {"out": out}, 2)
    torch.testing.assert_close(out, merged_reference(part, score))


@pytest.mark.parametrize("steps", [1, 4])
def test_carries_that_read_each_other(steps):
    generator = torch.Generator().manual_seed(1)
    x, y = (torch.randn(2, 8, 8, generator=generator) for _ in range(2))
    out = torch.full((2, 8, 8), float("nan"))
    code = rendered(exchanged, (x, y, steps, out))
    # One of the two waits for the other.
    assert copies(code) == 1
    simulate_independent_fragment(code, {"x": x, "y": y}, {"out": out}, 2)
    torch.testing.assert_close(out, exchanged_reference(x, y, steps))


@pytest.mark.parametrize(
    ("kernel", "reference"), [(ring, ring_reference), (scaled, scaled_reference)]
)
def test_only_carries_of_a_circle_are_stored_apart(kernel, reference):
    generator = torch.Generator().manual_seed(3)
    x, y = (torch.randn(2, 8, 8, generator=generator) for _ in range(2))
    out = torch.full((2, 8, 8), float("nan"))
    code = rendered(kernel, (x, y, 3, out))
    # Two of three carries that all read each other, one of a pair.
    assert copies(code) == (2 if kernel is ring else 1)
    simulate_independent_fragment(code, {"x": x, "y": y}, {"out": out}, 2)
    torch.testing.assert_close(out, reference(x, y, 3))


def test_a_carry_without_axes_is_written_in_place():
    x = torch.randn(2, 8, 8, generator=torch.Generator().manual_seed(5))
    out = torch.full((2, 8, 8), float("nan"))
    code = rendered(running, (x, 3, out))
    assert copies(code) == 0
    simulate_independent_fragment(code, {"x": x}, {"out": out}, 2)
    torch.testing.assert_close(out, running_reference(x, 3))


def test_a_carry_that_reads_one_element_of_itself():
    x = torch.randn(2, 32, generator=torch.Generator().manual_seed(4))
    out = torch.full((2, 32), float("nan"))
    code = rendered(shifted, (x, 3, out))
    simulate_independent_fragment(code, {"x": x}, {"out": out}, 2)
    torch.testing.assert_close(out, shifted_reference(x, 3))


@pytest.mark.parametrize("steps", [1, 3])
def test_a_carry_that_reads_other_elements_of_itself(steps):
    x = torch.randn(2, 8, 8, generator=torch.Generator().manual_seed(2))
    out = torch.full((2, 8, 8), float("nan"))
    code = rendered(turned, (x, steps, out))
    simulate_independent_fragment(code, {"x": x}, {"out": out}, 2)
    torch.testing.assert_close(out, turned_reference(x, steps))
