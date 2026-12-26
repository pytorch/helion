"""Kernels that move several slices of a row: they share the threads of the row, and the seeds say so."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute import CutePointwiseVecHeuristic
from helion._testing import DEVICE
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

ROWS, SLOTS = 200, 300


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _write(
    a: torch.Tensor, b: torch.Tensor, slots: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Each row goes to the slot that an index gives it."""
    first = a.size(1)
    for rows in hl.tile(a.size(0)):
        slot = slots[rows]
        hl.store(out, [slot, slice(0, first)], a[rows, :])
        hl.store(out, [slot, slice(first, first + b.size(1))], b[rows, :])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _join(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    first, second = a.size(1), a.size(1) + b.size(1)
    out = torch.empty([a.size(0), second + c.size(1)], dtype=a.dtype, device=a.device)
    for rows in hl.tile(a.size(0)):
        out[rows, :first] = a[rows, :] * 2
        out[rows, first:second] = b[rows, :] + 1
        out[rows, second:] = c[rows, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split(
    x: torch.Tensor, scale: torch.Tensor, like: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    first = like.size(1)
    left = torch.empty([x.size(0), first], dtype=x.dtype, device=x.device)
    right = torch.empty([x.size(0), x.size(1) - first], dtype=x.dtype, device=x.device)
    for rows in hl.tile(x.size(0)):
        factor = scale[rows][:, None]
        left[rows, :] = x[rows, :first] * factor
        right[rows, :] = x[rows, first:] * factor
    return left, right


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _outer(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Every pair of an element of ``a`` and one of ``b``."""
    out = torch.empty([a.size(0), a.size(1), b.size(1)], dtype=a.dtype, device=a.device)
    for rows in hl.tile(a.size(0)):
        out[rows, :, :] = a[rows, :][:, :, None] * b[rows, :][:, None, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _outer_apart(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The elements of ``out`` lie two apart."""
    for rows in hl.tile(a.size(0)):
        out[rows, :, :] = a[rows, :][:, :, None] * b[rows, :][:, None, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _planes(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """A join of planes: the heads of a row are a slice beside its two parts."""
    a, b = a[:, None, :].expand(-1, 16, -1), b[:, None, :].expand(-1, 16, -1)
    first = a.size(2)
    shape = [a.size(0), a.size(1), first + b.size(2)]
    out = torch.empty(shape, dtype=a.dtype, device=a.device)
    for rows in hl.tile(a.size(0)):
        out[rows, :, :first] = a[rows, :, :]
        out[rows, :, first:] = b[rows, :, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _spread(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The upper half of ``x``'s row goes to every plane, and ``y``'s row has a plane's
    elements: a store meets the two rows, and no value has both as dims."""
    half = x.size(1) // 2
    planes = x.new_zeros([y.size(1), x.size(0), half])
    twice = torch.empty_like(y)
    for rows in hl.tile(x.size(0)):
        halves = x[rows, :].reshape([rows, 2, half])  # pyrefly: ignore[no-matching-overload]
        _, last = hl.split(halves.permute(0, 2, 1))
        hl.store(planes, [slice(None), rows, slice(None)], last)
        twice[rows, :] = y[rows, :] * 2
    return planes, twice


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _placed(
    a: torch.Tensor, b: torch.Tensor, rows_at: torch.Tensor, columns_at: torch.Tensor
) -> torch.Tensor:
    """Every pair of an element of ``a`` and one of ``b``, stored where indices say."""
    out = a.new_zeros([512, 512])
    for rows in hl.tile(a.size(0)):
        product = a[rows, :][:, :, None] * b[rows, :][:, None, :]
        row, column = rows_at[rows, :][:, :, None], columns_at[rows, :][:, None, :]
        hl.store(out, [row, column], product)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _moved(x: torch.Tensor, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Indices place the planes: each access has one slice, and an index of another."""
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        planes = hl.load(x, [rows, source[:], slice(None)])
        hl.store(out, [rows, target[:], slice(None)], planes)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _window(x: torch.Tensor, start: int) -> torch.Tensor:
    stop = start + 64
    out = torch.empty([x.size(0), 64], dtype=x.dtype, device=x.device)
    for rows in hl.tile(x.size(0)):
        out[rows, :] = hl.load(x, [rows, slice(start, stop)]) * 2
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_window(x: torch.Tensor, start: int, scale: torch.Tensor) -> torch.Tensor:
    stop = start + 64
    out = torch.empty([x.size(0), 64], dtype=x.dtype, device=x.device)
    for rows in hl.tile(x.size(0)):
        out[rows, :] = hl.load(x, [rows, slice(start, stop)]) * scale[rows][:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_loops(
    x: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    whole, left, right = torch.empty_like(x), torch.empty_like(a), torch.empty_like(b)
    for rows in hl.tile(x.size(0)):
        whole[rows, :] = x[rows, :]
    for rows in hl.tile(a.size(0)):
        left[rows, :] = a[rows, :]
        right[rows, :] = b[rows, :]
    return whole, left, right


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _largest(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each of the eight elements that a row stores is read from all of it."""
    values = torch.empty([x.size(0), 8], dtype=x.dtype, device=x.device)
    places = torch.empty([x.size(0), 8], dtype=torch.int64, device=x.device)
    for rows in hl.tile(x.size(0)):
        value, place = torch.topk(x[rows, :], 8, dim=-1)
        values[rows, :] = value
        places[rows, :] = place
    return values, places


def _args(kernel: helion.Kernel, widths: tuple[int, int], device: str = "cpu") -> tuple:
    like = {"dtype": torch.bfloat16, "device": device}
    a, b = (torch.randn(ROWS, width, **like) for width in widths)
    if kernel is _write:
        slots = torch.randperm(SLOTS, device=device)[:ROWS]
        return a, b, slots, torch.zeros(SLOTS, sum(widths), **like)
    if kernel is _join:
        return a, b, torch.randn(ROWS, 128, **like)
    if kernel is _split:
        return torch.cat([a, b], -1), torch.randn(ROWS, **like), a
    if kernel is _largest:
        return (a,)
    if kernel is _outer_apart:
        return a, b, torch.zeros(ROWS, widths[0], 2 * widths[1], **like)[..., ::2]
    if kernel is _moved:
        order = torch.arange(widths[1])
        return torch.zeros(ROWS, *widths[::-1], **like), order, order.flip(0)
    if kernel is _placed:
        return a, b, *(torch.randint(512, (ROWS, width)) for width in widths)
    if kernel is _two_loops:
        return torch.randn(ROWS, 32, **like), a, b
    return a, b


def _launch(bound: BoundKernel, config: helion.Config) -> tuple[int, ...]:
    found = re.search(r"block=\(([\d, ]+)\)", bound.to_code(config))
    assert found is not None
    return tuple(int(extent) for extent in found.group(1).split(","))


def _seeds(bound: BoundKernel) -> list[helion.Config]:
    device_ir = bound.host_function.device_ir
    with bound.env, bound.host_function:
        return CutePointwiseVecHeuristic.get_seed_configs(bound.env, device_ir)


@pytest.mark.parametrize(
    ("widths", "rolled"), [((512, 64), True), ((64, 512), False), ((512, 768), True)]
)
def test_slices_with_one_thread_count_share_an_axis(
    widths: tuple[int, int], rolled: bool
) -> None:
    """The first slice is walked in chunks if it is wide, and the second one whole."""
    bound = cpu_bind(_write, _args(_write, widths))
    shared = helion.Config(block_sizes=[8], num_threads=[8, 16, 16])
    assert _launch(bound, shared) == (16, 8, 1)
    assert ("_REDUCTION_BLOCK_1" in bound.to_code(shared)) is rolled
    apart = helion.Config(block_sizes=[8], num_threads=[8, 16, 8])
    assert _launch(bound, apart) == (16, 8, 8)


def test_slices_that_meet_in_a_value_keep_their_axes() -> None:
    bound = cpu_bind(_outer, _args(_outer, (64, 32)))
    config = helion.Config(block_sizes=[2], num_threads=[2, 16, 16])
    assert _launch(bound, config) == (16, 16, 2)


def test_a_view_of_a_row_keeps_it_apart_from_a_rolled_slice() -> None:
    """On one axis the threads would store a diagonal of the planes."""
    bound = cpu_bind(_spread, _args(_spread, (256, 64)))
    config = helion.Config(
        block_sizes=[1], num_threads=[1, 8, 8, 1], reduction_loops=[16]
    )
    assert _launch(bound, config) == (8, 8, 1)


def test_a_loop_keeps_its_slices_off_an_axis_that_another_loop_widens() -> None:
    """The launch has the 32 threads of the first loop's rows.  Half of them would load
    and store past the rows of 16 elements."""
    bound = cpu_bind(_two_loops, _args(_two_loops, (48, 16)))
    config = helion.Config(
        block_sizes=[1, 1], num_threads=[1, 1, 32, 16, 16], reduction_loops=[None, 32]
    )
    assert _launch(bound, config) == (32, 16, 1)


def test_a_bound_that_the_kernel_computes_keeps_the_seeds() -> None:
    x, scale = torch.randn(ROWS, 256), torch.randn(ROWS)
    assert _seeds(cpu_bind(_window, (x, 8)))
    assert _seeds(cpu_bind(_scaled_window, (x, 8, scale)))


@pytest.mark.parametrize(
    "kernel",
    [_largest, _moved, _outer, _outer_apart, _placed, _planes],
    ids=lambda k: k.name,
)
def test_other_kernels_get_no_seeds_of_slices(kernel: helion.Kernel) -> None:
    """Their seeds leave the threads of every slice to the compiler."""
    seeds = _seeds(cpu_bind(kernel, _args(kernel, (256, 64))))
    assert seeds
    assert all(set(seed.config["num_threads"][1:]) == {0} for seed in seeds)


@pytest.mark.parametrize(
    ("kernel", "widths", "threads"),
    [
        (_write, (512, 64), [32, 16, 64]),
        (_split, (64, 512), [32, 16, 64]),
        (_join, (512, 768), [32, 16, 64]),
        (_join, (512, 24), [8, 4]),
    ],
)
def test_the_seeds_share_the_threads_of_a_row(
    kernel: helion.Kernel, widths: tuple[int, int], threads: list[int]
) -> None:
    bound = cpu_bind(kernel, _args(kernel, widths))
    seeds = _seeds(bound)
    launches = [_launch(bound, seed) for seed in seeds]
    assert [launch[0] for launch in launches] == threads
    for seed, (row, rows, rest) in zip(seeds, launches, strict=True):
        assert (rows, rest) == (seed.block_sizes[0], 1)
        assert 128 <= row * rows <= 256
        packets = seed.config["cute_vector_widths"]
        for width, packet in zip(widths, packets, strict=False):
            assert packet == min(8, width // row & -(width // row))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kernel", "widths"),
    [
        (_write, (512, 64)),
        (_write, (512, 768)),
        (_join, (64, 512)),
        (_join, (512, 768)),
        (_split, (512, 64)),
        (_split, (64, 512)),
    ],
)
def test_shared_threads_move_every_element(
    kernel: helion.Kernel, widths: tuple[int, int]
) -> None:
    args = _args(kernel, widths, str(DEVICE))
    bound = kernel.bind(args)
    if kernel is _write:
        want = [args[3].clone()]
        want[0][args[2]] = torch.cat(args[:2], -1)
    elif kernel is _join:
        want = [torch.cat([args[0] * 2, args[1] + 1, args[2]], -1)]
    else:
        want = [*(args[0] * args[1][:, None]).split(widths, -1)]
    for config in _seeds(bound):
        if kernel is _write:
            args[3].zero_()
        got = bound.compile_config(config)(*args)
        got = got if isinstance(got, tuple) else (got,)
        for tensor, expected in zip(got, want, strict=True):
            torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
