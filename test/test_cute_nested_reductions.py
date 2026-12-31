"""Two reductions over whole slices of which one reduces the results of the other, and
reductions over two slices whose values have other readers too."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F

import helion
from helion._compiler.cute.lane_loops.owner_guards import _grouped_reduce
from helion._compiler.cute.lane_loops.owner_guards import block_dim_definitions
from helion._compiler.cute.reduce_call import runtime_lane_expr
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

# (The lane without a GPU leaves out the tests that are marked ``cuda`` too.)
pytestmark = [skipUnlessBackends(["cute"]), pytest.mark.cpu_only]

_kernel = helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")


@_kernel
def _sum_of_the_largest(x: torch.Tensor, out: torch.Tensor) -> None:
    for a in hl.tile(x.size(0)):
        out[a] = x[a, :, :].amax(-1).sum(-1)


@_kernel
def _softmax_of_row_sums(x: torch.Tensor, out: torch.Tensor) -> None:
    """The second reduction's own axis is stored."""
    for a in hl.tile(x.size(0)):
        out[a, :] = torch.softmax(x[a, :, :].sum(-1), -1)


@_kernel
def _sum_apart(x: torch.Tensor, out: torch.Tensor) -> None:
    """The two axes are no neighbors: one reduction over both cannot be flattened."""
    for b in hl.tile(x.size(1)):
        out[b] = x[:, b, :].sum((0, 2))


@_kernel
def _double_centered(x: torch.Tensor, out: torch.Tensor) -> None:
    """The mean of both axes beside that of each."""
    for a in hl.tile(x.size(0)):
        v = x[a, :, :]
        rows, columns = v.mean(-1, keepdim=True), v.mean(-2, keepdim=True)
        out[a, :, :] = v - rows - columns + v.mean((-1, -2), keepdim=True)


@_kernel
def _sum_of_each_tile(x: torch.Tensor, out: torch.Tensor) -> None:
    """Both axes are the tile's own, of which the last tiles are not full."""
    for a, b in hl.tile([x.size(0), x.size(1)], block_size=[16, 8]):
        out[a.id, b.id] = x[a, b].sum((0, 1))


@_kernel
def _group_norm(x: torch.Tensor, out: torch.Tensor) -> None:
    for a, b in hl.tile([x.size(0), x.size(1)]):
        v = x[a, b, :, :]
        centered = v - v.mean((-1, -2), keepdim=True)
        n = x.size(2) * x.size(3)
        variance = (centered * centered).sum(-1).sum(-1) / n
        out[a, b, :, :] = centered * torch.rsqrt(variance + 1e-5)[:, :, None, None]


@_kernel
def _group_norm_in_place(x: torch.Tensor) -> None:
    """The store writes what the load reads: its layout stays."""
    for a, b in hl.tile([x.size(0), x.size(1)]):
        v = x[a, b, :, :]
        x[a, b, :, :] = v - v.mean((-1, -2), keepdim=True)


@_kernel
def _by_the_largest(x: torch.Tensor, out: torch.Tensor) -> None:
    """A pointwise op reads the slices ahead of what the reduction finds in them."""
    for a in hl.tile(x.size(0)):
        v = x[a, :, :]
        out[a, :, :] = v / v.abs().amax((-1, -2), keepdim=True)


@_kernel
def _centered_beside_a_sum(
    x: torch.Tensor, y: torch.Tensor, total: torch.Tensor, out: torch.Tensor
) -> None:
    """The slices of ``y`` have one reader, and are flattened ahead of those of ``x``."""
    for a in hl.tile(x.size(0)):
        total[a] = y[a, :, :].sum((-1, -2))
        v = x[a, :, :]
        out[a, :, :] = v - v.mean((-1, -2), keepdim=True)


@_kernel
def _one_column_in_each(
    x: torch.Tensor, total: torch.Tensor, out: torch.Tensor
) -> None:
    """``out`` is wider than what is stored in it."""
    for a in hl.tile(x.size(0)):
        v = x[a, :, :]
        total[a] = v.sum((-1, -2))
        out[a, :, :] = v


@_kernel
def _sum_ahead_of_a_vote(
    x: torch.Tensor, total: torch.Tensor, found: torch.Tensor
) -> None:
    for a in hl.tile(x.size(0)):
        v = x[a, :, :]
        total[a] = v.sum((-1, -2))
        found[a] = (v > 6).any((-1, -2))


@_kernel
def _sum_behind_a_vote(
    x: torch.Tensor, total: torch.Tensor, found: torch.Tensor
) -> None:
    for a in hl.tile(x.size(0)):
        v = x[a, :, :]
        found[a] = (v > 6).any((-1, -2))
        total[a] = v.sum((-1, -2))


@_kernel
def _mean_of_means(x: torch.Tensor, out: torch.Tensor) -> None:
    for a in hl.tile(x.size(0)):
        out[a] = x[a, :, :].mean(-1).mean(-1)


_REFERENCES: dict[Kernel, Callable[[torch.Tensor], torch.Tensor]] = {
    _by_the_largest: lambda x: x / x.abs().amax((-1, -2), True),
    _mean_of_means: lambda x: x.mean(2).mean(1),
    _sum_of_the_largest: lambda x: x.amax(2).sum(1),
    _softmax_of_row_sums: lambda x: x.sum(2).softmax(-1),
    _sum_apart: lambda x: x.sum((0, 2)),
    _double_centered: lambda x: (
        x - x.mean(-1, True) - x.mean(-2, True) + x.mean((-1, -2), True)
    ),
}


def _with_threads(bound: BoundKernel, outer: int, inner: int) -> helion.Config:
    """A config with these threads for the reduction that reduces the other's results,
    and for the other."""
    spec = bound.config_spec
    ((first, second),) = spec.cute_nested_reductions
    counts = [0] * len(spec.num_threads)
    counts[spec.num_threads.block_id_to_index(first)] = outer
    counts[spec.num_threads.block_id_to_index(second)] = inner
    return spec.normalized_config(
        helion.Config.from_dict({"block_sizes": [1], "num_threads": counts})
    )


# Threads that hold a row each, some rows or all of them, beside one or several threads
# for the elements of a row: each has its own way from the one reduction to the other.
_SPLITS = [(64, 4), (8, 32), (1, 32), (64, 1)]


@pytest.mark.parametrize("rows", [37, 16])
@pytest.mark.parametrize(
    "kernel", [_sum_of_the_largest, _softmax_of_row_sums, _sum_apart]
)
def test_every_split_of_the_threads_compiles(kernel: Kernel, rows: int) -> None:
    """(16 rows on threads of their own are reduced in a warp, 37 in shared memory.)"""
    shape = (rows, 5, 33) if kernel is _sum_apart else (5, rows, 33)
    x = torch.empty(shape)
    bound = cpu_bind(kernel, (x, _REFERENCES[kernel](x)))
    for split in ((0, 0), *_SPLITS):
        assert "cute" in bound.to_code(_with_threads(bound, *split))


def test_long_rows_stay_whole() -> None:
    """The planner rolls a reduction of more elements than a loop's threads, but none of
    a pair, and a config that a search draws has no loop for them."""
    bound = cpu_bind(_sum_of_the_largest, (torch.empty(4, 512, 2048), torch.empty(4)))
    spec = bound.config_spec
    default = spec.default_config()
    assert spec.reduction_loops
    drawn = {"block_sizes": [1], "reduction_loops": [64] * len(spec.reduction_loops)}
    spec.normalize(drawn, _fix_invalid=True)
    for config in (default.config, drawn):
        assert not any(config.get("reduction_loops", ()))
    assert "cute" in bound.to_code(default)


def test_a_search_leaves_out_registers_that_hold_too_little() -> None:
    """A slice of 256 x 256 values is 64 for each of 1024 threads, times the tile's
    elements: 255 registers hold those of three."""
    bound = cpu_bind(_sum_of_the_largest, (torch.empty(8, 256, 256), torch.empty(8)))
    spec = bound.config_spec
    key = "cute_fragment_register_lanes"
    assert getattr(spec, f"{key}_root_ids")
    for tile, threads, held in ((1, 1024, True), (4, 1024, False), (1, 128, False)):
        raw = {"block_sizes": [tile], key: 8, "cute_fragment_threads": threads}
        drawn = dict(raw)
        spec.normalize(drawn, _fix_invalid=True)
        assert bool(drawn.get(key)) == held
        if not held:
            with pytest.raises(helion.exc.InvalidConfig, match="no registers"):
                spec.normalize(dict(raw))
    larger = cpu_bind(_sum_of_the_largest, (torch.empty(8, 1024, 512), torch.empty(8)))
    assert not getattr(larger.config_spec, f"{key}_root_ids")


def test_a_group_norm_is_a_row_of_its_flattened_slices() -> None:
    x = torch.empty(3, 5, 4, 32)
    bound = cpu_bind(_group_norm, (x, torch.empty_like(x)))
    spec = bound.config_spec
    assert spec.cute_nested_reductions == ()
    (reduction,) = spec.reduction_loops
    assert reduction.size_hint == 128
    code = bound.to_code(spec.default_config())
    assert "x.flatten(2, 3)" in code and "out.flatten(2, 3)" in code


@pytest.mark.parametrize(
    ("kernel", "others"),
    [
        (_by_the_largest, [(5, 12, 33)]),
        (_centered_beside_a_sum, [(5, 12, 33), (5,), (5, 12, 33)]),
        (_sum_ahead_of_a_vote, [(5,), (5,)]),
        (_sum_behind_a_vote, [(5,), (5,)]),
    ],
)
def test_nothing_is_left_of_a_reduction_that_is_flattened(
    kernel: Kernel, others: list[tuple[int, ...]]
) -> None:
    args = (torch.empty(5, 12, 33), *map(torch.empty, others))
    bound = cpu_bind(kernel, args)
    spec = bound.config_spec
    assert spec.cute_nested_reductions == ()
    (reduction,) = spec.reduction_loops
    assert reduction.size_hint == 12 * 33
    assert bound.to_code(spec.default_config())


def test_a_store_that_repeats_a_value_keeps_its_layout() -> None:
    args = (torch.empty(5, 12, 1), torch.empty(5), torch.empty(5, 12, 8))
    bound = cpu_bind(_one_column_in_each, args)
    code = bound.to_code(bound.config_spec.default_config())
    assert "out.flatten" not in code


def test_a_mean_of_means_is_no_mean_of_all_values() -> None:
    """The sum of all of them can overflow where each mean does not."""
    bound = cpu_bind(_mean_of_means, (torch.empty(5, 12, 33), torch.empty(5)))
    assert len(bound.config_spec.cute_nested_reductions) == 1


def test_a_tensor_that_is_loaded_and_stored_keeps_its_layout() -> None:
    bound = cpu_bind(_group_norm_in_place, (torch.empty(3, 5, 4, 32),))
    assert "flatten" not in bound.to_code(bound.config_spec.default_config())


@pytest.mark.parametrize(
    ("call", "block", "reduced"),
    [
        # Rows of the first axis: whole, a part of it, and not at all.
        ("shared(v, RUNTIME, 1, 64, 16)", (64, 4, 4), {0}),
        ("shared(v, RUNTIME, 1, 64, 16)", (128, 4, 2), {0}),
        ("shared(v, RUNTIME, 1, 64, 16)", (32, 4, 4), None),
        # The second axis between two others, and the first two together.
        ("shared(v, T0 + T1 * 32 + T2 * 256, 32, 256, 4)", (32, 8, 4), {1}),
        ("shared(v, T0 + T1 * 32 + T2 * 256, 1, 256, 4)", (32, 8, 4), {0, 1}),
        ("shared(v, T0 + T1 * 48, 32, 96, 4)", (48, 2, 4), None),
        ("warp(v, T0 + T1 * 4, 4, 16)", (4, 4, 8), {1}),
        ("arch(v, 8)", (8, 4, 1), {0}),
        ("arch(v, 8)", (1, 8, 4), {1}),
        # The first stage of a reduction over more than a warp.
        ("arch(v, 32)", (128, 4, 1), None),
    ],
)
def test_thread_axes_of_a_grouped_reduction(
    call: str, block: tuple[int, int, int], reduced: set[int] | None
) -> None:
    def shared(lane: str, pre: int, span: int, count: int) -> str:
        return (
            "_cute_grouped_reduce_shared_two_stage(v, 'sum', cutlass.Float32(0), "
            f"{lane}, a, b, pre={pre}, group_span={span}, group_count={count})"
        )

    def warp(lane: str, pre: int, span: int) -> str:
        return (
            "_cute_grouped_reduce_warp(v, 'sum', cutlass.Float32(0), "
            f"{lane}, pre={pre}, group_span={span})"
        )

    name, _, rest = call.partition("(v, ")
    *lane, last = rest.rstrip(")").split(", ")
    numbers = [int(part) for part in (*lane, last) if part.isdigit()]
    text = lane[0] if lane else ""
    for axis in range(3):
        text = text.replace(f"T{axis}", f"cute.arch.thread_idx()[{axis}]")
    text = text.replace("RUNTIME", runtime_lane_expr("cutlass.Int32"))
    value = {
        "shared": lambda: shared(text, *numbers),
        "warp": lambda: warp(text, *numbers),
        "arch": lambda: (
            f"cute.arch.warp_reduction_sum(v, threads_in_group={numbers[0]})"
        ),
    }[name]()
    (statement,) = ast.parse(f"x = {value}").body
    dims = block_dim_definitions(dict(enumerate(block)))
    found = _grouped_reduce(statement, dims)
    assert (None if found is None else set(found[1])) == reduced


@pytest.mark.cuda
@pytest.mark.parametrize("kernel", _REFERENCES)
def test_nested_reductions_are_right(kernel: Kernel) -> None:
    x = torch.randint(-4, 5, (5, 37, 33), device=DEVICE).to(torch.float32)
    want = _REFERENCES[kernel](x)
    bound = kernel.bind((x, torch.empty_like(want)))
    configs = [bound.config_spec.default_config()]
    if bound.config_spec.cute_nested_reductions and kernel is not _double_centered:
        configs += [_with_threads(bound, *split) for split in _SPLITS]
    for config in configs:
        out = torch.full_like(want, float("nan"))
        bound.compile_config(config)(x, out)
        torch.testing.assert_close(out, want, msg=f"wrong with {config}")


@pytest.mark.cuda
def test_a_mean_of_large_values_does_not_overflow() -> None:
    x = torch.full((3, 32, 64), 2.0**118, device=DEVICE)
    out = torch.empty(3, device=DEVICE)
    _mean_of_means(x, out)
    assert (out == 2.0**118).all()


@pytest.mark.cuda
def test_slices_with_several_readers_are_right() -> None:
    x, y = torch.randint(-4, 5, (2, 5, 12, 33), device=DEVICE).to(torch.float32)
    total, out = torch.empty(5, device=DEVICE), torch.empty_like(x)
    _centered_beside_a_sum(x, y, total, out)
    torch.testing.assert_close(total, y.sum((1, 2)))
    torch.testing.assert_close(out, x - x.mean((1, 2), True))
    column, wide = x[:, :, :1].contiguous(), torch.empty(5, 12, 8, device=DEVICE)
    _one_column_in_each(column, total, wide)
    torch.testing.assert_close(total, column.sum((1, 2)))
    torch.testing.assert_close(wide, column.expand(5, 12, 8))


@pytest.mark.cuda
def test_a_sum_over_both_axes_of_a_tile_is_right() -> None:
    x = torch.randint(-4, 5, (37, 20), device=DEVICE).to(torch.float32)
    out = torch.full((3, 3), float("nan"), device=DEVICE)
    _sum_of_each_tile(x, out)
    whole = F.pad(x, (0, 4, 0, 11)).view(3, 16, 3, 8)
    torch.testing.assert_close(out, whole.sum((1, 3)))


@pytest.mark.cuda
@pytest.mark.parametrize("shape", [(3, 5, 4, 33), (2, 3, 16, 16)])
def test_a_group_norm_is_right(shape: tuple[int, ...]) -> None:
    x = torch.randn(shape, device=DEVICE)
    out = torch.empty_like(x)
    bound = _group_norm.bind((x, out))
    want = F.group_norm(x.flatten(1, 2), shape[1], eps=1e-5).view_as(x)
    for loop in (None, 64):
        config = helion.Config(block_sizes=[2, 2], reduction_loops=[loop])
        bound.compile_config(config)(x, out)
        torch.testing.assert_close(out, want, rtol=1e-4, atol=1e-4)
    changed = x.clone()
    _group_norm_in_place(changed)
    torch.testing.assert_close(changed, x - x.mean((-1, -2), True))
