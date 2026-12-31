"""CPU checks of the backward of inputs that a tile loop reads whole."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion.experimental.autodiff import FXToHelionConverter
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import Kernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["triton", "cute"])]


def _backward(
    kernel: Kernel[object],
    grad_out: torch.Tensor,
    *args: torch.Tensor,
    block_size: int | None = 16,
) -> tuple[torch.Tensor, ...]:
    """``helion.experimental.backward`` without a GPU.

    The forward binds against a modelled device, which gives the backward its
    graph, and the generated backward runs in eager reference mode. There an
    ``hl.tile`` without a block size takes its whole extent in one tile, in
    which reading an input whole and by tile give the same numbers, so here
    it takes tiles of ``block_size``; ``None`` keeps the one tile.
    """
    tile_ref = hl.tile._ref_fn

    def tile_in_blocks(
        begin_or_end: object, end_or_none: object, given: object
    ) -> object:
        return tile_ref(
            begin_or_end, end_or_none, block_size if given is None else given
        )

    with cpu_render_target():
        kernel.bind(args)
        with (
            patch.dict(os.environ, {"HELION_INTERPRET": "1"}),
            patch.object(hl.tile, "_ref_fn", tile_in_blocks),
        ):
            grads = helion.experimental.backward(kernel, grad_out, *args)
    return grads if isinstance(grads, tuple) else (grads,)


def _backward_and_source(
    kernel: Kernel[object], grad_out: torch.Tensor, *args: torch.Tensor
) -> tuple[tuple[torch.Tensor, ...], str]:
    """``_backward`` and the source of the backward kernel it generates."""
    sources: list[str] = []
    convert = FXToHelionConverter.convert

    def record(converter: FXToHelionConverter) -> str:
        sources.append(convert(converter))
        return sources[-1]

    with patch.object(FXToHelionConverter, "convert", record):
        grads = _backward(kernel, grad_out, *args)
    (source,) = sources
    return grads, source


@helion.kernel(autotune_effort="none")
def _count_against_whole(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = (x[tile].unsqueeze(1) > t[None, :]).sum(1) * x[tile]
    return out


@helion.kernel(autotune_effort="none")
def _count_added(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + (t[:, None] < x[tile].unsqueeze(0)).sum(0)
    return out


@helion.kernel(autotune_effort="none")
def _reload_doubled(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile, None] = x[tile].unsqueeze(1)
        out[tile, None] = out[:, None] * 2
    return out


@helion.kernel(autotune_effort="none")
def _tile_long_weight(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = x[tile] * w[:]
    return out


@helion.kernel(autotune_effort="none")
def _tile_long_weight_scaled(
    x: torch.Tensor, w: torch.Tensor, s: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = x[tile] * w[:] * s[()]
    return out


@helion.kernel(autotune_effort="none")
def _tile_long_scaled(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = x[:] * s[()]
    return out


@helion.kernel(autotune_effort="none")
def _weighted(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * w[:]
    return out


@helion.kernel(autotune_effort="none", static_shapes=False)
def _dynamic_tile_long_scaled(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = x[:] * s[()]
    return out


@helion.kernel(autotune_effort="none", static_shapes=False)
def _dynamic_tile_long_viewed(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = x[:].unsqueeze(0).squeeze(0) * s[()]
    return out


@helion.kernel(autotune_effort="none")
def _weighted_rows_with_count(
    x: torch.Tensor, w: torch.Tensor, t: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        out[row, :] = x[row, :] * w[:] + (
            x[row, :].unsqueeze(2) > t[None, None, :]
        ).sum(2)
    return out


@helion.kernel(autotune_effort="none")
def _tile_long_centered(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = x[tile] * (w[:] - w[:].mean())
    return out


@helion.kernel(autotune_effort="none")
def _tile_long_centered_scan(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        v = w[:] - w[:].mean()
        out[tile] = torch.cumsum(x[tile] * v, 0)
    return out


@helion.kernel(autotune_effort="none")
def _tile_long_and_counted(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        counts = (x[tile].unsqueeze(1) > t[None, :]).sum(1)
        out[tile] = x[tile] * t[:] + counts * x[tile]
    return out


@helion.kernel(autotune_effort="none")
def _tile_long_stored(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = w[:] * 2.0
    return out


@helion.kernel(autotune_effort="none")
def _count_against_inserted_sum(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = (x[tile].unsqueeze(1) > t[None, :].sum(0)).sum(1) * x[tile]
    return out


@helion.kernel(autotune_effort="none")
def _tile_long_reshaped(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = x[tile] * w[:].reshape(w.size(0))
    return out


@helion.kernel(autotune_effort="none")
def _tile_long_unsqueezed(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = x[tile] * w[:].unsqueeze(0).squeeze(0)
    return out


@helion.kernel(autotune_effort="none")
def _tile_long_squeezed(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = x[tile] * w[None, :].squeeze(0)
    return out


@helion.kernel(autotune_effort="none")
def _tile_long_unit_axis_summed(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = x[tile] * w[:].unsqueeze(0).sum(0)
    return out


@helion.kernel(autotune_effort="none")
def _tile_long_compared(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = (x[tile] > t[None, :]).squeeze(0) * x[tile]
    return out


@helion.kernel(autotune_effort="none")
def _tile_long_padded_product(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = (x[tile] * t[None, :]).squeeze(0)
    return out


@helion.kernel(autotune_effort="none")
def _tile_long_padded_scaled(
    x: torch.Tensor, t: torch.Tensor, s: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = (x[tile] * t[None, :] * s[()]).squeeze(0)
    return out


@helion.kernel(autotune_effort="none")
def _grid_rows_weighted(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.grid(x.size(0)):
        out[i, :] = x[i, :] * mask[:]
    return out


@helion.kernel(autotune_effort="none")
def _summed_rows_and_count(
    x: torch.Tensor, t: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_k in hl.tile(x.size(1)):
            acc = acc + x[tile_m, tile_k].sum(-1)
        counts = (t[:, None] < y[tile_m].unsqueeze(0)).sum(0)
        out[tile_m] = acc + counts * y[tile_m]
    return out


@helion.kernel(autotune_effort="none")
def _grid_one_doubled(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for _ in hl.grid(1):
        out[:] = x[:] * 2
    return out


@helion.kernel(autotune_effort="none")
def _count_and_indexed_bias(
    x: torch.Tensor, t: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = t[None, :]
        b = bias[0].sum()
        out[tile] = (v < x[tile].unsqueeze(1)).sum(1) + x[tile] + b
    return out


@helion.kernel(autotune_effort="none")
def _indexed_bias(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        b = bias[0].sum()
        out[tile] = x[tile] + b
    return out


@helion.kernel(autotune_effort="none")
def _literal_index(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=y.dtype, device=y.device)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = x[:] * y[0]
    return out


@helion.kernel(autotune_effort="none")
def _count_scaled(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = (t[:, None] < x[tile].unsqueeze(0)).sum(0) * x[tile]
    return out


# Squeezing the leading None keeps the inserted one.
@helion.kernel(autotune_effort="none")
def _squeezed_count_scaled(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        t_col = t[None, :, None].squeeze(0)
        out[tile] = (t_col < x[tile].unsqueeze(0)).sum(0) * x[tile]
    return out


# w's inserted axis meets z's axis in an outer product, also after a squeeze
# of a leading None.
@helion.kernel(autotune_effort="none")
def _outer(x: torch.Tensor, w: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m, :] = x[tile_m, :] * (w[:, None] * z[None, :]).sum(0)
    return out


@helion.kernel(autotune_effort="none")
def _squeezed_outer(x: torch.Tensor, w: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        w_col = w[None, :, None].squeeze(0)
        out[tile_m, :] = x[tile_m, :] * (w_col * z[None, :]).sum(0)
    return out


# The sum over the inserted axis sums the row in the backward.
@helion.kernel(autotune_effort="none")
def _summed_axis(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m, :] = x[tile_m, :] * w[:, None, :].sum(1)
    return out


# The amax masks its operand, and u = v copies v.
@helion.kernel(autotune_effort="none")
def _max_centered_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        v = w[:, None, :]
        out[tile_m, :] = x[tile_m, :] * (v - v.amax(-1, keepdim=True)).squeeze(1)
    return out


@helion.kernel(autotune_effort="none")
def _renamed_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        v = w[:, None, :]
        u = v
        out[tile_m, :] = x[tile_m, :] * (u * v).squeeze(1)
    return out


# bias[0, :] of a bias of one element has no axis to pair with w's.
@helion.kernel(autotune_effort="none")
def _rows_with_one_element_bias(
    x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m, :] = x[tile_m, :] * (w[None, None, :] + bias[0, :]).squeeze(0)
    return out


@helion.kernel(autotune_effort="none")
def _grid_rows_with_one_element_bias(
    x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.grid(x.size(0)):
        out[i, :] = x[i, :] * (w[None, None, :] + bias[0, :]).squeeze(0).squeeze(0)
    return out


@helion.kernel(autotune_effort="none")
def _rows_times_matrix(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), w.size(1)], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m, :] = x[tile_m, :] @ w[:, :]
    return out


# Neither z[0:32] nor the sum over the tile of rows has the tile's axis.
@helion.kernel(autotune_effort="none")
def _rows_scaled_by_a_slice(
    x: torch.Tensor, w: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m, :] = x[tile_m, :] * (w[:] * z[0:32])
    return out


@helion.kernel(autotune_effort="none")
def _rows_scaled_by_a_column_sum(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m, :] = x[tile_m, :] * (w[:] * x[tile_m, :].sum(0))
    return out


@helion.kernel(autotune_effort="none")
def _tile_long_sliced_weight(
    x: torch.Tensor, w: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=64):
        out[tile] = x[tile] * (w[:] * z[0:64])
    return out


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_inserted_axis_after_whole_slice_is_rejected() -> None:
    # Without the axis, equal lengths compare x and t pairwise, and the
    # backward reads t to recompute the count.
    x = torch.randn(64)
    t = torch.randn(64)
    rows = torch.randn(4, 32)
    w = torch.randn(32)
    z = torch.randn(32)
    for kernel, args in (
        (_count_scaled, (x, t)),
        (_squeezed_count_scaled, (x, t)),
        (_outer, (rows, w, z)),
        (_squeezed_outer, (rows, w, z)),
        (_summed_axis, (rows, w[None, :])),
    ):
        with pytest.raises(
            helion.exc.AutodiffNotSupported, match="axis inserted after a sliced one"
        ):
            _backward(kernel, torch.ones_like(args[0]), *args)


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_inserted_axis_read_beside_an_init_is_rejected() -> None:
    # The zeros of acc come first among the compute graph's placeholders,
    # so the backward's read of t is primals_3, not the second input's.
    x = torch.randn(64, 32)
    t = torch.randn(64)
    y = torch.randn(64)
    with pytest.raises(
        helion.exc.AutodiffNotSupported, match="axis inserted after a sliced one"
    ):
        _backward(_summed_rows_and_count, torch.ones(64), x, t, y)


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_inserted_axis_without_a_read_in_the_backward() -> None:
    # The count carries no gradient, so the backward reads no value of t and
    # does not replay the comparison it would misread.
    torch.manual_seed(0)
    x = torch.randn(64)
    t = torch.randn(64)
    grad_out = torch.randn(64)
    grad_x, grad_t = _backward(_count_added, grad_out, x, t)
    torch.testing.assert_close(grad_x, grad_out)
    torch.testing.assert_close(grad_t, torch.zeros_like(t))


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_masked_and_copied_whole_reads_keep_their_axes() -> None:
    # The backward replays the mask and the copy as their operand, so the
    # squeeze drops the inserted axis there as well.
    torch.manual_seed(0)
    x = torch.randn(64, 48)
    w = torch.randn(1, 48)
    grad_out = torch.randn(64, 48)
    for kernel, weight in (
        (_max_centered_rows, lambda w: w - w.amax(-1, keepdim=True)),
        (_renamed_rows, lambda w: w * w),
    ):
        x_ref = x.clone().requires_grad_(True)
        w_ref = w.clone().requires_grad_(True)
        (x_ref * weight(w_ref)).backward(grad_out)
        grad_x, grad_w = _backward(kernel, grad_out, x, w)
        torch.testing.assert_close(grad_x, x_ref.grad)
        torch.testing.assert_close(grad_w, w_ref.grad)


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_one_element_operand_keeps_the_axes_of_a_whole_read() -> None:
    # The add pairs no element of w with another, so w meets x only after
    # the squeezes, in a value of the loop's rank.
    torch.manual_seed(0)
    x = torch.randn(4, 32)
    w = torch.randn(32)
    bias = torch.randint(0, 5, (1, 1))
    grad_out = torch.randn(4, 32)
    for kernel in (_rows_with_one_element_bias, _grid_rows_with_one_element_bias):
        grad_x, grad_w, _ = _backward(kernel, grad_out, x, w, bias)
        torch.testing.assert_close(grad_x, grad_out * (w + bias[0]))
        torch.testing.assert_close(grad_w, (grad_out * x).sum(0))


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_matmul_with_one_column_keeps_its_backward() -> None:
    # The matmul sums over the one wide axis of w, so the wide axis of its
    # result, the tile of rows, is not w's.
    torch.manual_seed(0)
    x = torch.randn(64, 48)
    w = torch.randn(48, 1)
    grad_out = torch.randn(64, 1)
    grad_x, grad_w = _backward(_rows_times_matrix, grad_out, x, w)
    torch.testing.assert_close(grad_x, grad_out @ w.T)
    torch.testing.assert_close(grad_w, x.T @ grad_out)


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_whole_read_meets_the_tile_where_the_tile_s_axis_is() -> None:
    # w meets the columns of x, not its tile of rows, once a value without
    # the tile's axis has passed it on.
    torch.manual_seed(0)
    x = torch.randn(4, 32)
    w = torch.randn(32)
    z = torch.randint(0, 5, (32,))
    grad_out = torch.randn(4, 32)
    for kernel, args, weight in (
        (_rows_scaled_by_a_slice, (x, w, z), lambda x, w: w * z),
        (_rows_scaled_by_a_column_sum, (x, w), lambda x, w: w * x.sum(0)),
    ):
        x_ref = x.clone().requires_grad_(True)
        w_ref = w.clone().requires_grad_(True)
        (x_ref * weight(x_ref, w_ref)).backward(grad_out)
        grad_x, grad_w = _backward(kernel, grad_out, *args)[:2]
        torch.testing.assert_close(grad_x, x_ref.grad)
        torch.testing.assert_close(grad_w, w_ref.grad)


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_reload_of_a_stored_value_is_not_a_whole_input() -> None:
    # The reload reads the stored x[tile].unsqueeze(1), which has the axis
    # that out[:, None] inserts.
    torch.manual_seed(0)
    x = torch.randn(64)
    grad_out = torch.randn(64)
    (grad_x,) = _backward(_reload_doubled, grad_out, x)
    torch.testing.assert_close(grad_x, 2 * grad_out)


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_input_loaded_first_by_literal_index_does_not_set_the_loop() -> None:
    # bias[0] is loaded before x[tile], first among the 1-D inputs once t,
    # which the forward reads whole, gives way; the loop still spans x.
    torch.manual_seed(0)
    x = torch.randn(64)
    bias = torch.randint(0, 5, (5,))
    grad_out = torch.randn(64)
    for kernel, args in (
        (_count_and_indexed_bias, (x, torch.randn(64), bias)),
        (_indexed_bias, (x, bias)),
    ):
        torch.testing.assert_close(_backward(kernel, grad_out, *args)[0], grad_out)


@skipIfRefEager("reads compiler state, which ref mode does not build")
@pytest.mark.parametrize(
    "block_size",
    [
        None,
        pytest.param(
            16,
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="autodiff-subscript-entries-by-position",
            ),
        ),
    ],
)
def test_literal_index_does_not_set_the_iteration(block_size: int | None) -> None:
    # y[0] reads no tile of y, so the loop still spans x, and in one tile
    # grad_y sums every element of grad_out. In smaller tiles each tile
    # stores its own sum into the one element of grad_y.
    torch.manual_seed(0)
    x = torch.randint(0, 5, (64,))
    y = torch.randn(1)
    grad_out = torch.randn(64)
    _, grad_y = _backward(_literal_index, grad_out, x, y, block_size=block_size)
    torch.testing.assert_close(grad_y, (grad_out * x).sum().reshape(1))


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_count_against_a_whole_read_spans_every_tile() -> None:
    # t is as long as x, so a backward that read t by tile would count each
    # element of x against one tile of t, which only tiles smaller than x
    # show.
    torch.manual_seed(0)
    x = torch.randn(64)
    t = torch.randn(64)
    grad_out = torch.randn(64)
    x_ref = x.clone().requires_grad_(True)
    ((x_ref.unsqueeze(1) > t[None, :]).sum(1) * x_ref).backward(grad_out)
    grad_x, grad_t = _backward(_count_against_whole, grad_out, x, t)
    torch.testing.assert_close(grad_x, x_ref.grad)
    torch.testing.assert_close(grad_t, torch.zeros_like(t))


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_whole_read_along_the_tile_keeps_tile_loads() -> None:
    # Under one forward tile as long as x, a whole read lines up with the
    # tile, so a backward in smaller tiles reads it by tile as well. The
    # rank-0 s takes the broadcast path.
    torch.manual_seed(0)
    x = torch.randn(64)
    w = torch.randint(0, 5, (64,))
    s = torch.tensor(3)
    t = torch.randn(64)
    grad_out = torch.randn(64)
    for kernel, args, load, grad_x in (
        (_tile_long_weight, (x, w), "w_tile = w[tile]", grad_out * w),
        (_tile_long_weight_scaled, (x, w, s), "w_tile = w[tile_0]", grad_out * w * s),
        (_tile_long_scaled, (x, s), "x_tile = x[tile_0]", grad_out * s),
        # Views that only add or drop axes of extent 1 keep w along the tile.
        (_tile_long_reshaped, (x, w), "w_tile = w[tile]", grad_out * w),
        (_tile_long_unsqueezed, (x, w), "w_tile = w[tile]", grad_out * w),
        (_tile_long_squeezed, (x, w), "w_tile = w[tile]", grad_out * w),
        # So does a sum over such an axis alone, which keeps every value.
        (_tile_long_unit_axis_summed, (x, w), "w_tile = w[tile]", grad_out * w),
        # So does an axis of extent 1 that pads the meeting with the tile,
        # where the squeeze drops it as the backward reads t without it.
        (_tile_long_compared, (x, t), "t_tile = t[tile]", grad_out * (x > t)),
        (_tile_long_padded_product, (x, t), "t_tile = t[tile]", grad_out * t),
        # A rank-0 factor before the squeeze brings no axes.
        (_tile_long_padded_scaled, (x, t, s), "t_tile = t[tile_0]", grad_out * t * s),
        # w meets the tile after a slice that no tile indexes.
        (_tile_long_sliced_weight, (x, w, t), "w_tile = w[tile]", grad_out * w * t),
        # Without static shapes, x and out have one symbolic length.
        (_dynamic_tile_long_scaled, (x, s), "x_tile = x[tile_0]", grad_out * s),
        (_dynamic_tile_long_viewed, (x, s), "x_tile = x[tile_0]", grad_out * s),
    ):
        grads, source = _backward_and_source(kernel, grad_out, *args)
        assert load in source
        torch.testing.assert_close(grads[0], grad_x)


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_one_element_whole_read_in_a_loop_of_one_element() -> None:
    # The loop's one tile reads all of w, so the gradient of w needs no sum
    # across tiles; over a longer loop it still does.
    torch.manual_seed(0)
    x = torch.randn(1)
    w = torch.randn(1)
    grad_out = torch.randn(1)
    grad_x, grad_w = _backward(_weighted, grad_out, x, w)
    torch.testing.assert_close(grad_x, grad_out * w)
    torch.testing.assert_close(grad_w, grad_out * x)
    with pytest.raises(helion.exc.AutodiffNotSupported, match="sum across tiles"):
        _backward(_weighted, torch.ones(64), torch.randn(64), w)


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_extra_axis_without_a_read_in_the_backward() -> None:
    # The count carries no gradient, so the backward reads no value of t
    # and the gradient of w, a reduction over rows, does not slice it.
    torch.manual_seed(0)
    x = torch.randn(4, 32)
    w = torch.randn(32)
    t = torch.randint(0, 5, (32,))
    grad_out = torch.randn(4, 32)
    grad_x, grad_w, _ = _backward(_weighted_rows_with_count, grad_out, x, w, t)
    torch.testing.assert_close(grad_x, grad_out * w)
    torch.testing.assert_close(grad_w, (grad_out * x).sum(0))


@skipIfRefEager("reads compiler state, which ref mode does not build")
@pytest.mark.parametrize(
    "case", ["centered", "counted", "shorter_than_loop", "inserted_axis_sum"]
)
def test_whole_read_the_backward_cannot_replay_is_rejected(case: str) -> None:
    # A backward in smaller tiles than the forward's one tile reads w by
    # tile only where the forward's w[:] passes no reduction (a mean), has
    # no other whole use (a count over all of t) and is as long as the
    # loop (64 of 128 elements). A sum over the None axis of t[None, :]
    # sums all of t in the backward.
    x = torch.randn(64)
    kernel, args, error = {
        "centered": (_tile_long_centered, (x, torch.randn(64)), "lines up"),
        "counted": (
            _tile_long_and_counted,
            (x, torch.randint(0, 5, (64,))),
            "lines up",
        ),
        "shorter_than_loop": (
            _tile_long_stored,
            (torch.randn(128), torch.randn(64)),
            "sum across tiles",
        ),
        "inserted_axis_sum": (
            _count_against_inserted_sum,
            (x, torch.tensor([0, 2, 2, 2, 2])),
            "computed over an inserted axis",
        ),
    }[case]
    with pytest.raises(helion.exc.AutodiffNotSupported, match=error):
        _backward(kernel, torch.ones_like(args[0]), *args)


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_whole_read_along_the_tile_in_a_scan_without_tiles() -> None:
    # The backward of the scan tiles no axis and loads all of w, so it takes
    # the mean over all of w, as the forward's one tile does.
    torch.manual_seed(0)
    x = torch.randn(64)
    w = torch.randn(64)
    grad_out = torch.randn(64)
    x_ref = x.clone().requires_grad_(True)
    w_ref = w.clone().requires_grad_(True)
    torch.cumsum(x_ref * (w_ref - w_ref.mean()), 0).backward(grad_out)
    grad_x, grad_w = _backward(_tile_long_centered_scan, grad_out, x, w)
    torch.testing.assert_close(grad_x, x_ref.grad)
    torch.testing.assert_close(grad_w, w_ref.grad)


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_grid_loop_whole_read_keeps_its_backward() -> None:
    # An hl.grid loop indexes no tile, so mask[:] lines up with none.
    torch.manual_seed(0)
    x = torch.randn(16, 32)
    mask = torch.randn(32)
    grad_out = torch.randn(16, 32)
    grad_x, grad_mask = _backward(_grid_rows_weighted, grad_out, x, mask)
    torch.testing.assert_close(grad_x, grad_out * mask)
    torch.testing.assert_close(grad_mask, (grad_out * x).sum(0))


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_loop_that_indexes_nothing_reads_no_input_whole() -> None:
    # Every iteration of the loop doubles all of x, so the backward replays
    # one.
    torch.manual_seed(0)
    x = torch.randn(64)
    grad_out = torch.randn(64)
    (grad_x,) = _backward(_grid_one_doubled, grad_out, x)
    torch.testing.assert_close(grad_x, 2 * grad_out)
