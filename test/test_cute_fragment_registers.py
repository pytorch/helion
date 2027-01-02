"""Results of computed fragments that hold their values in registers."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing.cute_register_kernels import LANES
from helion._testing.cute_register_kernels import SUMS
from helion._testing.cute_register_kernels import THREADS
from helion._testing.cute_register_kernels import balanced_rows
from helion._testing.cute_register_kernels import best_experts
from helion._testing.cute_register_kernels import best_experts_inputs
from helion._testing.cute_register_kernels import best_experts_reference
from helion._testing.cute_register_kernels import best_paths
from helion._testing.cute_register_kernels import best_paths_inputs
from helion._testing.cute_register_kernels import best_paths_reference
from helion._testing.cute_register_kernels import delta_rule
from helion._testing.cute_register_kernels import delta_rule_inputs
from helion._testing.cute_register_kernels import delta_rule_reference
from helion._testing.cute_register_kernels import doubling_rows
from helion._testing.cute_register_kernels import draft_attention
from helion._testing.cute_register_kernels import draft_attention_inputs
from helion._testing.cute_register_kernels import draft_attention_reference
from helion._testing.cute_register_kernels import even_columns
from helion._testing.cute_register_kernels import extrema
from helion._testing.cute_register_kernels import extrema_reference
from helion._testing.cute_register_kernels import extreme_places
from helion._testing.cute_register_kernels import extreme_places_reference
from helion._testing.cute_register_kernels import fibonacci_rows
from helion._testing.cute_register_kernels import slot_memory
from helion._testing.cute_register_kernels import slot_memory_inputs
from helion._testing.cute_register_kernels import slot_memory_reference
from helion._testing.cute_register_kernels import solver
from helion._testing.cute_register_kernels import solver_inputs
from helion._testing.cute_register_kernels import solver_reference
from helion._testing.cute_register_kernels import sweeps_by_stage
from helion._testing.cute_register_kernels import symmetric_power
from helion._testing.cute_register_kernels import whole_sweeps
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

AUTO = -1

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)


def _layout(
    lanes: int, threads: int, sums: bool = False, blocks: list[int] | None = None
) -> dict[str, object]:
    fields: dict[str, object] = {LANES: lanes, THREADS: threads}
    if sums:
        fields[SUMS] = True
    if blocks is not None:
        fields["block_sizes"] = blocks
    return fields


def _compiled(
    kernel: helion.Kernel, args: tuple[object, ...], fields: dict[str, object]
) -> Callable[..., object]:
    bound = kernel.bind(args)
    config = dict(bound.config_spec.default_config().config) | fields
    return bound.compile_config(helion.Config.from_dict(config))


def _close(
    got: torch.Tensor, want: torch.Tensor, rtol: float = 2e-5, atol: float = 2e-5
) -> None:
    torch.testing.assert_close(got.double(), want.double(), rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "fields",
    [
        _layout(32, 32, blocks=[16]),
        _layout(16, 32, blocks=[16]),
        _layout(2, 32, blocks=[16]),
        _layout(4, 128, blocks=[32]),
        _layout(8, 128, sums=True, blocks=[16]),
    ],
    ids=str,
)
def test_a_recurrence_over_partial_tiles(fields: dict[str, object]) -> None:
    torch.manual_seed(0)
    args = delta_rule_inputs(DEVICE)
    out, final = _compiled(delta_rule, args, fields)(*args)
    want, state = delta_rule_reference(*args)
    assert out.dtype == torch.bfloat16
    _close(final, state)
    _close(out, want, rtol=8e-3, atol=2e-3)


@pytest.mark.parametrize(
    "fields",
    [
        _layout(16, 64),
        _layout(32, 128),
        _layout(1, 128, sums=True),
        _layout(4, 256, sums=True),
    ],
    ids=str,
)
def test_a_solver_whose_vectors_cross_the_axes(fields: dict[str, object]) -> None:
    torch.manual_seed(1)
    a, b = solver_inputs(64, device=DEVICE)
    fn = _compiled(solver, (a, b, 5), fields)
    _close(fn(a, b, 5), solver_reference(a, b, 5), rtol=2e-4, atol=2e-4)
    # The loop is entered with the number of steps of each call.
    assert not fn(a, b, 0).any()


@pytest.mark.parametrize(
    "fields",
    [
        _layout(32, 32, blocks=[16, 16]),
        _layout(16, 64, blocks=[8, 16]),
        _layout(16, 64, sums=True, blocks=[16, 8]),
        _layout(4, 64, blocks=[16, 16]),
    ],
    ids=str,
)
def test_two_tiled_loops_over_the_same_slots(fields: dict[str, object]) -> None:
    torch.manual_seed(2)
    args = slot_memory_inputs(DEVICE)
    got = _compiled(slot_memory, args, fields)(*args)
    for value, want in zip(got, slot_memory_reference(*args), strict=True):
        _close(value, want)


@functools.cache
def _matrices(dtype: torch.dtype, rows: int = 64, cols: int = 32) -> torch.Tensor:
    torch.manual_seed(3)
    x = (torch.randn(3, rows, cols, device=DEVICE) * 100).to(dtype)
    if dtype.is_floating_point:
        x[1, 5, 7] = float("nan")
    return x


@pytest.mark.parametrize(
    ("dtype", "fields", "rtol"),
    [
        (torch.float32, _layout(16, 64), 1e-5),
        (torch.float32, _layout(4, 64, sums=True), 1e-5),
        (torch.bfloat16, _layout(32, 32), 2e-2),
        (torch.float64, _layout(16, 64), 1e-12),
        (torch.int32, _layout(1, 64), 0),
        (torch.int64, _layout(16, 128, sums=True), 0),
    ],
    ids=str,
)
def test_extrema_and_sums_along_every_axis(
    dtype: torch.dtype, fields: dict[str, object], rtol: float
) -> None:
    x = _matrices(dtype)
    got = _compiled(extrema, (x,), fields)(x)
    for value, want in zip(got, extrema_reference(x), strict=True):
        assert value.dtype == dtype
        # One NaN reaches its column's maximum and its row's minimum, no others.
        assert torch.equal(value.isnan(), want.isnan())
        _close(value.nan_to_num(), want.nan_to_num(), rtol=rtol, atol=0)


@pytest.mark.parametrize(
    ("experts", "fields"),
    [
        # One lane compares three experts, or a warp alone all of them.
        (384, _layout(AUTO, 128, blocks=[1])),
        (96, _layout(32, 32, blocks=[1])),
        # Tokens beside the experts, some of them past the end.
        (128, _layout(8, 128, blocks=[4])),
        (128, _layout(8, 128, sums=True, blocks=[4])),
        # Some lanes have an expert less than others, or none.
        (500, _layout(AUTO, 128, blocks=[1])),
        (33, _layout(32, 32, blocks=[2])),
    ],
    ids=str,
)
def test_the_first_of_equal_experts_is_the_best(
    experts: int, fields: dict[str, object]
) -> None:
    torch.manual_seed(10)
    args = best_experts_inputs(5, experts, DEVICE)
    ids, shares = _compiled(best_experts, (*args, 6), fields)(*args, 6)
    want, share = best_experts_reference(*args, 6)
    assert torch.equal(ids, want)
    _close(shares, share)


@pytest.mark.parametrize(
    "fields",
    [_layout(AUTO, 64), _layout(1, 64), _layout(8, 128), _layout(4, 128, sums=True)],
    ids=str,
)
def test_the_first_of_equal_paths_is_the_best(fields: dict[str, object]) -> None:
    torch.manual_seed(11)
    args = best_paths_inputs(states=64, device=DEVICE)
    back, score = _compiled(best_paths, args, fields)(*args)
    want, best = best_paths_reference(*args)
    assert torch.equal(back, want)
    assert torch.equal(score, best)


@pytest.mark.parametrize(
    ("dtype", "fields"),
    [
        (torch.float32, _layout(AUTO, 128)),
        (torch.bfloat16, _layout(16, 64)),
        (torch.float64, _layout(4, 64, sums=True)),
        (torch.int32, _layout(1, 64)),
        (torch.int64, _layout(16, 128, sums=True)),
    ],
    ids=str,
)
def test_places_of_extrema_along_every_axis(
    dtype: torch.dtype, fields: dict[str, object]
) -> None:
    # (Whole numbers: the steps are exact in 16 bits, and many elements are equal.)
    x = (_matrices(torch.float32) / 40).round().to(dtype)
    if dtype.is_floating_point:
        # A NaN is the largest and the smallest element, the first one of two.
        x[1, 5, 20] = x[2, 9, 7] = x[2, 40, 7] = float("nan")
    got = _compiled(extreme_places, (x,), fields)(x)
    for value, want in zip(got, extreme_places_reference(x), strict=True):
        assert torch.equal(value, want)


@pytest.mark.parametrize(
    ("size", "width", "fields"),
    [
        (288, 64, {}),
        (288, 64, _layout(AUTO, 64, blocks=[1])),
        (288, 64, _layout(AUTO, 128, blocks=[2])),
        (288, 64, _layout(32, 32, blocks=[4])),
        # No number of lanes divides these axes evenly.
        (100, 60, {}),
        (100, 60, _layout(AUTO, 64, blocks=[1])),
        (100, 60, _layout(8, 128, blocks=[4])),
    ],
    ids=str,
)
def test_the_attention_of_a_draft_block(
    size: int, width: int, fields: dict[str, object]
) -> None:
    torch.manual_seed(8)
    args = draft_attention_inputs(size, width, DEVICE)
    got = _compiled(draft_attention, args, fields)(*args)
    _close(got.cpu(), draft_attention_reference(*args))


@pytest.mark.parametrize(
    ("dtype", "shape", "fields"),
    [
        (torch.float32, (50, 36), _layout(AUTO, 64)),
        (torch.bfloat16, (36, 50), _layout(16, 64)),
        (torch.int32, (33, 47), _layout(4, 64, sums=True)),
    ],
    ids=str,
)
def test_axes_that_end_inside_a_lane(
    dtype: torch.dtype, shape: tuple[int, int], fields: dict[str, object]
) -> None:
    x = (_matrices(dtype, *shape) / 40).nan_to_num().round().to(dtype)
    got = _compiled(extrema, (x,), fields)(x)
    for value, want in zip(got, extrema_reference(x), strict=True):
        _close(value, want, rtol=3e-2 if dtype == torch.bfloat16 else 1e-5, atol=0)
    got = _compiled(extreme_places, (x,), fields)(x)
    for value, want in zip(got, extreme_places_reference(x), strict=True):
        assert torch.equal(value, want)


@pytest.mark.parametrize("states", [33, 100])
def test_paths_over_states_that_no_lanes_divide(states: int) -> None:
    torch.manual_seed(5)
    args = best_paths_inputs(states=states, device=DEVICE)
    got = _compiled(best_paths, args, {LANES: AUTO})(*args)
    for value, want in zip(got, best_paths_reference(*args), strict=True):
        assert value.equal(want)


@pytest.mark.parametrize("threads", [32, 64])
def test_carries_that_trade_places(threads: int) -> None:
    torch.manual_seed(4)
    x = torch.rand(5, 64, device=DEVICE)
    last, norm = _compiled(fibonacci_rows, (x, 4), _layout(32, threads))(x, 4)
    a, b = x.double(), x.double() + 1.0
    for _ in range(4):
        a, b = b, a + b / b.sum(1, keepdim=True)
    _close(last, a)
    _close(norm, b.sum(1))


@pytest.mark.parametrize(
    "fields", [_layout(8, 32), _layout(16, 64), _layout(1, 64, sums=True)], ids=str
)
def test_a_matrix_read_along_both_axes(fields: dict[str, object]) -> None:
    torch.manual_seed(5)
    x = torch.randn(3, 32, 32, device=DEVICE)
    got = _compiled(symmetric_power, (x,), fields)(x)
    m = x.double()
    for _ in range(2):
        m = m / (1.0 + m.sum(2).abs())[:, :, None]
    _close(got, (m + m.transpose(1, 2)).sum(2))


@pytest.mark.parametrize(
    "fields",
    [_layout(32, 32, blocks=[16]), _layout(8, 128, blocks=[32])],
    ids=str,
)
def test_a_mask_picks_the_elements_of_a_packet(fields: dict[str, object]) -> None:
    torch.manual_seed(6)
    x = torch.randn(32, 40, device=DEVICE)
    scale = torch.rand(3, device=DEVICE) + 0.5
    got = _compiled(even_columns, (x, scale), fields)(x, scale)
    even = torch.arange(40, device=DEVICE) % 2 == 0
    want = scale.double().cumprod(0)[:, None] * (x.double() * even).sum(0)
    assert not got[:, ~even].any()
    _close(got, want)


@pytest.mark.parametrize(
    "fields",
    [_layout(16, 64, blocks=[16]), _layout(1, 64, sums=True, blocks=[32])],
    ids=str,
)
def test_every_step_stores_over_the_last_one(fields: dict[str, object]) -> None:
    torch.manual_seed(7)
    x = torch.randn(3, 32, 64, device=DEVICE)
    w = torch.randn(5, 32, device=DEVICE)
    fields = fields | {"reduction_loops": [None]}
    got = _compiled(whole_sweeps, (x, w), fields)(x, w)
    scale = x.double().sum(2) * w[-1].double()
    want = (x.double() * scale[:, :, None]).sum(1)
    _close(got, want, rtol=1e-4, atol=1e-4)


def test_a_stage_of_a_flat_launch() -> None:
    torch.manual_seed(9)
    x = torch.randn(3, 32, 64, device=DEVICE)
    w = torch.randn(5, 32, device=DEVICE)
    fields = _layout(16, 64, blocks=[16, 4])
    fields |= {"pid_type": "flat", "reduction_loops": [8]}
    out, total = _compiled(sweeps_by_stage, (x, w), fields)(x, w)
    scale = x.double().sum(2) * w[-1].double()
    want = (x.double() * scale[:, :, None]).sum(1)
    _close(out, want, rtol=1e-4, atol=1e-4)
    _close(total, want.sum(1), rtol=1e-3, atol=1e-3)


def test_a_row_carried_over_tiles_of_rows() -> None:
    torch.manual_seed(10)
    x = torch.randn(6, 32, 128, device=DEVICE)
    w = torch.randn(6, 128, device=DEVICE)
    got = _compiled(doubling_rows, (x, w), _layout(AUTO, 128, blocks=[2, 8]))(x, w)
    scale = 2.0 ** (torch.arange(32, device=DEVICE) // 8)
    tile = x.double() * (w.double()[:, None, :] * scale[:, None])
    _close(got, tile - tile.sum(-1, keepdim=True), rtol=1e-4, atol=1e-3)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _narrowed_product(
    x: torch.Tensor, y: torch.Tensor, start: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(start)
    for _ in hl.grid(1):
        out[:, :] = hl.dot(x[:, :], y[:, :], acc=start[:, :], out_dtype=like.dtype)
    return out


@pytest.mark.parametrize("product", [torch.bfloat16, torch.float32], ids=str)
def test_a_product_is_rounded_ahead_of_its_accumulator(product: torch.dtype) -> None:
    """Each product is 257, which bf16 holds as 256."""
    x = torch.ones(16, 16, device=DEVICE, dtype=torch.bfloat16)
    x[:, 0] = 242
    args = (x, torch.ones_like(x), torch.full((16, 16), -256.0, device=DEVICE))
    args += (torch.empty(1, device=DEVICE, dtype=product),)
    fields = {LANES: AUTO}
    bound = _narrowed_product.bind(args)
    config = dict(bound.config_spec.default_config().config) | fields
    assert "register_tile" in bound.to_code(helion.Config.from_dict(config))
    got = _compiled(_narrowed_product, args, fields)(*args)
    total = 0.0 if product == torch.bfloat16 else 1.0
    _close(got, torch.full_like(got, total))


@pytest.mark.parametrize(
    "fields",
    [_layout(8, 256, blocks=[8]), _layout(32, 128, sums=True, blocks=[4])],
    ids=str,
)
def test_a_tile_of_matrices(fields: dict[str, object]) -> None:
    torch.manual_seed(8)
    x = torch.rand(10, 32, 32, device=DEVICE) + 0.1
    got = _compiled(balanced_rows, (x,), fields)(x)
    m = x.double()
    _close(got, (m / m.sum(1, keepdim=True)).sum(2))
