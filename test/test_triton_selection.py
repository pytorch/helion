"""torch.sort and torch.topk on Triton: padding lanes, 64-bit values and the
selections whose indices go unused.

Source checks and runs of the generated code in Triton's CPU interpreter make
up the CPU lane; the GPU check is marked ``cuda``.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import os
import re
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import helion
from helion import _compat
from helion._testing import DEVICE
from helion._testing import onlyOn
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._testing.triton_codegen import interpret_triton_selection
from helion._utils import triton_is_available
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    # The kernels name their backend, so other backends' lanes would only
    # repeat these tests.
    skipUnlessBackends(["triton"]),
    pytest.mark.skipif(
        not triton_is_available(), reason="Triton is required for source generation"
    ),
]


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _row_selections(x: torch.Tensor):
    m, n = x.shape
    ascending = torch.empty_like(x)
    ascending_order = torch.empty((m, n), dtype=torch.int64, device=x.device)
    descending = torch.empty_like(x)
    descending_order = torch.empty((m, n), dtype=torch.int64, device=x.device)
    smallest = torch.empty((m, 3), dtype=x.dtype, device=x.device)
    smallest_order = torch.empty((m, 3), dtype=torch.int64, device=x.device)
    largest = torch.empty((m, 3), dtype=x.dtype, device=x.device)
    largest_order = torch.empty((m, 3), dtype=torch.int64, device=x.device)
    for row in hl.tile(m):
        up, up_order = torch.sort(x[row, :], dim=-1)
        ascending[row, :] = up
        ascending_order[row, :] = up_order
        down, down_order = torch.sort(x[row, :], dim=-1, descending=True)
        descending[row, :] = down
        descending_order[row, :] = down_order
        low, low_order = torch.topk(x[row, :], 3, dim=-1, largest=False)
        smallest[row, :] = low
        smallest_order[row, :] = low_order
        high, high_order = torch.topk(x[row, :], 3, dim=-1)
        largest[row, :] = high
        largest_order[row, :] = high_order
    return (
        ascending,
        ascending_order,
        descending,
        descending_order,
        smallest,
        smallest_order,
        largest,
        largest_order,
    )


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _row_selected_values(x: torch.Tensor):
    m, n = x.shape
    ascending = torch.empty_like(x)
    descending = torch.empty_like(x)
    smallest = torch.empty((m, 3), dtype=x.dtype, device=x.device)
    largest = torch.empty((m, 3), dtype=x.dtype, device=x.device)
    for row in hl.tile(m):
        ascending[row, :] = torch.sort(x[row, :], dim=-1).values
        descending[row, :] = torch.sort(x[row, :], dim=-1, descending=True).values
        smallest[row, :] = torch.topk(x[row, :], 3, dim=-1, largest=False).values
        largest[row, :] = torch.topk(x[row, :], 3, dim=-1).values
    return ascending, descending, smallest, largest


_SIGNED_OF_SIZE = {2: torch.int16, 4: torch.int32, 8: torch.int64}

# NaNs of either sign with payloads of their own, quiet and signaling.
_NAN_BITS = {
    torch.float16: (0xFE05, 0x7C01, 0xFC03),
    torch.bfloat16: (0xFFC5, 0x7F81, 0xFF83),
    torch.float32: (0xFFC00005, 0x7F800001, 0xFF800003),
    torch.float64: (0xFFF8000000000005, 0x7FF0000000000001, 0xFFF0000000000003),
}


def _interpret_on(backend, kernel, inputs, path, monkeypatch):
    """Run ``kernel``, a Triton kernel of this module, compiled for
    ``backend`` from its default config, on ``inputs`` in Triton's CPU
    interpreter."""
    with patch.dict(os.environ, {"ENABLE_TILE": "1"} if backend == "tileir" else {}):
        if backend != "triton":
            kernel = helion.kernel(
                kernel.fn, backend=backend, static_shapes=True, autotune_effort="none"
            )
        bound = kernel._bind_isolated(inputs)
        code = bound.to_code(bound.config_spec.default_config())
        # TileIR cannot legalize gather.
        assert backend != "tileir" or "tl.gather" not in code
        return interpret_triton_selection(code, inputs, path, monkeypatch)


def _bits(x: torch.Tensor) -> torch.Tensor:
    """The bit patterns of x, as signed integers of its width."""
    return x.view(_SIGNED_OF_SIZE[x.element_size()])


def _nans(dtype: torch.dtype) -> torch.Tensor:
    width = dtype.itemsize * 8
    signed = [bits - (bits >> (width - 1) << width) for bits in _NAN_BITS[dtype]]
    return torch.tensor(signed, dtype=_SIGNED_OF_SIZE[dtype.itemsize]).view(dtype)


def _padded_rows(dtype: torch.dtype) -> torch.Tensor:
    """Rows of 17 elements, which a block of 32 lanes holds, where zero padding
    would sort among the elements: positive ones (zeros first ascending),
    negative ones (zeros first descending), and ties with the extremes of the
    dtype (for floating point infinities, signed zeros and NaNs of either sign
    with payloads of their own)."""
    positive = torch.arange(17) * 5 % 7 + 1
    negative = -(torch.arange(17) * 3 % 5 + 1)
    if dtype.is_floating_point:
        nan, inf = float("nan"), float("inf")
        mixed = torch.tensor(
            [nan, 3, -inf, -0.0, 0, inf, -2, nan, 0, -0.0, 3, -2, 1, -1, inf, -inf, nan]
        ).to(dtype)
        _bits(mixed)[mixed.isnan()] = _bits(_nans(dtype))
    else:
        low, high = torch.iinfo(dtype).min, torch.iinfo(dtype).max
        mixed = torch.tensor(
            [high, 3, low, 0, 0, high, -2, low, 0, 3, -2, 1, -1, high, low, 5, -5],
            dtype=dtype,
        )
    return torch.stack([positive.to(dtype), negative.to(dtype), mixed])


def _stable_selections(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """_row_selections in eager: NaNs order above infinity, equal elements
    keep their input order, and top-3 takes the first three of a stable sort."""
    up = torch.sort(x, dim=-1, stable=True)
    down = torch.sort(x, dim=-1, descending=True, stable=True)
    return (
        *up,
        *down,
        up.values[:, :3],
        up.indices[:, :3],
        down.values[:, :3],
        down.indices[:, :3],
    )


def _assert_selections(x, actual, expected):
    """(values, indices) pairs match eager's, and float values are the bits of
    the elements their indices name, signed zeros and NaN payloads included."""
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0, equal_nan=True)
    if x.dtype.is_floating_point:
        for values, indices in zip(actual[::2], actual[1::2], strict=True):
            assert torch.equal(_bits(values), _bits(x).gather(-1, indices))


def _assert_selected_values(actual, expected):
    """Values-only selections match eager's and hold the same bits, NaN signs
    and payloads included, in any order among elements that compare equal."""
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0, equal_nan=True)
        if result.dtype.is_floating_point:
            assert torch.equal(
                _bits(result).sort(dim=-1).values, _bits(reference).sort(dim=-1).values
            )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    # Packed value/index keys for the floats of up to 32 bits and for
    # integers (without used indices, the sorts and the integer top-ks order
    # images of the values' own bits, 16-bit ones too, as FP16 to FP32
    # conversion drops NaN payloads on GPUs, while float top-k keeps the
    # keys); ranks for 64-bit integer and float values.
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.int32,
        torch.int64,
        torch.float64,
    ],
)
@skipIfRefEager("eager's unstable sort and top-k order ties their own way")
@skipIfTileIR(
    "the kernels name the Triton backend, which gathers the selected values; "
    "this job's TileIR toolchain does not legalize tt.gather"
)
def test_selection_ignores_padding_lanes(dtype):
    x = _padded_rows(dtype).to(DEVICE)
    expected = _stable_selections(x)
    _assert_selections(x, _row_selections(x), expected)
    # Selections whose indices go unused order the values alone.
    _assert_selected_values(_row_selected_values(x), expected[::2])


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@skipIfRefEager("executes generated source through Triton's CPU interpreter")
def test_selected_values_keep_their_bits(cpu_codegen, dtype, tmp_path, monkeypatch):
    # The CPU lane's view of the values-only half of the GPU test above.
    x = _padded_rows(dtype)
    bound = _row_selected_values._bind_isolated((x,))
    actual = interpret_triton_selection(
        bound.to_code(bound.config_spec.default_config()),
        (x,),
        tmp_path / "selected_values.py",
        monkeypatch,
    )
    _assert_selected_values(actual, _stable_selections(x)[::2])


@skipIfRefEager("inspects generated source")
def test_selection_without_indices_orders_values_alone(cpu_codegen):
    def code(kernel, dtype):
        bound = kernel._bind_isolated((torch.ones(3, 17, dtype=dtype),))
        return bound.to_code(bound.config_spec.default_config())

    # Without used indices, 32-bit values sort as 32-bit images rather than
    # value/index keys; top-k keeps its keys to gather its k outputs.
    values_only = code(_row_selected_values, torch.float32)
    assert "sort_keys" not in values_only
    assert values_only.count("tl.gather(") == 2
    assert "sort_keys" in code(_row_selections, torch.float32)
    # 64-bit values skip the quadratic ranks behind the indices, and used
    # indices gather the values rather than sorting them too.
    for dtype in (torch.int64, torch.float64):
        assert "tl.sum(" not in code(_row_selected_values, dtype)
        with_indices = code(_row_selections, dtype)
        assert "tl.sum(" in with_indices
        assert "tl.sort(" not in with_indices
        assert "tl.topk(" not in with_indices


# Packed keys for float32; ranks for float64, whose values must still be the
# elements their indices name.
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@skipIfRefEager("executes generated TileIR source through Triton's CPU interpreter")
def test_tileir_selection_ignores_padding_lanes(
    cpu_codegen, dtype, tmp_path, monkeypatch
):
    x = _padded_rows(dtype)
    actual = _interpret_on(
        "tileir", _row_selections, (x,), tmp_path / "tileir_selection.py", monkeypatch
    )
    _assert_selections(x, actual, _stable_selections(x))


def _narrow_rows(dtype: torch.dtype) -> torch.Tensor:
    """Two 17-element rows with ties and the extremes of ``dtype``. Triton's
    CPU interpreter decodes float8_e4m3fn NaNs as +-480, so they stay out."""
    if dtype == torch.bool:
        return torch.stack([torch.arange(17) % 3 == 0, torch.arange(17) % 2 == 1])
    if dtype.is_floating_point:
        row = torch.tensor(
            [3, 0.25, -448, -0.0, 0, 448, -2, 3, 0, -0.0, 3, -2, 1, -1, 448, -448, 0.5]
        )
    else:
        low, high = torch.iinfo(dtype).min, torch.iinfo(dtype).max
        row = torch.tensor(
            [high, 3, low, 0, 0, high, 2, low, 0, 3, 5, 1, 7, high, low, 5, 6]
        )
    return torch.stack([row, row.flip(0)]).to(dtype)


def _assert_narrow_selections(x, selections, selected_values):
    """_row_selections and _row_selected_values of the one-byte ``x`` match
    eager's over FP32, which holds every value of these dtypes and sorts
    stably: the same indices, and values that are the elements their indices
    name, signed zeros included."""
    expected = _stable_selections(x.to(torch.float32))
    for values, indices, reference, order in zip(
        selections[::2], selections[1::2], expected[::2], expected[1::2], strict=True
    ):
        assert torch.equal(indices, order)
        assert torch.equal(
            values.view(torch.uint8), x.view(torch.uint8).gather(-1, indices)
        )
        assert torch.equal(values.to(torch.float32), reference)
    for values, reference in zip(selected_values, expected[::2], strict=True):
        assert torch.equal(values.to(torch.float32), reference)


# Bools and uint8 take the unsigned images, int8 widens and truncates, and
# float8, which has no bit-exact image, goes through packed keys in every
# selection and reads its values at their indices: by tl.gather, or on
# TileIR as 8-bit payloads.
@pytest.mark.parametrize(
    ("dtype", "backend"),
    [
        (torch.bool, "triton"),
        (torch.uint8, "triton"),
        (torch.int8, "triton"),
        (torch.float8_e4m3fn, "triton"),
        (torch.float8_e4m3fn, "tileir"),
    ],
)
@skipIfRefEager("executes generated selections through Triton's CPU interpreter")
def test_narrow_values_select_like_eager(
    cpu_codegen, dtype, backend, tmp_path, monkeypatch
):
    x = _narrow_rows(dtype)
    selections = _interpret_on(
        backend, _row_selections, (x,), tmp_path / "narrow_selections.py", monkeypatch
    )
    selected_values = _interpret_on(
        backend, _row_selected_values, (x,), tmp_path / "narrow_values.py", monkeypatch
    )
    _assert_narrow_selections(x, selections, selected_values)


# int8 images and float8's casts to FP32 and gathers, compiled for a GPU; the
# interpreter above does not run those lowerings as a GPU does.
@pytest.mark.cuda
@onlyOn(["cuda", "rocm", "xpu"])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
@skipIfRefEager("eager sorts neither float8 nor ties in a stable order")
@skipIfTileIR(
    "the kernels name the Triton backend, which gathers the selected values; "
    "this job's TileIR toolchain does not legalize tt.gather"
)
def test_narrow_values_select_like_eager_on_gpu(dtype):
    if (
        dtype == torch.float8_e4m3fn
        and DEVICE.type == "cuda"
        and torch.cuda.get_device_capability() < (8, 9)
    ):
        pytest.skip("Triton's fp8e4nv needs CUDA capability 8.9")
    if dtype == torch.float8_e4m3fn and DEVICE.type == "xpu":
        pytest.skip("XPU orders float8 ties unlike eager")
    x = _narrow_rows(dtype).to(DEVICE)
    _assert_narrow_selections(x, _row_selections(x), _row_selected_values(x))


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _divided_sort(x: torch.Tensor, divisor: torch.Tensor):
    values = torch.empty_like(x)
    widened = torch.empty(x.size(), dtype=torch.float32, device=x.device)
    indices = torch.empty(x.size(), dtype=torch.int64, device=x.device)
    for row in hl.tile(x.size(0)):
        sorted_values, order = torch.sort(x[row, :] / divisor[row, :], dim=-1)
        values[row, :] = sorted_values
        # No store rounds these: the sort must return the rounded values.
        widened[row, :] = sorted_values.to(torch.float32)
        indices[row, :] = order
    return values, widened, indices


def _divided_rows(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows and divisors of 3 whose quotients differ in FP32 but tie in pairs
    once rounded to ``dtype`` (1538 / 3 and 1537 / 3 round to 512.5 in
    float16; 388 / 3 and 386 / 3 to 129 in bfloat16)."""
    start = 1538 if dtype == torch.float16 else 388
    x = (start - torch.arange(34)).to(dtype).view(2, 17)
    return x, torch.full_like(x, 3)


def _assert_divided_sort(x, divisor, values, widened, indices) -> None:
    # The division keeps an FP32 quotient, but ties keep their input order,
    # as eager's stable sort of the rounded quotients does, and the values
    # are the rounded quotients wherever they go.
    expected = torch.sort(x / divisor, dim=-1, stable=True)
    assert torch.equal(indices, expected.indices)
    assert torch.equal(values, expected.values)
    assert torch.equal(widened, expected.values.to(torch.float32))


# tl.gather reads the values, or TileIR's per-slot payloads.
@pytest.mark.parametrize("backend", ["triton", "tileir"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@skipIfRefEager("executes generated sorts through Triton's CPU interpreter")
def test_sort_indices_follow_rounded_values(
    cpu_codegen, backend, dtype, tmp_path, monkeypatch
):
    inputs = _divided_rows(dtype)
    results = _interpret_on(
        backend, _divided_sort, inputs, tmp_path / "divided_sort.py", monkeypatch
    )
    _assert_divided_sort(*inputs, *results)


@pytest.mark.cuda
@onlyOn(["cuda", "rocm", "xpu"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@skipIfRefEager("eager's unstable sort orders ties its own way")
@skipIfTileIR(
    "the kernels name the Triton backend, which gathers the selected values; "
    "this job's TileIR toolchain does not legalize tt.gather"
)
def test_sort_indices_follow_rounded_values_on_gpu(dtype):
    inputs = tuple(t.to(DEVICE) for t in _divided_rows(dtype))
    _assert_divided_sort(*inputs, *_divided_sort(*inputs))


def _jagged_sorts(x: torch.Tensor, lengths: torch.Tensor):
    ascending = torch.zeros_like(x)
    descending = torch.zeros_like(x)
    order = torch.zeros(x.size(), dtype=torch.int64, device=x.device)
    for tile_b in hl.tile(x.size(0)):
        row_lengths = lengths[tile_b]
        for tile_k in hl.jagged_tile(row_lengths):
            ascending[tile_b, tile_k] = torch.sort(x[tile_b, tile_k], dim=-1).values
            down, down_order = torch.sort(x[tile_b, tile_k], dim=-1, descending=True)
            descending[tile_b, tile_k] = down
            order[tile_b, tile_k] = down_order
    return ascending, descending, order


# Packed keys and ranks, each with and without used indices.
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
@skipIfRefEager("executes generated jagged sorts through Triton's CPU interpreter")
def test_sort_inside_a_jagged_tile(cpu_codegen, dtype, tmp_path, monkeypatch):
    # A jagged tile's mask spans its parent's rows, [rows, columns]. Each
    # 4-wide tile of a row sorts the elements before the row's length.
    x = _ties((5, 11), dtype)
    lengths = torch.tensor([11, 3, 0, 7, 5])
    bound = helion.kernel(
        _jagged_sorts, backend="triton", static_shapes=True, autotune_effort="none"
    )._bind_isolated((x, lengths))
    config = bound.config_spec.default_config()
    config.config["block_sizes"] = [2, 4]
    ascending, descending, order = interpret_triton_selection(
        bound.to_code(config), (x, lengths), tmp_path / "jagged_sort.py", monkeypatch
    )
    for row, length in enumerate(lengths.tolist()):
        for start in range(0, length, 4):
            tile = slice(start, min(start + 4, length))
            _assert_selections(
                x[row, tile],
                (descending[row, tile], order[row, tile]),
                torch.sort(x[row, tile], descending=True, stable=True),
            )
            _assert_selected_values(
                (ascending[row, tile],), (torch.sort(x[row, tile]).values,)
            )
        # The lanes past the row's length are not stored.
        for result in (ascending, descending, order):
            assert not result[row, length:].any()


def _ties(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Elements of both signs with many ties; for floating point also signed
    zeros and NaNs of either sign with payloads of their own."""
    x = (torch.arange(torch.Size(shape).numel()).reshape(shape) * 7 % 11 - 5).to(dtype)
    if dtype.is_floating_point:
        x[..., 1::8] = -0.0
        nans = _bits(_nans(dtype))
        for i, column in enumerate(range(5, shape[-1], 12)):
            _bits(x)[..., column] = nans[i % len(nans)]
    return x


def _tile_sort(x: torch.Tensor):
    values = torch.empty_like(x)
    indices = torch.empty(x.size(), dtype=torch.int64, device=x.device)
    for tile_m, tile_n in hl.tile(x.size()):
        sorted_values, order = torch.sort(x[tile_m, tile_n], dim=-1, descending=True)
        values[tile_m, tile_n] = sorted_values
        indices[tile_m, tile_n] = order
    return values, indices


# Packed keys, and ranks for 64-bit integers and floats.
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.float64])
@skipIfRefEager("executes generated selection over a tile through the CPU interpreter")
def test_sort_indices_over_a_partial_tile(cpu_codegen, dtype, tmp_path, monkeypatch):
    # 48-element rows in tiles of 32: the second tile holds 16 elements and 16
    # lanes past the end of the row, which take no rank. Each tile sorts on its
    # own; its indices count from the tile's start.
    x = _ties((5, 48), dtype)
    bound = helion.kernel(
        _tile_sort, backend="triton", static_shapes=True, autotune_effort="none"
    )._bind_isolated((x,))
    config = bound.config_spec.default_config()
    config.config["block_sizes"] = [8, 32]
    values, indices = interpret_triton_selection(
        bound.to_code(config), (x,), tmp_path / "tile_sort.py", monkeypatch
    )
    for start in (0, 32):
        tile = slice(start, start + 32)
        _assert_selections(
            x[:, tile],
            (values[:, tile], indices[:, tile]),
            torch.sort(x[:, tile], dim=-1, descending=True, stable=True),
        )


def _tile_topk(x: torch.Tensor):
    values = torch.empty((x.size(0), 4), dtype=x.dtype, device=x.device)
    indices = torch.empty((x.size(0), 4), dtype=torch.int64, device=x.device)
    for tile_m, tile_n in hl.tile(x.size()):
        selected, order = torch.topk(x[tile_m, tile_n], 4, dim=-1, largest=False)
        values[tile_m, :] = selected
        indices[tile_m, :] = order
    return values, indices


# Packed keys for float32 and int32, ranks for int64.
@pytest.mark.parametrize(
    ("operation", "dtype"),
    [("sort", torch.float32), ("topk", torch.int32), ("topk", torch.int64)],
)
@skipIfRefEager("executes generated selection over a tile through the CPU interpreter")
def test_selection_indices_over_a_tile(
    cpu_codegen, operation, dtype, tmp_path, monkeypatch
):
    # The positions behind the indices span the selected value's last dim:
    # the tile's block of 8, not the size hint of its extent.
    if operation == "sort":
        x = torch.randn(8, 32, dtype=dtype)
        kernel = _tile_sort
    else:
        x = torch.randperm(64).to(dtype).view(8, 8)
        kernel = _tile_topk
    bound = helion.kernel(
        kernel, backend="triton", static_shapes=True, autotune_effort="none"
    )._bind_isolated((x,))
    config = bound.config_spec.default_config()
    config.config["block_sizes"] = [2, 8]
    values, indices = interpret_triton_selection(
        bound.to_code(config), (x,), tmp_path / "tile_selection.py", monkeypatch
    )
    if operation == "sort":
        # Each 8-wide tile of a 32-wide row sorts on its own; its indices
        # count from the tile's start.
        for start in range(0, 32, 8):
            tile = slice(start, start + 8)
            _assert_selections(
                x[:, tile],
                (values[:, tile], indices[:, tile]),
                torch.sort(x[:, tile], dim=-1, descending=True, stable=True),
            )
    else:
        _assert_selections(
            x, (values, indices), torch.topk(x, 4, dim=-1, largest=False)
        )


def _batched_selections(x: torch.Tensor):
    batches, rows, n = x.shape
    values = torch.empty_like(x)
    indices = torch.empty(x.size(), dtype=torch.int64, device=x.device)
    smallest = torch.empty((batches, rows, 3), dtype=x.dtype, device=x.device)
    smallest_order = torch.empty((batches, rows, 3), dtype=torch.int64, device=x.device)
    for batch, row in hl.tile([batches, rows]):
        sorted_values, order = torch.sort(x[batch, row, :], dim=-1)
        values[batch, row, :] = sorted_values
        indices[batch, row, :] = order
        low, low_order = torch.topk(x[batch, row, :], 3, dim=-1, largest=False)
        smallest[batch, row, :] = low
        smallest_order[batch, row, :] = low_order
    return values, indices, smallest, smallest_order


# Packed keys, and ranks for 64-bit integers and floats.
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.float64])
@skipIfRefEager("executes generated dynamic-shape selections through the interpreter")
def test_selections_over_3d_values_of_dynamic_width(
    cpu_codegen, dtype, tmp_path, monkeypatch
):
    # Two tiled dims of blocks 2 make each value 3-D, with partial tiles in
    # both. One kernel, bound at width 17, serves every width.
    bound = helion.kernel(
        _batched_selections,
        backend="triton",
        static_shapes=False,
        autotune_effort="none",
    )._bind_isolated((_ties((3, 5, 17), dtype),))
    config = bound.config_spec.default_config()
    config.config["block_sizes"] = [2, 2]
    code = bound.to_code(config)
    for width in (17, 19, 33):
        x = _ties((3, 5, width), dtype)
        actual = interpret_triton_selection(
            code, (x,), tmp_path / "batched_selections.py", monkeypatch
        )
        up = torch.sort(x, dim=-1, stable=True)
        expected = (*up, up.values[..., :3], up.indices[..., :3])
        _assert_selections(x, actual, expected)


def _sum_combine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # noqa: FURB118
    return a + b


def _max_combine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.maximum(a, b)


def _or_combine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # noqa: FURB118
    return a | b


def _sum_pairs(
    left: tuple[torch.Tensor, torch.Tensor], right: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    return left[0] + right[0], left[1] + right[1]


@skipIfRefEager("executes generated source through Triton's CPU interpreter")
def test_hl_reduce_over_a_top_k_takes_its_other_past_k(
    cpu_codegen, tmp_path, monkeypatch
):
    """``torch.topk(v, 3)`` holds its three results in four slots, the fourth
    the next element in order.  ``hl.reduce`` over them takes its ``other``
    in that slot, as it does in the lanes past a padded ``hl.arange``, and
    not the fourth largest element."""

    def reduced(x: torch.Tensor, src: torch.Tensor):
        m = x.size(0)
        three = torch.zeros([m], dtype=x.dtype, device=x.device)
        order = torch.zeros([m], dtype=torch.int64, device=x.device)
        five = torch.zeros([m], dtype=x.dtype, device=x.device)
        lowest = torch.zeros([m], dtype=x.dtype, device=x.device)
        least = torch.zeros([m], dtype=x.dtype, device=x.device)
        four = torch.zeros([m], dtype=x.dtype, device=x.device)
        for tile in hl.tile(m):
            v = src[hl.arange(8)]
            top = torch.topk(v, 3)
            zero = x[tile] * 0
            three[tile] = hl.reduce(_sum_combine, top.values + 1.0, other=0.0) + zero
            order[tile] = (
                hl.reduce(_sum_combine, top.indices + 1, other=0) + tile.index * 0
            )
            five[tile] = (
                hl.reduce(_sum_combine, torch.topk(v, 5).values, other=0.0) + zero
            )
            # The eighth slot's element, the smallest, 0, would win the max.
            lowest[tile] = (
                hl.reduce(_max_combine, -torch.topk(v, 6).values, other=float("-inf"))
                + zero
            )
            low = torch.topk(v, 3, largest=False).values
            least[tile] = hl.reduce(_sum_combine, low + 1.0, other=0.0) + zero
            # A power of two has no slot to spare.
            four[tile] = (
                hl.reduce(_sum_combine, torch.topk(v, 4).values, other=0.0) + zero
            )
        return three, order, five, lowest, least, four

    def reduced_pairs(x: torch.Tensor, src: torch.Tensor):
        m = x.size(0)
        plus_one = torch.zeros([m], dtype=x.dtype, device=x.device)
        twice = torch.zeros([m], dtype=x.dtype, device=x.device)
        for tile in hl.tile(m):
            top = torch.topk(src[hl.arange(8)], 3).values
            a, b = hl.reduce(_sum_pairs, (top + 1.0, top * 2.0), other=(0.0, 0.0))
            plus_one[tile] = a + x[tile] * 0
            twice[tile] = b + x[tile] * 0
        return plus_one, twice

    def reduced_integers(x: torch.Tensor, src: torch.Tensor):
        # A float ``other`` for integer values: the fill has their dtype, as
        # a float literal would make the block float32.
        m = x.size(0)
        largest = torch.zeros([m], dtype=torch.int64, device=x.device)
        bits = torch.zeros([m], dtype=torch.int64, device=x.device)
        for tile in hl.tile(m):
            top = torch.topk(src[hl.arange(8)], 3).values
            largest[tile] = hl.reduce(_max_combine, top, other=0.0) + tile.index * 0
            bits[tile] = hl.reduce(_or_combine, top, other=0.0) + tile.index * 0
        return largest, bits

    def run(kernel, name, src):
        bound = helion.kernel(
            kernel, backend="triton", static_shapes=True, autotune_effort="none"
        )._bind_isolated((x, src))
        code = bound.to_code(bound.config_spec.default_config())
        return code, interpret_triton_selection(
            code, (x, src), tmp_path / f"{name}.py", monkeypatch
        )

    x = torch.arange(6, dtype=torch.float32)
    src = torch.tensor([2.0, 3.0, 1.0, 3.0, 2.0, 1.0, 5.0, 0.0])
    code, (three, order, five, lowest, least, four) = run(reduced, "reduced", src)

    def every_row(value: torch.Tensor) -> torch.Tensor:
        return value.expand(x.size(0)).to(torch.float64)

    top = torch.topk(src, 3)
    assert torch.equal(three.double(), every_row((top.values + 1.0).sum()))
    assert torch.equal(order.double(), every_row((top.indices + 1).sum()))
    assert torch.equal(five.double(), every_row(torch.topk(src, 5).values.sum()))
    assert torch.equal(lowest.double(), every_row((-torch.topk(src, 6).values).amax()))
    low = torch.topk(src, 3, largest=False).values
    assert torch.equal(least.double(), every_row((low + 1.0).sum()))
    assert torch.equal(four.double(), every_row(torch.topk(src, 4).values.sum()))
    assert "tl.arange(0, 4) < 4" not in code
    _, (plus_one, twice) = run(reduced_pairs, "reduced_pairs", src)
    assert torch.equal(plus_one.double(), every_row((top.values + 1.0).sum()))
    assert torch.equal(twice.double(), every_row((top.values * 2.0).sum()))
    # 2**24 + 1 is no float32.
    whole = torch.tensor([16777217, 3, 2, 0, 0, 0, 0, 0])
    code, (largest, bits) = run(reduced_integers, "reduced_integers", whole)
    assert largest.tolist() == [16777217] * 6
    assert bits.tolist() == [16777217 | 3 | 2] * 6
    # An integer fill: Triton takes no ``tl.full`` of a float for an integer
    # dtype but zero, which its CPU interpreter does not show.
    fills = r"tl\.arange\(0, 4\) < 3, \w+, (tl\.full\(\[\], [^)]+\))\)"
    assert re.findall(fills, code) == ["tl.full([], 0, tl.int64)"] * 2


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _rows_top_k_reduced(x: torch.Tensor):
    m = x.size(0)
    three = torch.zeros([m], dtype=x.dtype, device=x.device)
    lowest = torch.zeros([m], dtype=x.dtype, device=x.device)
    order = torch.zeros([m], dtype=torch.int64, device=x.device)
    four = torch.zeros([m], dtype=x.dtype, device=x.device)
    for tile in hl.tile(m):
        top = torch.topk(x[tile, :], 3, dim=-1)
        three[tile] = hl.reduce(_sum_combine, top.values + 1.0, dim=-1, other=0.0)
        order[tile] = hl.reduce(_sum_combine, top.indices + 1, dim=-1, other=0)
        lowest[tile] = hl.reduce(
            _max_combine,
            -torch.topk(x[tile, :], 6, dim=-1).values,
            dim=-1,
            other=float("-inf"),
        )
        four[tile] = hl.reduce(
            _sum_combine, torch.topk(x[tile, :], 4, dim=-1).values, dim=-1, other=0.0
        )
    return three, order, lowest, four


@skipIfRefEager("inspects generated source")
def test_the_tile_mask_of_a_top_k_covers_its_slots(cpu_codegen):
    """The values of ``torch.topk(x[tile, :], 3)`` are typed ``[block, 3]``
    and held in ``[block, 4]``: their tile's mask is broadcast to the shape
    of the value it masks, as ``[block, 3]`` is no block shape."""
    bound = _rows_top_k_reduced._bind_isolated((torch.zeros([6, 8]),))
    code = bound.to_code(bound.config_spec.default_config())
    assert re.search(r"tl\.broadcast_to\(mask_\d+\[:, None\], \w+\.shape\)", code)
    assert "[_BLOCK_SIZE_0, 3]" not in code


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@skipIfRefEager("eager's top-k has no slots past k")
@skipIfTileIR(
    "the kernels name the Triton backend, which gathers the selected values; "
    "this job's TileIR toolchain does not legalize tt.gather"
)
def test_hl_reduce_along_a_top_k_of_rows_on_gpu():
    # Rows with distinct elements, in no order, and a partial last tile.
    x = (torch.arange(48, dtype=torch.float32).reshape(6, 8) * 7.0) % 11.0
    x = (x + torch.arange(8, dtype=torch.float32) * 0.125).to(DEVICE)
    three, order, lowest, four = _rows_top_k_reduced(x)
    top = torch.topk(x, 3, dim=-1)
    torch.testing.assert_close(three, (top.values + 1.0).sum(-1))
    assert torch.equal(order, (top.indices + 1).sum(-1))
    assert torch.equal(lowest, (-torch.topk(x, 6, dim=-1).values).amax(-1))
    torch.testing.assert_close(four, torch.topk(x, 4, dim=-1).values.sum(-1))


def _bool_or(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a | b) == True  # noqa: E712


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _integers_reduced_with_a_float_other(xi: torch.Tensor, isrc: torch.Tensor):
    m, n = xi.shape
    lanes = torch.empty([m], dtype=xi.dtype, device=xi.device)
    slots = torch.zeros([m], dtype=torch.int64, device=xi.device)
    rows = torch.zeros([n], dtype=xi.dtype, device=xi.device)
    for i in hl.grid(m):
        # 56 lanes past the range of 200 each count the 1.
        row = hl.load(xi, [i, hl.arange(200)])
        lanes[i] = hl.reduce(_sum_combine, row, dim=0, other=1.0)
    for tile in hl.tile(m):
        top = torch.topk(isrc[hl.arange(8)], 3).values
        slots[tile] = hl.reduce(_sum_combine, top, other=1.0) + tile.index * 0
    for tile in hl.tile(m, block_size=32):
        # Sixteen rows in a tile of 32: the masked rows each count the 1.
        rows[:] = rows[:] + hl.reduce(_sum_combine, xi[tile, :], dim=0, other=1.0)
    return lanes, slots, rows


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _bools_of_a_top_k_reduced(xi: torch.Tensor, src: torch.Tensor):
    out = torch.zeros([xi.size(0)], dtype=torch.bool, device=xi.device)
    for tile in hl.tile(xi.size(0)):
        positive = torch.topk(src[hl.arange(8)], 3).values > 0
        out[tile] = hl.reduce(_bool_or, positive) | (tile.index < 0)
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _negative_byte_fill(x: torch.Tensor, fill: hl.constexpr) -> torch.Tensor:
    out = x.new_empty((x.size(1),))
    for t in hl.tile(x.size(0), block_size=8):
        out[:] = hl.reduce(_sum_combine, x[t, :], dim=0, other=fill)
    return out


@skipIfRefEager("inspects generated source")
def test_negative_byte_fills_use_unsigned_literals(cpu_codegen):
    x = torch.ones((6, 16), dtype=torch.uint8)
    for fill in (-255, -128, -1):
        b = _negative_byte_fill._bind_isolated((x, fill))
        code = b.to_code(b.config_spec.default_config())
        expected = x.new_full((), fill).item()
        assert f"tl.full([], {expected}, tl.uint8)" in code


@skipIfRefEager("inspects generated source")
@pytest.mark.parametrize("first, second", [(-1, -1.0), (-1.0, -1)])
def test_integer_and_float_byte_fills_keep_distinct_masks(cpu_codegen, first, second):
    @helion.kernel(backend="triton", static_shapes=True)
    def reduce_pair(x, a: hl.constexpr, b: hl.constexpr):
        out = x.new_empty((2, x.size(1)))
        for t in hl.tile(x.size(0), block_size=8):
            row = x[t, :]
            out[0, :] = hl.reduce(_sum_combine, row, dim=0, other=a)
            out[1, :] = hl.reduce(_sum_combine, row, dim=0, other=b)
        return out

    bound = reduce_pair._bind_isolated(
        (torch.ones((6, 16), dtype=torch.uint8), first, second)
    )
    code = bound.to_code(bound.config_spec.default_config())
    assert "tl.full([], 255, tl.uint8)" in code
    assert "tl.full([], -1.0, tl.uint8)" in code


@skipIfRefEager("inspects generated source")
def test_negative_byte_fill_launch_options_follow_triton_jit(
    cpu_codegen: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Even with backend="triton" on the kernel, the TileIR fork can send
    # the reduction helper to either compiler in the same process.
    @dataclass
    class CUDAOptions:
        enable_reflect_ftz: bool = True

    @dataclass
    class TileIROptions:
        occupancy: int = 1

    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setitem(
        sys.modules,
        "triton.backends.nvidia.compiler",
        SimpleNamespace(CUDAOptions=CUDAOptions),
    )
    monkeypatch.setitem(
        sys.modules,
        "triton.backends.tileir.compiler",
        SimpleNamespace(TileIROptions=TileIROptions),
    )
    probe = functools.cache(_compat._supported_launch_options.__wrapped__)
    monkeypatch.setattr(_compat, "_supported_launch_options", probe)
    monkeypatch.setattr(
        _compat.triton_jit.JITFunction, "enable_tile", True, raising=False
    )
    with patch.object(_compat.triton_jit, "_is_tileir_enabled", create=True) as enabled:
        # Prime the cache with a CUDA override, then use the TileIR default.
        enabled.return_value = False
        assert _compat.supported_launch_options() == {"enable_reflect_ftz"}
        enabled.side_effect = lambda default: default
        x = torch.ones((6, 16), dtype=torch.uint8)
        bound = _negative_byte_fill._bind_isolated((x, -255))
        code = bound.to_code(bound.config_spec.default_config())
        assert "enable_reflect_ftz" not in code
        assert _compat.supported_launch_options() == {"occupancy"}


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@skipIfRefEager("reference folds do not include the masked rows yet")
def test_negative_byte_fills_on_gpu():
    x = torch.ones((6, 16), device=DEVICE, dtype=torch.uint8)
    for fill in (-255, -1):
        expected = torch.cat((x, x.new_full((2, 16), fill))).sum(0, dtype=x.dtype)
        torch.testing.assert_close(_negative_byte_fill(x, fill), expected)


@skipIfRefEager("inspects generated source")
def test_the_fills_of_integer_and_bool_inputs_have_their_dtype(cpu_codegen):
    """``other=1.0`` for integers is ``1`` in the input's dtype in the lanes
    past a range, in the slots past a top-k's k and in a tile's masked
    lanes, and the default ``other`` of a bool is a bool."""
    xi = torch.zeros([16, 200], dtype=torch.int32)
    bound = _integers_reduced_with_a_float_other._bind_isolated(
        (xi, torch.zeros([8], dtype=torch.int64))
    )
    code = bound.to_code(bound.config_spec.default_config())
    # The range's lanes and the tile's rows, each through its tile mask.
    assert code.count("tl.full([], 1, tl.int32)") == 2
    assert "tl.full([], 1.0" not in code
    slots = r"tl\.arange\(0, 4\) < 3, \w+, (tl\.full\(\[\], [^)]+\))\)"
    assert re.findall(slots, code) == ["tl.full([], 1, tl.int64)"]
    bound = _bools_of_a_top_k_reduced._bind_isolated((xi, torch.zeros([8])))
    code = bound.to_code(bound.config_spec.default_config())
    assert re.findall(slots, code) == ["tl.full([], 0, tl.int1)"]

    def a_range_no_slice_shares(xi: torch.Tensor):
        # No dim of the kernel has 100 elements, so the lanes past the range
        # are masked where they are reduced and not by a tile's mask.
        counts = torch.empty([xi.size(0)], dtype=xi.dtype, device=xi.device)
        for i in hl.grid(xi.size(0)):
            row = hl.load(xi, [i, hl.arange(100)])
            counts[i] = hl.reduce(_sum_combine, row, dim=0, other=1.0)
        return counts

    bound = helion.kernel(
        a_range_no_slice_shares,
        backend="triton",
        static_shapes=True,
        autotune_effort="none",
    )._bind_isolated((xi,))
    code = bound.to_code(bound.config_spec.default_config())
    lanes = r"tl\.arange\(0, 128\) < 100, \w+, (tl\.full\(\[\], [^)]+\))\)"
    assert re.findall(lanes, code) == ["tl.full([], 1, tl.int32)"]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@skipIfRefEager("eager has no masked lanes for other to fill")
@skipIfTileIR(
    "the kernels name the Triton backend, which gathers the selected values; "
    "this job's TileIR toolchain does not legalize tt.gather"
)
def test_hl_reduce_fills_masked_lanes_in_the_inputs_kind_on_gpu():
    """Triton itself rejects ``tl.full([], 1.0, tl.int32)`` and a bool
    combine of a block that an integer literal made int32; its CPU
    interpreter takes both."""
    torch.manual_seed(0)
    xi = torch.randint(-5, 5, (16, 200), dtype=torch.int32, device=DEVICE)
    isrc = torch.tensor([16777217, 3, 2, 0, 0, 0, 0, 0], device=DEVICE)
    lanes, slots, rows = _integers_reduced_with_a_float_other(xi, isrc)
    assert torch.equal(lanes, xi.sum(-1, dtype=torch.int32) + 56)
    assert slots.tolist() == [16777217 + 3 + 2 + 1] * 16
    assert torch.equal(rows, xi.sum(0, dtype=torch.int32) + 16)
    src = torch.arange(1.0, 9.0, device=DEVICE)
    assert _bools_of_a_top_k_reduced(xi, src).all()


@skipIfRefEager("executes generated sorts through the CPU interpreter")
def test_sort_beside_a_flattened_tile(cpu_codegen, tmp_path, monkeypatch):
    # flatten_loops makes the two tile dims one dimension of the value. Rows
    # behind it sort on their own; a sort along it would run across the tile,
    # so it pins the loop unflattened, and codegen refuses one that still
    # reaches it.
    def sort_rows(x: torch.Tensor):
        values = torch.empty_like(x)
        indices = torch.empty(x.size(), dtype=torch.int64, device=x.device)
        for batch, row in hl.tile(x.shape[:-1]):
            sorted_values, order = torch.sort(x[batch, row, :], dim=-1)
            values[batch, row, :] = sorted_values
            indices[batch, row, :] = order
        return values, indices

    def sort_tiles(x: torch.Tensor):
        values = torch.empty_like(x)
        for tile_a, tile_b in hl.tile(x.size()):
            values[tile_a, tile_b] = torch.sort(x[tile_a, tile_b], dim=-1).values
        return values

    def flattened(kernel, x: torch.Tensor):
        bound = helion.kernel(
            kernel, backend="triton", static_shapes=True, autotune_effort="none"
        )._bind_isolated((x,))
        config = bound.config_spec.default_config()
        config.config.update(block_sizes=[2, 2], flatten_loops=[True])
        return bound, config

    x = torch.randn(2, 4, 17)
    bound, config = flattened(sort_rows, x)
    values, indices = interpret_triton_selection(
        bound.to_code(config), (x,), tmp_path / "flattened_sort.py", monkeypatch
    )
    expected = torch.sort(x, dim=-1, stable=True)
    torch.testing.assert_close(values, expected.values, rtol=0, atol=0)
    torch.testing.assert_close(indices, expected.indices, rtol=0, atol=0)
    bound, config = flattened(sort_tiles, x[0])
    (spec,) = bound.config_spec.flatten_loops
    assert spec.pinned
    with patch("helion._compiler.compile_environment.BlockSizeInfo.pin_unflattened"):
        bound, config = flattened(sort_tiles, x[0])
        with pytest.raises(helion.exc.InvalidConfig, match="dim 1 of a flattened"):
            bound.to_code(config)


@skipIfRefEager("executes generated source through Triton's CPU interpreter")
def test_sort_with_the_stable_flag(cpu_codegen, tmp_path, monkeypatch):
    """``torch.sort(..., stable=True)`` (``aten.sort.stable``) is the sort the
    default overload gets: equal elements keep their input order."""

    def stable(x: torch.Tensor):
        m, n = x.shape
        values = torch.empty_like(x)
        order = torch.empty((m, n), dtype=torch.int64, device=x.device)
        down_order = torch.empty((m, n), dtype=torch.int64, device=x.device)
        for row in hl.tile(m):
            up, up_order = torch.sort(x[row, :], dim=-1, stable=True)
            values[row, :] = up
            order[row, :] = up_order
            down = torch.sort(x[row, :], dim=-1, descending=True, stable=True)
            down_order[row, :] = down.indices
        return values, order, down_order

    def stable_values(x: torch.Tensor):
        values = torch.empty_like(x)
        for row in hl.tile(x.size(0)):
            values[row, :] = torch.sort(x[row, :], dim=-1, stable=True).values
        return values

    def interpret(kernel, x, name):
        bound = helion.kernel(
            kernel, backend="triton", static_shapes=True, autotune_effort="none"
        )._bind_isolated((x,))
        code = bound.to_code(bound.config_spec.default_config())
        return code, interpret_triton_selection(
            code, (x,), tmp_path / name, monkeypatch
        )

    x = _padded_rows(torch.float32)
    expected = _stable_selections(x)
    _, (values, order, down_order) = interpret(stable, x, "stable.py")
    assert torch.equal(order, expected[1])
    assert torch.equal(down_order, expected[3])
    assert torch.equal(_bits(values), _bits(expected[0]))
    # Without used indices too: the zeros and the NaNs stay in input order,
    # where the default overload orders an image of the bits.
    code, values = interpret(stable_values, x, "stable_values.py")
    assert torch.equal(_bits(values), _bits(expected[0]))
    assert "sort_keys" in code and "sort_image" not in code
    # Equal integers are the same bits, so theirs stays the image sort.
    x = _padded_rows(torch.int32)
    code, values = interpret(stable_values, x, "stable_integers.py")
    assert torch.equal(values, _stable_selections(x)[0])
    assert "sort_image" in code and "sort_keys" not in code


@skipIfRefEager("executes generated source through Triton's CPU interpreter")
def test_stable_sort_of_lanes_that_may_be_padding_is_refused(
    cpu_codegen, tmp_path, monkeypatch
):
    """``hl.arange(3)`` and ``hl.zeros([3])`` are four lanes, and a sort would
    order the fourth among the three elements. Where the sort is lowered such
    a dim is typed with its lane count, as a dim of four elements is, and a
    length computed from a block size is padded too. So a sort given
    ``stable`` is lowered only along a tile's or a slice's dim, of a value
    that is computed from no value with another kind of dim, and equals
    eager there."""

    def of_the_range(src: torch.Tensor, x: torch.Tensor):
        order = torch.zeros([3, x.size(0)], dtype=torch.int64, device=x.device)
        for tile in hl.tile(x.size(0)):
            r = hl.arange(3)
            order[r, tile] = torch.sort(src[r], stable=True).indices[:, None]
        return order

    def of_the_shape_of_the_range(src: torch.Tensor, x: torch.Tensor):
        # None of the range's data: no node of the value leads to the range.
        order = torch.zeros([3, x.size(0)], dtype=torch.int64, device=x.device)
        for tile in hl.tile(x.size(0)):
            ones = torch.ones_like(src[hl.arange(3)])
            order[hl.arange(3), tile] = torch.sort(ones, stable=True).indices[:, None]
        return order

    def of_a_tensor_of_three(src: torch.Tensor, x: torch.Tensor):
        # No range in the kernel.
        out = torch.zeros([x.size(0)], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            ones = hl.zeros([3], dtype=x.dtype) + 1.0
            out[tile] = torch.sort(ones, stable=True).values.sum() + x[tile, 0] * 0
        return out

    def of_a_slice_beside_a_range_of_its_length(src: torch.Tensor, x: torch.Tensor):
        # The load through the range of three gives the slice of three columns
        # its four lanes too.
        values = torch.zeros([x.size(0), 3], dtype=x.dtype, device=x.device)
        firsts = torch.zeros([3, x.size(0)], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            r = hl.arange(3)
            firsts[r, tile] = src[r][:, None] + x[tile, 0][None, :]
            part = x[tile, 0:3] - 1.0
            values[tile, :] = torch.sort(part, dim=-1, stable=True).values
        return values, firsts

    def of_a_power_of_two_range(src: torch.Tensor, x: torch.Tensor):
        # A limit: four elements in four lanes have the shape of three in four.
        order = torch.zeros([4, x.size(0)], dtype=torch.int64, device=x.device)
        for tile in hl.tile(x.size(0)):
            r = hl.arange(4)
            order[r, tile] = torch.sort(src[r], stable=True).indices[:, None]
        return order

    def of_a_length_computed_from_a_block_size(src: torch.Tensor, x: torch.Tensor):
        # 3 * block size elements in the next power of two lanes: no block.
        out = torch.zeros([x.size(0)], dtype=torch.int64, device=x.device)
        for tile in hl.tile(x.size(0)):
            r = hl.arange(3 * tile.block_size, dtype=torch.int32)
            out[tile] = torch.sort(r, stable=True).indices.sum() + tile.index * 0
        return out

    def of_a_length_that_is_a_grid_index(src: torch.Tensor, x: torch.Tensor):
        # The index resolves to its loop's block and is no block's size.
        out = torch.zeros([4], dtype=torch.int64, device=x.device)
        for i in hl.grid(4):
            ones = hl.zeros([i], dtype=x.dtype) + 1.0
            out[i] = torch.sort(ones, stable=True).indices.sum()
        return out

    def of_a_single_element(src: torch.Tensor, x: torch.Tensor):
        # The sort takes its extent and mask from the sorted dim's block.
        values = torch.zeros([x.size(0), 1], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            one = x[tile, 0][:, None]
            values[tile, :] = torch.sort(one, dim=-1, stable=True).values
        return values

    def of_rows_of_the_range(src: torch.Tensor, x: torch.Tensor):
        # Along the tile's dim; the sum over the range's dim behind the sort
        # would add the fourth row.
        out = torch.zeros([x.size(0)], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            rows = src[hl.arange(3)][:, None] + x[tile, 0][None, :]
            out[tile] = torch.sort(rows, dim=-1, stable=True).values.sum(0)
        return out

    def of_rows_of_a_length_computed_from_a_block_size(
        src: torch.Tensor, x: torch.Tensor
    ):
        out = torch.zeros([x.size(0)], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            r = hl.arange(3 * tile.block_size)
            rows = r[:, None] + x[tile, 0][None, :]
            out[tile] = torch.sort(rows, dim=-1, stable=True).values.sum(0)
        return out

    def fed_by_the_range(src: torch.Tensor, x: torch.Tensor):
        # A limit: only a sum over the range reaches the sorted rows.
        values = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            total = src[hl.arange(3)].sum()
            values[tile, :] = torch.sort(x[tile, :] + total, dim=-1, stable=True).values
        return values

    def fed_by_a_tensor_of_three(src: torch.Tensor, x: torch.Tensor):
        # No range in the kernel: a sum over a factory's three elements,
        # which are four lanes, reaches the sorted rows.
        values = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            total = (hl.zeros([3], dtype=x.dtype) + 1.0).sum()
            values[tile, :] = torch.sort(x[tile, :] + total, dim=-1, stable=True).values
        return values

    def read_in_an_inner_loop(src: torch.Tensor, x: torch.Tensor):
        values = torch.zeros([*x.shape, src.size(0)], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            rows = x[tile, :] + src[hl.arange(3)].sum()
            for step in hl.tile(src.size(0)):
                up = torch.sort(rows, dim=-1, stable=True).values
                values[tile, :, step] = up[:, :, None] + src[step][None, None, :] * 0
        return values

    def carried_from_the_range(src: torch.Tensor, x: torch.Tensor):
        values = torch.zeros([*x.shape, src.size(0)], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            carry = x[tile, :] * 1.0
            for step in hl.tile(src.size(0)):
                # The carry's update, below the sort, brings the range in.
                up = torch.sort(carry, dim=-1, stable=True).values
                values[tile, :, step] = up[:, :, None] + src[step][None, None, :] * 0
                carry = carry + src[hl.arange(3)].sum()
        return values

    def of_a_loop_result(src: torch.Tensor, x: torch.Tensor):
        # A limit: the loop's body is not followed, and the kernel has a range.
        values = torch.empty_like(x)
        firsts = torch.zeros([3, x.size(0)], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            r = hl.arange(3)
            firsts[r, tile] = src[r][:, None] + x[tile, 0][None, :]
            rows = x[tile, :] * 1.0
            for step in hl.tile(src.size(0)):
                rows = rows + src[step].sum()
            values[tile, :] = torch.sort(rows, dim=-1, stable=True).values
        return values, firsts

    def beside_the_range(src: torch.Tensor, x: torch.Tensor):
        values = torch.empty_like(x)
        order = torch.empty(x.shape, dtype=torch.int64, device=x.device)
        carried = torch.zeros([*x.shape, src.size(0)], dtype=x.dtype, device=x.device)
        firsts = torch.zeros([3, x.size(0)], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            r = hl.arange(3)
            firsts[r, tile] = src[r][:, None] + x[tile, 0][None, :]
            # A dim of one element among the values the rows are computed from.
            rows = x[tile, :] + x[tile, 0][:, None] * 0.0
            up, up_order = torch.sort(rows, dim=-1, stable=True)
            values[tile, :] = up
            order[tile, :] = up_order
            rows = x[tile, :] * 1.0
            for step in hl.tile(src.size(0)):
                rows = rows * -2 + src[step].sum()
                again = torch.sort(rows, dim=-1, stable=True).values
                carried[tile, :, step] = (
                    again[:, :, None] + src[step][None, None, :] * 0
                )
        return values, order, firsts, carried

    def of_a_loop_result_with_tiles_and_slices_only(src: torch.Tensor, x: torch.Tensor):
        values = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            rows = x[tile, :] * 1.0
            for step in hl.tile(src.size(0)):
                rows = rows + src[step].sum()
            values[tile, :] = torch.sort(rows, dim=-1, stable=True).values
        return values

    def bind(kernel, args):
        return helion.kernel(
            kernel, backend="triton", static_shapes=True, autotune_effort="none"
        )._bind_isolated(args)

    src = torch.tensor([2.0, 3.0, 1.0, 0.5])
    x = torch.tensor([[3.0, 1.0, 2.0, 1.0, 3.0], [0.5, 0.5, -1.0, 4.0, -1.0]])
    for kernel in (
        # The sorted dim is no tile's and no slice's.
        of_the_range,
        of_the_shape_of_the_range,
        of_a_tensor_of_three,
        of_a_slice_beside_a_range_of_its_length,
        of_a_power_of_two_range,
        of_a_length_computed_from_a_block_size,
        of_a_length_that_is_a_grid_index,
        of_a_single_element,
        # Another dim of the sorted value is none.
        of_rows_of_the_range,
        of_rows_of_a_length_computed_from_a_block_size,
        # A slice's dim of a value computed from one with such a dim.
        fed_by_the_range,
        fed_by_a_tensor_of_three,
        read_in_an_inner_loop,
        carried_from_the_range,
        of_a_loop_result,
    ):
        with pytest.raises(
            helion.exc.BackendUnsupported, match="may hold padding lanes"
        ):
            bind(kernel, (src, x))
    bound = bind(beside_the_range, (src, x))
    config = bound.config_spec.default_config()
    # One tile of the inner loop: the carry is updated once.
    config.config.update(block_sizes=[2, 4])
    values, order, firsts, carried = interpret_triton_selection(
        bound.to_code(config), (src, x), tmp_path / "beside_the_range.py", monkeypatch
    )
    expected = torch.sort(x, dim=-1, stable=True)
    assert torch.equal(values, expected.values)
    assert torch.equal(order, expected.indices)
    assert torch.equal(firsts, src[:3, None] + x[None, :, 0])
    again = torch.sort(x * -2 + src.sum(), dim=-1, stable=True).values
    assert torch.equal(carried, again[:, :, None].expand(-1, -1, 4))
    # With no dim but tiles' and slices' in the kernel, a loop's result is
    # nothing to refuse.
    bound = bind(of_a_loop_result_with_tiles_and_slices_only, (src, x))
    config = bound.config_spec.default_config()
    config.config.update(block_sizes=[2, 4])
    values = interpret_triton_selection(
        bound.to_code(config), (src, x), tmp_path / "of_a_loop_result.py", monkeypatch
    )
    assert torch.equal(values, torch.sort(x + src.sum(), dim=-1, stable=True).values)
