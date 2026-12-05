"""Tile dependency analysis against the enumeration oracle (test/_tile_dependency_oracle.py).

Small two-root kernels that each stress one rule of the analysis (offset views,
clamps, floor division and remainders of negative values, mixed radices,
element sizes, transposed and strided views, dynamic shapes), plus the chain
kernels of test_cross_loop_codegen at static and dynamic shapes.  Every
relation must contain the truth in bytes, keys must pair with items, regions
called exact must be equal, and every overlapping pair of roots must be
ordered.
"""

from __future__ import annotations

import inspect
from unittest import mock

import pytest
import torch

from . import _tile_dependency_oracle as oracle
from . import test_cross_loop_codegen
import helion
from helion._compiler import tile_dependency as td
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cuda_metadata_trace
import helion.language as hl


def _kernel(fn):
    return helion.kernel(fn, static_shapes=True, autotune_effort="none")


@_kernel
def negative_offset_view(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.zeros_like(x)
    part = tmp[:, 64:128]
    out = torch.empty_like(x)
    for tr, tc in hl.tile([rows, 64]):
        part[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, width]):
        out[tr, tc] = tmp[tr, tc] * 2
    return out


@_kernel
def positive_offset_view(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    part = tmp[:, 64:128]
    out = torch.empty((rows, 64), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, width]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, 64]):
        out[tr, tc] = part[tr, tc] * 2
    return out


@_kernel
def carrying_offset_view(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    shifted = tmp.view(-1)[32 : 32 + (rows - 1) * width].view(rows - 1, width)
    out = torch.empty((rows - 1, width), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, width]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows - 1, width]):
        out[tr, tc] = shifted[tr, tc] * 2
    return out


@_kernel
def clamp_min(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n):
        out[t] = hl.load(tmp, [torch.clamp(t.index, min=100)]) * 2
    return out


@_kernel
def clamp_max(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n):
        out[t] = hl.load(tmp, [torch.clamp(t.index, max=20)]) * 2
    return out


@_kernel
def negative_remainder(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n):
        out[t] = hl.load(tmp, [(t.index - 40) % n]) * 2
    return out


@_kernel
def shifted_floor_division(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n):
        out[t] = hl.load(tmp, [(t.index + 40) // 2]) * 2
    return out


@_kernel
def where_shift(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n):
        out[t] = (
            hl.load(tmp, [torch.where(t.index < 64, t.index + 64, t.index - 64)]) * 2
        )
    return out


@_kernel
def maximum_constant(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n):
        out[t] = (
            hl.load(tmp, [torch.maximum(t.index, torch.full_like(t.index, 100))]) * 2
        )
    return out


@_kernel
def elementwise_lane_sum(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty((n // 2,), dtype=x.dtype, device=x.device)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n // 2, block_size=16):
        out[t] = hl.load(tmp, [t.index + hl.arange(16)]) * 2
    return out


@_kernel
def compound_remainder(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tr, tc in hl.tile([rows, width], block_size=[16, 16]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, width], block_size=[16, 16]):
        col = (64 * (tc.id % 3)) % 96 + tc.index % 16
        out[tr, tc] = hl.load(tmp, [tr.index[:, None], col[None, :]]) * 2
    return out


@_kernel
def clipped_mixed_radix(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.zeros_like(x)
    out = torch.empty_like(x)
    for ta, tb in hl.tile([4, 40], block_size=[1, 16]):
        idx = ta.id * 48 + tb.index
        hl.store(tmp, [idx], hl.load(x, [idx]) + 1)
    for t in hl.tile(n):
        out[t] = tmp[t] * 2
    return out


@_kernel
def wider_element_view(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    raw = tmp.view(torch.int8)
    out = torch.empty((rows, 2 * width), dtype=torch.int8, device=x.device)
    for tr, tc in hl.tile([rows, width]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, 2 * width]):
        out[tr, tc] = raw[tr, tc]
    return out


@_kernel
def narrower_element_view(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    raw = tmp.view(torch.int8)[:n]
    out = torch.empty((n,), dtype=torch.int8, device=x.device)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n):
        out[t] = raw[t]
    return out


@_kernel
def upper_bytes_of_written_half(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    upper = tmp.view(torch.int8)[n // 2 : n]
    out = torch.empty((n // 2,), dtype=torch.int8, device=x.device)
    for t in hl.tile(n // 2):
        tmp[t] = x[t] + 1
    for t in hl.tile(n // 2):
        out[t] = upper[t]
    return out


@_kernel
def negative_slice(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tr in hl.tile(rows):
        tmp[tr, :] = x[tr, :] + 1
    for tr in hl.tile(rows):
        out[tr, 0:-16] = tmp[tr, 0:-16] * 2
    return out


@_kernel
def transposed_view(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    tt = tmp.t()
    out = torch.empty((width, rows), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, width]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tc, tr in hl.tile([width, rows]):
        out[tc, tr] = tt[tc, tr] * 2
    return out


@_kernel
def two_divisors(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tr, tc in hl.tile([rows, width], block_size=[16, 1]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, 384], block_size=[16, 1]):
        c = tc.begin
        out[tr, tc.begin % width] = hl.load(
            tmp, [tr.index, ((c % 192) // 96) * 96 + c % 96]
        )
    return out


@_kernel
def strided_rows(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty((rows // 2, width), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, width]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows // 2, width]):
        out[tr, tc] = hl.load(tmp, [(tr.index * 2 + 1)[:, None], tc.index[None, :]])
    return out


def _updates_input_in_place(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    for tr, tc in hl.tile([rows, width]):
        x[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, width]):
        x[tr, tc] = x[tr, tc] * 2
    return x


def _reads_the_upper_half(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    upper = tmp[:, width // 2 :]
    out = torch.empty((rows, width // 2), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, width]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, width // 2]):
        out[tr, tc] = upper[tr, tc] * 2
    return out


def _dynamic(fn):
    return helion.kernel(fn, static_shapes=False, autotune_effort="none")


CASES = {
    "negative_offset_view": (negative_offset_view, (64, 256), torch.float32),
    "positive_offset_view": (positive_offset_view, (64, 256), torch.float32),
    "carrying_offset_view": (carrying_offset_view, (36, 64), torch.float32),
    "clamp_min": (clamp_min, (256,), torch.float32),
    "clamp_max": (clamp_max, (256,), torch.float32),
    "negative_remainder": (negative_remainder, (256,), torch.float32),
    "shifted_floor_division": (shifted_floor_division, (256,), torch.float32),
    "where_shift": (where_shift, (128,), torch.float32),
    "maximum_constant": (maximum_constant, (256,), torch.float32),
    "elementwise_lane_sum": (elementwise_lane_sum, (256,), torch.float32),
    "compound_remainder": (compound_remainder, (32, 192), torch.float32),
    "clipped_mixed_radix": (clipped_mixed_radix, (192,), torch.float32),
    "wider_element_view": (wider_element_view, (32, 64), torch.float16),
    "narrower_element_view": (narrower_element_view, (256,), torch.int16),
    "upper_bytes_of_written_half": (upper_bytes_of_written_half, (256,), torch.int16),
    "negative_slice": (negative_slice, (32, 64), torch.float32),
    "transposed_view": (transposed_view, (64, 48), torch.float32),
    "two_divisors": (two_divisors, (32, 192), torch.float32),
    "strided_rows": (strided_rows, (64, 32), torch.float32),
    "dynamic_upper_half": (_dynamic(_reads_the_upper_half), (64, 128), torch.float32),
}


def _config(kernel: helion.Kernel, args: tuple[object, ...]) -> helion.Config:
    """Block sizes 16 (the cases' explicit sizes kept)."""
    bound = kernel.bind(args)
    config = bound.config_spec.default_config().config
    config["block_sizes"] = [16] * len(config.get("block_sizes", []))
    return helion.Config(**config)


def _check(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    runtime_args: tuple[object, ...] | None = None,
) -> oracle.Report:
    with cuda_metadata_trace():
        return oracle.check(
            kernel, args, _config(kernel, args), runtime_args=runtime_args
        )


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
@pytest.mark.parametrize("name", sorted(CASES))
def test_relations_contain_the_truth(name: str) -> None:
    kernel, shape, dtype = CASES[name]
    x = (torch.randn(shape) * 100).to(dtype)
    oracle_report = _check(kernel, (x,))
    oracle_report.assert_sound()


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_an_input_updated_in_place_under_dynamic_shapes() -> None:
    """The binding compiled from a contiguous input serves an expanded view
    (the dynamic cache key leaves strides out), whose rows alias."""
    kernel = _dynamic(_updates_input_in_place)
    contiguous = torch.randn(64, 128)
    expanded = torch.randn(1, 128).expand(64, 128)
    _check(kernel, (contiguous,), runtime_args=(expanded,)).assert_sound()


def _chain_kernels() -> list[str]:
    return sorted(
        name
        for name, value in vars(test_cross_loop_codegen).items()
        if isinstance(value, helion.Kernel)
        and len(inspect.signature(value.fn).parameters) == 1
    )


_CHAIN_SHAPES = {1: (200,), 2: (48, 80), 3: (8, 6, 80)}


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
@pytest.mark.parametrize("name", _chain_kernels())
def test_chain_kernels(name: str, static: bool) -> None:
    fn = getattr(test_cross_loop_codegen, name).fn
    kernel = helion.kernel(fn, static_shapes=static, autotune_effort="none")
    rank = next(
        rank
        for rank, shape in _CHAIN_SHAPES.items()
        if _binds(kernel, (torch.randn(shape),))
    )
    _check(kernel, (torch.randn(_CHAIN_SHAPES[rank]),)).assert_sound()


def _binds(kernel: helion.Kernel, args: tuple[object, ...]) -> bool:
    try:
        with cuda_metadata_trace():
            kernel.bind(args)
    except Exception:
        return False
    return True


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_the_oracle_finds_views_compared_in_elements() -> None:
    """Without the element-size guard, an int8 view of int16 elements pairs
    consumer c with producer c and misses an edge: the oracle must see both."""
    for name, kind in (
        ("narrower_element_view", "unsound"),
        ("upper_bytes_of_written_half", "missing_edge"),
    ):
        kernel, shape, dtype = CASES[name]
        with mock.patch.object(td, "_element_size", lambda access: 1):
            # A fresh kernel: the cached binding has the guard.
            report = _check(_kernel(kernel.fn), (torch.zeros(shape, dtype=dtype),))
        assert report.kinds() == {kind}, report.findings
