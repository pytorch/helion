"""Epilogue subtiling of a store that indexes with a scalar of the split
tile: the scalar is one element of the target, not the tile the pieces
divide.

Each store here keeps the split tile's dim in its value (a plane of the
target takes the tile's elements through a ``:``), so that the position
the store is split at decides it: a store whose chain reduces the tile
away is not offered the split at all
(``test_epilogue_subtiling_reductions.py``)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import skipIfRefEagerMark
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._testing.triton_codegen import interpret_triton_selection
from helion._testing.triton_codegen import (
    skip_unless_interpreter_stores_through_descriptors,
)
from helion._utils import triton_is_available
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("binds kernels and reads their config specs and generated code"),
]

# The kernels name their backend, so another backend's lane would only repeat
# these tests.
_TRITON = skipUnlessBackends(["triton"])
_CUTE = skipUnlessBackends(["cute"])
_needs_triton = pytest.mark.skipif(
    not triton_is_available(), reason="Triton is required for source generation"
)
_ROWS, _COLUMNS, _BLOCK = 8, 16, 8
_INNER = 32
_SUBTILED = {"block_sizes": [4, _BLOCK], "epilogue_subtile": 2}


def _tile_planes(
    x: torch.Tensor, out: torch.Tensor, scalar: hl.constexpr
) -> torch.Tensor:
    """Each column tile stored as one plane: the scalar beside a ``:`` that
    takes the tile's elements."""
    m, n = x.shape
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            if scalar == "begin":
                plane = tile_n.begin
            elif scalar == "id":
                plane = tile_n.id
            else:
                plane = tile_n.end
            out[plane, tile_m, :] = x[tile_m, tile_n] * 2.0
    return out


def _planes(x: torch.Tensor, scalar: str) -> torch.Tensor:
    """What ``_tile_planes`` stores: plane ``scalar`` of each column tile
    holds the tile, doubled."""
    expected = torch.zeros([_COLUMNS + 1, _ROWS, _BLOCK])
    for begin in range(0, _COLUMNS, _BLOCK):
        plane = {"begin": begin, "id": begin // _BLOCK, "end": begin + _BLOCK}[scalar]
        expected[plane] = 2.0 * x[:, begin : begin + _BLOCK]
    return expected


def _doubled(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
    return out


def _products(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A matmul with a tiled K loop, stored through its column tile."""
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc * 2.0
    return out


def _inputs() -> torch.Tensor:
    return torch.randn([_ROWS, _COLUMNS], generator=torch.Generator().manual_seed(0))


def _triton(function: Callable[..., torch.Tensor]) -> helion.Kernel:
    return helion.kernel(function, backend="triton", static_shapes=True)


@_TRITON
@_needs_triton
@pytest.mark.parametrize("scalar", ["begin", "id", "end"])
def test_a_plane_store_at_a_scalar_of_the_split_tile_is_not_split(
    cpu_codegen: None, scalar: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Split along the scalar's position, the one store of a plane became two
    # stores of half a plane each, the second a plane further on.
    x = _inputs()
    args = (x, torch.zeros([_COLUMNS + 1, _ROWS, _BLOCK]), scalar)
    bound = _triton(_tile_planes).bind(args)
    # The candidate flag says nothing about the scalar here: the store's
    # ``:`` is a full slice, which a store through tensor descriptors may be
    # split along, and this render uses none.
    code = bound.to_triton_code(helion.Config(**_SUBTILED))
    assert code.count("tl.store(") == 1
    out = interpret_triton_selection(
        code, args, tmp_path / f"planes_{scalar}.py", monkeypatch
    )
    torch.testing.assert_close(out, _planes(x, scalar))


@_TRITON
@_needs_triton
def test_a_store_through_the_tile_is_split(cpu_codegen: None) -> None:
    bound = _triton(_doubled).bind((_inputs(), torch.zeros([_ROWS, _COLUMNS])))
    assert bound.config_spec.epilogue_subtile_candidate_enabled
    code = bound.to_triton_code(helion.Config(**_SUBTILED))
    assert code.count("tl.store(") == 2


def _slices_at_a_grid_index(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Each row tile stored through two full slices into every plane, the
    plane a grid index ahead of the tile."""
    for plane in hl.grid(out.size(0)):
        for tile_m in hl.tile(x.size(0)):
            out[plane, tile_m, :, :] = x[tile_m, :, :] * 2.0
    return out


def _slices_at_a_tile_begin(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile_p in hl.tile(out.size(0), block_size=1):
        for tile_m in hl.tile(x.size(0)):
            out[tile_p.begin, tile_m, :, :] = x[tile_m, :, :] * 2.0
    return out


def _slices_without_a_tile(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for plane in hl.grid(out.size(0)):
        out[plane, :, :] = x[:, :] * 2.0
    return out


@_TRITON
@_needs_triton
@skipIfTileIR(
    "TileIR's Triton asks the CUDA device for its target where the "
    "interpreter makes a tensor descriptor; the interpreter runs without a GPU"
)
@pytest.mark.parametrize(
    ("function", "shape"),
    [
        (_slices_at_a_grid_index, [8, 16, _INNER]),
        (_slices_at_a_tile_begin, [8, 16, _INNER]),
        (_slices_without_a_tile, [16, _INNER]),
    ],
)
def test_a_descriptor_store_with_a_slice_behind_a_scalar_stays_whole(
    cpu_codegen: None,
    function: Callable[..., torch.Tensor],
    shape: list[int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A store through tensor descriptors is split along a full slice.  The
    # walk that finds the slice counts a scalar entry as a dim of the stored
    # value, so it read a slice behind one against the next dim of the value:
    # the split halved the value along one dim and stored the halves along
    # another, and 15,360 of the 16,384 elements of the first two stores were
    # wrong.  Such a store is not split.
    x = torch.randn(shape, generator=torch.Generator().manual_seed(0))
    args = (x, torch.zeros([4, *shape]))
    with patch("helion._compat._supports_tensor_descriptor", return_value=True):
        bound = _triton(function).bind(args)
        config = dict(bound.config_spec.default_config())
        config.update(indexing="tensor_descriptor", epilogue_subtile=2)
        code = bound.to_triton_code(helion.Config(**config))
    assert code.count("out_desc.store(") == 1
    skip_unless_interpreter_stores_through_descriptors()
    out = interpret_triton_selection(
        code, args, tmp_path / f"{function.__name__}.py", monkeypatch
    )
    torch.testing.assert_close(out, (2.0 * x).expand(4, *shape))


@_CUTE
def test_cute_offers_the_split_for_a_store_through_the_tile() -> None:
    # CuTe offers the split to a kernel with a contraction only
    # (``search_surface.detect_collective_knobs``): the store follows a
    # matmul with a tiled K loop.
    pytest.importorskip("cutlass")
    generator = torch.Generator().manual_seed(0)
    a = torch.randn([_ROWS, _INNER], generator=generator)
    b = torch.randn([_INNER, _COLUMNS], generator=generator)
    args = (a, b, torch.zeros([_ROWS, _COLUMNS]))
    with cpu_target():
        bound = cpu_bind(
            helion.kernel(_products, backend="cute", static_shapes=True), args
        )
    assert bound.config_spec.epilogue_subtile_candidate_enabled


@_CUTE
@pytest.mark.parametrize("scalar", ["begin", "id", "end"])
def test_cute_renders_a_plane_store_at_a_scalar_whole(scalar: str) -> None:
    # Split along the scalar, the render had two stores.  (No flag check, as
    # in the Triton test of this store.)
    pytest.importorskip("cutlass")
    args = (_inputs(), torch.zeros([_COLUMNS + 1, _ROWS, _BLOCK]), scalar)
    with cpu_target():
        bound = cpu_bind(
            helion.kernel(_tile_planes, backend="cute", static_shapes=True), args
        )
        whole = bound.to_code(helion.Config(block_sizes=_SUBTILED["block_sizes"]))
        assert bound.to_code(helion.Config(**_SUBTILED)) == whole
