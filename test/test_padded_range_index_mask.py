"""The lanes of an index tensor that hold no element stay masked: a padded
range's padding lanes and the padding lanes of a tile's block, along the
axis they lie on, whichever index tensor types the dim they share.

``hl.arange(6)`` is eight lanes in Triton's code, the last two padding.
Without a GPU: the generated code runs in Triton's interpreter on views
inside larger buffers, whose margins a store may not change and a load may
not read.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.triton_codegen import interpret_triton_selection
from helion._utils import triton_is_available
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

    from helion.runtime.kernel import Kernel

pytestmark = [
    pytest.mark.cpu_only,
    # The kernels name their backend, so other backends' lanes would only
    # repeat these tests.
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("runs generated code"),
    pytest.mark.skipif(
        not triton_is_available(), reason="Triton is required for source generation"
    ),
]

# The elements on either side of each dim of the views the kernels use, and
# what the margins of the loaded tensor hold.
MARGIN = 4
OUTSIDE = 1.0e6


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_range_behind_a_tiles_index_tensor(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        a = hl.arange(out.size(1))
        c = r[tile]
        out[c, a, row] = (a * 100.0)[:]
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_range_ahead_of_a_tiles_index_tensor(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        a = hl.arange(out.size(0))
        c = r[tile]
        out[a, c, row] = (a * 100.0)[:]
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _an_atomic_add_through_a_tiles_own_index_and_a_range(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        a = hl.arange(out.size(1))
        hl.atomic_add(out, [tile.index, a, row], (a * 100.0)[:])
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_load_beside_a_subscript_of_the_range(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        a = hl.arange(src.size(1))
        c = r[tile]
        scale = (a * 100.0)[:]
        hl.atomic_add(acc, [0], src[c, a, row].sum() + scale.sum())
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_tiles_index_tensor_along_the_last_dim_of_a_product_of_ranges(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(out.size(1))
        columns = a[:, None] * 0 + a[None, :]
        out[r[tile], columns] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_tiles_index_tensor_along_the_first_dim_of_a_product_of_ranges(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        c = r[tile][:, None]
        columns = a[:, None] * 6 + a[None, :]
        out[c, columns] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _three_index_tensors_of_three_dims(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        c = r[tile][:, None, None]
        b = a[:, None, None]
        d = a[None, :, None]
        out[c, b, d] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _an_atomic_add_through_a_range_ahead_of_a_tiles_own_index(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        a = hl.arange(out.size(0))
        hl.atomic_add(out, [a, tile.index, row], 1.0)
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _an_atomic_add_through_the_index_tensors_of_two_tiles(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
        hl.atomic_add(out, [rows[0], tile_r.index, tile_c.index], 1.0)
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_range_beside_its_reduction_dim_on_another_axis(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        b = a[:, None]
        c = r[tile]
        out[b, c, a] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_range_behind_a_range_of_another_length(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for _tile in hl.tile(r.size(0)):
        row = rows[0]
        a = hl.arange(6)
        q = hl.arange(7)[:]
        out[q, a, row] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_stepped_range_behind_a_tiles_index_tensor(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        s = hl.arange(1, 13, 2)
        c = r[tile]
        out[c, s, row] = (s * 100.0)[:]
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_stepped_range_ahead_of_a_tiles_index_tensor(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        s = hl.arange(1, 13, 2)
        c = r[tile]
        out[s, c, row] = (s * 100.0)[:]
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_range_added_to_its_own_column(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        m = a[:, None] * 0 + a
        out[r[tile], m] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_subscript_of_a_range_added_to_its_column(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        m = a[:, None] * 0 + a[:]
        out[r[tile], m] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _the_column_sum_stored_inside_a_loop(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        m = a[:, None] * 0 + a[:]
        c = r[tile]
        for _repeat in hl.grid(2):
            out[c, m] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _the_column_sum_permuted(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        m = (a[:, None] * 0 + a[:]).permute(1, 0)
        out[r[tile][:, None], m] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _the_column_sum_stacked(
    out: torch.Tensor,
    src: torch.Tensor,
    acc: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        m = a[:, None] * 0 + a[:]
        out[r[tile], torch.stack([m, m])] = 1.0
    return out


def _on_views(
    kernel: Kernel[object],
    block: int | list[int] | None,
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    elements: int = 6,
    shape: tuple[int, ...] = (6, 6, 3),
) -> tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The kernel's code at a block size (``None``: the default config's; a
    list: a block for each tile),
    run in Triton's interpreter with ``out`` a view of zeros of ``shape``
    and ``src`` a view of ones, each inside a larger buffer (``src``'s
    margins hold ``OUTSIDE``): the code, ``out``'s buffer, ``out``, the sum
    ``acc`` and the tile's index tensor ``r`` of ``elements`` indices."""
    rows = torch.tensor([1, 0], dtype=torch.int32)
    r = torch.tensor([3, 0, 5, 1, 4, 2] * 2, dtype=torch.int32)[:elements]
    inside = (slice(MARGIN, -MARGIN),) * len(shape)
    base = torch.zeros([size + 2 * MARGIN for size in shape])
    source = torch.full(base.shape, OUTSIDE)
    source[inside] = 1.0
    acc = torch.zeros(1)
    args = (base[inside], source[inside], acc, rows, r)
    kernel.reset()
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        config = bound.config_spec.default_config()
        if block is not None:
            config.config["block_sizes"] = block if isinstance(block, list) else [block]
        code = bound.to_code(config)
    interpret_triton_selection(code, args, path, monkeypatch)
    return code, base, base[inside], acc, r


def _access(code: str, call: str) -> str:
    (line,) = [line.strip() for line in code.splitlines() if call in line]
    return line


def _margins(base: torch.Tensor) -> torch.Tensor:
    margins = base.clone()
    margins[(slice(MARGIN, -MARGIN),) * base.ndim] = 0.0
    return margins


def _masks_six_lanes_once(code: str, access: str) -> bool:
    """Whether the whole mask of ``access`` is one comparison of eight lanes
    with six: the range's own term, or the mask of a reduction dim of six
    elements."""
    found = re.search(r", (?:mask_(\d+)|tl\.arange\(0, 8\) < 6)\)$", access)
    if found is None:
        return False
    return found[1] is None or f"mask_{found[1]} = indices_{found[1]} < 6" in code


def test_a_range_behind_a_tiles_index_tensor_keeps_its_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As an index a padded range brings a mask of its first six lanes.  It
    was left out where the index's literal dim resolved to a reduction dim
    of that length with a mask of its own, by its size: a reduction dim of
    six elements anywhere in the kernel (here the stored value's, a
    subscript of a tensor computed from the range) dropped the range's
    mask, whether or not the access applied that dim's mask along the
    range's lanes.  Beside a 0-d index tensor the range shares a dim of the
    value with the tile's index tensor ahead of it, which types the dim:
    the access takes the tile's mask, and in blocks of one element the tile
    has none.  The store then wrote the range's two padding lanes outside
    the dim, and here outside the view."""
    code, base, view, _, _ = _on_views(
        _a_range_behind_a_tiles_index_tensor, 1, tmp_path / "behind.py", monkeypatch
    )
    store = _access(code, "tl.store(")
    assert not _margins(base).any(), store
    assert store.endswith("tl.arange(0, 8) < 6)"), store
    assert view.any()


def test_a_block_full_of_a_longer_tile_leaves_the_ranges_padding_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tile over twelve elements in blocks of 8: the first block is full
    of the tile's elements, so the tile's mask is all true there, and the
    range's lanes 6 and 7 are padding all the same.  (PyTorch refuses to
    broadcast twelve indices with six; the kernel pairs the lanes of each
    block, and may not store outside the tensor whatever it pairs.)"""
    code, base, view, _, _ = _on_views(
        _a_range_behind_a_tiles_index_tensor,
        8,
        tmp_path / "full.py",
        monkeypatch,
        elements=12,
    )
    store = _access(code, "tl.store(")
    assert not _margins(base).any(), store
    assert store.endswith("& (tl.arange(0, 8) < 6))"), store
    assert view.any()


def test_a_range_ahead_of_a_tiles_index_tensor_stays_masked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the range ahead it types the shared dim.  Where the store takes
    the mask of the reduction dim that the range's length resolves to, that
    mask covers the range's padding lanes along the axis they lie on and
    the range's own is left out.  The two are one comparison of the same
    lanes, and the test asks for either, once: which of them the store
    carries follows from how the shared dim is typed, not from the masks."""
    code, base, view, _, _ = _on_views(
        _a_range_ahead_of_a_tiles_index_tensor, 1, tmp_path / "ahead.py", monkeypatch
    )
    store = _access(code, "tl.store(")
    assert not _margins(base).any(), store
    assert _masks_six_lanes_once(code, store), store
    assert view.any()


def test_an_atomic_add_keeps_the_ranges_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An atomic takes its mask from the same lowering, and pairs the
    tile's own index (``tile.index``) with the range as well: in blocks of
    one element it added the range's padding lanes outside the dim."""
    code, base, view, _, _ = _on_views(
        _an_atomic_add_through_a_tiles_own_index_and_a_range,
        1,
        tmp_path / "atomic.py",
        monkeypatch,
    )
    add = _access(code, "tl.atomic_add(out")
    assert not _margins(base).any(), add
    assert "mask=tl.arange(0, 8) < 6" in add, add
    assert view.any()


def test_a_load_keeps_the_ranges_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reduction dim need not be the access's own value: a subscript of
    a tensor computed from the range in another statement makes it, and a
    load through the tile's index tensor and the range read the range's two
    padding lanes behind the dim.  The loaded view holds ones and its
    margins a million: no element of the margins may reach the sum."""
    code, _, _, acc, _ = _on_views(
        _a_load_beside_a_subscript_of_the_range, 1, tmp_path / "load.py", monkeypatch
    )
    load = _access(code, "tl.load(src")
    assert float(acc) < OUTSIDE, load
    assert "tl.arange(0, 8) < 6" in load, load


@pytest.mark.parametrize("leading", [False, True])
def test_each_dim_of_an_index_tensor_keeps_its_own_mask(
    leading: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An index tensor of two dims that both run over the range has an axis
    for each, and each dim is the range's reduction dim.  One lies along
    the position that dim types; the other shares its axis with the tile's
    index tensor, along the last dim or (with a new axis) along the first,
    where the access took the tile's mask alone: the mask of one axis
    covers no lane of another.  Each dim brings its own block's mask along
    its own axis.  No 0-d index tensor stands in the subscript."""
    kernel, shape, own = (
        (
            _a_tiles_index_tensor_along_the_first_dim_of_a_product_of_ranges,
            (6, 36),
            r"mask_\d+\[:, None\]",
        )
        if leading
        else (
            _a_tiles_index_tensor_along_the_last_dim_of_a_product_of_ranges,
            (6, 6),
            r"mask_\d+\[None, :\]",
        )
    )
    code, base, view, _, _ = _on_views(
        kernel, 1, tmp_path / "product.py", monkeypatch, shape=shape
    )
    store = _access(code, "tl.store(")
    assert not _margins(base).any(), store
    assert re.search(own, store), store
    assert view.any()


def test_an_index_tensor_of_more_dims_is_masked_where_its_lanes_lie(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three index tensors of three dims, each with one dim of more than one
    element.  The lowering lays such index tensors out by their place among
    them and takes the mask of the second position for ``b``, whose six
    elements run along the first axis, beside the tile's: an index tensor of
    more dims keeps its own axes.  The range's mask goes with its lanes, on
    whichever axis they lie; in blocks of one element the tile has no mask
    there, and ``b``'s padding lanes indexed behind the second dim."""
    code, base, view, _, _ = _on_views(
        _three_index_tensors_of_three_dims,
        1,
        tmp_path / "three.py",
        monkeypatch,
        shape=(6, 6, 6),
    )
    store = _access(code, "tl.store(")
    assert not _margins(base).any(), store
    assert re.search(r"mask_\d+\[:, None, None\]", store), store
    assert view.any()


def test_a_tiles_index_behind_a_range_takes_the_tiles_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other way round: the range stands first and types the shared dim,
    and the tile's own index behind it brings the padding lanes of the
    tile's block.  A tile of twelve elements in blocks of 8: lanes 4 and 5
    of the second block are the indices 12 and 13, which the range's mask
    lets through.  The access took no mask of the tile; each dim of an index
    tensor now brings the mask of its own block along its lanes."""
    code, base, view, _, _ = _on_views(
        _an_atomic_add_through_a_range_ahead_of_a_tiles_own_index,
        8,
        tmp_path / "tile.py",
        monkeypatch,
        elements=12,
        shape=(6, 12, 3),
    )
    add = _access(code, "tl.atomic_add(out")
    assert not _margins(base).any(), add
    assert "mask_0" in add, add
    assert "tl.arange(0, 8) < 6" in add, add
    assert view.any()


def test_index_tensors_of_two_tiles_in_one_dim_take_each_tiles_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Beside a 0-d index tensor the index tensors of two tiles share one
    dim of the value, typed by the first: the access took that tile's mask
    alone (none in blocks of one element), and the second tile's padding
    lane was added behind the tensor's last dim.  Three elements in blocks
    of 2: the second block's second lane is index 3."""
    code, base, view, _, _ = _on_views(
        _an_atomic_add_through_the_index_tensors_of_two_tiles,
        [1, 2],
        tmp_path / "two.py",
        monkeypatch,
        shape=(2, 2, 3),
    )
    add = _access(code, "tl.atomic_add(out")
    assert not _margins(base).any(), add
    assert "mask=mask_1" in add, add
    assert view.any()


def test_a_reduction_dim_of_the_ranges_length_on_another_axis_covers_no_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The range's own mask is left out only where the access takes, along
    the range's lanes, the mask of a reduction dim of the range's length.
    ``b`` brings that mask along the first axis (``a[:, None]`` names the
    range's extent by a reduction dim of six), while the range itself
    shares the second axis with the tile's index tensor: a mask along
    another axis covers none of its lanes, and the range's own stands.  By
    the dim's size alone it was left out, and in blocks of one element the
    store wrote the range's two padding lanes behind the last dim."""
    code, base, view, _, _ = _on_views(
        _a_range_beside_its_reduction_dim_on_another_axis,
        1,
        tmp_path / "axis.py",
        monkeypatch,
        shape=(6, 6, 6),
    )
    store = _access(code, "tl.store(")
    assert not _margins(base).any(), store
    assert re.search(r"mask_\d+\[:, None\]", store), store
    assert "(tl.arange(0, 8) < 6)[None, :]" in store, store
    assert view.any()


def test_a_reduction_dim_of_another_length_covers_no_lane_of_the_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nor does a reduction dim of another length along the range's own
    lanes: ``q`` types the shared dim by a reduction dim of seven elements,
    whose mask lets the range's lane 6 through.  (PyTorch refuses to
    broadcast seven indices with six; the kernel pairs the lanes, and may
    not store outside the tensor whatever it pairs.)"""
    code, base, view, _, _ = _on_views(
        _a_range_behind_a_range_of_another_length,
        1,
        tmp_path / "length.py",
        monkeypatch,
        shape=(8, 6, 3),
    )
    store = _access(code, "tl.store(")
    assert not _margins(base).any(), store
    assert re.search(r"mask_\d+ & \(tl\.arange\(0, 8\) < 6\)\)$", store), store
    assert view.any()


@pytest.mark.parametrize("ahead", [False, True])
def test_a_range_with_a_start_and_a_step_is_masked_by_its_lanes(
    ahead: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``hl.arange(1, 13, 2)`` holds six indices in eight lanes: a start and
    a step change the values of the lanes, not which of them hold elements.
    Behind the tile's index tensor the range's own mask compares the lanes'
    positions.  Ahead of it the range types the shared dim, and the mask of
    the reduction dim that names its six elements is the same comparison
    over the same lanes: where the store takes that mask, the range's own
    is left out."""
    kernel, shape = (
        (_a_stepped_range_ahead_of_a_tiles_index_tensor, (12, 6, 3))
        if ahead
        else (_a_stepped_range_behind_a_tiles_index_tensor, (6, 12, 3))
    )
    code, base, view, _, r = _on_views(
        kernel, 1, tmp_path / "step.py", monkeypatch, shape=shape
    )
    store = _access(code, "tl.store(")
    assert not _margins(base).any(), store
    if ahead:
        assert _masks_six_lanes_once(code, store), store
    else:
        assert store.endswith(", tl.arange(0, 8) < 6)"), store
    # Each block of one element stores the range's six values in its own
    # row or column: the kernel pairs the lanes of a block.
    values = torch.arange(1, 13, 2)
    expected = torch.zeros(shape)
    index = (
        (values[:, None], r.long()[None, :], 1)
        if ahead
        else (r.long()[:, None], values[None, :], 1)
    )
    expected[index] = (values * 100.0)[:, None] if ahead else values * 100.0
    torch.testing.assert_close(view, expected)


@pytest.mark.parametrize("subscripted", [False, True])
def test_a_dim_that_the_indexs_code_does_not_have_is_left_as_it_was(
    subscripted: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The masks follow the lanes of the generated code.  The lowering lays
    a pointwise operand of fewer dims out by its block or size
    (``broadcast_expand_dims``): both operands of ``a[:, None] * 0 + a``
    lie along the first dim of the sum, whose second dim, six elements by
    its type, is one lane of the code.  No axis of the access holds lanes
    there, so the dim takes no padding term (the range as it is) and no
    mask of its own block (a subscript of the range, whose dim is the
    reduction dim): a mask of more lanes than the pointer is an error in
    Triton, and the store compiled before.  A tile of one element, where
    the store is PyTorch's."""
    kernel = (
        _a_subscript_of_a_range_added_to_its_column
        if subscripted
        else _a_range_added_to_its_own_column
    )
    code, base, view, _, r = _on_views(
        kernel, 1, tmp_path / "lanes.py", monkeypatch, elements=1, shape=(6, 6)
    )
    store = _access(code, "tl.store(")
    assert re.search(r", mask_\d+\[:, None\]\)$", store), store
    every = torch.arange(6)
    expected = torch.zeros(6, 6)
    expected[r.long(), every[:, None] * 0 + every] = 1.0
    torch.testing.assert_close(view, expected)
    assert not _margins(base).any()


@pytest.mark.parametrize("between", ["a loop", "a permute", "a stack"])
def test_the_lanes_of_an_index_are_followed_or_left_alone(
    between: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where the lanes of such an index lie has to be known at the access,
    whatever stands between.  Through a loop body that captures the index
    and through a ``permute`` the lanes are followed (the permuted index is
    one lane along its first dim).  Behind a node that does not say where
    the lanes went (a ``stack``) no dim of the index is known, and each is
    left as it was.  Each store compiled before with one mask, and is
    PyTorch's for a tile of one element."""
    kernel, mask = {
        "a loop": (_the_column_sum_stored_inside_a_loop, r"mask_\d+\[:, None\]"),
        "a permute": (_the_column_sum_permuted, r"mask_\d+\[None, :\]"),
        "a stack": (_the_column_sum_stacked, r"mask_\d+\[None, :, None\]"),
    }[between]
    code, base, view, _, r = _on_views(
        kernel, 1, tmp_path / "between.py", monkeypatch, elements=1, shape=(6, 6)
    )
    store = _access(code, "tl.store(")
    assert re.search(rf", {mask}\)$", store), store
    every = torch.arange(6)
    m = every[:, None] * 0 + every
    expected = torch.zeros(6, 6)
    if between == "a permute":
        expected[r.long()[:, None], m.permute(1, 0)] = 1.0
    elif between == "a stack":
        expected[r.long(), torch.stack([m, m])] = 1.0
    else:
        expected[r.long(), m] = 1.0
    torch.testing.assert_close(view, expected)
    assert not _margins(base).any()


@pytest.mark.parametrize("ahead", [False, True])
def test_a_range_and_a_tiles_index_tensor_in_one_block_match_eager(
    ahead: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default config's block of 8 holds the tile's six elements: the
    tile's index tensor and the range pair lane by lane, as PyTorch pairs
    them, and the range's mask beside the tile's changes no element."""
    kernel = (
        _a_range_ahead_of_a_tiles_index_tensor
        if ahead
        else _a_range_behind_a_tiles_index_tensor
    )
    _, base, view, _, r = _on_views(kernel, None, tmp_path / "block.py", monkeypatch)
    every = torch.arange(6)
    expected = torch.zeros(6, 6, 3)
    index = (every, r.long(), 1) if ahead else (r.long(), every, 1)
    expected[index] = every * 100.0
    torch.testing.assert_close(view, expected)
    assert not _margins(base).any()


def _columns_as_two_rows(
    x: torch.Tensor, out: torch.Tensor, total: torch.Tensor
) -> None:
    for tile in hl.tile(x.size(0), block_size=4):
        columns = hl.arange(6).reshape(2, 3)
        values = x[tile, columns]
        out[tile, columns] = values
        total[tile] = values.amax(2).sum(1)


def _columns_as_three_rows(
    x: torch.Tensor, out: torch.Tensor, total: torch.Tensor
) -> None:
    for tile in hl.tile(x.size(0), block_size=4):
        columns = hl.arange(6).reshape(3, 2)
        values = x[tile, columns]
        hl.atomic_add(out, [tile, columns], values)
        total[tile] = values.sum(1).amax(1)


@pytest.mark.parametrize("fn", [_columns_as_two_rows, _columns_as_three_rows])
def test_a_view_of_a_range_is_masked_by_its_own_dims(
    fn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The eight lanes of the range hold 0 to 7, and those of a view of it as ``[2, 3]``
    are 2 x 4: its columns 0 to 2 and 3 to 5, and a lane behind each row that is no
    column.  The mask of the range, ``lane < 6``, is not that of the view."""
    x = (torch.arange(8 * 6, dtype=torch.float32) * 7 % 23 + 1).view(8, 6)
    base, source = torch.zeros(12, 14), torch.full((12, 14), OUTSIDE)
    source[2:10, 4:10] = x
    args = source[2:10, 4:10], base[2:10, 4:10], torch.zeros(8)
    kernel = helion.kernel(
        fn, backend="triton", static_shapes=True, autotune_effort="none"
    )
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        code = bound.to_code(bound.config_spec.default_config())
    interpret_triton_selection(code, args, tmp_path / "view.py", monkeypatch)
    expected = torch.zeros(12, 14)
    expected[2:10, 4:10] = x
    torch.testing.assert_close(base, expected)
    two_rows = fn is _columns_as_two_rows
    rows = x.view(8, 2, 3) if two_rows else x.view(8, 3, 2)
    total = rows.amax(2).sum(1) if two_rows else rows.sum(1).amax(1)
    torch.testing.assert_close(args[2], total)
