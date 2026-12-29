"""A tile whose block size the shape environment replaced by its value
(a block size fixed to 64 that meets a ``reshape`` to a width of 64): the
subscript entry is still the tile, though its expression is the literal."""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion import exc
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_CUTE = {"backend": "cute", "static_shapes": True}


@helion.kernel(**_CUTE)
def _reshaped_tile_stored(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 64]):
        out[tile_m, tile_n] = x[tile_m, tile_n].reshape([tile_m, 64]) * 2.0
    return out


@helion.kernel(**_CUTE)
def _reshaped_tile_added(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 64]):
        hl.atomic_add(
            out, [tile_m, tile_n], x[tile_m, tile_n].reshape([tile_m, 64]) * 2.0
        )
    return out


@helion.kernel(**_CUTE)
def _shifted_reshaped_tile_stored(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The column tile reached through ``tile.index + 1``."""
    for tile_m, tile_n in hl.tile([x.size(0), 128], block_size=[None, 64]):
        columns = tile_n.index + 1
        out[tile_m, columns] = x[tile_m, columns].reshape([tile_m, 64]) * 2.0
    return out


@helion.kernel(**_CUTE)
def _shifted_reshaped_tile_added(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile_m, tile_n in hl.tile([x.size(0), 128], block_size=[None, 64]):
        columns = tile_n.index + 1
        hl.atomic_add(
            out, [tile_m, columns], x[tile_m, columns].reshape([tile_m, 64]) * 2.0
        )
    return out


@helion.kernel(**_CUTE)
def _plane_of_reshaped_tile(
    x: torch.Tensor, out: torch.Tensor, plane: hl.constexpr, through: hl.constexpr
) -> torch.Tensor:
    """One plane of ``x`` per tile of the inner loop, doubled; the plane is
    an integer or a scalar of that tile, the store goes through the column
    tile or through ``:``."""
    m, p, n = x.shape
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 64]):
        for tile_p in hl.tile(p):
            if plane == "int":
                index = 1
            elif plane == "id":
                index = tile_p.id
            else:
                index = tile_p.begin
            value = x[tile_m, index, tile_n].reshape([tile_m, 64]) * 2.0
            if through == "tile":
                out[tile_m, index, tile_n] = value
            else:
                out[tile_m, index, :] = value
    return out


@helion.kernel(**_CUTE)
def _reshaped_tile_stored_then_read(
    x: torch.Tensor, out: torch.Tensor, y: torch.Tensor, literal: hl.constexpr
) -> torch.Tensor:
    """Each tile of ``x`` doubled into ``out``, then 32 columns of ``out``
    read back.  With ``literal`` the tile is reshaped to its own shape."""
    m, n = x.shape
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 64]):
        tile = x[tile_m, tile_n]
        if literal:
            tile = tile.reshape([tile_m, 64])
        out[tile_m, tile_n] = tile * 2.0
        y[tile_m, :] = out[tile_m, 0:32]
    return out


@helion.kernel(**_CUTE)
def _sums_of_chunks(
    x: torch.Tensor, out: torch.Tensor, rows: hl.constexpr
) -> torch.Tensor:
    """One sum for every ``rows`` rows. A tile holds whole chunks."""
    block_m = hl.register_block_size(rows, 4 * rows)
    for tile_m, tile_n in hl.tile(x.shape, block_size=[block_m, None]):
        parts = tile_m.block_size // rows
        chunks = x[tile_m, tile_n].view(parts, rows, tile_n)
        out[tile_m.begin // rows + hl.arange(0, parts), tile_n] = chunks.sum(1)
    return out


@helion.kernel(**_CUTE)
def _sums_of_windows(
    x: torch.Tensor, out: torch.Tensor, width: hl.constexpr
) -> torch.Tensor:
    """One sum for every ``width`` columns of a row."""
    for tile_m, tile_n in hl.tile(x.shape):
        windows = tile_n.block_size // width
        t = x[tile_m, tile_n].reshape(tile_m.block_size * windows, width)
        column = tile_n.begin // width + hl.arange(windows)
        sums = t.sum(1).reshape(tile_m.block_size, windows)
        hl.store(out, [tile_m.index[:, None], column[None, :]], sums)
    return out


def _render(kernel: helion.Kernel, args: tuple[object, ...]) -> str:
    with cpu_target():
        bound = cpu_bind(kernel, args)
        return bound.to_code(bound.config_spec.default_config())


def _column_threads(code: str) -> bool:
    """Whether the column tile (block 1) runs on a thread axis of its own."""
    return (
        re.search(r"indices_1 = tile_offset_1 \+ .*cute\.arch\.thread_idx\(\)", code)
        is not None
    )


@pytest.mark.parametrize(
    ("kernel", "columns"),
    [
        (_reshaped_tile_stored, 128),
        (_reshaped_tile_added, 128),
        # The tile reached through ``tile.index + 1``: the index is no
        # block-size symbol, and ``tile.index`` observes the tile.
        (_shifted_reshaped_tile_stored, 129),
        (_shifted_reshaped_tile_added, 129),
    ],
)
def test_a_write_through_a_tile_of_literal_width_keeps_its_threads(
    kernel: helion.Kernel, columns: int
) -> None:
    # The store's index is the tile, by its block-size symbol.  Looked up by
    # the simplified expression (the literal 64), the tile's block was not
    # seen and lost its thread axis: each row's thread wrote the tile's
    # first column only.
    x = torch.zeros([8, columns])
    code = _render(kernel, (x, torch.zeros_like(x)))
    assert _column_threads(code)
    assert re.search(r"block=\(\d+, 64, 1\)", code)


def test_a_read_waits_for_a_store_through_a_tile_of_literal_width() -> None:
    # The loop dependency checker took the tile for the single index 64, and
    # the read of columns 0 to 31 for apart from the store: no barrier.  The
    # reshape changes no value, so the kernel is the one of the plain tile.
    args = (torch.zeros([8, 128]), torch.zeros([8, 128]), torch.zeros([8, 32]))
    plain, literal = (
        _render(_reshaped_tile_stored_then_read, (*args, flag))
        for flag in (False, True)
    )
    barriers = plain.count("cute.arch.sync_threads()")
    assert barriers > 0
    assert literal.count("cute.arch.sync_threads()") == barriers
    assert _column_threads(literal)


# The scalar kinds beside the integer they behave like, through the tile and
# through the slice.
@pytest.mark.parametrize("plane", ["int", "begin", "id"])
def test_a_scalar_index_holds_no_literal_dim(plane: str) -> None:
    # A scalar of a block has the block and keeps no dim of the loaded
    # value.  Given a holder, it left the load's literal dim without one:
    # the store through ``:`` rendered (every element read the tile's
    # first), and the store through the tile was refused.
    x = torch.zeros([8, 4, 64])
    code = _render(_plane_of_reshaped_tile, (x, torch.zeros_like(x), plane, "tile"))
    assert _column_threads(code)
    with pytest.raises(exc.BackendUnsupported, match="held by block id 1's tile"):
        _render(_plane_of_reshaped_tile, (x, torch.zeros_like(x), plane, "slice"))


@pytest.mark.parametrize("rows", [16, 64, 128])
def test_a_sum_over_the_chunks_of_a_tile_runs_on_the_tile(rows: int) -> None:
    # ``x[tile_m, tile_n].view(parts, 16, tile_n).sum(1)`` adds rows that the
    # threads of ``tile_m`` hold. The reduction block of 16 indexes no row:
    # each of its threads held one row of the tile and they added it 16
    # times, and a loop over it in steps of 8 added the tile twice.
    args = (torch.zeros([4 * rows, 64]), torch.zeros([4, 64]), rows)
    with cpu_target():
        bound = cpu_bind(_sums_of_chunks, args)
        spec = bound.config_spec
        assert [loop.pinned for loop in spec.reduction_loops] == [True]
        default = spec.default_config()
        # Two chunks of a tile are on different threads, so a tile holds one.
        assert default.config["block_sizes"][0] == rows
        assert "_REDUCTION_BLOCK" not in bound.to_code(default)
        rolled, plain = (
            bound.to_code(helion.Config(block_sizes=[rows, 4], reduction_loops=[steps]))
            for steps in (8, None)
        )
    assert rolled == plain
    assert f"block=({rows}, 4, 1)" in plain
    if rows > 32:
        # The 64 columns are as many as the rows of a chunk. Their tile is on
        # the other thread axis, 64 threads apart.
        assert f"pre=1, group_span={rows}, group_count=4" in plain


@pytest.mark.parametrize("width", [8, 32, 64])
def test_a_sum_over_the_windows_of_a_tile_runs_on_the_tile(width: int) -> None:
    # The reshape to [tile_m.block_size * windows, width] merges the rows with
    # the windows. The columns of a window are still those of ``tile_n``.
    args = (torch.zeros([64, 256]), torch.zeros([64, 256 // width]), width)
    with cpu_target():
        bound = cpu_bind(_sums_of_windows, args)
        spec = bound.config_spec
        assert [loop.pinned for loop in spec.reduction_loops] == [True]
        assert spec.default_config().config["block_sizes"][1] == width
        code = bound.to_code(helion.Config(block_sizes=[1, width]))
        # The threads of a tile of two windows would add both as one.
        with pytest.raises(exc.BackendUnsupported):
            bound.to_code(helion.Config(block_sizes=[1, 2 * width]))
    assert f"block=({width}, 1, 1)" in code
