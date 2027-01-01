"""CuTe refuses a store whose target tile binds one block id to two axes
(``cute/repeated_block_ids.py``): the SIMT lowering gives each block id one
lane coordinate, so the store would reach only the tile's diagonal."""

from __future__ import annotations

import functools
import re

import pytest
import torch

import helion
from helion._compiler.cute import memory_ops
from helion._testing import skipIfRefEager
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_thread_simulator import execute_pointwise_thread_program
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _repeated_tile_store(x: torch.Tensor) -> torch.Tensor:
    rows, channels = x.shape
    out = torch.zeros([channels, rows, channels], dtype=x.dtype, device=x.device)
    for c in hl.tile(channels):
        for r in hl.tile(rows):
            out[c, r, c] = x[r, c][None, :, :]
    return out


@skipIfRefEager("generates code")
def test_a_store_target_repeating_a_block_id_is_refused() -> None:
    # ``out[c, r, c]`` broadcasts the ``[r, c]`` value along both of ``c``'s
    # axes, and eager writes the whole tile; one lane coordinate for both
    # axes stored only ``out[i, r, i]``.
    x = torch.empty(784, 128, dtype=torch.bfloat16)
    with cpu_target():
        bound = cpu_bind(_repeated_tile_store, (x,))
        config = bound.config_spec.normalized_config(
            helion.Config(block_sizes=[64, 32])
        )
        with pytest.raises(
            helion.exc.BackendUnsupported,
            match="indexes two axes of one tensor by block id 0",
        ):
            bound.to_code(config)


@skipIfRefEager("generates code")
def test_a_repeated_block_of_one_element_renders() -> None:
    # A one-element block's diagonal is the whole tile.
    x = torch.empty(64, 64)
    with cpu_target():
        bound = cpu_bind(_repeated_tile_store, (x,))
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(block_sizes=[1, 16]))
        )
    assert re.search(r"\(out\.iterator[^\n]*\)\.store\(", code), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fixed_one_element_store(x: torch.Tensor) -> torch.Tensor:
    batch, rows = x.shape
    out = torch.zeros([batch, rows, batch], dtype=x.dtype, device=x.device)
    for b, r in hl.tile([batch, rows], block_size=[1, None]):
        out[b, r, b] = x[b, r][:, :, None]
    return out


@skipIfRefEager("generates code")
def test_a_repeated_fixed_block_of_one_element_renders() -> None:
    # The block variable of a fixed one-element tile keeps a larger hint; the
    # config's block size decides.
    x = torch.empty(64, 64)
    with cpu_target():
        bound = cpu_bind(_fixed_one_element_store, (x,))
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(block_sizes=[16]))
        )
    assert re.search(r"\(out\.iterator[^\n]*\)\.store\(", code), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _expanded_tile_store(x: torch.Tensor) -> torch.Tensor:
    rows, channels = x.shape
    out = torch.zeros([channels, rows, channels], dtype=x.dtype, device=x.device)
    for c in hl.tile(channels):
        for r in hl.tile(rows):
            v = x[r, c]
            out[c, r, c] = v[None, :, :].expand(v.size(1), v.size(0), v.size(1))
    return out


@skipIfRefEager("generates code")
def test_an_expanded_value_on_two_tiles_of_a_block_is_refused() -> None:
    # The broadcast store's loop walks ``c``'s broadcast axis only when its
    # other axis is a tensor index; with two tiles both take the lane.
    x = torch.empty(64, 64)
    with cpu_target():
        bound = cpu_bind(_expanded_tile_store, (x,))
        config = bound.config_spec.normalized_config(
            helion.Config(block_sizes=[16, 16])
        )
        with pytest.raises(
            helion.exc.BackendUnsupported,
            match="indexes two axes of one tensor by block id 0",
        ):
            bound.to_code(config)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gathered_column_store(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0), x.size(0)], dtype=x.dtype, device=x.device)
    for c in hl.tile(x.size(0)):
        out[c, idx[c]] = 1.0
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shifted_column_store(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0), x.size(0) + 1], dtype=x.dtype, device=x.device)
    for c in hl.tile(x.size(0)):
        out[c, c.index + 1] = 1.0
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _outer_index_store(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0), x.size(0)], dtype=x.dtype, device=x.device)
    for c in hl.tile(x.size(0)):
        out[c.index[:, None], c.index[None, :]] = 1.0
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shifted_broadcast_store(x: torch.Tensor) -> torch.Tensor:
    rows, channels = x.shape
    out = torch.zeros([channels, rows, channels + 1], dtype=x.dtype, device=x.device)
    for c in hl.tile(channels):
        for r in hl.tile(rows):
            out[c, r, c.index + 1] = x[r, c][None, :, :]
    return out


@pytest.mark.parametrize(
    "kernel",
    [
        _gathered_column_store,
        _shifted_column_store,
        _outer_index_store,
        _shifted_broadcast_store,
    ],
    ids=lambda kernel: kernel.name,
)
@skipIfRefEager("generates code")
def test_a_tensor_index_repeating_a_block_id_is_refused(
    kernel: helion.Kernel,
) -> None:
    # A tensor index's dims take the block of the tile they follow, as in a
    # load: ``out[c, idx[c]]`` addresses ``[c, c]`` like ``x[c, idx[c]]``, and
    # one lane coordinate for both axes stored only its diagonal.
    x = torch.empty(64, 64)
    idx = torch.zeros(64, dtype=torch.int64)
    args = (x, idx) if kernel is _gathered_column_store else (x,)
    with cpu_target():
        bound = cpu_bind(kernel, args)
        config = bound.config_spec.normalized_config(
            helion.Config(block_sizes=[16] * len(bound.config_spec.block_sizes))
        )
        with pytest.raises(
            helion.exc.BackendUnsupported,
            match="indexes two axes of one tensor by block id 0",
        ):
            bound.to_code(config)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _paired_index_store(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0), x.size(0)], dtype=x.dtype, device=x.device)
    for c in hl.tile(x.size(0)):
        out[c.index[:, None], idx[c][:, None]] = 1.0
    return out


@skipIfRefEager("generates code")
def test_tensor_indices_broadcast_together_count_their_block_once() -> None:
    # Two ``[c, 1]`` indices pair up element by element, one store per lane.
    x = torch.empty(64, 64)
    idx = torch.zeros(64, dtype=torch.int64)
    with cpu_target():
        bound = cpu_bind(_paired_index_store, (x, idx))
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(block_sizes=[16]))
        )
    assert re.search(r"\(out\.iterator[^\n]*\)\.store\(", code), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_row_store(data: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        val = hl.load(data, [tile_m, hl.arange(4)])
        val_3d = val[:, None, :].expand(val.size(0), val.size(0), 4)
        hl.store(out, [rows[tile_m], tile_m.index, hl.arange(4)], val_3d)
    return out


_ROW_STORE_ARGS = (torch.empty(10, 4), torch.zeros(10, dtype=torch.int32))


@functools.cache
def _broadcast_row_code(
    kernel: helion.Kernel,
    block: int,
    args: tuple[torch.Tensor, ...] = _ROW_STORE_ARGS,
) -> str:
    """The code of one of the broadcast row stores at a block size, with the
    kernel's name left out of it; rendered once per kernel and block."""
    with cpu_target():
        bound = cpu_bind(kernel, args)
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(block_sizes=[block])),
            output_origin_lines=False,
        )
    return code.replace(kernel.name, "kernel")


@skipIfRefEager("generates code")
def test_a_broadcast_store_with_a_lane_loop_renders() -> None:
    # ``rows[tile_m]`` and ``tile_m.index`` index two axes by one block, and
    # the value is broadcast along the second: the store's lowering walks that
    # axis with a loop of its own, writing the whole tile.
    code = _broadcast_row_code(_broadcast_row_store, 8)
    assert re.search(r"for bcast_lane\w* in range\(8\)", code), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_row_store_new_axis_first(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        val = hl.load(data, [tile_m, hl.arange(4)])
        val_4d = val[None, :, None, :].expand(1, val.size(0), val.size(0), 4)
        hl.store(out, [None, rows[tile_m], tile_m.index, hl.arange(4)], val_4d)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_row_store_new_axis_between(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        val = hl.load(data, [tile_m, hl.arange(4)])
        val_4d = val[:, None, None, :].expand(val.size(0), 1, val.size(0), 4)
        hl.store(out, [rows[tile_m], None, tile_m.index, hl.arange(4)], val_4d)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_row_store_new_axis_last(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        val = hl.load(data, [tile_m, hl.arange(4)])
        val_4d = val[:, None, :, None].expand(val.size(0), val.size(0), 4, 1)
        hl.store(out, [rows[tile_m], tile_m.index, hl.arange(4), None], val_4d)
    return out


@skipIfRefEager("generates code")
def test_a_broadcast_store_through_a_new_axis_ahead_of_its_tile_is_refused() -> None:
    # The lane loop's coordinate goes to the target's dim with the number of
    # the broadcast entry.  Behind a new axis that number is one more than the
    # dim's: the loop swept the range's dim under the tile's bound, and each
    # thread stored its own row of the tile only.
    for kernel in (
        _broadcast_row_store_new_axis_first,
        _broadcast_row_store_new_axis_between,
    ):
        with pytest.raises(
            helion.exc.BackendUnsupported,
            match=r"a new axis \(None\) ahead of the tile's index",
        ):
            _broadcast_row_code(kernel, 8)


@skipIfRefEager("generates code")
def test_a_broadcast_store_keeps_its_code_beside_a_new_axis_it_can_take() -> None:
    # A new axis behind the tile's index moves no entry the loop reads: the
    # code of the store without one.  A block of one element has no lane loop,
    # and the stores with a new axis ahead of the tile render as they did.
    twin = _broadcast_row_code(_broadcast_row_store, 8)
    assert _broadcast_row_code(_broadcast_row_store_new_axis_last, 8) == twin
    for kernel in (
        _broadcast_row_store_new_axis_first,
        _broadcast_row_store_new_axis_between,
    ):
        code = _broadcast_row_code(kernel, 1)
        assert "bcast_lane" not in code
        assert re.search(r"\(out\.iterator[^\n]*\)\.store\(", code), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_row_store_new_axis_ahead_of_its_range(
    data: torch.Tensor, data3: torch.Tensor, rows: torch.Tensor, copy: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 3], device=data.device, dtype=data.dtype)
    for tile in hl.tile(m):
        seen = hl.load(data, [tile, hl.arange(3)])
        hl.store(copy, [tile, hl.arange(3)], seen.view(seen.size(0), 3))
        val = data3[tile, :, hl.arange(3)]
        wide = val[:, None, :, :].expand(val.size(0), val.size(0), 1, 3)
        hl.store(out, [rows[tile], tile.index, None, hl.arange(3)], wide)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_row_store_new_axis_and_integer_around_its_range(
    data: torch.Tensor, data3: torch.Tensor, rows: torch.Tensor, copy: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 3, 2], device=data.device, dtype=data.dtype)
    for tile in hl.tile(m):
        seen = hl.load(data, [tile, hl.arange(3)])
        hl.store(copy, [tile, hl.arange(3)], seen.view(seen.size(0), 3))
        val = data3[tile, :, hl.arange(3)]
        wide = val[:, None, :, :].expand(val.size(0), val.size(0), 1, 3)
        hl.store(out, [rows[tile], tile.index, None, hl.arange(3), 1], wide)
    return out


_RANGE_STORE_ARGS = (
    torch.empty(10, 3),
    torch.empty(10, 1, 3),
    torch.zeros(10, dtype=torch.int32),
    torch.empty(10, 3),
)


@skipIfRefEager("generates code")
def test_a_broadcast_store_moves_its_range_behind_a_new_axis_by_the_dim() -> None:
    # Where the kernel's ranges are not all on one lane (a ``view`` of one),
    # the store's range takes the coordinate of the load's.  That coordinate
    # belongs to the range's dim of the target, which behind a new axis is
    # one less than the range's position: written at the position, it left
    # the target's dims (``list assignment index out of range``), or with an
    # integer behind the range replaced the integer and left the range's own
    # coordinate in place.
    for kernel, last in (
        (_broadcast_row_store_new_axis_ahead_of_its_range, ""),
        (
            _broadcast_row_store_new_axis_and_integer_around_its_range,
            r" \+ cutlass\.Int32\(1\) \* cutlass\.Int32\(out\.layout\.stride\[3\]\)",
        ),
    ):
        code = _broadcast_row_code(kernel, 8, _RANGE_STORE_ARGS)
        loaded = re.search(
            r"data3\.iterator[^\n]*cutlass\.Int32\(cutlass\.Int32\((iota\w*)\)\) \* "
            r"cutlass\.Int32\(data3\.layout\.stride\[2\]\)",
            code,
        )
        assert loaded is not None, code
        assert re.search(
            r"\(out\.iterator[^\n]*cutlass\.Int32\(cutlass\.Int32\("
            + loaded.group(1)
            + r"\)\) \* cutlass\.Int32\(out\.layout\.stride\[2\]\)"
            + last
            + r"\)\.store\(",
            code,
        ), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_row_store_integer_ahead_of_its_range(
    data: torch.Tensor, data3: torch.Tensor, rows: torch.Tensor, copy: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 2, 3], device=data.device, dtype=data.dtype)
    for tile in hl.tile(m):
        seen = hl.load(data, [tile, hl.arange(3)])
        hl.store(copy, [tile, hl.arange(3)], seen.view(seen.size(0), 3))
        val = hl.load(data, [tile, hl.arange(3)])
        wide = val[:, None, :].expand(val.size(0), val.size(0), 3)
        hl.store(out, [rows[tile], tile.index, 1, hl.arange(3)], wide)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_row_store_new_axis_behind_its_range(
    data: torch.Tensor, data3: torch.Tensor, rows: torch.Tensor, copy: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 3], device=data.device, dtype=data.dtype)
    for tile in hl.tile(m):
        seen = hl.load(data, [tile, hl.arange(3)])
        hl.store(copy, [tile, hl.arange(3)], seen.view(seen.size(0), 3))
        val = hl.load(data, [tile, hl.arange(3)])
        wide = val[:, None, :, None].expand(val.size(0), val.size(0), 3, 1)
        hl.store(out, [rows[tile], tile.index, hl.arange(3), None], wide)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_row_store_integer_ahead_of_another_range(
    data: torch.Tensor, data3: torch.Tensor, rows: torch.Tensor, copy: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 2, 6], device=data.device, dtype=data.dtype)
    for tile in hl.tile(m):
        seen = hl.load(data, [tile, hl.arange(3)])
        hl.store(copy, [tile, hl.arange(3)], seen.view(seen.size(0), 3))
        val = hl.load(data, [tile, hl.arange(3)])
        wide = val[:, None, :].expand(val.size(0), val.size(0), 3)
        hl.store(out, [rows[tile], tile.index, 1, hl.arange(3) + 3], wide)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_row_store_new_axis_in_its_load(
    data: torch.Tensor, data3: torch.Tensor, rows: torch.Tensor, copy: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 3], device=data.device, dtype=data.dtype)
    for tile in hl.tile(m):
        seen = hl.load(data, [tile, hl.arange(3)])
        hl.store(copy, [tile, hl.arange(3)], seen.view(seen.size(0), 3))
        val = hl.load(data, [tile, None, hl.arange(3)])
        wide = val.expand(val.size(0), val.size(0), 3)
        hl.store(out, [rows[tile], tile.index, hl.arange(3)], wide)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_row_store_integer_in_its_load(
    data: torch.Tensor, data3: torch.Tensor, rows: torch.Tensor, copy: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 3], device=data.device, dtype=data.dtype)
    for tile in hl.tile(m):
        seen = hl.load(data, [tile, hl.arange(3)])
        hl.store(copy, [tile, hl.arange(3)], seen.view(seen.size(0), 3))
        val = hl.load(data3, [tile, 0, hl.arange(3)])
        wide = val[:, None, :].expand(val.size(0), val.size(0), 3)
        hl.store(out, [rows[tile], tile.index, hl.arange(3)], wide)
    return out


_RANGE_OF_OUT = (
    r"cutlass\.Int32\(cutlass\.Int32\({iota}\)\) \* "
    r"cutlass\.Int32\(out\.layout\.stride\[2\]\)"
)
_RANGE_OF_OUT_BEHIND_AN_INTEGER = (
    r"cutlass\.Int32\(1\) \* cutlass\.Int32\(out\.layout\.stride\[2\]\) \+ "
    r"cutlass\.Int32\(cutlass\.Int32\({iota}\)\) \* "
    r"cutlass\.Int32\(out\.layout\.stride\[3\]\)"
)


@skipIfRefEager("generates code")
def test_a_broadcast_store_finds_its_range_by_the_dim_of_the_value() -> None:
    # The walk that moves the store's range onto the load's coordinate pairs
    # an entry of the store with an entry of the load when both make the same
    # dim of the stored value.  It took an entry's position for that dim, on
    # both sides.  Behind an integer of the store, which makes no dim, it
    # looked one dim too far; a value with a second new axis was not followed
    # to its load; and a new axis or an integer in the load's subscript put
    # the load's range at another position than its dim.  The store's range
    # then stayed on an axis of its own (136 of 1,200 or of 600 elements
    # wrong at a block of 8 with 10 rows, where the kernel's ranges are not
    # all on one lane).
    for kernel, tensor, stride, address in (
        (
            _broadcast_row_store_integer_ahead_of_its_range,
            "data",
            1,
            _RANGE_OF_OUT_BEHIND_AN_INTEGER,
        ),
        (_broadcast_row_store_new_axis_behind_its_range, "data", 1, _RANGE_OF_OUT),
        (_broadcast_row_store_new_axis_in_its_load, "data", 1, _RANGE_OF_OUT),
        (_broadcast_row_store_integer_in_its_load, "data3", 2, _RANGE_OF_OUT),
    ):
        code = _broadcast_row_code(kernel, 8, _RANGE_STORE_ARGS)
        # The stored value is the kernel's last load of the tensor.
        loaded = re.findall(
            rf"{tensor}\.iterator[^\n]*cutlass\.Int32\(cutlass\.Int32\((iota\w*)\)\) \* "
            rf"cutlass\.Int32\({tensor}\.layout\.stride\[{stride}\]\)",
            code,
        )
        assert loaded, code
        assert re.search(
            r"\(out\.iterator[^\n]*" + address.format(iota=loaded[-1]) + r"\)\.store\(",
            code,
        ), code
    # A store's range that is another than the load's is refused there, as
    # it is without the integer.
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match="whose index tensor differs from the loaded value's",
    ):
        _broadcast_row_code(
            _broadcast_row_store_integer_ahead_of_another_range, 8, _RANGE_STORE_ARGS
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _varying_value_across_its_tile(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        u = data[tile_m, 0]
        val = u[:, None].expand(u.size(0), 4)
        hl.store(out, [rows[tile_m], tile_m.index, slice(None)], val)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _varying_value_behind_an_integer(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([4, m, 2 * m], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        v = data[tile_m, 0]
        val = v[:, None].expand(v.size(0), v.size(0))
        hl.store(out, [3, tile_m.index, rows[tile_m]], val)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _one_element_behind_an_integer(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([4, m, 2 * m], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        index = rows[tile_m]
        val = data[2, 0][None, None].expand(1, index.size(0))
        hl.store(out, [3, tile_m.index, index], val)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _columns_across_their_tile(data: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        index = rows[tile_m]
        columns = hl.load(data, [0, hl.arange(4)]) * 2.0
        val = columns[None, :].expand(index.size(0), 4)
        hl.store(out, [tile_m, index, hl.arange(4)], val)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fill_across_its_tile(data: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        index = rows[tile_m]
        fill = hl.full([tile_m], 3.0, dtype=data.dtype)
        val = fill[:, None].expand(index.size(0), 4)
        hl.store(out, [index, tile_m.index, slice(None)], val)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_fills_across_their_tile(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        index = rows[tile_m]
        fill = hl.full([tile_m], 1.0, dtype=data.dtype) + hl.full(
            [tile_m], 2.0, dtype=data.dtype
        )
        val = fill[:, None].expand(index.size(0), 4)
        hl.store(out, [index, tile_m.index, slice(None)], val)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fill_times_a_scalar_across_its_tile(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        index = rows[tile_m]
        fill = hl.full([tile_m], 1.0, dtype=data.dtype) * tile_m.begin
        val = fill[:, None].expand(index.size(0), 4)
        hl.store(out, [index, tile_m.index, slice(None)], val)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _chosen_fill_across_its_tile(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        index = rows[tile_m]
        fill = hl.full([tile_m], 3.0, dtype=data.dtype)
        # A comparison of fills chooses between two different values.
        fill = torch.where(fill > 0, fill, -fill)
        val = fill[:, None].expand(index.size(0), 4)
        hl.store(out, [index, tile_m.index, slice(None)], val)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _chosen_load_across_its_tile(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        index = rows[tile_m]
        fill = hl.full([tile_m], 3.0, dtype=data.dtype)
        # The same choice by a condition that changes from row to row.
        fill = torch.where(data[tile_m, 0] > 0, fill, -fill)
        val = fill[:, None].expand(index.size(0), 4)
        hl.store(out, [index, tile_m.index, slice(None)], val)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _clamped_fill_across_its_tile(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        index = rows[tile_m]
        fill = hl.full([tile_m], 3.0, dtype=data.dtype)
        fill = torch.clamp(fill, max=hl.full([tile_m], 2.0, dtype=data.dtype))
        # GELU is traced as an op of Helion's own, no PyTorch overload.
        fill = torch.nn.functional.gelu(torch.exp(fill))
        val = fill.view(index.size(0))[:, None].expand(index.size(0), 4)
        hl.store(out, [index, tile_m.index, slice(None)], val)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _doubled_fill_across_its_tile(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        index = rows[tile_m]
        fill = hl.full([tile_m], 3.0, dtype=data.dtype)
        for _ in hl.static_range(30):
            fill = fill + fill
        val = fill[:, None].expand(index.size(0), 4)
        hl.store(out, [index, tile_m.index, slice(None)], val)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _loaded_columns_across_their_tile(
    line: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = rows.size(0)
    out = torch.zeros([m, 2 * m, 4], device=line.device, dtype=line.dtype)
    for tile_m in hl.tile(m):
        index = rows[tile_m]
        columns = hl.load(line, [hl.arange(4)])
        val = columns[None, :].expand(index.size(0), 4)
        hl.store(out, [tile_m, index, hl.arange(4)], val)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _loaded_row_across_its_tile(data: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        index = rows[tile_m]
        columns = hl.load(data, [0, hl.arange(4)])
        val = columns[None, :].expand(index.size(0), 4)
        hl.store(out, [tile_m, index, hl.arange(4)], val)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _loaded_row_beside_a_view(data: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    copy = torch.zeros_like(data)
    for tile_m in hl.tile(m):
        # A range read through a view prevents the broadcast-store
        # rewrite from reindexing another load.
        seen = hl.load(data, [tile_m, hl.arange(4)])
        hl.store(copy, [tile_m, hl.arange(4)], seen.view(seen.size(0), 4))
        index = rows[tile_m]
        columns = hl.load(data, [0, hl.arange(4)])
        val = columns[None, :].expand(index.size(0), 4)
        hl.store(out, [tile_m, index, hl.arange(4)], val)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _loaded_columns_through_one_range_beside_a_view(
    data: torch.Tensor, rows: torch.Tensor, line: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    copy = torch.zeros_like(data)
    for tile_m in hl.tile(m):
        seen = hl.load(data, [tile_m, hl.arange(4)])
        hl.store(copy, [tile_m, hl.arange(4)], seen.view(seen.size(0), 4))
        index = rows[tile_m]
        # One range for the load and the store.
        at = hl.arange(4)
        columns = hl.load(line, [at])
        val = columns[None, :].expand(index.size(0), 4)
        hl.store(out, [tile_m, index, at], val)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _loaded_columns_through_a_grid_beside_a_view(
    data: torch.Tensor, rows: torch.Tensor, line: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 4 * m], device=data.device, dtype=data.dtype)
    copy = torch.zeros_like(data)
    for tile_m in hl.tile(m):
        seen = hl.load(data, [tile_m, hl.arange(4)])
        hl.store(copy, [tile_m, hl.arange(4)], seen.view(seen.size(0), 4))
        index = rows[tile_m]
        # One index tensor of two dims, rows by columns.
        grid = index[:, None] * 4 + hl.arange(4)[None, :]
        columns = hl.load(line, [hl.arange(4)])
        val = columns[None, :].expand(index.size(0), 4)
        hl.store(out, [tile_m, grid], val)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _loaded_columns_through_a_slice_beside_a_view(
    data: torch.Tensor, rows: torch.Tensor, line: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    copy = torch.zeros_like(data)
    for tile_m in hl.tile(m):
        seen = hl.load(data, [tile_m, hl.arange(4)])
        hl.store(copy, [tile_m, hl.arange(4)], seen.view(seen.size(0), 4))
        index = rows[tile_m]
        columns = hl.load(line, [hl.arange(4)])
        val = columns[None, :].expand(index.size(0), 4)
        hl.store(out, [tile_m, index, slice(None)], val)
    return out


@skipIfRefEager("generates code")
def test_a_broadcast_store_of_a_value_that_varies_along_its_tile_is_refused() -> None:
    # The loop repeats each thread's one element along the tile entry.  The
    # value's dims stand against the region's from the right, so for a value
    # of lower rank than the region, and behind an integer entry, the tile
    # entry's dim of the value is another than the one ``expand`` broadcasts:
    # a value with one element per row of the tile there was stored as if it
    # had one for the whole tile (232 and 58 of 800 elements wrong at a block
    # of 8 with 10 rows).
    # A fill chosen by a condition that changes from row to row varies too.
    for kernel in (
        _varying_value_across_its_tile,
        _varying_value_behind_an_integer,
        _chosen_load_across_its_tile,
    ):
        with pytest.raises(
            helion.exc.BackendUnsupported,
            match="whose value varies along that tile",
        ):
            _broadcast_row_code(kernel, 8)


@skipIfRefEager("generates code")
def test_a_broadcast_store_of_one_element_along_its_tile_keeps_its_loop() -> None:
    # The stores of the same shapes that were right keep the loop: a value
    # with one element along the tile entry's dim (behind an integer), one
    # without a dim there (a value of lower rank), a fill, the sum of two
    # fills, a fill times a scalar of the tile, and fills through pointwise
    # ops of any kind: a comparison choosing between two values, and a
    # ``clamp`` by a tensor given by keyword, ``exp``, GELU and a ``view``.
    for kernel in (
        _one_element_behind_an_integer,
        _columns_across_their_tile,
        _fill_across_its_tile,
        _two_fills_across_their_tile,
        _fill_times_a_scalar_across_its_tile,
        _chosen_fill_across_its_tile,
        _clamped_fill_across_its_tile,
    ):
        code = _broadcast_row_code(kernel, 8)
        assert re.search(r"for bcast_lane\w* in range\(8\)", code), code


@skipIfRefEager("generates code")
def test_the_proof_of_one_element_looks_at_a_shared_value_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # ``fill = fill + fill``, thirty times: every sum uses the value below it
    # twice.  A proof that follows each path to a value takes 2 ** 30 steps
    # (the compiler hangs); this one looks at each value once.  The steps are
    # counted on the store's value before the kernel is rendered, so that a
    # proof that walks paths fails here instead of hanging the test.
    with cpu_target():
        bound = cpu_bind(_doubled_fill_across_its_tile, _ROW_STORE_ARGS)
        (value,) = (
            node.args[2]
            for info in bound.host_function.device_ir.graphs
            for node in info.graph.nodes
            if node.target is hl.store
        )
        steps: list[object] = []
        needs = memory_ops._cute_constant_along_needs

        def counted(node: torch.fx.Node, dim: int) -> list[tuple[object, int]] | None:
            steps.append(node)
            assert len(steps) <= 100, "the proof follows every path to a value"
            return needs(node, dim)

        monkeypatch.setattr(memory_ops, "_cute_constant_along_needs", counted)
        with bound.env:
            assert memory_ops._cute_constant_along(value, 0)
        assert 30 < len(steps) <= 100
        monkeypatch.undo()
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(block_sizes=[8])),
            output_origin_lines=False,
        )
    assert re.search(r"for bcast_lane\w* in range\(8\)", code), code


@skipIfRefEager("generates code")
def test_loaded_row_beside_a_view_at_one_row_per_block() -> None:
    x = torch.arange(40.0).view(10, 4)
    rows = torch.arange(10).flip(0)
    args = x, rows
    code = _broadcast_row_code(_loaded_row_beside_a_view, 1, args)
    # One write per element of the copy and one per scattered column.
    actual, _ = execute_pointwise_thread_program(code, args, expected_writes=80)
    expected = torch.zeros_like(actual)
    expected[torch.arange(10), rows] = x[0]
    torch.testing.assert_close(actual, expected)


@skipIfRefEager("generates code")
def test_a_broadcast_store_of_loaded_columns_compares_the_ranges() -> None:
    # The value has no dim on the tile's entry, and its dim along the range
    # stands against the store's range.  Read by position, the store's index
    # tensor was compared with the range of a load from a vector, and the
    # store was refused ("whose index tensor differs from the loaded
    # value's"); behind an integer in the load's subscript the two position
    # errors cancelled and the store compiled.  Both have the loop.
    line = (torch.empty(4), _ROW_STORE_ARGS[1])
    for kernel, args in (
        (_loaded_columns_across_their_tile, line),
        (_loaded_row_across_its_tile, _ROW_STORE_ARGS),
    ):
        code = _broadcast_row_code(kernel, 8, args)
        assert re.search(r"for bcast_lane\w* in range\(8\)", code), code
        assert re.search(r"\(out\.iterator[^\n]*\)\.store\(", code), code


@skipIfRefEager("generates code")
def test_realigning_loaded_columns_without_a_whole_index_proof_is_refused() -> None:
    # Rewriting a store over a reused tile requires the stronger proof
    # that the load's whole index can stand for the store's. Placing the
    # column range does not establish that. Keep the refusal for each
    # index form and where the columns are as long as the row tile.
    square = (torch.empty(4, 4), torch.zeros(4, dtype=torch.int32))
    with_line = (*_ROW_STORE_ARGS, torch.empty(4))
    for kernel, block, args in (
        (_loaded_row_beside_a_view, 2, _ROW_STORE_ARGS),
        (_loaded_row_beside_a_view, 8, _ROW_STORE_ARGS),
        (_loaded_row_beside_a_view, 4, square),
        (_loaded_columns_through_one_range_beside_a_view, 2, with_line),
        (_loaded_columns_through_one_range_beside_a_view, 8, with_line),
        (_loaded_columns_through_a_grid_beside_a_view, 8, with_line),
    ):
        with pytest.raises(
            helion.exc.BackendUnsupported,
            match="loaded through a range and without that tile",
        ):
            _broadcast_row_code(kernel, block, args)
    # Through a slice on the columns' dim the load's range takes the
    # slice's coordinate, and the store keeps its loop.
    code = _broadcast_row_code(
        _loaded_columns_through_a_slice_beside_a_view, 8, with_line
    )
    assert re.search(r"for bcast_lane\w* in range\(8\)", code), code


# A value loaded through an index tensor of two dims, stored through one.
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _wide_index_store_through_the_loads_node(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        both = hl.arange(2)[:, None] * 2 + hl.arange(2)[None, :]
        val = hl.load(data, [tile_m, both])
        wide = val[:, None, :, :].expand(val.size(0), val.size(0), 2, 2)
        hl.store(out, [rows[tile_m], tile_m.index, both], wide)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _wide_index_store_through_another_node(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        loaded = hl.arange(2)[:, None] * 2 + hl.arange(2)[None, :]
        stored = hl.arange(2)[:, None] * 2 + hl.arange(2)[None, :]
        val = hl.load(data, [tile_m, loaded])
        wide = val[:, None, :, :].expand(val.size(0), val.size(0), 2, 2)
        hl.store(out, [rows[tile_m], tile_m.index, stored], wide)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _wide_index_store_through_a_copy(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        loaded = hl.arange(2)[:, None] * 2 + hl.arange(2)[None, :]
        stored = loaded
        val = hl.load(data, [tile_m, loaded])
        wide = val[:, None, :, :].expand(val.size(0), val.size(0), 2, 2)
        hl.store(out, [rows[tile_m], tile_m.index, stored], wide)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_through_one_of_two_ranges_of_a_dim(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 8, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        outer = hl.arange(8).unsqueeze(1)
        first = hl.arange(4).unsqueeze(0)
        second = hl.arange(4)
        # ``first`` and ``second`` both size the last dim of the loaded value.
        val = hl.load(data, [tile_m, outer, first, second])
        wide = val[:, None, :, :].expand(val.size(0), val.size(0), 8, 4)
        hl.store(out, [rows[tile_m], tile_m.index, slice(None), second], wide)
    return out


@skipIfRefEager("generates code")
def test_a_broadcast_store_through_another_wide_index_tensor_is_refused() -> None:
    # The store's index tensors are compared with the index tensors the
    # value was loaded through, along every dim of the value an index
    # tensor has elements along, and only what the walk lists stands for
    # the load's: the load's own node where it is the load's one index
    # tensor along the dim, in a modeled kernel a node on the lane of each
    # of them, and a plain range for the load's one plain range of the
    # same arguments.  An index tensor of two dims makes two dims of the
    # value and is compared along both: the sum of two ranges written a
    # second time, and a copy of it in a variable of its own (another node
    # of the graph), are refused.
    for kernel in (
        _wide_index_store_through_another_node,
        _wide_index_store_through_a_copy,
    ):
        for block in (2, 8):
            with pytest.raises(
                helion.exc.BackendUnsupported,
                match="whose index tensor differs from the loaded value's",
            ):
                _broadcast_row_code(kernel, block)
    # Through the load's own node the store keeps its loop.
    code = _broadcast_row_code(_wide_index_store_through_the_loads_node, 8)
    assert re.search(r"for bcast_lane\w* in range\(8\)", code), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_through_the_first_of_two_ranges_of_a_dim(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 8, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        outer = hl.arange(8).unsqueeze(1)
        first = hl.arange(4)
        second = hl.arange(4) + 0
        val = hl.load(data, [tile_m, outer, first, second])
        wide = val[:, None, :, :].expand(val.size(0), val.size(0), 8, 4)
        hl.store(out, [rows[tile_m], tile_m.index, slice(None), first], wide)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_through_the_first_of_two_wide_ranges_of_a_dim(
    data: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    m = data.size(0)
    out = torch.zeros([m, 2 * m, 8, 4], device=data.device, dtype=data.dtype)
    for tile_m in hl.tile(m):
        outer = hl.arange(8).unsqueeze(1)
        first = hl.arange(4).unsqueeze(0)
        second = hl.arange(4)
        val = hl.load(data, [tile_m, outer, first, second])
        wide = val[:, None, :, :].expand(val.size(0), val.size(0), 8, 4)
        hl.store(out, [rows[tile_m], tile_m.index, slice(None), first], wide)
    return out


@skipIfRefEager("generates code")
def test_a_broadcast_store_through_one_of_two_index_tensors_of_a_dim_is_refused() -> (
    None
):
    # Two index tensors of the load that broadcast together size the last
    # dim of the loaded value: its element ``j`` is read at ``first[j]`` and
    # ``second[j]``.  The store's index tensor is one of the two, the load's
    # own node, and nothing shows that the other runs on its coordinate.
    # The store is refused through the second of the two and through the
    # first.  As one loop the store through the first, two plain ranges,
    # differs from reference mode in 864 of 6,400 elements at a block of 4
    # and in 1,632 at 8. The ranges now keep their own coordinate
    # even at those blocks, so the paired-index check runs first.
    args = (torch.empty(10, 8, 4, 4), _ROW_STORE_ARGS[1])
    for kernel in (
        _store_through_one_of_two_ranges_of_a_dim,
        _store_through_the_first_of_two_ranges_of_a_dim,
        _store_through_the_first_of_two_wide_ranges_of_a_dim,
    ):
        for block in (4, 8):
            with pytest.raises(
                helion.exc.BackendUnsupported,
                match="run along one dim of the shape they broadcast to",
            ):
                _broadcast_row_code(kernel, block, args)


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _traced_prefix_store(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.zeros_like(x)
    half = n // 2
    for t in hl.tile(m):
        out[t, :half] = x[t, :half]
    return out


@skipIfRefEager("generates code")
def test_a_store_through_a_traced_slice_bound_renders() -> None:
    # A slice beside the tile is not counted, whatever its stop (here a node
    # of the graph, ``sym_min``).
    x = torch.empty(64, 128)
    with cpu_target():
        bound = cpu_bind(_traced_prefix_store, (x,))
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(block_sizes=[16]))
        )
    assert re.search(r"\(out\.iterator[^\n]*\)\.store\(", code), code
