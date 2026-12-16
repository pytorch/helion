"""Several index tensors in one subscript, without a GPU: the generated
Triton code runs in Triton's interpreter and the generated CuTe code thread
by thread, against eager PyTorch.  ``test_indexing.py`` runs the same
kernels on the GPU."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute import cute_reshape
from helion._testing import cpu_render_target
from helion._testing import index_tensor_kernels
from helion._testing import matchesBackends
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_thread_model import execute_thread_program
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

    from helion.runtime.kernel import Kernel

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("runs generated code"),
]


def _interpreted(
    kernel: Kernel[object],
    args: tuple[torch.Tensor, ...],
    block: int | None,
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[str, tuple[torch.Tensor, ...]]:
    """The kernel's Triton code and its outputs in Triton's interpreter."""
    kernel.reset()
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        config = bound.config_spec.default_config()
        if block is not None:
            sizes = config.config["block_sizes"]
            config.config["block_sizes"] = [
                block if size > 1 else size for size in sizes
            ]
        code = bound.to_code(config)
    out = interpret_triton_selection(code, args, path, monkeypatch)
    return code, out if isinstance(out, tuple) else (out,)


@skipUnlessBackends(["triton"])
# 60 elements under a block of 16 mask the last tile of each dim.
@pytest.mark.parametrize(("n", "block"), [(64, None), (60, 16)])
def test_index_tensors_that_broadcast_match_eager(
    n: int, block: int | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """How index tensors of one subscript broadcast is one rule, which gives
    the value its shape and lays out the index expressions: several 1-D
    index tensors each run along a dim of their own, any other set aligns
    its dims at the last one, as in PyTorch.  A 1-D index tensor beside one
    of two dims is such a set (``x2[cm, cn[:, None]]``, and with one tile's
    index tensors ``x2[c, c[:, None]]``), in loads, stores and atomics.
    Each index tensor is expanded by its own dims at the end of the
    broadcast's, so one of fewer dims (one element behind a tile, or none:
    a 0-d index) broadcasts over the rest.  An index tensor that stands
    twice counts its dims once (``cube[row, row, c]``,
    ``x2[column, column]``)."""
    for kernel, args, expected, _ in index_tensor_kernels.cases("cpu", n):
        name = kernel.fn.__name__
        code, actual = _interpreted(
            kernel, args, block, tmp_path / f"{name}.py", monkeypatch
        )
        assert len(actual) == len(expected), name
        for position, (got, want) in enumerate(zip(actual, expected, strict=True)):
            torch.testing.assert_close(
                got, want, rtol=0, atol=0, msg=f"{name}, output {position}"
            )
        if kernel is index_tensor_kernels.ranks_loaded:
            # Where the broadcast is the whole value, an index tensor of
            # fewer dims is not expanded: it aligns at the last dim by
            # itself, and kernels that worked keep their code.
            assert re.search(
                r"tl\.load\(y3 \+ \(\w+ \* \d+ \+ \w+ \* \d+ \+ \w+ \* \d+\)", code
            ), code


@skipUnlessBackends(["triton", "cute"])
def test_one_index_tensor_twice_has_the_facts_of_two() -> None:
    """The facts of a load count the elements it addresses per lane, with a
    broadcast's dims where its first index tensor stands.  Found by
    identity, a tensor that stands twice placed them twice:
    ``x2[column, column]`` addressed ``[n, 1, n, 1]`` where
    ``x2[c, c[None, :]]`` addresses ``[n, 1]``, and counted no gather."""
    gathered = {}
    for kernel, args, _, _ in index_tensor_kernels.cases("cpu", 64):
        kernel.reset()
        with mock_cuda_unavailable():
            bound = cpu_bind(kernel, args)
        gathered[kernel.fn.__name__] = [
            fact.gather_numel
            for fact in bound.config_spec.memory_op_facts
            if fact.kind == "load" and fact.gather_numel is not None
        ]
    # One element per lane through two index tensors and through one twice.
    assert gathered["diagonals_loaded"] == [1, 1]
    assert gathered["scalar_twice"] == [1]
    # The four elements of the column, once.
    assert gathered["column_twice_behind_tile"] == [4, 4]


@skipUnlessBackends(["cute"])
def test_a_store_through_one_index_tensor_twice_on_cute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CuTe backend lays out the index tensors of a subscript itself
    and shares the shape rule: its walk over a store's subscript
    (``cute_reshape._subscript_slot_dims``) finds the first index tensor of
    a broadcast by its place too, so the store through ``[column, column]``
    has the two dims of its region, not four."""
    k = index_tensor_kernels
    t = k.inputs("cpu", 64)
    args = (t["x2"], t["cols"])
    k.diagonal_stored.reset()
    with cpu_render_target():
        bound = cpu_bind(k.diagonal_stored, args)
        config = bound.config_spec.default_config()
        code = bound.to_code(config)
        # The first bind reloads the backend's codegen modules: record the
        # walk's results in a second render.
        walk = cute_reshape._subscript_slot_dims
        slots: list[tuple[list[object], list[int | None]]] = []

        def recorded(
            state: object, tensor: torch.Tensor, subscript: object
        ) -> tuple[list[object], list[int | None]]:
            slots.append(walk(state, tensor, subscript))  # type: ignore[arg-type]
            return slots[-1]

        monkeypatch.setattr(cute_reshape, "_subscript_slot_dims", recorded)
        k.diagonal_stored.reset()
        assert cpu_bind(k.diagonal_stored, args).to_code(config) == code
    assert [(len(sizes), len(blocks)) for sizes, blocks in slots] == [(2, 2)]
    run = execute_thread_program(code, args)
    torch.testing.assert_close(
        run.result, k.diagonal_stored_reference(*args), rtol=0, atol=0
    )


@helion.kernel(backend="cute", static_shapes=True)
def _half_stored_through_one_column_twice(
    x: torch.Tensor, cols: torch.Tensor
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([d, n, n])
    for tile in hl.tile(n):
        _, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        column = cols[tile][:, None]
        out[0:h, column, column] = b.permute(1, 0)[:, :, None]
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _half_stored_through_two_columns(
    x: torch.Tensor, cols: torch.Tensor
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([d, n, n])
    for tile in hl.tile(n):
        _, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        column = cols[tile][:, None]
        column2 = cols[tile][:, None]
        out[0:h, column, column2] = b.permute(1, 0)[:, :, None]
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _half_stored_behind_one_column_twice(
    x: torch.Tensor, cols: torch.Tensor
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, n, h])
    for tile in hl.tile(n):
        _, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        column = cols[tile][:, None]
        out[column, column, :] = b[:, None, :]
    return out


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize(
    ("kernel", "refusal"),
    [
        (_half_stored_through_one_column_twice, "through a slice other than ':'"),
        (_half_stored_through_two_columns, "through a slice other than ':'"),
        (_half_stored_behind_one_column_twice, "through ':' beside a tensor index"),
    ],
    ids=["one_column_twice", "two_columns", "behind_one_column_twice"],
)
def test_a_split_view_stored_through_one_index_tensor_twice_is_refused(
    kernel: Kernel[object], refusal: str
) -> None:
    """The check of what a store does with an ``hl.split`` view walks the
    dims of the store's subscript as well (``view_subtile._subscript_slots``)
    and finds the first index tensor of a broadcast by its place: the view's
    dim meets the ``0:h`` slice, which is refused, whether the two index
    tensors are one tensor or two.  With the view's dim on a ``:`` behind
    the tensor, the store is refused like the one through two index tensors
    (``test_cute_split_view_stores.py``)."""
    x = torch.randn(32, 16)
    cols = torch.randperm(32)
    kernel.reset()
    with (
        cpu_render_target(),
        pytest.raises(exc.BackendUnsupported, match=refusal),
    ):
        bound = cpu_bind(kernel, (x, cols))
        bound.to_code(helion.Config(block_sizes=[32]))


@helion.kernel(backend="cute", static_shapes=True)
def _pairs_through_a_unit_index(
    x: torch.Tensor, y: torch.Tensor, cols: torch.Tensor, one: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` of n x 2 split into its two columns; ``cols[tile]`` and
    ``one[:]`` (one element) are two 1-D index tensors that broadcast."""
    n, d = x.shape
    stored = x.new_zeros([n, 4])
    loaded = x.new_zeros([n, 1])
    for tile in hl.tile(n):
        a, b = hl.split(x[tile, :].reshape([tile, d // 2, 2]))
        hl.store(stored, [cols[tile], one[:]], a, extra_mask=b > 0)
        loaded[tile, :] = hl.load(y, [cols[tile], one[:]], extra_mask=b > 0)
    return stored, loaded


@skipUnlessBackends(["cute"])
def test_a_split_view_through_index_tensors_that_run_along_a_dim_each() -> None:
    """The walk lays the index tensors out by the one rule as well: two 1-D
    index tensors that broadcast run along a dim each, so a split view of
    the access's two dims (the stored value, a mask) has its subscript's
    rank."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(32, 2, generator=generator)
    y = torch.randn(32, 4, generator=generator)
    cols = torch.randperm(32, generator=generator)
    args = (x, y, cols, torch.tensor([3]))
    _pairs_through_a_unit_index.reset()
    with cpu_render_target():
        bound = cpu_bind(_pairs_through_a_unit_index, args)
        code = bound.to_code(helion.Config(block_sizes=[32]))
    stored, loaded = execute_thread_program(code, args).result
    expected = torch.zeros(32, 4)
    expected[cols, 3] = torch.where(x[:, 1] > 0, x[:, 0], 0.0)
    torch.testing.assert_close(stored, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        loaded, torch.where(x[:, 1:] > 0, y[cols][:, 3:4], 0.0), rtol=0, atol=0
    )


@helion.kernel(backend="triton", static_shapes=True)
def _row_assigned_through_a_zero_dim_index_typed_with_a_tile_index(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
        out[rows[0], r[tile_r], tile_c.index] = y[tile_r]
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _row_loaded_through_a_zero_dim_index_typed_with_a_tile_index(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    loaded = torch.zeros_like(y)
    for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
        loaded[tile_r] = out[rows[0], r[tile_r], tile_c.index]
    return loaded


@helion.kernel(backend="triton", static_shapes=True)
def _number_assigned_through_a_zero_dim_index_typed_with_a_tile_index(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
        out[rows[0], r[tile_r], tile_c.index] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _columns_stored_through_a_zero_dim_index_typed_with_a_tile_index(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor, yc: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
        hl.store(out, [rows[0], r[tile_r], tile_c.index], yc[tile_c])
    return out


@skipUnlessBackends(["triton"])
def test_a_tensor_typed_for_a_paired_region_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``zero-dim-index-counts-among-index-tensors`` where one of the paired
    index tensors is a tile's own index.  Type propagation broadcasts the
    0-d index tensor, the gathered one and ``tile_c.index`` together, so an
    assigned value of one dim passes, where the same assignment with an int
    is a ``RankMismatch``.  The tile's index then becomes its tile: the
    lowering addresses the two tiles' block, and the value would be
    broadcast into it from the right, to elements that can change with the
    block sizes.  The assignment is refused by name, as is a load through
    the subscript.  A number is stored to the block; and so is the value
    of an ``hl.store`` call, which nothing compares with a region and
    which has the result it has beside an int."""
    rows = torch.tensor([1, 0], dtype=torch.int32)
    r = torch.arange(2, dtype=torch.int32)
    row_args = (torch.zeros(2, 2, 3), rows, r, torch.arange(2.0) + 10)
    for kernel in (
        _row_assigned_through_a_zero_dim_index_typed_with_a_tile_index,
        _row_loaded_through_a_zero_dim_index_typed_with_a_tile_index,
    ):
        kernel.reset()
        with mock_cuda_unavailable():
            bound = cpu_bind(kernel, row_args)
            with pytest.raises(exc.BackendUnsupported, match="is not decided"):
                bound.to_code(bound.config_spec.default_config())
    block = torch.zeros(2, 2, 3)
    block[1] = 1.0
    _, (out,) = _interpreted(
        _number_assigned_through_a_zero_dim_index_typed_with_a_tile_index,
        row_args,
        2,
        tmp_path / "number.py",
        monkeypatch,
    )
    torch.testing.assert_close(out, block, rtol=0, atol=0)
    column_args = (torch.zeros(2, 2, 3), rows, r, torch.arange(3.0) + 30)
    block[1] = column_args[3]
    _, (out,) = _interpreted(
        _columns_stored_through_a_zero_dim_index_typed_with_a_tile_index,
        column_args,
        2,
        tmp_path / "columns.py",
        monkeypatch,
    )
    torch.testing.assert_close(out, block, rtol=0, atol=0)


@helion.kernel(backend="triton", static_shapes=True)
def _added_through_a_zero_dim_index_behind_a_new_axis(
    out: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
        hl.atomic_add(out, [None, rows[0], tile_r.index, tile_c.index], 1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _added_through_a_zero_dim_index_a_tile_index_and_a_range_behind_a_new_axis(
    out: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    for tile_r, _tile_c in hl.tile([out.size(1), out.size(2)]):
        hl.atomic_add(out, [None, rows[0], tile_r.index, hl.arange(out.size(2))], 1)
    return out


@skipUnlessBackends(["triton"])
def test_a_zero_dim_index_among_tiles_beside_a_new_axis_is_refused_by_name() -> None:
    """The index tensors of two tiles index a dim each.  A 0-d index tensor
    among them makes the three broadcast together: the tiles' index tensors
    then share one dim, lane by lane, and which elements that reaches depends
    on the block sizes (``KNOWN_GAPS.md``,
    ``zero-dim-index-counts-among-index-tensors``).  Where the value has
    dims outside that broadcast (a new axis), the subscript is refused by
    name: its result would change with the block sizes.  The 1-D index
    tensors need not both be a tile's: one tile's index beside a range
    pairs the tile's lanes with the range's elements (code that Triton
    rejects in blocks of 2 against a range of 3), and is refused the same
    way."""
    args = (torch.zeros(2, 2, 3), torch.tensor([1, 0], dtype=torch.int32))
    for kernel in (
        _added_through_a_zero_dim_index_behind_a_new_axis,
        _added_through_a_zero_dim_index_a_tile_index_and_a_range_behind_a_new_axis,
    ):
        kernel.reset()
        with mock_cuda_unavailable():
            bound = cpu_bind(kernel, args)
            with pytest.raises(exc.BackendUnsupported, match="is not decided"):
                bound.to_code(bound.config_spec.default_config())


@helion.kernel(backend="triton", static_shapes=True)
def _through_one_tiles_index_tensors_beside_a_zero_dim_index(
    added: torch.Tensor,
    stored: torch.Tensor,
    behind: torch.Tensor,
    own: torch.Tensor,
    two: torch.Tensor,
    ranged: torch.Tensor,
    valued: torch.Tensor,
    lanes: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    r2: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        c = r[tile]
        b = r2[tile]
        a = hl.arange(r.size(0))
        hl.atomic_add(added, [None, row, c, c], 1.0)
        hl.store(stored, [row, c, c, None], 2.0)
        hl.store(behind, [c, c, row], 3.0)
        hl.atomic_add(own, [None, row, tile.index, tile.index], 1.0)
        hl.atomic_add(two, [None, row, c, b], 1.0)
        hl.store(ranged, [None, row, a, a], 4.0)
        hl.store(valued, [c, c, row], y[tile])
        hl.store(lanes, [None, row, a, a], a * 1.0)
    return added


@skipUnlessBackends(["triton"])
# Six elements in blocks of 2, and of 4, whose second block has two padding
# lanes.
@pytest.mark.parametrize("block", [2, 4])
def test_one_tiles_index_tensors_beside_a_zero_dim_index_pair_at_any_block_size(
    block: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the refusals above leave open is how the lanes of two tiles
    pair.  The 1-D index tensors of one tile pair lane by lane within it,
    and tensors of one length that no tile gives pair element by element:
    the same elements at every block size, which is PyTorch's result.  Such
    a subscript compiles beside a 0-d index tensor, also where the value has
    a new axis or the first index tensor stands again in an ``hl.store``:
    one index tensor twice, the tile's own index twice, two index tensors
    gathered through the tile, one range twice.  A stored
    tensor runs along the same lanes: the tile's block through the tile's
    index tensor, the range's own elements through the range.  Each target
    is a view inside a larger buffer that is compared whole."""
    rows = torch.tensor([1, 0], dtype=torch.int32)
    r = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    r2 = torch.tensor([1, 4, 0, 5, 2, 3], dtype=torch.int32)
    y = torch.tensor([10.0, -11.0, 12.0, 13.0, -14.0, 15.0])
    last = (2, 6)  # the targets whose 0-d index stands behind the pair
    bases = [
        torch.zeros(10, 10, 7) if n in last else torch.zeros(7, 10, 10)
        for n in range(8)
    ]
    expected = [base.clone() for base in bases]

    def views(buffers: list[torch.Tensor]) -> list[torch.Tensor]:
        return [
            base[2:8, 2:8, 2:5] if n in last else base[2:5, 2:8, 2:8]
            for n, base in enumerate(buffers)
        ]

    added, stored, behind, own, two, ranged, valued, lanes = views(expected)
    every = torch.arange(6)
    pairs = (r.long(), r.long())
    added[1].index_put_(pairs, torch.tensor(1.0), accumulate=True)
    stored[1][pairs] = 2.0
    behind[:, :, 1][pairs] = 3.0
    own[1].index_put_((every, every), torch.tensor(1.0), accumulate=True)
    two[1].index_put_((r.long(), r2.long()), torch.tensor(1.0), accumulate=True)
    ranged[1][every, every] = 4.0
    valued[:, :, 1][pairs] = y
    lanes[1][every, every] = every * 1.0
    _interpreted(
        _through_one_tiles_index_tensors_beside_a_zero_dim_index,
        (*views(bases), rows, r, r2, y),
        block,
        tmp_path / f"one_tile_{block}.py",
        monkeypatch,
    )
    for name, base, want in zip(
        ("added", "stored", "behind", "own", "two", "ranged", "valued", "lanes"),
        bases,
        expected,
        strict=True,
    ):
        torch.testing.assert_close(base, want, rtol=0, atol=0, msg=name)


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_stored_through_a_range_beside_a_zero_dim_index(
    out: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    r2: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        a = hl.arange(r.size(0))
        hl.store(out, [a, a, row], y[tile])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_mask_on_a_store_through_a_range_beside_a_zero_dim_index(
    out: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    r2: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        a = hl.arange(r.size(0))
        hl.store(out, [a, a, row, None], 1.0, extra_mask=y[tile] > 0)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_added_through_a_range_beside_a_zero_dim_index(
    out: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    r2: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        a = hl.arange(r.size(0))
        hl.atomic_add(out, [None, row, a, a], y[tile])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_swapped_in_through_a_range_beside_a_zero_dim_index(
    out: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    r2: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        a = hl.arange(r.size(0))
        hl.atomic_cas(out, [None, row, a, a], 0.0, y[tile])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_expected_through_a_range_beside_a_zero_dim_index(
    out: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    r2: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        a = hl.arange(r.size(0))
        hl.atomic_cas(out, [None, row, a, a], y[tile] * 0.0, 1.0)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _another_tiles_block_stored_through_one_tiles_index_tensor(
    out: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    r2: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile, tile2 in hl.tile([r.size(0), r2.size(0)]):
        row = rows[0]
        c = r[tile]
        hl.store(out, [c, c, row], y[tile2])
    return out


@skipUnlessBackends(["triton"])
def test_an_operand_of_another_lane_source_keeps_the_subscript_refused() -> None:
    """One lane source means the operands as well.  The value of a store or
    an atomic and an ``extra_mask`` run along the region the subscript
    addresses; the lowering compares no shape of theirs with it.  A tile's
    block through a range that no tile gives (as a stored value, a mask, an
    added value, either operand of an ``hl.atomic_cas``) and the block of
    another tile than the index tensors' are a second lane source: such a
    store or add would run where the block sizes let the two broadcast (a
    block of 1), with one block's elements over the whole region, block
    after block, and fail on a shape at other block sizes.  The subscript
    is refused by name.

    That holds while the tile's loop has several blocks: six elements in
    blocks of 4 here.  (The default config gives six elements a block of 8,
    which holds them all: the test below.)  A block that the kernel fixes
    is a known number, equal to another tile's fixed block without sharing
    its lanes: two tiles fixed at blocks of 4 are two lane sources."""
    args = (
        torch.zeros(6, 6, 3),
        torch.tensor([1, 0], dtype=torch.int32),
        torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32),
        torch.tensor([1, 4, 0, 5, 2, 3], dtype=torch.int32),
        torch.tensor([10.0, -11.0, 12.0, 13.0, -14.0, 15.0]),
    )
    behind_a_new_axis = torch.zeros(3, 6, 6)
    for kernel, out in (
        (_a_tiles_block_stored_through_a_range_beside_a_zero_dim_index, args[0]),
        (_a_tiles_mask_on_a_store_through_a_range_beside_a_zero_dim_index, args[0]),
        (
            _a_tiles_block_added_through_a_range_beside_a_zero_dim_index,
            behind_a_new_axis,
        ),
        (
            _a_tiles_block_swapped_in_through_a_range_beside_a_zero_dim_index,
            behind_a_new_axis,
        ),
        (
            _a_tiles_block_expected_through_a_range_beside_a_zero_dim_index,
            behind_a_new_axis,
        ),
        (_another_tiles_block_stored_through_one_tiles_index_tensor, args[0]),
        (_a_fixed_block_of_four_stored_through_a_range, behind_a_new_axis),
        (_another_tiles_fixed_block_stored_through_one_tiles_index_tensor, args[0]),
    ):
        kernel.reset()
        with mock_cuda_unavailable():
            bound = cpu_bind(kernel, (out, *args[1:]))
            config = bound.config_spec.default_config()
            config.config["block_sizes"] = [4] * len(config.config["block_sizes"])
            with pytest.raises(exc.BackendUnsupported, match="is not decided"):
                bound.to_code(config)


@helion.kernel(backend="triton", static_shapes=True)
def _a_fixed_block_of_four_stored_through_a_range(
    out: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    r2: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0), block_size=4):
        row = rows[0]
        a = hl.arange(r.size(0))
        hl.store(out, [None, row, a, a], y[tile])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _another_tiles_fixed_block_stored_through_one_tiles_index_tensor(
    out: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    r2: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile, tile2 in hl.tile([r.size(0), r2.size(0)], block_size=[4, 4]):
        row = rows[0]
        c = r[tile]
        hl.store(out, [c, c, row], y[tile2])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_fixed_block_of_eight_stored_through_a_range(
    out: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    r2: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0), block_size=8):
        row = rows[0]
        a = hl.arange(r.size(0))
        hl.store(out, [None, row, a, a], y[tile])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_of_the_regions_rank_added_through_a_range(
    out: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    r2: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    # The value has the region's two dims: Triton 3.7's atomics take no
    # value of fewer dims than their pointer.
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        a = hl.arange(r.size(0))
        hl.atomic_add(out, [None, row, a, a], y[tile][None, :])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_mask_on_a_store_through_a_range_behind_a_new_axis(
    out: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    r2: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        a = hl.arange(r.size(0))
        hl.store(out, [None, row, a, a], 1.0, extra_mask=y[tile] > 0)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_assigned_through_a_slice_beside_a_zero_dim_index_twice(
    out: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    r2: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        out[:, row, row] = y[tile]
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _added_through_the_index_tensors_of_two_tiles_beside_a_zero_dim_index(
    out: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    r2: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile, tile2 in hl.tile([r.size(0), r2.size(0)]):
        row = rows[0]
        c = r[tile]
        d = r2[tile2]
        hl.atomic_add(out, [None, row, c, d], 1.0)
    return out


@skipUnlessBackends(["triton"])
def test_a_tile_that_one_block_holds_is_no_lane_source_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tile is a lane source of its own while its loop has several
    blocks.  Where one block holds the tile's whole extent, lane ``i`` holds
    element ``i`` of it, as for a range of that many elements: the kernel is
    the statement on whole tensors.  Both numbers are known when the kernel
    is compiled: the extent of a static shape, and the block of the config
    being compiled or the one ``hl.tile(..., block_size=8)`` fixes.  The
    default config gives six elements a block of 8, so these kernels are
    PyTorch's result at their default config: a tile's block as the value,
    the mask or the added value through a range of the tile's extent, the
    block of another tile of that extent, and the index tensors of two
    such tiles, which pair element by element.  The same kernels in blocks
    of 4 are refused (the test above).  (A compare-and-swap through a
    range of six elements is
    Triton's own error at any block size: its operands are broadcast to
    the range's six elements, no power of two.)  Each target is a view
    inside a larger buffer that is compared whole."""
    rows = torch.tensor([1, 0], dtype=torch.int32)
    r = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    r2 = torch.tensor([1, 4, 0, 5, 2, 3], dtype=torch.int32)
    y = torch.tensor([10.0, -11.0, 12.0, 13.0, -14.0, 15.0])
    every = torch.arange(6)
    pairs = (r.long(), r.long())

    def diagonal(value: torch.Tensor | float) -> torch.Tensor:
        out = torch.zeros(3, 6, 6)
        out[1][every, every] = value
        return out

    def last(index: tuple[torch.Tensor, ...], value: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(6, 6, 3)
        out[:, :, 1][index] = value
        return out

    counted = torch.zeros(3, 6, 6)
    counted[1].index_put_((r.long(), r2.long()), torch.tensor(1.0), accumulate=True)
    column = torch.zeros(6, 3, 3)
    column[:, 1, 1] = y
    cases = [
        (
            _a_tiles_block_stored_through_a_range_beside_a_zero_dim_index,
            last((every, every), y),
        ),
        (
            _a_tiles_mask_on_a_store_through_a_range_behind_a_new_axis,
            diagonal((y > 0).float()),
        ),
        (_a_tiles_block_of_the_regions_rank_added_through_a_range, diagonal(y)),
        (_another_tiles_block_stored_through_one_tiles_index_tensor, last(pairs, y)),
        (_a_fixed_block_of_eight_stored_through_a_range, diagonal(y)),
        (
            _added_through_the_index_tensors_of_two_tiles_beside_a_zero_dim_index,
            counted,
        ),
        # A 0-d index tensor that stands twice: the tile's block over a
        # slice of the tile's extent.
        (
            _a_tiles_block_assigned_through_a_slice_beside_a_zero_dim_index_twice,
            column,
        ),
    ]
    for number, (kernel, want) in enumerate(cases):
        base = torch.zeros([size + 4 for size in want.shape])
        expected = base.clone()
        inside = tuple(slice(2, 2 + size) for size in want.shape)
        expected[inside] = want
        args = (base[inside], rows, r, r2, y)
        kernel.reset()
        with mock_cuda_unavailable():
            blocks = cpu_bind(kernel, args).config_spec.default_config().block_sizes
        # One block holds the six elements: the default config's, or the
        # one the kernel fixes (the config then has none).
        assert all(block >= 6 for block in blocks), kernel.name
        _interpreted(kernel, args, None, tmp_path / f"whole_{number}.py", monkeypatch)
        torch.testing.assert_close(base, expected, rtol=0, atol=0, msg=kernel.name)


@helion.kernel(backend="triton", static_shapes=True)
def _through_a_tiles_own_index_beside_a_zero_dim_index(
    out: torch.Tensor,
    gathered: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        row = rows[0]
        out[row, tile.index, tile.index] = y[tile]
        gathered[row, tile.index, r[tile]] = y[tile]
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _through_a_tiles_own_index_in_fixed_blocks_of_one_element(
    out: torch.Tensor,
    gathered: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(y.size(0), block_size=1):
        row = rows[0]
        out[row, tile.index, tile.index] = y[tile]
        gathered[row, tile.index, r[tile]] = y[tile]
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _through_a_tiles_own_index_and_a_range(
    out: torch.Tensor,
    gathered: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        row = rows[0]
        a = hl.arange(y.size(0))
        out[row, tile.index, a] = y[tile]
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_square_assigned_through_a_tiles_own_index(
    out: torch.Tensor,
    gathered: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        row = rows[0]
        out[None, row, tile.index, tile.index] = gathered[row, tile, tile]
    return out


@skipUnlessBackends(["triton"])
def test_one_tile_in_blocks_of_one_element_pairs_with_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tile's own index beside a 0-d index tensor is typed as an index
    tensor and lowered as its tile: an assigned tensor and a load are
    refused, because the tile's block against itself (``[B, B]``) holds
    other elements than the pairs with every block of more than one element
    (``test_a_tensor_typed_for_a_paired_region_is_refused``).  A block of
    one element against itself is the one pair: with the block the config
    gives, or the one ``hl.tile(..., block_size=1)`` fixes, the kernel is
    PyTorch's result, and a kernel that fixes that block has no other
    config.  It compiles there and is refused in blocks of 2: the tile's
    index twice, and beside an index tensor gathered through the tile.
    Beside a range, which no tile gives, it is refused in blocks of one
    element too."""
    rows = torch.tensor([1, 0], dtype=torch.int32)
    r = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    y = torch.tensor([10.0, -11.0, 12.0, 13.0, -14.0, 15.0])
    every = torch.arange(6)
    diagonal = torch.zeros(2, 6, 6)
    diagonal[1][every, every] = y
    paired = torch.zeros(2, 6, 6)
    paired[1][every, r.long()] = y
    for name, kernel, block in (
        ("config", _through_a_tiles_own_index_beside_a_zero_dim_index, 1),
        ("fixed", _through_a_tiles_own_index_in_fixed_blocks_of_one_element, None),
    ):
        out, gathered = torch.zeros(2, 6, 6), torch.zeros(2, 6, 6)
        _interpreted(
            kernel,
            (out, gathered, rows, r, y),
            block,
            tmp_path / f"{name}.py",
            monkeypatch,
        )
        torch.testing.assert_close(out, diagonal, rtol=0, atol=0, msg=name)
        torch.testing.assert_close(gathered, paired, rtol=0, atol=0, msg=name)
    # In blocks of 2 the tile's block against itself is a square of four
    # elements for two pairs; and in blocks of one element a range beside
    # the tile's index is a second lane source, whose every element each
    # block meets.
    # A value of the tile's block twice is none that the pairs take on
    # whole tensors (PyTorch raises): blocks of one element would broadcast
    # it all the same.
    for kernel, block in (
        (_through_a_tiles_own_index_beside_a_zero_dim_index, 2),
        (_through_a_tiles_own_index_and_a_range, 1),
        (_a_square_assigned_through_a_tiles_own_index, 1),
    ):
        kernel.reset()
        with mock_cuda_unavailable():
            bound = cpu_bind(
                kernel, (torch.zeros(2, 6, 6), torch.zeros(2, 6, 6), rows, r, y)
            )
            config = bound.config_spec.default_config()
            config.config["block_sizes"] = [block]
            with pytest.raises(exc.BackendUnsupported, match="is not decided"):
                bound.to_code(config)


@helion.kernel(backend="triton", static_shapes=True)
def _a_number_added_through_a_range_that_stands_twice(
    out: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for _tile in hl.tile(y.size(0)):
        a = hl.arange(y.size(0))
        hl.atomic_add(out, [1, a, a], 1.0)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_added_through_a_range_that_stands_twice(
    out: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        a = hl.arange(y.size(0))
        hl.atomic_add(out, [1, a, a], y[tile])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_expected_through_a_range_that_stands_twice(
    out: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        a = hl.arange(y.size(0))
        hl.atomic_cas(out, [1, a, a], y[tile] * 0.0, 1.0)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_swapped_in_through_a_range_that_stands_twice(
    out: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        a = hl.arange(y.size(0))
        hl.atomic_cas(out, [1, a, a], 0.0, y[tile])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_exchanged_through_a_range_that_stands_twice(
    out: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        a = hl.arange(y.size(0))
        hl.atomic_xchg(out, [1, a, a], y[tile])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_mask_on_a_load_through_a_range_that_stands_twice(
    out: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        a = hl.arange(y.size(0))
        loaded = hl.load(out, [1, a, a], extra_mask=y[tile] > 0)
        hl.store(out, [1, a, a], loaded + 1.0)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_assigned_through_a_range_that_stands_twice(
    out: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        a = hl.arange(y.size(0))
        out[1, a, a] = y[tile][:, None] + (a * 0.0)[None, :]
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_added_through_a_range_twice_apart_from_a_zero_dim_index(
    out: torch.Tensor, y: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        row = rows[0]
        a = hl.arange(y.size(0))
        hl.atomic_add(out, [row, None, a, a], y[tile])
    return out


@skipUnlessBackends(["triton"])
def test_an_operand_of_other_lanes_through_an_index_tensor_that_stands_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An index tensor that stands twice in a subscript (``[1, a, a]``)
    runs along a dim at each place.  An atomic, a load and a subscript
    assignment through it bind, and nothing compares an operand's shape
    with the region: a tile's block through a range of the whole dim (an
    atomic's value, either operand of a compare-and-swap, a load's mask, an
    assigned tensor of the region's rank) would run where the block size
    lets it broadcast.  Such an operand is refused by name, also where a
    0-d index tensor stands apart from the range (``[row, None, a, a]``):
    it is read
    as an integer, and the kernel is refused as the one with an integer in
    its place.  A number has no dims: the add compiles, to every element of
    the region, once a block (three blocks of 2 over six elements).
    ``hl.store`` through such a subscript is not refused (``KNOWN_GAPS.md``,
    ``store-value-of-a-tiles-block-over-a-whole-dim``).

    The operand is another lane source while the tile's loop has several
    blocks (six elements in blocks of 4 here).  Where one block holds the
    tile (the default config's 8) its block is the dim's six elements: the
    assignment compiles, each index tensor a dim of its own as beside an
    integer."""
    y = torch.tensor([10.0, -11.0, 12.0, 13.0, -14.0, 15.0])
    rows = torch.tensor([1, 0], dtype=torch.int32)
    for kernel, more in (
        (_a_tiles_block_added_through_a_range_that_stands_twice, ()),
        (_a_tiles_block_expected_through_a_range_that_stands_twice, ()),
        (_a_tiles_block_swapped_in_through_a_range_that_stands_twice, ()),
        (_a_tiles_block_exchanged_through_a_range_that_stands_twice, ()),
        (_a_tiles_mask_on_a_load_through_a_range_that_stands_twice, ()),
        (_a_tiles_block_assigned_through_a_range_that_stands_twice, ()),
        (
            _a_tiles_block_added_through_a_range_twice_apart_from_a_zero_dim_index,
            (rows,),
        ),
    ):
        kernel.reset()
        with mock_cuda_unavailable():
            bound = cpu_bind(kernel, (torch.zeros(3, 6, 6), y, *more))
            config = bound.config_spec.default_config()
            config.config["block_sizes"] = [4]
            with pytest.raises(
                exc.BackendUnsupported, match="a dim that the region does not have"
            ):
                bound.to_code(config)
    whole = torch.zeros(7, 10, 10)
    rowwise = whole.clone()
    rowwise[2:5, 2:8, 2:8][1] = y[:, None].expand(6, 6)
    _interpreted(
        _a_tiles_block_assigned_through_a_range_that_stands_twice,
        (whole[2:5, 2:8, 2:8], y),
        None,
        tmp_path / "a_whole_tile_through_a_range_twice.py",
        monkeypatch,
    )
    torch.testing.assert_close(whole, rowwise, rtol=0, atol=0)
    base = torch.zeros(7, 10, 10)
    expected = base.clone()
    expected[2:5, 2:8, 2:8][1] = 3.0
    _interpreted(
        _a_number_added_through_a_range_that_stands_twice,
        (base[2:5, 2:8, 2:8], y),
        2,
        tmp_path / "a_number_through_a_range_twice.py",
        monkeypatch,
    )
    torch.testing.assert_close(base, expected, rtol=0, atol=0)


@helion.kernel(static_shapes=True)
def _added_through_a_zero_dim_index_that_stands_twice(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([r.size(0), c.size(0)]):
        row = rows[0]
        hl.atomic_add(out, [row, row, r[tile_r], c[tile_c]], 1.0)
    return out


@helion.kernel(static_shapes=True)
def _added_through_a_host_zero_dim_index_that_stands_twice(
    out: torch.Tensor, s: torch.Tensor, r: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([r.size(0), c.size(0)]):
        hl.atomic_add(out, [s, s, r[tile_r], c[tile_c]], 1.0)
    return out


@helion.kernel(static_shapes=True)
def _row_stored_through_a_tile_index_tensor_that_stands_first_twice(
    out: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    c: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([r.size(0), c.size(0)]):
        row = rows[0]
        first = c[tile_c]
        out[first, first, row, r[tile_r]] = y[tile_r]
    return out


@helion.kernel(static_shapes=True)
def _added_through_a_tile_index_tensor_that_stands_twice(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([r.size(0), c.size(0)]):
        row = rows[0]
        second = r[tile_r]
        hl.atomic_add(out, [row, second, second, c[tile_c]], 1.0)
    return out


@helion.kernel(static_shapes=True)
def _row_stored_through_a_zero_dim_index_twice_a_tile_index_and_a_range(
    out: torch.Tensor,
    rows: torch.Tensor,
    r: torch.Tensor,
    c: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    for tile_r, _tile_c in hl.tile([r.size(0), c.size(0)]):
        row = rows[0]
        out[row, row, tile_r.index, hl.arange(out.size(3))] = y[tile_r]
    return out


@skipUnlessBackends(["triton", "cute"])
def test_a_zero_dim_index_among_tiles_with_its_first_tensor_twice_is_refused() -> None:
    """Other subscripts of that gap that are refused by name: the first index
    tensor stands again (``[row, row, r[tile_r], c[tile_c]]``).  The
    subscript binds into the gap: Triton pairs the tiles' lanes by the
    block, and CuTe stores a tensor to elements that change with the block
    sizes.  So it is refused for an atomic, with a 0-d index tensor that the
    body loads and with a 0-d host tensor, and for a store of a tensor; and
    for a tensor stored through one tile's index beside a range, which are
    1-D index tensors with the lanes of two sources like those of two tiles.
    Under a lowering that has no config with the statement's result (CuTe
    runs each index tensor along a dim of its own) that is when the kernel
    is bound.  Triton's lowering knows the config and refuses when the code
    is generated: these index tensors of two and of three elements pair at
    no config.  With another index tensor than the first standing twice the
    kernel is left alone, and binds."""
    rows = torch.tensor([1, 0], dtype=torch.int32)
    r = torch.arange(2, dtype=torch.int32)
    c = torch.arange(3, dtype=torch.int32)
    added = (torch.zeros(2, 2, 2, 3), rows, r, c)
    hosted = (torch.zeros(2, 2, 2, 3), torch.tensor(1, dtype=torch.int32), r, c)
    stored = (torch.zeros(3, 3, 2, 2), rows, r, c, torch.ones(2))
    ranged = (torch.zeros(2, 2, 2, 3), rows, r, c, torch.ones(2))
    in_the_lowering = matchesBackends(["triton"])
    for kernel, args, lowering_says in [
        (_added_through_a_zero_dim_index_that_stands_twice, added, "stands twice"),
        (
            _added_through_a_host_zero_dim_index_that_stands_twice,
            hosted,
            "stands twice",
        ),
        (
            _row_stored_through_a_tile_index_tensor_that_stands_first_twice,
            stored,
            "stands twice",
        ),
        (
            _row_stored_through_a_zero_dim_index_twice_a_tile_index_and_a_range,
            ranged,
            "typed together with a tile's index",
        ),
    ]:
        kernel.reset()
        with mock_cuda_unavailable():
            if not in_the_lowering:
                with pytest.raises(exc.BackendUnsupported, match="stands twice"):
                    cpu_bind(kernel, args)
                continue
            bound = cpu_bind(kernel, args)
            with pytest.raises(exc.BackendUnsupported, match=lowering_says):
                bound.to_code(bound.config_spec.default_config())
    _added_through_a_tile_index_tensor_that_stands_twice.reset()
    with mock_cuda_unavailable():
        bound = cpu_bind(_added_through_a_tile_index_tensor_that_stands_twice, added)
        code = bound.to_code(bound.config_spec.default_config())
    assert "atomic_add" in code, code


@helion.kernel(static_shapes=True)
def _stored_through_a_tile_index_tensor_twice_around_a_range(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        c = r[tile]
        out[c, hl.arange(out.size(1)), c] = 5.0
    return out


@helion.kernel(static_shapes=True)
def _added_through_a_tile_index_tensor_twice_ahead_of_a_range(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        c = r[tile]
        hl.atomic_add(out, [c, c, hl.arange(out.size(2))], 1.0)
    return out


@helion.kernel(static_shapes=True)
def _stored_through_a_tiles_own_index_twice_around_a_range(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        own = tile.index
        out[own, hl.arange(out.size(1)), own] = 5.0
    return out


@helion.kernel(static_shapes=True)
def _added_through_a_range_twice_ahead_of_one_tiles_index_tensors(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(out.size(0))
        hl.atomic_add(out, [a, a, r[tile], tile.index], 1.0)
    return out


@helion.kernel(static_shapes=True)
def _added_through_a_range_ahead_of_a_tile_index_tensor_twice(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        c = r[tile]
        hl.atomic_add(out, [hl.arange(out.size(0)), c, c], 1.0)
    return out


@helion.kernel(static_shapes=True)
def _stored_by_hl_store_through_a_tile_index_tensor_twice_around_a_range(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        c = r[tile]
        hl.store(out, [c, hl.arange(out.size(1)), c], 5.0)
    return out


@helion.kernel(static_shapes=True)
def _added_through_one_tiles_index_tensor_twice_inside_a_host_tensor(
    out: torch.Tensor, r: torch.Tensor, h: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        c = r[tile]
        hl.atomic_add(out, [h, c, c, h], 1.0)
    return out


@skipUnlessBackends(["triton", "cute"])
def test_one_tiles_index_tensors_at_two_dims_behind_a_repeated_first_one() -> None:
    """1-D index tensors without a 0-d one run along a dim each.  Where the
    first of them stands again and two of them are one tile's (a tensor
    gathered through the tile twice, the tile's own index held in a name,
    two tensors of the tile behind a range that stands twice, or inside a
    host tensor that stands first and again), the tile's
    block would index against itself, block after block: the elements
    reached change with the block size.  It is an error, by name, where the
    index tensors are counted, for a store and for an atomic, and for a call
    of ``hl.store``, which has no result but reaches the same elements."""
    r = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    cube = (torch.zeros(6, 6, 6), r)
    for kernel, args in [
        (_stored_through_a_tile_index_tensor_twice_around_a_range, cube),
        (_stored_by_hl_store_through_a_tile_index_tensor_twice_around_a_range, cube),
        (_added_through_a_tile_index_tensor_twice_ahead_of_a_range, cube),
        (_stored_through_a_tiles_own_index_twice_around_a_range, cube),
        (
            _added_through_a_range_twice_ahead_of_one_tiles_index_tensors,
            (torch.zeros(6, 6, 6, 6), r),
        ),
        (
            _added_through_one_tiles_index_tensor_twice_inside_a_host_tensor,
            (
                torch.zeros(6, 6, 6, 6),
                r,
                torch.tensor([4, 1, 3, 5, 0, 2], dtype=torch.int32),
            ),
        ),
    ]:
        kernel.reset()
        with (
            mock_cuda_unavailable(),
            pytest.raises(
                exc.BackendUnsupported, match="two 1-D index tensors of one tile"
            ),
        ):
            cpu_bind(kernel, args)


@helion.kernel(backend="triton", static_shapes=True)
def _stored_by_hl_store_through_a_tile_in_blocks_of_one_twice(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0), block_size=1):
        c = r[tile]
        a = hl.arange(6)
        hl.store(out, [c, a, c], 5.0)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _added_through_a_tile_in_a_block_of_eight_twice(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0), block_size=8):
        c = r[tile]
        a = hl.arange(6)
        hl.atomic_add(out, [c, a, c], 1.0)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _added_through_a_tile_in_blocks_of_two_twice(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0), block_size=2):
        c = r[tile]
        a = hl.arange(6)
        hl.atomic_add(out, [c, a, c], 1.0)
    return out


@helion.kernel(backend="triton", static_shapes=False)
def _added_through_a_tile_twice_under_dynamic_shapes(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0), block_size=8):
        c = r[tile]
        a = hl.arange(6)
        hl.atomic_add(out, [c, a, c], 1.0)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _stored_through_a_range_twice_around_a_tile_of_one_element_twice(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0), block_size=8):
        c = r[tile]
        a = hl.arange(6)
        hl.store(out, [a, c, c, a], 5.0)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _stored_through_a_range_twice_around_an_integer_twice(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for _tile in hl.tile(r.size(0), block_size=8):
        a = hl.arange(6)
        hl.store(out, [a, 3, 3, a], 5.0)
    return out


@skipUnlessBackends(["triton"])
def test_a_tile_at_two_dims_that_no_config_can_split_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal of one tile at two dims leaves alone a tile that no
    config can split: its extent is known when the kernel is bound, and it
    has ONE element or the kernel fixes a block size that holds it.
    ``[c, a, c]`` with one element in ``r`` is ``out[r[0], :, r[0]]``, which
    a dim each and PyTorch's broadcast of the one-element index tensors
    both give, in ``hl.store`` and in an atomic, in a block of one element
    and in a block of eight; and whatever stands beside it, as with an
    integer in its place: around it a range of six at two dims
    (``[a, c, c, a]``) runs along a dim each, as in ``[a, 3, 3, a]``.  Six
    elements in a block fixed at eight are the whole tile at each dim: the
    atomic adds to every element of ``out``.  In blocks fixed at two the
    kernel stays refused, and the refusal names the way out; so does the
    tile of one element under dynamic shapes, whose extent is a symbol
    when the kernel is bound: that kernel serves longer tensors, where the
    block indexes against itself."""
    one = torch.tensor([3], dtype=torch.int32)
    stored = torch.zeros(6, 6, 6)
    stored[3, :, 3] = 5.0
    _, (out,) = _interpreted(
        _stored_by_hl_store_through_a_tile_in_blocks_of_one_twice,
        (torch.zeros(6, 6, 6), one),
        None,
        tmp_path / "stored.py",
        monkeypatch,
    )
    torch.testing.assert_close(out, stored, rtol=0, atol=0)
    added = torch.zeros(6, 6, 6)
    added[3, :, 3] = 1.0
    _, (out,) = _interpreted(
        _added_through_a_tile_in_a_block_of_eight_twice,
        (torch.zeros(6, 6, 6), one),
        None,
        tmp_path / "added.py",
        monkeypatch,
    )
    torch.testing.assert_close(out, added, rtol=0, atol=0)
    each = torch.zeros(6, 6, 6, 6)
    each[:, 3, 3, :] = 5.0
    for name, kernel in [
        ("tile", _stored_through_a_range_twice_around_a_tile_of_one_element_twice),
        ("integer", _stored_through_a_range_twice_around_an_integer_twice),
    ]:
        _, (out,) = _interpreted(
            kernel,
            (torch.zeros(6, 6, 6, 6), one),
            None,
            tmp_path / f"range_twice_{name}.py",
            monkeypatch,
        )
        torch.testing.assert_close(out, each, rtol=0, atol=0)
    six = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    _added_through_a_tile_in_a_block_of_eight_twice.reset()
    _, (out,) = _interpreted(
        _added_through_a_tile_in_a_block_of_eight_twice,
        (torch.zeros(6, 6, 6), six),
        None,
        tmp_path / "added_six.py",
        monkeypatch,
    )
    torch.testing.assert_close(out, torch.ones(6, 6, 6), rtol=0, atol=0)
    for kernel, r in [
        (_added_through_a_tile_in_blocks_of_two_twice, six),
        (_added_through_a_tile_twice_under_dynamic_shapes, one),
    ]:
        kernel.reset()
        with (
            mock_cuda_unavailable(),
            pytest.raises(
                exc.BackendUnsupported,
                match="two 1-D index tensors of one tile.*"
                "fix a block size that holds it",
            ),
        ):
            cpu_bind(kernel, (torch.zeros(6, 6, 6), r))


@helion.kernel(static_shapes=True)
def _stored_through_a_tile_over_a_loaded_bound_twice(
    out: torch.Tensor, r: torch.Tensor, end: torch.Tensor
) -> torch.Tensor:
    for _outer in hl.tile(1):
        for tile in hl.tile(end[0], block_size=8):
            c = r[tile]
            hl.store(out, [c, hl.arange(6), c], 1.0)
    return out


@helion.kernel(static_shapes=True)
def _stored_through_a_tile_in_a_shared_registered_block_twice(
    out: torch.Tensor, r: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    block = hl.register_block_size(8)
    for tile in hl.tile(x.size(0), block_size=block):
        x[tile] = x[tile] + 1.0
    for tile in hl.tile(r.size(0), block_size=block):
        c = r[tile]
        a = hl.arange(6)
        hl.store(out, [c, a, c], 1.0)
    return out


@skipUnlessBackends(["triton", "cute"])
def test_a_tile_at_two_dims_whose_block_has_no_size_stays_refused() -> None:
    """A tile is left alone at two dims only where its extent is known when
    the kernel is bound.  Two tiles have no extent at all there, a block
    whose size is ``None``: a tile over a bound that the kernel loads, and
    a tile in a registered block that loops of other extents share.  Each
    stays refused, by name, also with a block size that the kernel fixes."""
    six = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    for kernel, args in [
        (
            _stored_through_a_tile_over_a_loaded_bound_twice,
            (torch.zeros(6, 6, 6), six, torch.tensor([6], dtype=torch.int32)),
        ),
        (
            _stored_through_a_tile_in_a_shared_registered_block_twice,
            (torch.zeros(6, 6, 6), torch.cat([six, six]), torch.zeros(6)),
        ),
    ]:
        kernel.reset()
        with (
            mock_cuda_unavailable(),
            pytest.raises(
                exc.BackendUnsupported, match="two 1-D index tensors of one tile"
            ),
        ):
            cpu_bind(kernel, args)


@skipUnlessBackends(["triton"])
def test_a_tiles_index_tensor_twice_behind_a_range_that_stands_once_binds() -> None:
    """With the tile's index tensor twice behind a range that stands once,
    the first index tensor is the range's and stands once: the kernel
    binds."""
    r = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    kernel = _added_through_a_range_ahead_of_a_tile_index_tensor_twice
    kernel.reset()
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, (torch.zeros(6, 6, 6), r))
        code = bound.to_code(bound.config_spec.default_config())
    assert "atomic_add" in code, code


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_added_through_a_slice_ahead_of_a_zero_dim_index(
    out: torch.Tensor, rows: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        hl.atomic_add(out, [slice(None), rows[0]], y[tile])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_added_through_a_slice_ahead_of_zero_dim_indexes_apart(
    out: torch.Tensor, rows: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        hl.atomic_add(out, [slice(None), rows[0], 1, rows[1]], y[tile])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_added_through_a_slice_ahead_of_two_zero_dim_indexes(
    out: torch.Tensor, rows: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        hl.atomic_add(out, [slice(None), rows[0], rows[1]], y[tile])
    return out


@skipUnlessBackends(["triton"])
def test_an_atomic_of_a_tiles_block_over_a_sliced_dim_is_right_where_one_block_holds_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An atomic whose operand is a tile's block, over the whole dim that a
    slice selects, is the statement on whole tensors where one block holds
    the dim: six elements in the default config's block of 8.  A 0-d index
    tensor behind the slice indexes as the integer in its place does: one
    (``[:, z]``), two that stand apart (``[:, z, 1, q]``) and two that stand
    together (``[:, z, q]``).  The kernels bind and are not refused.  What
    smaller blocks give is the listed gap
    ``store-value-of-a-tiles-block-over-a-whole-dim`` and is not held
    here."""
    rows = torch.tensor([1, 0], dtype=torch.int32)
    y = torch.arange(6.0) + 1
    one = torch.zeros(6, 2)
    one[:, 1] = y
    apart = torch.zeros(6, 2, 2, 2)
    apart[:, 1, 1, 0] = y
    together = torch.zeros(6, 2, 2)
    together[:, 1, 0] = y
    for kernel, expected in [
        (_a_tiles_block_added_through_a_slice_ahead_of_a_zero_dim_index, one),
        (_a_tiles_block_added_through_a_slice_ahead_of_zero_dim_indexes_apart, apart),
        (_a_tiles_block_added_through_a_slice_ahead_of_two_zero_dim_indexes, together),
    ]:
        _, (out,) = _interpreted(
            kernel,
            (torch.zeros(expected.shape), rows, y),
            8,
            tmp_path / f"{kernel.name}.py",
            monkeypatch,
        )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@helion.kernel(backend="triton", static_shapes=True)
def _a_value_with_a_leading_dim_stored_through_a_tiles_index_and_a_range(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(y.size(0)):
        c = r[tile]
        a = hl.arange(y.size(0))
        out[c, a, rows[0]] = y[tile][None, :]
    return out


def _leading_dim_arguments() -> tuple[torch.Tensor, ...]:
    return (
        torch.zeros(6, 6, 2),
        torch.tensor([1, 0], dtype=torch.int32),
        torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32),
        torch.tensor([10.0, -11.0, 12.0, 13.0, -14.0, 15.0]),
    )


@skipUnlessBackends(["triton"])
def test_a_value_with_a_leading_dim_through_paired_lane_sources_is_refused() -> None:
    """A value with a dim of one element ahead of its region's dims is an
    operand that Triton refuses as it is; with that dim dropped the store is
    the one of the value without it.  Through a 0-d index tensor beside a
    tile's index tensor and a range, that store pairs the lanes of two
    sources, and at a block of one element it stores another result than
    the statement on whole tensors
    (``zero-dim-index-counts-among-index-tensors``).  The value with the
    leading dim does not join it: while the tile's loop has several blocks
    (six elements in blocks of 4) the store is refused, by name."""
    kernel = _a_value_with_a_leading_dim_stored_through_a_tiles_index_and_a_range
    kernel.reset()
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, _leading_dim_arguments())
        config = bound.config_spec.default_config()
        config.config["block_sizes"] = [4]
        with pytest.raises(
            exc.BackendUnsupported,
            match="an operand that has dims ahead of the region's",
        ):
            bound.to_code(config)


@skipUnlessBackends(["triton"])
def test_a_value_with_a_leading_dim_is_stored_where_one_block_holds_the_tile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where one block holds the tile's six elements (the default config's
    block of 8), the tile's index tensor and the range are one lane source:
    the leading dim is dropped as an assignment drops it, and the store is
    the statement on whole tensors."""
    out, rows, r, y = _leading_dim_arguments()
    expected = torch.zeros(6, 6, 2)
    expected[r.long(), torch.arange(6), 1] = y[None, :]
    _, (stored,) = _interpreted(
        _a_value_with_a_leading_dim_stored_through_a_tiles_index_and_a_range,
        (out, rows, r, y),
        None,
        tmp_path / "leading_dim.py",
        monkeypatch,
    )
    torch.testing.assert_close(stored, expected, rtol=0, atol=0)


@helion.kernel(static_shapes=True)
def _number_stored_through_a_host_zero_dim_index_that_stands_twice(
    out: torch.Tensor, s: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([out.size(2), out.size(3)]):
        out[s, s, tile_r.index, tile_c.index] = 1.0
    return out


@skipUnlessBackends(["triton", "cute"])
def test_a_host_zero_dim_index_that_stands_twice_keeps_binding() -> None:
    """A number stored through two tiles' own indexes beside a 0-d host
    tensor (a kernel argument) that stands first and again keeps binding: an
    assignment of a number compares nothing, with a host tensor in the 0-d
    index's place as with one that the body loads."""
    _number_stored_through_a_host_zero_dim_index_that_stands_twice.reset()
    with mock_cuda_unavailable():
        cpu_bind(
            _number_stored_through_a_host_zero_dim_index_that_stands_twice,
            (torch.zeros(2, 2, 2, 3), torch.tensor(1)),
        )


@helion.kernel(static_shapes=True)
def _number_stored_through_two_tiles_own_indexes_beside_a_zero_dim_index(
    out: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([out.size(2), out.size(3)]):
        row = rows[0]
        out[row, row, tile_r.index, tile_c.index] = 1.0
    return out


def _own_index_arguments() -> tuple[torch.Tensor, ...]:
    return (torch.zeros(2, 2, 4, 4), torch.tensor([1, 0], dtype=torch.int32))


@skipUnlessBackends(["triton", "cute"])
def test_a_number_stored_through_two_tiles_own_indexes_keeps_binding() -> None:
    """An assignment of a number has no result and compares nothing, like
    ``hl.store``: the refusal at bind does not ask about its subscript,
    which is each lowering's.  With a loaded 0-d index that stands twice
    beside the own indexes of two tiles the kernel binds."""
    kernel = _number_stored_through_two_tiles_own_indexes_beside_a_zero_dim_index
    kernel.reset()
    with mock_cuda_unavailable():
        cpu_bind(kernel, _own_index_arguments())


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("block", [1, 2, 8])
def test_a_number_stored_through_two_tiles_own_indexes_matches_eager(
    block: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tile's own index in a store is replaced by its tile, so that store
    addresses the tiles' dims: the statement on whole tensors in blocks of
    one and of two elements and in blocks that hold the tiles."""
    expected = torch.zeros(2, 2, 4, 4)
    expected[1, 1] = 1.0
    _, (out,) = _interpreted(
        _number_stored_through_two_tiles_own_indexes_beside_a_zero_dim_index,
        _own_index_arguments(),
        block,
        tmp_path / f"own_indexes_{block}.py",
        monkeypatch,
    )
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@helion.kernel(static_shapes=True)
def _added_through_two_tiles_in_one_fixed_block_each(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([4, 4], block_size=[4, 4]):
        row = rows[0]
        hl.atomic_add(out, [row, row, r[tile_r], c[tile_c]], 1.0)
    return out


@helion.kernel(static_shapes=True)
def _added_through_two_tiles_in_fixed_blocks_of_two(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([4, 4], block_size=[2, 2]):
        row = rows[0]
        hl.atomic_add(out, [row, row, r[tile_r], c[tile_c]], 1.0)
    return out


@skipUnlessBackends(["triton"])
def test_two_tiles_that_one_block_each_holds_pair_as_on_whole_tensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Triton's lowering pairs the lanes of the two tiles' index tensors,
    which is the statement on whole tensors where one block holds each
    tile.  A kernel that fixes such blocks has no other config: it binds,
    compiles and adds to eager's four elements.  So does the kernel whose
    blocks the config gives, at a config with such blocks.  In blocks of two
    elements the lanes pair within a block: that config is refused, by
    name, when its code is generated, whether the kernel fixes the blocks or
    the config gives them."""
    rows = torch.tensor([1, 0], dtype=torch.int32)
    r = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
    c = torch.tensor([1, 3, 0, 2], dtype=torch.int32)
    expected = torch.zeros(2, 2, 4, 4)
    expected.index_put_(
        (torch.tensor(1), torch.tensor(1), r.long(), c.long()),
        torch.tensor(1.0),
        accumulate=True,
    )
    by_the_config = _added_through_a_zero_dim_index_that_stands_twice
    for kernel, block in [
        (_added_through_two_tiles_in_one_fixed_block_each, None),
        (by_the_config, 4),
    ]:
        _, (out,) = _interpreted(
            kernel,
            (torch.zeros(2, 2, 4, 4), rows, r, c),
            block,
            tmp_path / f"{kernel.name}.py",
            monkeypatch,
        )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    for kernel, block in [
        (_added_through_two_tiles_in_fixed_blocks_of_two, None),
        (by_the_config, 2),
    ]:
        kernel.reset()
        with mock_cuda_unavailable():
            bound = cpu_bind(kernel, (torch.zeros(2, 2, 4, 4), rows, r, c))
            config = bound.config_spec.default_config()
            if block is not None:
                sizes = config.config["block_sizes"]
                config.config["block_sizes"] = [block] * len(sizes)
            with pytest.raises(exc.BackendUnsupported, match="stands twice"):
                bound.to_code(config)


@helion.kernel(static_shapes=True)
def _hl_stored_through_a_zero_dim_index_that_stands_twice(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([r.size(0), c.size(0)]):
        row = rows[0]
        hl.store(out, [row, row, r[tile_r], c[tile_c]], 1.0)
    return out


def _hl_store_arguments() -> tuple[torch.Tensor, ...]:
    return (
        torch.zeros(2, 2, 2, 3),
        torch.tensor([1, 0], dtype=torch.int32),
        torch.arange(2, dtype=torch.int32),
        torch.arange(3, dtype=torch.int32),
    )


@skipUnlessBackends(["triton"])
def test_hl_store_with_its_first_index_tensor_twice_is_refused_in_the_lowering() -> (
    None
):
    """``hl.store`` has no result whose shape type propagation counts, so
    the refusal at bind does not see it.  With the 0-d index among them the
    index tensors of the two tiles pair lane by lane, and which elements
    meet changes with the block sizes (``KNOWN_GAPS.md``,
    ``zero-dim-index-counts-among-index-tensors``): the lowering refuses the
    subscript by name."""
    kernel = _hl_stored_through_a_zero_dim_index_that_stands_twice
    kernel.reset()
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, _hl_store_arguments())
        with pytest.raises(exc.BackendUnsupported, match="stands twice"):
            bound.to_code(bound.config_spec.default_config())


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("block_sizes", [[2, 2], [1, 1]])
def test_hl_store_with_its_first_index_tensor_twice_keeps_compiling_on_cute(
    block_sizes: list[int],
) -> None:
    """The CuTe backend compiles that ``hl.store``: each thread stores at
    its own lanes of the two tiles, which reaches every element of the
    tiles' block whatever the block sizes."""
    kernel = _hl_stored_through_a_zero_dim_index_that_stands_twice
    args = _hl_store_arguments()
    kernel.reset()
    with cpu_render_target():
        code = cpu_bind(kernel, args).to_code(helion.Config(block_sizes=block_sizes))
    expected = torch.zeros(2, 2, 2, 3)
    expected[1, 1] = 1.0
    torch.testing.assert_close(
        execute_thread_program(code, args).result, expected, rtol=0, atol=0
    )


@helion.kernel(backend="metal", static_shapes=True)
def _stored_through_a_zero_dim_index_behind_a_new_axis(
    out: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
        hl.store(out, [None, rows[0], rows[tile_r], rows[tile_c]], 1.0)
    return out


@skipUnlessBackends(["metal"])
@forbid_cuda_work()
def test_a_zero_dim_index_among_tiles_beside_a_new_axis_compiles_per_thread() -> None:
    """The refusal above is of a lowering that expands index expressions.
    Metal holds one index per thread and expands nothing: each thread
    stores at its own lanes of the two tiles, which reaches every element
    of the tiles' block at any block size.  The subscript compiles there,
    with the element that the body loads for the 0-d index (``load``) as it
    is in the address."""
    args = (torch.zeros(2, 2, 3), torch.tensor([1, 0, 1], dtype=torch.int32))
    bound = _stored_through_a_zero_dim_index_behind_a_new_axis.bind(args)
    code = bound.to_code(bound.config_spec.default_config())
    assert re.search(
        r"tl\.store\(out \+ \(load \* 6 \+ load_1 \* 3 \+ load_2 \* 1\), 1\.0, ",
        code,
    ), code


@helion.kernel(backend="metal", static_shapes=True)
def _stored_through_a_zero_dim_index_that_stands_twice_on_metal(
    out: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([out.size(2), out.size(3)]):
        row = rows[0]
        hl.store(out, [row, row, rows[tile_r], rows[tile_c]], 1.0)
    return out


@skipUnlessBackends(["metal"])
@forbid_cuda_work()
def test_hl_store_with_its_first_index_tensor_twice_stays_refused_on_metal() -> None:
    """An ``hl.store`` whose first index tensor stands again beside a 0-d
    index tensor and the index tensors of two tiles is refused by name on
    Metal as on Triton: the refusal is of the subscript, whatever a lowering
    does with its index expressions.  The tiles run over two and over three
    elements: two tiles of one extent that one block each holds whole pair
    element by element, and are no two lane sources."""
    args = (torch.zeros(2, 2, 2, 3), torch.tensor([1, 0, 1], dtype=torch.int32))
    bound = _stored_through_a_zero_dim_index_that_stands_twice_on_metal.bind(args)
    with pytest.raises(exc.BackendUnsupported, match="stands twice"):
        bound.to_code(bound.config_spec.default_config())


@helion.kernel(backend="triton", static_shapes=True)
def _swapped_with_operands_along_the_tile_behind_flattened_tiles(
    new: torch.Tensor, expected: torch.Tensor, w: torch.Tensor, e: torch.Tensor
) -> torch.Tensor:
    for tile_j in hl.tile(new.size(0)):
        for tile_m, tile_n in hl.tile([new.size(1), new.size(2)]):
            for tile_k in hl.tile(new.size(3)):
                hl.atomic_cas(
                    new, [tile_j, tile_m, tile_n, tile_k], 0, w[tile_k][None, None, :]
                )
                hl.atomic_cas(
                    expected,
                    [tile_j, tile_m, tile_n, tile_k],
                    e[tile_k][None, None, :],
                    9,
                )
    return new


@helion.kernel(backend="triton", static_shapes=True)
def _operands_along_a_tile_ahead_of_flattened_tiles(
    stored: torch.Tensor,
    added: torch.Tensor,
    masked: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    for tile_i in hl.tile(stored.size(0)):
        for tile_j in hl.tile(stored.size(1)):
            for tile_m, tile_n in hl.tile([stored.size(2), stored.size(3)]):
                value = v[tile_j][:, None, None]
                hl.store(stored, [tile_i, tile_j, tile_m, tile_n], value)
                hl.atomic_add(added, [tile_i, tile_j, tile_m, tile_n], value)
                hl.store(
                    masked,
                    [tile_i, tile_j, tile_m, tile_n],
                    7,
                    extra_mask=value % 2 == 0,
                )
    return stored


@helion.kernel(backend="triton", static_shapes=True)
def _swapped_with_an_operand_along_a_tile_ahead_of_flattened_tiles(
    swapped: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    for tile_i in hl.tile(swapped.size(0)):
        for tile_j in hl.tile(swapped.size(1)):
            for tile_m, tile_n in hl.tile([swapped.size(2), swapped.size(3)]):
                hl.atomic_cas(
                    swapped,
                    [tile_i, tile_j, tile_m, tile_n],
                    0,
                    v[tile_j][:, None, None],
                )
    return swapped


def _interpreted_with_flattened_tiles(
    kernel: Kernel[object],
    args: tuple[torch.Tensor, ...],
    block_sizes: list[int],
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run the kernel's Triton code in Triton's interpreter with its loop
    over two dims flattened."""
    kernel.reset()
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        config = bound.config_spec.default_config()
        config.config["block_sizes"] = block_sizes
        config.config["flatten_loops"] = [True]
        code = bound.to_code(config)
    interpret_triton_selection(code, args, path, monkeypatch)


@skipUnlessBackends(["triton"])
def test_an_operand_of_fewer_dims_gets_the_pointers_dims_over_flattened_tiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An operand of a store, an atomic or a compare-and-swap, and a mask,
    gets one dim for each dim of the pointer it reaches, whatever its rank
    and wherever it has one element.  Where ``flatten_loops`` makes two
    tiles one dim of the pointer, an operand with one element along each of
    them has two dims of one element for that dim.  It gets one dim for
    the pair, with the region's rank and with fewer dims:

    - An operand of ``hl.atomic_cas`` along the tile behind the pair
      (``w[tile_k][None, None, :]`` for ``out[tile_j, tile_m, tile_n,
      tile_k]``) has three dims for a pointer of three.
    - A value along a tile ahead of the pair (``v[tile_j][:, None, None]``
      for ``out[tile_i, tile_j, tile_m, tile_n]``) stands on the dim of
      ``tile_j``, also with the two blocks equal, as here: in a store, an
      add, a mask and a compare-and-swap."""
    w = torch.arange(1, 7, dtype=torch.int32)
    e = w + 100
    # Every second element along the last dim holds the value the swap
    # expects.
    even = (torch.arange(6) % 2 == 0).expand(2, 4, 8, 6)
    new = torch.where(even, 0, 5).to(torch.int32)
    expected = torch.where(even, e, -3).to(torch.int32)
    _interpreted_with_flattened_tiles(
        _swapped_with_operands_along_the_tile_behind_flattened_tiles,
        (new, expected, w, e),
        [2, 2, 4, 2],
        tmp_path / "behind.py",
        monkeypatch,
    )
    torch.testing.assert_close(new, torch.where(even, w, 5).to(torch.int32))
    torch.testing.assert_close(expected, torch.where(even, 9, -3).to(torch.int32))

    # Four elements a dim in blocks of 2: the blocks of the two tiles ahead
    # of the pair are equal, so a value on the wrong one meets no shape
    # error.
    v = torch.tensor([3, 4, 6, 9], dtype=torch.int32)
    along_j = v[None, :, None, None].expand(4, 4, 4, 4)
    stored, added, masked, swapped = (
        torch.zeros(4, 4, 4, 4, dtype=torch.int32) for _ in range(4)
    )
    _interpreted_with_flattened_tiles(
        _operands_along_a_tile_ahead_of_flattened_tiles,
        (stored, added, masked, v),
        [2, 2, 2, 2],
        tmp_path / "ahead.py",
        monkeypatch,
    )
    torch.testing.assert_close(stored, along_j, msg="stored")
    torch.testing.assert_close(added, along_j, msg="added")
    torch.testing.assert_close(
        masked, torch.where(along_j % 2 == 0, 7, 0).to(torch.int32), msg="masked"
    )
    _interpreted_with_flattened_tiles(
        _swapped_with_an_operand_along_a_tile_ahead_of_flattened_tiles,
        (swapped, v),
        [2, 2, 2, 2],
        tmp_path / "ahead_swapped.py",
        monkeypatch,
    )
    torch.testing.assert_close(swapped, along_j, msg="swapped")


@helion.kernel(backend="triton", static_shapes=True)
def _a_ranges_values_stored_through_a_gathered_index_and_the_range(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        row = rows[0]
        a = hl.arange(r.size(0))
        c = r[tile]
        out[c, a, row] = (a * 100.0)[None, :]
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_behind_a_new_axis_assigned_over_a_whole_dim(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        out[1, :, 2] = (r[tile] * 1.0)[None, :]
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _another_tiles_block_behind_a_new_axis_assigned_at_a_tile(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile, tile2 in hl.tile([out.size(1), r.size(0)]):
        out[1, tile, 2] = (r[tile2] * 1.0)[None, :]
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_block_behind_a_new_axis_assigned_at_its_tile(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        out[1, tile, 2] = (r[tile] * 1.0)[None, :]
    return out


@skipUnlessBackends(["triton"])
def test_dims_ahead_are_dropped_only_from_a_value_of_the_regions_dims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A value's dims of one element ahead of the region's are dropped where
    the dims that stay are the region's as they are typed: one element, the
    same tile's block, or as many elements of a dim that no tile gives.  A
    tile's block over a whole dim, another tile's block at a tile, and a
    range's six elements at the dim that a tile's index tensor types
    beside a 0-d index tensor are none of these.  Triton refuses such a
    value with the dims in place, at every block size: also where one
    block holds the tile's whole extent, so that no config decides whether
    the kernel compiles.  Dropped, the value would broadcast wherever the
    block sizes let it: in blocks of one element each block's element
    would go over the whole row, and the row would end as six times the
    last one.  The tile's own block at its tile keeps its reshape."""
    from triton.runtime.interpreter import InterpreterError

    rows = torch.tensor([1, 0], dtype=torch.int32)
    r = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    for kernel, shape in (
        (_a_tiles_block_behind_a_new_axis_assigned_over_a_whole_dim, (3, 6, 3)),
        (_another_tiles_block_behind_a_new_axis_assigned_at_a_tile, (3, 6, 3)),
        (_a_ranges_values_stored_through_a_gathered_index_and_the_range, (6, 6, 3)),
    ):
        for block in (1, 8):
            kernel.reset()
            args = (torch.zeros(shape), rows, r)
            with mock_cuda_unavailable():
                bound = cpu_bind(kernel, args)
                config = bound.config_spec.default_config()
                sizes = config.config["block_sizes"]
                config.config["block_sizes"] = [block] * len(sizes)
                code = bound.to_code(config)
            (store,) = [line for line in code.splitlines() if "tl.store(" in line]
            assert "reshape" not in store, (kernel.name, block, store)
            with pytest.raises(InterpreterError, match="shape|rank"):
                interpret_triton_selection(
                    code,
                    args,
                    tmp_path / f"{kernel.name}_{block}.py",
                    monkeypatch,
                )
            assert not args[0].any(), (kernel.name, block)
    expected = torch.zeros(3, 6, 3)
    expected[1, :, 2] = r.to(torch.float32)
    code, (out,) = _interpreted(
        _a_tiles_block_behind_a_new_axis_assigned_at_its_tile,
        (torch.zeros(3, 6, 3), rows, r),
        4,
        tmp_path / "at_its_tile.py",
        monkeypatch,
    )
    (store,) = [line for line in code.splitlines() if "tl.store(" in line]
    assert "tl.reshape(" in store, store
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_index_and_a_range_along_one_dim_beside_a_slice(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        out[r[tile][None, None, :], a[None, :], :] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_index_and_a_range_along_one_dim_beside_a_second_tile(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile, tile2 in hl.tile([r.size(0), out.size(2)]):
        a = hl.arange(6)
        out[r[tile][None, None, :], a[None, :], tile2.index] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_range_ahead_of_a_tiles_index_and_the_range_along_one_dim(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        hl.atomic_add(out, [a, r[tile][None, :, None], a[None, :, None]], 1.0)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_index_and_a_range_along_a_dim_each_beside_a_slice(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        out[r[tile][None, None, :], a[:, None], :] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _two_index_tensors_of_one_tile_along_one_dim_beside_a_slice(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        out[r[tile][None, None, :], tile.index[None, :], :] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_index_and_a_range_along_one_dim_of_the_whole_value(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        out[r[tile][None, None, :], a[None, :], a[None, None, :]] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tiles_index_in_a_block_of_eight_and_a_range_along_one_dim(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0), block_size=8):
        a = hl.arange(6)
        out[r[tile][None, None, :], a[None, :], :] = 1.0
    return out


@skipUnlessBackends(["triton"])
def test_two_lane_sources_along_one_dim_are_refused_config_by_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Index tensors that broadcast together, not all 1-D, align from the
    trailing end.  Two kinds of subscript have valid index expressions only
    with that layout: one with an index tensor of two dims or more that has
    fewer dims than the broadcast, in a value with a dim outside it (a
    slice, a second tile); and one whose 1-D index tensor would run along
    the dim of its place if each tensor had a dim of its own.  Where such a
    subscript puts a tile's block and a range along one dim, their lanes
    pair within a block: the range's six values for each element of the tile
    in blocks of one element, and the statement on whole tensors where one
    block holds the tile.  A config whose block does not hold the tile is an
    error, by name, when its code is generated; one whose block does
    compiles, to eager's result.  That is of a tile with as many elements
    as the range: in a block that holds it, a tile of one element (which
    eager broadcasts against the six) or of five (for which eager raises)
    would pair its block's lanes with the range's under its own mask, and
    stays an error by name."""
    r = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    index, a = r.to(torch.int64), torch.arange(6)
    beside_a_slice = torch.zeros(6, 6, 3)
    beside_a_slice[index[None, None, :], a[None, :], :] = 1.0
    beside_a_tile = torch.zeros(6, 6, 6)
    beside_a_tile[index[None, None, :], a[None, :], :] = 1.0
    added = torch.zeros(6, 6, 6)
    added.index_put_(
        (a, index[None, :, None], a[None, :, None]),
        torch.tensor(1.0),
        accumulate=True,
    )
    for kernel, expected in [
        (_a_tiles_index_and_a_range_along_one_dim_beside_a_slice, beside_a_slice),
        (_a_tiles_index_and_a_range_along_one_dim_beside_a_second_tile, beside_a_tile),
        (_a_range_ahead_of_a_tiles_index_and_the_range_along_one_dim, added),
    ]:
        for block in (1, 2):
            kernel.reset()
            with mock_cuda_unavailable():
                bound = cpu_bind(kernel, (torch.zeros(expected.shape), r))
                config = bound.config_spec.default_config()
                sizes = config.config["block_sizes"]
                config.config["block_sizes"] = [block] * len(sizes)
                with pytest.raises(
                    exc.BackendUnsupported,
                    match="the lanes of two sources along one dim",
                ):
                    bound.to_code(config)
        _, (out,) = _interpreted(
            kernel,
            (torch.zeros(expected.shape), r),
            8,
            tmp_path / f"{kernel.name}.py",
            monkeypatch,
        )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    for rows in ([3], [3, 0, 5, 1, 4]):
        short = torch.tensor(rows, dtype=torch.int32)
        for kernel in (
            _a_tiles_index_in_a_block_of_eight_and_a_range_along_one_dim,
            _a_tiles_index_and_a_range_along_one_dim_beside_a_slice,
        ):
            kernel.reset()
            with mock_cuda_unavailable():
                bound = cpu_bind(kernel, (torch.zeros(6, 6, 3), short))
                config = bound.config_spec.default_config()
                if config.config["block_sizes"]:
                    config.config["block_sizes"] = [8]
                with pytest.raises(
                    exc.BackendUnsupported,
                    match="the lanes of two sources along one dim",
                ):
                    bound.to_code(config)


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("block", [1, 8])
def test_the_aligned_subscripts_beside_the_refused_ones_compile(
    block: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the refusal leaves: a tile's block and a range along a dim
    each, and two index tensors of ONE tile along one dim (their lanes pair
    within the tile at every block size), both beside a slice, are the
    statement on whole tensors at a block of one element and at a block
    that holds the tile.  A subscript whose broadcast is the whole value
    compiles: the statement on whole tensors where one block holds the
    tile."""
    r = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    index, a = r.to(torch.int64), torch.arange(6)
    along_a_dim_each = torch.zeros(6, 6, 3)
    along_a_dim_each[index[None, None, :], a[:, None], :] = 1.0
    of_one_tile = torch.zeros(6, 6, 3)
    of_one_tile[index[None, None, :], a[None, :], :] = 1.0
    for kernel, expected in [
        (_a_tiles_index_and_a_range_along_a_dim_each_beside_a_slice, along_a_dim_each),
        (_two_index_tensors_of_one_tile_along_one_dim_beside_a_slice, of_one_tile),
    ]:
        _, (out,) = _interpreted(
            kernel,
            (torch.zeros(6, 6, 3), r),
            block,
            tmp_path / f"{kernel.name}_{block}.py",
            monkeypatch,
        )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    if block == 8:
        whole = torch.zeros(6, 6, 6)
        whole[index[None, None, :], a[None, :], a[None, None, :]] = 1.0
        _, (out,) = _interpreted(
            _a_tiles_index_and_a_range_along_one_dim_of_the_whole_value,
            (torch.zeros(6, 6, 6), r),
            block,
            tmp_path / "of_the_whole_value.py",
            monkeypatch,
        )
        torch.testing.assert_close(out, whole, rtol=0, atol=0)


@helion.kernel(backend="triton", static_shapes=True)
def _an_index_of_two_dims_and_a_tile_ahead_of_a_zero_dim_index(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        b = hl.arange(4)
        x = b[:, None] * 0 + a[None, :]
        t = tile.index
        out[x, t, rows[0]] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _an_index_of_two_dims_and_a_tile_ahead_of_a_number(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        b = hl.arange(4)
        x = b[:, None] * 0 + a[None, :]
        t = tile.index
        out[x, t, 1] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_tile_ahead_of_an_index_of_two_dims_and_a_zero_dim_index(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        b = hl.arange(4)
        x = b[:, None] * 0 + a[None, :]
        t = tile.index
        out[t, x, rows[0]] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _an_index_of_two_dims_and_a_zero_dim_index_ahead_of_a_tile(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        b = hl.arange(4)
        x = b[:, None] * 0 + a[None, :]
        t = tile.index
        out[x, rows[0], t] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _an_index_of_one_dim_and_a_tile_ahead_of_a_zero_dim_index(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        t = tile.index
        out[a, t, rows[0]] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_zero_dim_index_and_a_number_ahead_of_an_index_of_two_dims(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for _tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        b = hl.arange(4)
        x = b[:, None] * 0 + a[None, :]
        out[rows[0], 2, x] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _an_index_of_two_dims_and_a_new_axis_ahead_of_a_zero_dim_index(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for _tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        b = hl.arange(4)
        x = b[:, None] * 0 + a[None, :]
        out[x, None, rows[0]] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _added_through_two_indexes_of_three_dims_a_slice_between_and_a_zero_dim_index(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for _tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        b = hl.arange(4)
        x = b[:, None, None] * 0 + b[None, :, None] * 0 + a[None, None, :]
        y = b[:, None, None] * 0 + b[None, :, None] * 0 + a[None, None, :]
        hl.atomic_add(out, [x, slice(None), y, rows[0]], 1.0)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _stored_through_an_index_of_two_dims_twice_and_a_zero_dim_index(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for _tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        b = hl.arange(4)
        x = b[:, None] * 0 + a[None, :]
        out[x, 1, x, rows[0]] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _stored_through_an_index_of_two_dims_and_a_range_beside_a_zero_dim_index(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for _tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        b = hl.arange(4)
        a2 = hl.arange(6)
        x = b[:, None] * 0 + a[None, :]
        out[x, 1, a2, rows[0]] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _added_through_an_index_of_two_dims_and_a_range_beside_a_zero_dim_index(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for _tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        b = hl.arange(4)
        a2 = hl.arange(6)
        x = b[:, None] * 0 + a[None, :]
        hl.atomic_add(out, [x, 1, a2, rows[0]], 1.0)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _stored_through_an_index_of_two_dims_twice(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for _tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        b = hl.arange(4)
        x = b[:, None] * 0 + a[None, :]
        out[x, 1, x] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _stored_with_dims_ahead_through_an_index_of_two_dims_apart(
    out: torch.Tensor, v: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(v.size(0)):
        x = 6 * hl.arange(4)[:, None] + hl.arange(6)[None, :]
        hl.store(out, [x, tile, rows[0]], v[tile][None, None, None, None, :])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _added_with_dims_ahead_through_an_index_of_two_dims_apart(
    out: torch.Tensor, v: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(v.size(0)):
        x = 6 * hl.arange(4)[:, None] + hl.arange(6)[None, :]
        hl.atomic_add(out, [x, tile, r[tile]], v[tile][None, None, None, None, None, :])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _stored_under_a_mask_with_dims_ahead_through_an_index_of_two_dims_apart(
    out: torch.Tensor, v: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(v.size(0)):
        x = 6 * hl.arange(4)[:, None] + hl.arange(6)[None, :]
        mask = v[tile][None, None, None, None, :] > 2.0
        hl.store(out, [x, tile, rows[0]], 1.0, extra_mask=mask)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _swapped_against_dims_ahead_through_an_index_of_two_dims_apart(
    out: torch.Tensor, v: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(v.size(0)):
        x = 6 * hl.arange(4)[:, None] + hl.arange(6)[None, :]
        hl.atomic_cas(
            out,
            [x, tile, rows[0]],
            (v[tile] * 0.0)[None, None, None, None, :],
            v[tile][None, None, :],
        )
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _swapped_to_dims_ahead_through_an_index_of_two_dims_apart(
    out: torch.Tensor, v: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(v.size(0)):
        x = 6 * hl.arange(4)[:, None] + hl.arange(6)[None, :]
        hl.atomic_cas(
            out,
            [x, tile, rows[0]],
            (v[tile] * 0.0)[None, None, :],
            v[tile][None, None, None, None, :],
        )
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _stored_through_an_index_of_two_dims_apart(
    out: torch.Tensor, v: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(v.size(0)):
        x = 6 * hl.arange(4)[:, None] + hl.arange(6)[None, :]
        hl.store(out, [x, tile, rows[0]], v[tile][None, None, :])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _stored_with_one_dim_ahead_through_an_index_of_two_dims_apart(
    out: torch.Tensor, v: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(v.size(0)):
        x = 6 * hl.arange(4)[:, None] + hl.arange(6)[None, :]
        hl.store(out, [x, tile, rows[0]], v[tile][None, None, None, :])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _stored_through_a_padded_index_of_two_dims_twice_beside_a_tile(
    out: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(out.size(1)):
        a = hl.arange(2)[None, :]
        out[a, tile, a] = 1.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _added_through_a_tiles_index_and_a_range_twice(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        hl.atomic_add(out, [tile.index, a, a], 1.0)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _added_through_a_tiles_index_and_two_ranges(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        a2 = hl.arange(6)
        hl.atomic_add(out, [tile.index, a, a2], 1.0)
    return out


@skipUnlessBackends(["triton"])
def test_an_index_of_two_dims_apart_from_a_zero_dim_index_renders() -> None:
    """Index tensors that do not stand together in a subscript (a tile, a
    slice or an integer between them) do not broadcast together: each is
    laid out along ONE dim of the value (KNOWN_GAPS.md,
    ``index-tensor-of-several-dims-apart-from-another-index-tensor``).  A
    0-d index tensor among them is one of those index tensors, and the
    subscript is not refused: its code renders at blocks of 1 and 8, as
    upstream main renders it, and some such subscripts are PyTorch's result
    at every block size (the next test).  What the others compute at some
    block sizes is the listed gap and is not held here."""
    rows = torch.tensor([1, 0], dtype=torch.int32)
    r = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    for kernel, shape in [
        (_an_index_of_two_dims_and_a_tile_ahead_of_a_zero_dim_index, (6, 6, 3)),
        (_stored_through_an_index_of_two_dims_twice_and_a_zero_dim_index, (6, 3, 6, 3)),
        (
            _added_through_two_indexes_of_three_dims_a_slice_between_and_a_zero_dim_index,
            (6, 6, 6, 3),
        ),
    ]:
        for block in (1, 8):
            kernel.reset()
            with mock_cuda_unavailable():
                bound = cpu_bind(kernel, (torch.zeros(shape), rows, r))
                config = bound.config_spec.default_config()
                config.config["block_sizes"] = [block]
                bound.to_code(config)


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("block", [1, 2, 8])
def test_an_index_of_two_dims_beside_a_range_and_a_zero_dim_index_matches_eager(
    block: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``out[x, 1, a2, z]`` with ``x`` of two dims whose last dim has the
    range's six lanes, apart from the range ``a2``, and a 0-d index tensor:
    the layout of index tensors that stand apart puts the last dim of ``x``
    on the range's, where PyTorch broadcasts the two, so a store of a number
    and an atomic add reach PyTorch's elements at every block size, the add
    four times each in each block of the tile's loop."""
    rows = torch.tensor([1, 0], dtype=torch.int32)
    r = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    x = torch.arange(4)[:, None] * 0 + torch.arange(6)[None, :]
    index = (x, torch.tensor(1), torch.arange(6), rows[0].long())
    stored = torch.zeros(6, 3, 6, 3)
    stored[index] = 1.0
    blocks = -(-6 // block)
    added = torch.zeros(6, 3, 6, 3).index_put_(
        index, torch.tensor(float(blocks)), accumulate=True
    )
    for kernel, expected in [
        (
            _stored_through_an_index_of_two_dims_and_a_range_beside_a_zero_dim_index,
            stored,
        ),
        (
            _added_through_an_index_of_two_dims_and_a_range_beside_a_zero_dim_index,
            added,
        ),
    ]:
        _, (out,) = _interpreted(
            kernel,
            (torch.zeros(expected.shape), rows, r),
            block,
            tmp_path / f"{kernel.name}_{block}.py",
            monkeypatch,
        )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("block", [1, 8])
def test_a_number_stored_through_an_index_of_two_dims_twice_matches_eager(
    block: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``out[x, 1, x] = 1.0`` with ``x`` of two dims that stands twice, an
    integer between: the number reaches PyTorch's elements at blocks of 1
    and 8."""
    rows = torch.tensor([1, 0], dtype=torch.int32)
    r = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    x = torch.arange(4)[:, None] * 0 + torch.arange(6)[None, :]
    expected = torch.zeros(6, 3, 6)
    expected[x, 1, x] = 1.0
    _, (out,) = _interpreted(
        _stored_through_an_index_of_two_dims_twice,
        (torch.zeros(6, 3, 6), rows, r),
        block,
        tmp_path / f"twice_{block}.py",
        monkeypatch,
    )
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("block", [1, 2, 8])
def test_an_operand_with_dims_ahead_through_an_index_of_two_dims_apart_keeps_them(
    block: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An index tensor of two dims that stands apart from the other index
    tensors (``[x, tile, rows[0]]``, ``[x, tile, r[tile]]``) is laid along
    one dim of the value, and its further dim is a dim of the pointer that
    the typed region does not have.  A value, a mask or an operand of
    ``hl.atomic_cas`` (the expected and the new value, masked in a block of
    8 over six elements) with dims of one element ahead of the region's
    keeps the dims it is written with there; with more dims than the
    pointer, as here, the access is Triton's rank or shape error at every
    block size, as without the rule that drops such dims elsewhere.
    Dropped, they would put the value's lanes on the pointer's last dims,
    another result at some block size (24 of the statement's 144 elements
    in blocks of 8)."""
    from triton.runtime.errors import InterpreterError

    v = torch.arange(1, 7, dtype=torch.float32)
    rows = torch.tensor([1, 0], dtype=torch.int32)
    r = torch.tensor([5, 3, 1, 0, 2, 4])
    for kernel, shape in [
        (_stored_with_dims_ahead_through_an_index_of_two_dims_apart, (24, 6, 3)),
        (_added_with_dims_ahead_through_an_index_of_two_dims_apart, (24, 6, 6)),
        (
            _stored_under_a_mask_with_dims_ahead_through_an_index_of_two_dims_apart,
            (24, 6, 3),
        ),
        (
            _swapped_against_dims_ahead_through_an_index_of_two_dims_apart,
            (24, 6, 3),
        ),
        (
            _swapped_to_dims_ahead_through_an_index_of_two_dims_apart,
            (24, 6, 3),
        ),
    ]:
        # Triton 3.7.1's atomics raise "Cannot broadcast, rank mismatch",
        # as `tl.broadcast_to` does for the operands of a compare-and-swap.
        with pytest.raises(
            InterpreterError,
            match="pointer argument to have shape|make_shape_compatible"
            "|Cannot broadcast, rank mismatch",
        ):
            _interpreted(
                kernel,
                (torch.zeros(shape), v, rows, r),
                block,
                tmp_path / f"{kernel.name}_{block}.py",
                monkeypatch,
            )


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("block", [1, 2, 8])
def test_a_value_with_one_dim_ahead_through_an_index_of_two_dims_apart_broadcasts(
    block: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through ``[x, tile, rows[0]]`` (``x`` of two dims, laid along one dim
    of the value) the pointer has one dim more than the typed region.  A
    value with ONE dim of one element ahead of the region has the pointer's
    rank: it keeps that dim and broadcasts over the pointer as it is
    written, so it stores what the value without that dim stores (PyTorch's
    statement in a block of 1, the listed layout in a block of 8), and in
    blocks of 2 both are Triton's shape error."""
    from triton.runtime.errors import InterpreterError

    v = torch.arange(1, 7, dtype=torch.float32)
    rows = torch.tensor([1, 0], dtype=torch.int32)
    r = torch.tensor([5, 3, 1, 0, 2, 4])
    kernels = [
        _stored_through_an_index_of_two_dims_apart,
        _stored_with_one_dim_ahead_through_an_index_of_two_dims_apart,
    ]
    if block == 2:
        for kernel in kernels:
            with pytest.raises(InterpreterError, match="make_shape_compatible"):
                _interpreted(
                    kernel,
                    (torch.zeros(24, 6, 3), v, rows, r),
                    block,
                    tmp_path / f"{kernel.name}_{block}.py",
                    monkeypatch,
                )
        return
    (written,), (one_ahead,) = (
        _interpreted(
            kernel,
            (torch.zeros(24, 6, 3), v, rows, r),
            block,
            tmp_path / f"{kernel.name}_{block}.py",
            monkeypatch,
        )[1]
        for kernel in kernels
    )
    torch.testing.assert_close(one_ahead, written, rtol=0, atol=0)


@skipUnlessBackends(["triton"])
def test_a_padded_index_of_two_dims_twice_beside_a_tile_fails_as_it_did() -> None:
    """``out[a, tile, a] = 1.0`` with ``a = hl.arange(2)[None, :]``: an
    index tensor whose two dims come from padded ranges fails in the layout
    of index tensors that stand apart, the lowering's error."""
    kernel = _stored_through_a_padded_index_of_two_dims_twice_beside_a_tile
    kernel.reset()
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, (torch.zeros(2, 4, 2),))
        with pytest.raises(
            exc.InductorLoweringError, match="Invalid index 3 for shape"
        ):
            bound.to_code(bound.config_spec.default_config())


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("block", [1, 8])
def test_a_range_twice_behind_a_tiles_index_runs_along_a_dim_at_each_place(
    block: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Several 1-D index tensors run along a dim each, at each place they
    stand at.  A range that stands twice behind a tile's index has a dim at
    each place: the atomic adds to all 216 elements, as the same statement
    with the range written as two values does, and not to the 36 elements
    ``out[t, i, i]``."""
    r = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    for kernel in [
        _added_through_a_tiles_index_and_a_range_twice,
        _added_through_a_tiles_index_and_two_ranges,
    ]:
        _, (out,) = _interpreted(
            kernel,
            (torch.zeros(6, 6, 6), r),
            block,
            tmp_path / f"{kernel.name}_{block}.py",
            monkeypatch,
        )
        torch.testing.assert_close(out, torch.ones(6, 6, 6), rtol=0, atol=0)


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("block", [1, 8])
def test_subscripts_near_out_x_tile_z_are_the_statement_on_whole_tensors(
    block: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The statement on whole tensors in every block, for subscripts near
    ``out[x, tile, z]`` (``x`` of two dims, ``z`` a 0-d index tensor, the
    listed layout): an integer in the place of ``z`` (``out[x, tile, 1]``),
    and ``z`` beside ``x`` (ahead of the tile, and with the tile ahead of
    both); the tile's own index is the tile's dim, and the index tensor
    keeps its two.  So do an index tensor of ONE dim apart from the 0-d
    one, which has no second dim to place, and an index tensor of two
    dims apart from it where no other dim of the value has lanes: with an
    integer between them the value has no dim besides the index tensor's
    own and nothing is expanded, and a new axis is a dim of one element."""
    rows = torch.tensor([1, 0], dtype=torch.int32)
    r = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    x = torch.arange(4)[:, None] * 0 + torch.arange(6)[None, :]
    with_a_number = torch.zeros(6, 6, 3)
    with_a_number[x, :, 1] = 1.0
    behind_the_tile = torch.zeros(6, 6, 3)
    behind_the_tile[:, x, 1] = 1.0
    ahead_of_the_tile = torch.zeros(6, 3, 6)
    ahead_of_the_tile[x, 1, :] = 1.0
    one_dim = torch.zeros(6, 6, 3)
    one_dim[torch.arange(6), :, 1] = 1.0
    number_between = torch.zeros(3, 6, 6)
    number_between[1, 2, x] = 1.0
    new_axis_between = torch.zeros(6, 3)
    new_axis_between[x, None, 1] = 1.0
    for kernel, expected in [
        (_an_index_of_two_dims_and_a_tile_ahead_of_a_number, with_a_number),
        (_a_tile_ahead_of_an_index_of_two_dims_and_a_zero_dim_index, behind_the_tile),
        (
            _an_index_of_two_dims_and_a_zero_dim_index_ahead_of_a_tile,
            ahead_of_the_tile,
        ),
        (_an_index_of_one_dim_and_a_tile_ahead_of_a_zero_dim_index, one_dim),
        (
            _a_zero_dim_index_and_a_number_ahead_of_an_index_of_two_dims,
            number_between,
        ),
        (
            _an_index_of_two_dims_and_a_new_axis_ahead_of_a_zero_dim_index,
            new_axis_between,
        ),
    ]:
        _, (out,) = _interpreted(
            kernel,
            (torch.zeros(expected.shape), rows, r),
            block,
            tmp_path / f"{kernel.name}_{block}.py",
            monkeypatch,
        )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@helion.kernel(backend="triton", static_shapes=True)
def _an_index_of_two_dims_and_a_tile_ahead_of_an_index_of_one_dim(
    out: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        a = hl.arange(6)
        b = hl.arange(4)
        x = b[:, None] * 0 + a[None, :]
        out[x, tile, r[tile]] = 1.0
    return out


@skipUnlessBackends(["triton"])
def test_an_index_of_two_dims_apart_from_one_with_a_dim_compiles_as_it_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An index tensor of two dims apart from an index tensor that has a
    dim compiles.  One block that holds
    the tile gives PyTorch's result.  What smaller blocks give is the
    listed gap
    ``index-tensor-of-several-dims-apart-from-another-index-tensor`` and
    is not held here."""
    r = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    x = torch.arange(4)[:, None] * 0 + torch.arange(6)[None, :]
    expected = torch.zeros(6, 6, 6)
    expected[x, :, r.long()] = 1.0
    _, (out,) = _interpreted(
        _an_index_of_two_dims_and_a_tile_ahead_of_an_index_of_one_dim,
        (torch.zeros(6, 6, 6), r),
        8,
        tmp_path / "apart.py",
        monkeypatch,
    )
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@helion.kernel(backend="triton", static_shapes=True)
def _a_copy_through_a_tiles_own_index_beside_a_zero_dim_index(
    out: torch.Tensor, src: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        z = rows[0]
        a = hl.arange(6)
        b = hl.arange(4)
        x = b[:, None] * 0 + a[None, :]
        t = tile.index
        out[x, z, t] = src[x, z, t] * 2.0
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _a_copy_through_a_tile_beside_a_zero_dim_index(
    out: torch.Tensor, src: torch.Tensor, rows: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(r.size(0)):
        z = rows[0]
        a = hl.arange(6)
        b = hl.arange(4)
        x = b[:, None] * 0 + a[None, :]
        out[x, z, tile] = src[x, z, tile] * 2.0
    return out


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("block", [1, 8])
def test_a_copy_through_a_tiles_own_index_is_the_copy_through_the_tile(
    block: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tensor loaded and stored through one subscript with a tile's own
    index beside an index tensor and a 0-d index tensor: type propagation
    types the tile's index as an index tensor that pairs with the others,
    and the lowering addresses the tile's dim, in the load as in the store.
    Each loaded element goes back to the place it was loaded from, at every
    block size, so the copy is not among the accesses refused for a value
    typed for a paired region: it is the kernel with the tile in the place
    of its own index, the statement with the tile's dim on both sides."""
    rows = torch.tensor([1, 0], dtype=torch.int32)
    r = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int32)
    src = torch.arange(6 * 3 * 6, dtype=torch.float32).reshape(6, 3, 6) + 1
    x = torch.arange(4)[:, None] * 0 + torch.arange(6)[None, :]
    expected = torch.zeros(6, 3, 6)
    expected[x, 1, :] = src[x, 1, :] * 2.0
    for kernel in (
        _a_copy_through_a_tiles_own_index_beside_a_zero_dim_index,
        _a_copy_through_a_tile_beside_a_zero_dim_index,
    ):
        _, (out,) = _interpreted(
            kernel,
            (torch.zeros(6, 3, 6), src, rows, r),
            block,
            tmp_path / f"{kernel.name}_{block}.py",
            monkeypatch,
        )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
