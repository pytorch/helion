"""Epilogue subtiling of a store whose chain gives up a dim of the split
tile (a reduction of it, which would reduce each piece alone, or a view
that folds it): such a store is not split.  Nor is a store whose chain has
no value ahead of it to take apart, through its tile or through a full
slice."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._testing.triton_codegen import descriptor_coordinates
from helion._testing.triton_codegen import interpret_triton_selection
from helion._testing.triton_codegen import (
    skip_unless_interpreter_stores_through_descriptors,
)
from helion._utils import triton_is_available
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# The kernels name their backend, so another backend's lane would only repeat
# these tests.
pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("renders and interprets generated code"),
    skipUnlessBackends(["triton"]),
    pytest.mark.skipif(
        not triton_is_available(), reason="Triton is required for source generation"
    ),
]
_ROWS, _COLUMNS = 8, 16
_SUBTILED = {"block_sizes": [4, 8], "epilogue_subtile": 2}


def _minus_sums(x: torch.Tensor, out: torch.Tensor, dim: hl.constexpr) -> torch.Tensor:
    """Each tile minus its sums along ``dim``, kept: along 1 the sums are
    over the column tile, the one a split takes apart."""
    m, n = x.shape
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            tile = x[tile_m, tile_n]
            out[tile_m, tile_n] = tile.sum(dim, keepdim=True) - tile
    return out


def _sums_of_magnitudes(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The reduction behind an elementwise op of the same chain (``abs``
    keeps the padding's zeros, so no mask ends the chain between them), its
    dim counted from the end."""
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        tile = x[tile_m, tile_n]
        out[tile_m, tile_n] = torch.abs(tile).sum(-1, keepdim=True) * tile
    return out


def _minus_sums_of_both(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """One reduction of both tiles."""
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        tile = x[tile_m, tile_n]
        out[tile_m, tile_n] = tile.sum((0, 1), keepdim=True) - tile
    return out


def _minus_sums_of_each(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A reduction of the row tile, which a split keeps, then one of the
    column tile."""
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        tile = x[tile_m, tile_n]
        out[tile_m, tile_n] = tile.sum(0, keepdim=True).sum(1, keepdim=True) - tile
    return out


def _plus_argmax(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        tile = x[tile_m, tile_n]
        out[tile_m, tile_n] = tile.argmax(1, keepdim=True) + tile
    return out


def _outer_sums(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Both dims of the reduced value are the split tile's: the sum keeps one
    of them and reduces the other."""
    for tile_n in hl.tile(x.size(1)):
        row = x[0, tile_n]
        out[0, tile_n] = (row[:, None] * row[None, :]).sum(1) + row
    return out


def _minus_sums_beside_the_chain(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The chain is the subtraction alone: the sums are its second operand."""
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        tile = x[tile_m, tile_n]
        out[tile_m, tile_n] = tile - tile.sum(1, keepdim=True)
    return out


def _minus_means(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A mean lowers into several buffers and keeps no tensor argument: the
    chain that starts with it has no value ahead of it."""
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        tile = x[tile_m, tile_n]
        out[tile_m, tile_n] = tile.mean(1, keepdim=True) - tile
    return out


def _minus_means_of_rows(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The mean of the row tile, which a split of the columns keeps."""
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        tile = x[tile_m, tile_n]
        out[tile_m, tile_n] = tile.mean(0, keepdim=True) - tile
    return out


def _filled_plus_one(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A factory at the head of the chain."""
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        out[tile_m, tile_n] = torch.full_like(x[tile_m, tile_n], 3.0) + 1.0
    return out


def _doubled_through_a_flat_view(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A view that folds both tiles into one dim, whose size is the whole
    tile's, and one back."""
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        flat = x[tile_m, tile_n].reshape(-1, tile_m.block_size * tile_n.block_size)
        out[tile_m, tile_n] = flat.reshape(tile_m, tile_n) * 2.0
    return out


def _regrouped(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for m, n in hl.tile([x.size(0), x.size(1)]):
        out[m, n] = x[m, n].transpose(0, 1).reshape(m, n) * 2.0
    return out


def _same_shape(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for m, n in hl.tile([x.size(0), x.size(1)]):
        out[m, n] = x[m, n].reshape(m, n) * 2.0
    return out


def _gated(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for m in hl.tile(x.size(0), block_size=16):
        v = x[m, :]
        out[m, :] = torch.sigmoid(v) * v
    return out


def _transposed(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for m in hl.tile(x.size(1), block_size=4):
        out[m, :] = x[:, m].transpose(0, 1) * 2.0
    return out


def _sums_of_planes(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for n in hl.tile(x.size(2), block_size=16):
        out[:, n] = x[:, :, n].sum(0)
    return out


def _sum_and_first(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for m in hl.tile(x.size(0), block_size=4):
        out[m, :] = x[m, :, :].sum(-1) + x[m, :, 0]
    return out


def _whole_transpose(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for m, n in hl.tile([x.size(0), x.size(1)]):
        out[m, n] = x[m, n].T * 2.0
    return out


def _full_columns(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, :], acc=acc)
        out[tile_m, :] = acc.to(out.dtype)
    return out


def _gather(x: torch.Tensor, bias: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for m in hl.tile(x.size(1), block_size=16):
        v = x[:, m]
        out[m, :] = torch.gather(v + bias[None, m], 0, v).T
    return out


def _masked(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for m in hl.tile(x.size(1), block_size=16):
        hl.store(out, [m, slice(None)], x[:, m].T * 2.0, extra_mask=x[:, m].T > 0)
    return out


def _broadcast(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for m in hl.tile(x.size(0), block_size=4):
        hl.store(out, [m, slice(None), slice(None)], x[m, :, :].sum(0))
    return out


def _padded_atomic(out: torch.Tensor) -> torch.Tensor:
    for m in hl.tile(out.size(0), block_size=16):
        v = hl.full([16, 48], 1.0)
        hl.atomic_add(out, [m, slice(None)], v * 2.0)
    return out


def _rolled(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for m in hl.tile(x.size(0)):
        v = x[m, :]
        out[m, :] = v - v.amax(-1, keepdim=True)
    return out


def _row_means_over_a_slice(x3: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A mean at the head of a chain whose store has a full slice."""
    for tile_m in hl.tile(x3.size(0), block_size=4):
        out[tile_m, :] = x3[tile_m, :, :].mean(-1) * 2.0
    return out


def _row_sums_over_a_slice(x3: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The same store behind a sum, which has a value ahead of it."""
    for tile_m in hl.tile(x3.size(0), block_size=4):
        out[tile_m, :] = x3[tile_m, :, :].sum(-1)
    return out


def _two_operands_over_a_slice(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Two values that span the store's full slice; ``x`` is the head."""
    for tile_n in hl.tile(x.size(1), block_size=16):
        out[:, tile_n] = x[:, tile_n] + y[:, tile_n]
    return out


def _scaled_over_a_slice(
    x: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The second operand has one element along the slice."""
    for tile_n in hl.tile(x.size(1), block_size=16):
        out[:, tile_n] = x[:, tile_n] * scale[None, tile_n]
    return out


def _row_sums_of_two_over_a_slice(
    x3: torch.Tensor, y3: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The second operand enters the chain ahead of its reduction."""
    for tile_m in hl.tile(x3.size(0), block_size=4):
        out[tile_m, :] = (x3[tile_m, :, :] + y3[tile_m, :, :]).sum(-1)
    return out


def _selected_over_a_slice(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The head of the chain is read twice, by the compare and the select."""
    for tile_m in hl.tile(x.size(0), block_size=16):
        v = x[tile_m, :]
        out[tile_m, :] = torch.where(v > 0, v, 0.0)
    return out


# What each kernel computes for one tile.
_HEADLESS: dict[Callable[..., torch.Tensor], Callable[[torch.Tensor], torch.Tensor]] = {
    _minus_means: lambda t: t.mean(1, keepdim=True) - t,
    _minus_means_of_rows: lambda t: t.mean(0, keepdim=True) - t,
    _filled_plus_one: lambda t: torch.full_like(t, 4.0),
}
_REDUCED: dict[Callable[..., torch.Tensor], Callable[[torch.Tensor], torch.Tensor]] = {
    _sums_of_magnitudes: lambda t: torch.abs(t).sum(-1, keepdim=True) * t,
    _minus_sums_of_both: lambda t: t.sum((0, 1), keepdim=True) - t,
    _minus_sums_of_each: lambda t: t.sum(0, keepdim=True).sum(1, keepdim=True) - t,
    _plus_argmax: lambda t: t.argmax(1, keepdim=True) + t,
    _doubled_through_a_flat_view: lambda t: t * 2.0,
}


def _input() -> torch.Tensor:
    return torch.randn([_ROWS, _COLUMNS], generator=torch.Generator().manual_seed(0))


def _per_tile(
    x: torch.Tensor, compute: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """``compute`` over the tiles of four rows and eight columns."""
    out = torch.zeros_like(x)
    for rows in range(0, _ROWS, 4):
        for columns in range(0, _COLUMNS, 8):
            tile = x[rows : rows + 4, columns : columns + 8]
            out[rows : rows + 4, columns : columns + 8] = compute(tile)
    return out


def _run_whole(
    kernel: Callable[..., torch.Tensor],
    args: tuple[object, ...],
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    saved: str = json.dumps(_SUBTILED),
) -> torch.Tensor:
    """The kernel's result under a config that names the split, as an earlier
    version saved it for this kernel or a search picked it: the kernel is
    not offered the split, the config loads and keeps the option, and the
    store is rendered whole."""
    config = helion.Config.from_json(saved)
    bound = helion.kernel(
        kernel, backend="triton", static_shapes=True, config=config
    ).bind(args)
    assert not bound.config_spec.epilogue_subtile_candidate_enabled
    assert bound.config_spec.normalized_config(config).config["epilogue_subtile"] == 2
    code = bound.to_triton_code()
    assert code.count("tl.store(") == 1
    return interpret_triton_selection(code, args, path, monkeypatch)


def test_a_reduction_of_the_split_tile_is_not_split(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Split along the column tile, each half was subtracted from the sum of
    # that half: the store rendered two pieces of ``half.sum(1) - half``.
    x = _input()
    args = (x, torch.zeros_like(x), 1)
    out = _run_whole(_minus_sums, args, tmp_path / "sums.py", monkeypatch)
    torch.testing.assert_close(out, _per_tile(x, lambda t: t.sum(1, keepdim=True) - t))


@pytest.mark.parametrize("kernel", list(_REDUCED), ids=lambda kernel: kernel.__name__)
def test_each_reduction_of_the_split_tile_is_not_split(
    kernel: Callable[..., torch.Tensor],
    cpu_codegen: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = _input()
    args = (x, torch.zeros_like(x))
    out = _run_whole(kernel, args, tmp_path / "kernel.py", monkeypatch)
    torch.testing.assert_close(out, _per_tile(x, _REDUCED[kernel]))


def test_a_reduction_that_keeps_a_dim_of_the_split_tile_is_not_split(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = _input()
    args = (x, torch.zeros_like(x))
    saved = json.dumps({"block_sizes": [8], "epilogue_subtile": 2})
    out = _run_whole(_outer_sums, args, tmp_path / "outer.py", monkeypatch, saved)
    expected = torch.zeros_like(x)
    for columns in range(0, _COLUMNS, 8):
        row = x[0, columns : columns + 8]
        expected[0, columns : columns + 8] = (row[:, None] * row[None, :]).sum(1) + row
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("kernel", list(_HEADLESS), ids=lambda kernel: kernel.__name__)
def test_a_chain_without_a_value_ahead_of_it_is_not_split(
    kernel: Callable[..., torch.Tensor],
    cpu_codegen: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The chain's own result stood in for the value to split, and its views
    # were put ahead of the chain: a config with the split failed to render
    # ("Argument ... of Node 'view_default' was used before it has been
    # defined").
    x = _input()
    args = (x, torch.zeros_like(x))
    out = _run_whole(kernel, args, tmp_path / "kernel.py", monkeypatch)
    torch.testing.assert_close(out, _per_tile(x, _HEADLESS[kernel]))


_X3 = torch.randn(8, 64, 16, generator=torch.Generator().manual_seed(2))


def _rendered_with_descriptors(
    kernel: Callable[..., torch.Tensor],
    args: tuple[torch.Tensor, ...],
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **overrides: object,
) -> tuple[bool, str, Callable[[], torch.Tensor]]:
    """Whether the kernel is offered the split, its code under a config
    that stores through tensor descriptors and names the split, and a
    function that runs that code in Triton's CPU interpreter and returns
    what it computes.  A test calls the function after its checks of the
    code: an interpreter that cannot store through a descriptor (fbtriton's)
    skips the test there.  The config is loaded from JSON, as a saved one
    is, and keeps the option."""
    args = tuple(arg.clone() for arg in args)
    with cpu_target():
        bound = cpu_bind(
            helion.kernel(kernel, backend="triton", static_shapes=True), args
        )
        saved = json.dumps(
            {
                **bound.config_spec.default_config().config,
                "indexing": "tensor_descriptor",
                "epilogue_subtile": 2,
                **overrides,
            }
        )
        config = helion.Config.from_json(saved)
        normalized = bound.config_spec.normalized_config(config).config
        assert normalized["epilogue_subtile"] == 2
        code = bound.to_code(config)

    def interpret() -> torch.Tensor:
        skip_unless_interpreter_stores_through_descriptors()
        result = interpret_triton_selection(code, args, path, monkeypatch)
        assert isinstance(result, torch.Tensor)
        return result

    return bound.config_spec.epilogue_subtile_candidate_enabled, code, interpret


def test_views_of_equal_sized_tiles(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The view requests (m, n) in both cases. After the transpose the
    # column split is on the first axis, even when the extents match.
    x = torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64)
    args = (x, torch.zeros_like(x))
    saved = json.dumps({"block_sizes": [64, 64], "epilogue_subtile": 2})
    out = _run_whole(_regrouped, args, tmp_path / "whole.py", monkeypatch, saved)
    torch.testing.assert_close(out, x.T * 2.0)
    out = _run_whole(_whole_transpose, args, tmp_path / "trans.py", monkeypatch, saved)
    torch.testing.assert_close(out, x.T * 2.0)

    bound = helion.kernel(_same_shape, backend="triton", static_shapes=True).bind(args)
    code = bound.to_triton_code(helion.Config.from_json(saved))
    assert code.count("tl.store(") == 2
    result = interpret_triton_selection(code, args, tmp_path / "split.py", monkeypatch)
    torch.testing.assert_close(result, x * 2.0)


@pytest.mark.parametrize(
    ("kernel", "x", "expected", "stores"),
    [
        (_gated, _X3[0], _X3[0].sigmoid() * _X3[0], 2),
        (_transposed, _X3[0], _X3[0].T * 2.0, 2),
        (_sums_of_planes, _X3, _X3.sum(0), 2),
        (_sum_and_first, _X3, _X3.sum(-1) + _X3[:, :, 0], 1),
    ],
    ids=["repeated_input", "permuted_slice", "moved_slice", "second_operand"],
)
def test_follow_the_slice_through_the_chain(
    kernel: Callable[..., torch.Tensor],
    x: torch.Tensor,
    expected: torch.Tensor,
    stores: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    offered, code, interpret = _rendered_with_descriptors(
        kernel, (x, torch.zeros_like(expected)), tmp_path / "k.py", monkeypatch
    )
    assert offered == (stores == 2)
    assert code.count("out_desc.store(") == stores
    torch.testing.assert_close(interpret(), expected)


def test_full_slice_of_a_literal_width_accumulator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.empty((256, 1024), dtype=torch.float16)
    y = torch.empty((1024, 64), dtype=x.dtype)
    offered, code, _ = _rendered_with_descriptors(
        _full_columns, (x, y), tmp_path / "mm.py", monkeypatch, block_sizes=[64, 32]
    )
    assert offered
    assert code.count("out_desc.store(") == 2


def test_gather_can_read_the_other_piece(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.zeros(64, 16, dtype=torch.int64)
    x[32:] = 1
    out = torch.full((16, 64), -1, dtype=x.dtype)
    offered, code, interpret = _rendered_with_descriptors(
        _gather, (x, x[0], out), tmp_path / "gather.py", monkeypatch
    )
    assert not offered
    assert "tl.split(" not in code
    torch.testing.assert_close(interpret(), torch.zeros_like(out))


def test_padded_factory_width_cannot_split_a_descriptor_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = torch.zeros(16, 48)
    offered, code, interpret = _rendered_with_descriptors(
        _padded_atomic,
        (out,),
        tmp_path / "atomic.py",
        monkeypatch,
        atomic_indexing="tensor_descriptor",
    )
    assert not offered
    assert "tl.split(" not in code
    torch.testing.assert_close(interpret(), torch.full_like(out, 2.0))


@pytest.mark.parametrize("case", ["padded", "mask", "broadcast", "rolled"])
def test_whole_store_for_an_incompatible_split(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = {}
    if case == "mask":
        kernel = _masked
        x = _X3[0]
        expected = torch.relu(x.T) * 2.0
    elif case == "padded":
        kernel = _gated
        x = _X3[0].T[:, :48].contiguous()
        expected = x.sigmoid() * x
    elif case == "broadcast":
        kernel = _broadcast
        x = _X3
        expected = (
            x.view(2, 4, 64, 16).sum(1, keepdim=True).expand(2, 4, 64, 16).reshape_as(x)
        )
    else:
        kernel = _rolled
        x = _X3.reshape(32, 256)
        expected = x - x.amax(-1, keepdim=True)
        config = {"block_sizes": [4], "reduction_loops": [32]}
    offered, code, interpret = _rendered_with_descriptors(
        kernel,
        (x, torch.zeros(expected.shape)),
        tmp_path / "k.py",
        monkeypatch,
        **config,
    )
    if case != "rolled":
        assert not offered
    assert "tl.split(" not in code
    torch.testing.assert_close(interpret(), expected)


def test_a_slice_behind_a_chain_without_a_value_ahead_of_it_is_not_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The split of a full slice takes the value ahead of the chain apart as
    # the tile split does: with a mean at the head it failed the same way.
    offered, code, interpret = _rendered_with_descriptors(
        _row_means_over_a_slice,
        (_X3, torch.zeros(8, 64)),
        tmp_path / "k.py",
        monkeypatch,
    )
    assert not offered
    assert code.count("out_desc.store(") == 1
    torch.testing.assert_close(interpret(), _X3.mean(-1) * 2.0)


def test_a_slice_behind_a_chain_with_a_value_ahead_of_it_is_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The sum's operand is the value ahead of the chain, and the sum keeps
    # the slice's dim where it is: the store is split along the slice.
    offered, code, interpret = _rendered_with_descriptors(
        _row_sums_over_a_slice,
        (_X3, torch.zeros(8, 64)),
        tmp_path / "k.py",
        monkeypatch,
    )
    assert offered
    assert code.count("out_desc.store(") == 2
    assert ("offset_0", "32") in descriptor_coordinates(code, "store")
    torch.testing.assert_close(interpret(), _X3.sum(-1))


def test_a_slice_under_a_whole_operand_of_the_chain_is_not_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The split of a slice halves the head of the chain alone: half of ``x``
    # met all of ``y`` (a ShapeMismatch when the code was rendered).  The
    # store stays whole; it is not split along its tile instead.
    generator = torch.Generator().manual_seed(3)
    x = torch.randn(64, 32, generator=generator)
    y = torch.randn(64, 32, generator=generator)
    offered, code, interpret = _rendered_with_descriptors(
        _two_operands_over_a_slice,
        (x, y, torch.zeros(64, 32)),
        tmp_path / "k.py",
        monkeypatch,
    )
    assert not offered
    assert code.count("out_desc.store(") == 1
    torch.testing.assert_close(interpret(), x + y)


def test_a_slice_under_a_whole_operand_ahead_of_a_reduction_is_not_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The sum of the two operands is taken of a half of ``x3`` and all of
    # ``y3`` whatever the chain does with it afterwards.
    y3 = torch.randn(8, 64, 16, generator=torch.Generator().manual_seed(6))
    offered, code, interpret = _rendered_with_descriptors(
        _row_sums_of_two_over_a_slice,
        (_X3, y3, torch.zeros(8, 64)),
        tmp_path / "k.py",
        monkeypatch,
    )
    assert not offered
    assert code.count("out_desc.store(") == 1
    torch.testing.assert_close(interpret(), (_X3 + y3).sum(-1))


def test_a_slice_under_an_operand_of_one_element_along_it_is_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An operand with one element along the slice broadcasts over each half.
    generator = torch.Generator().manual_seed(4)
    x = torch.randn(64, 32, generator=generator)
    scale = torch.randn(32, generator=generator)
    offered, code, interpret = _rendered_with_descriptors(
        _scaled_over_a_slice,
        (x, scale, torch.zeros(64, 32)),
        tmp_path / "k.py",
        monkeypatch,
    )
    assert offered
    assert code.count("out_desc.store(") == 2
    assert ("32", "offset_0") in descriptor_coordinates(code, "store")
    torch.testing.assert_close(interpret(), x * scale[None, :])


def test_a_slice_under_a_second_read_of_the_head_is_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The value ahead of the chain is halved wherever the chain reads it:
    # it is no operand from outside.
    x = torch.randn(64, 32, generator=torch.Generator().manual_seed(5))
    offered, code, interpret = _rendered_with_descriptors(
        _selected_over_a_slice,
        (x, torch.zeros(64, 32)),
        tmp_path / "k.py",
        monkeypatch,
    )
    assert offered
    assert code.count("out_desc.store(") == 2
    assert ("offset_0", "16") in descriptor_coordinates(code, "store")
    torch.testing.assert_close(interpret(), torch.where(x > 0, x, 0.0))


@pytest.mark.parametrize(
    ("kernel", "extra"),
    [(_minus_sums, (0,)), (_minus_sums_beside_the_chain, ())],
    ids=["another_tile", "beside_the_chain"],
)
def test_other_reductions_keep_the_split(
    kernel: Callable[..., torch.Tensor], extra: tuple[int, ...], cpu_codegen: None
) -> None:
    # The sums along the row tile are the same for each half of the column
    # tile, and sums that are an operand of the chain are taken of the whole
    # tile before it is split: the store keeps its two pieces.
    x = _input()
    args = (x, torch.zeros_like(x), *extra)
    bound = helion.kernel(kernel, backend="triton", static_shapes=True).bind(args)
    assert bound.config_spec.epilogue_subtile_candidate_enabled
    code = bound.to_triton_code(helion.Config(**_SUBTILED))
    assert code.count("tl.store(") == 2
