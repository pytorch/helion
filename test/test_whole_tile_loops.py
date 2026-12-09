"""Device loops whose bounds are computed from tensor values but whose extent
the bounds' arithmetic proves a multiple of the block (``loop_bounds``): a
block-sparse walk drops the tile mask from its loads and reductions on Triton.

Source checks make up the CPU lane; the GPU check, marked ``cuda``, runs the
kernels on whole and clamped blocks.
"""

from __future__ import annotations

import ast
from unittest.mock import patch

import pytest
import torch

import helion
from helion import _compat
from helion._compiler import indexing_strategy
from helion._compiler.loop_bounds import known_power_of_two_divisor
from helion._testing import DEVICE
from helion._testing import onlyOn
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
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
def _block_sparse_row_sums(
    x: torch.Tensor, blocks: torch.Tensor, span: hl.constexpr, stride: hl.constexpr
) -> torch.Tensor:
    """Per row, the sum of ``x[row, start:end]`` over the listed blocks, with
    ``start = blocks[i] * stride`` and ``end = min(start + span, N)``."""
    m, n = x.shape
    out = torch.zeros([m], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(span)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for block in hl.tile(blocks.size(0), block_size=1):
            start = blocks[block.id] * stride
            end = torch.minimum(start + span, start.new_full([], n))
            for tile_n in hl.tile(start, end, block_size=block_n):
                acc = acc + torch.sum(x[tile_m, tile_n], dim=-1)
        out[tile_m] = acc
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _block_sparse_double(
    x: torch.Tensor, blocks: torch.Tensor, span: hl.constexpr, stride: hl.constexpr
) -> torch.Tensor:
    """``2 * x`` over the listed blocks' columns (as ``_block_sparse_row_sums``
    walks them), zero elsewhere: a store in the walk, which on N = 256 drops
    its mask."""
    m, n = x.shape
    out = torch.zeros_like(x)
    block_n = hl.register_block_size(span)
    for tile_m in hl.tile(m):
        for block in hl.tile(blocks.size(0), block_size=1):
            start = blocks[block.id] * stride
            end = torch.minimum(start + span, start.new_full([], n))
            for tile_n in hl.tile(start, end, block_size=block_n):
                out[tile_m, tile_n] = x[tile_m, tile_n] * 2
    return out


@helion.kernel(
    backend="triton",
    static_shapes=False,
    index_dtype=torch.int32,
    autotune_effort="none",
)
def _wide_end_fill(
    x: torch.Tensor, out: torch.Tensor, scale: int, variant: hl.constexpr
) -> torch.Tensor:
    """Ones in ``out[:, :end]`` for an ``end`` that traces as int32 but that
    the device code computes in int64 (eager's int32 value is 0):

    - 0: ``min(x[0] * 4 * scale, 0)``, a product with a host scalar;
    - 1: the same through a conversion to int32, which emits no cast;
    - 2: ``min(where(x[0] < 0, x[0], zeros(1, int32)) * full([], 4, int32),
      0)`` with an int64 ``x``, whose ``where`` takes the int64 branch's
      width.  The factor is a tensor on purpose: Helion's ``mul`` casts a
      product with a literal back to its traced dtype, which would narrow
      the end and leave the test nothing to catch.
    """
    m, _ = out.shape
    for tile_m in hl.tile(m):
        if variant == 2:
            value = x[0]
            zero = hl.full([1], 0, dtype=torch.int32)
            picked = torch.where(value < 0, value, zero).reshape(())
            end = torch.clamp_max(picked * hl.full([], 4, dtype=torch.int32), 0)
        else:
            end = torch.clamp_max((x[0] * 4) * scale, 0)
            if variant == 1:
                end = torch.ops.prims.convert_element_type.default(end, torch.int32)
        for tile_n in hl.tile(0, end, block_size=4):
            out[tile_m, tile_n] = torch.ones(
                [tile_m, tile_n], dtype=out.dtype, device=out.device
            )
    return out


# Per ``_wide_end_fill`` variant: ``x`` (its eager ``end`` is 0, its device
# value -2**32 + 16 or -2**34 + 64, whose int32 narrowing is 16 or 64) and
# ``scale``.
_WIDE_END_INPUTS = {
    0: ([-268435455], torch.int32, 4),
    1: ([-268435455], torch.int32, 4),
    2: ([-(2**32) + 16], torch.int64, 1),
}


def _reference(x, blocks, span, stride):
    out = torch.zeros(x.size(0), dtype=torch.float32, device=x.device)
    for block in blocks.tolist():
        start = block * stride
        out += x[:, start : min(start + span, x.size(1))].float().sum(-1)
    return out


def _data_dependent_masks(code: str) -> list[str]:
    """The tile masks the generated device code bounds by a computed value
    (the inner loop's ``end``) rather than a static extent."""
    return [
        ast.unparse(node)
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]).startswith("mask_")
        and isinstance(node.value, ast.Compare)
        and not isinstance(node.value.comparators[0], ast.Constant)
    ]


def _code(
    n: int, span: int, stride: int, block_n: int, dtype: torch.dtype = torch.int32
) -> str:
    x = torch.zeros(32, n)
    blocks = torch.zeros(3, dtype=dtype)
    bound = _block_sparse_row_sums._bind_isolated((x, blocks, span, stride))
    # ``block_n`` is registered before the row tile.
    return bound.to_triton_code(helion.Config(block_sizes=[block_n, 16]))


@skipIfRefEager("inspects generated device code")
@pytest.mark.parametrize(
    ("n", "span", "stride", "block_n", "masked"),
    [
        # The blocks tile N: every tile is whole.
        (256, 64, 64, 32, False),
        # The min with N clamps the last block (192:256); its tiles stay whole
        # while the block divides N.
        (256, 96, 96, 32, False),
        # A span wider than N clamps every block to N (FlexAttention's empty
        # mask): whole tiles while the block divides N.
        (256, 1 << 20, 1 << 20, 64, False),
        # N, the span or the stride leaves a partial tile.
        (250, 64, 64, 32, True),
        (256, 48, 48, 32, True),
        (256, 64, 48, 32, True),
    ],
)
def test_block_sparse_walk_masks(cpu_codegen, n, span, stride, block_n, masked):
    masks = _data_dependent_masks(_code(n, span, stride, block_n))
    assert bool(masks) == masked, masks


@skipIfRefEager("inspects generated device code")
def test_wide_bounds_keep_masks(cpu_codegen):
    # int64 bounds run the loop cast to the int32 index type while the mask
    # compares the lanes with the uncast end, so whole tiles are not taken
    # from them.
    assert _data_dependent_masks(_code(256, 64, 64, 32, torch.int64))


@skipIfRefEager("inspects generated device code")
def test_unsigned_index_type_keeps_masks(cpu_codegen):
    # Triton's loop compares its counter signed while an unsigned mask
    # compares the lanes unsigned, so an unsigned index type takes no
    # whole-tile proof, even for bounds of its own type.
    kernel = helion.kernel(
        _block_sparse_row_sums.fn,
        backend="triton",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.uint32,
    )
    bound = kernel._bind_isolated(
        (torch.zeros(32, 256), torch.zeros(3, dtype=torch.uint32), 64, 64)
    )
    code = bound.to_triton_code(helion.Config(block_sizes=[32, 16]))
    assert _data_dependent_masks(code)


@skipIfRefEager("inspects generated device code")
@pytest.mark.parametrize("variant", sorted(_WIDE_END_INPUTS))
def test_wide_bounds_computed_from_int32_keep_masks(cpu_codegen, variant):
    # The device code computes ``end`` in int64 although the trace types it
    # int32 (``_wide_end_fill``); the loop runs over it narrowed to int32,
    # and only the mask, which compares with the wide value, keeps the
    # narrowed loop from storing.
    values, dtype, scale = _WIDE_END_INPUTS[variant]
    x = torch.tensor(values, dtype=dtype)
    bound = _wide_end_fill._bind_isolated((x, torch.zeros(4, 64), scale, variant))
    code = bound.to_triton_code(helion.Config(block_sizes=[4]))
    # The row mask compares with the dynamic ``m``; the loop's compares with
    # the computed end.
    end_masks = [mask for mask in _data_dependent_masks(code) if "< m" not in mask]
    assert end_masks, code


@skipIfRefEager("inspects generated device code")
@pytest.mark.parametrize(("span", "block_pointer"), [(64, True), (48, False)])
def test_whole_tiles_take_block_pointers(cpu_codegen, span, block_pointer):
    # A whole tile can neither store past its loop's end nor read there, so
    # under ``indexing="block_ptr"`` the store of a whole-tile walk takes a
    # block pointer, as for a static extent the block divides; a walk with
    # partial tiles keeps its masked pointer store.  (Triton 3.9 has no block
    # pointers; the source is rendered as for an earlier Triton.)
    bound = _block_sparse_double._bind_isolated(
        (torch.zeros(32, 256), torch.zeros(3, dtype=torch.int32), span, 64)
    )
    with (
        patch.object(_compat, "_supports_block_ptr", lambda: True),
        patch.object(
            indexing_strategy, "block_ptr_offsets_must_fit_int32", lambda: True
        ),
    ):
        code = bound.to_triton_code(
            helion.Config(block_sizes=[32, 16], indexing="block_ptr")
        )
    stores = [line.strip() for line in code.splitlines() if "tl.store(" in line]
    assert stores, code
    assert all(("make_block_ptr" in line) == block_pointer for line in stores), stores


def _bounds_graph(fill: object, factor: object, dtype: torch.dtype):
    """``start = load * factor``, ``end = minimum(start + factor, full(fill))``
    as device IR traces them, with scalar ``dtype`` values."""
    graph = torch.fx.Graph()
    scalar = torch.empty((), dtype=dtype)

    def node(target: object, *args: object, **kwargs: object) -> torch.fx.Node:
        result = graph.call_function(target, args, kwargs)
        result.meta["val"] = scalar
        return result

    loaded = graph.placeholder("loaded")
    loaded.meta["val"] = scalar
    start = node(torch.ops.aten.mul.Tensor, loaded, factor)
    end = node(
        torch.ops.aten.minimum.default,
        node(torch.ops.aten.add.Tensor, start, factor),
        node(torch.ops.aten.full.default, [], fill),
    )
    return start, end


def test_bounds_divisors():
    start, end = _bounds_graph(4096, 128, torch.int32)
    assert known_power_of_two_divisor(start) == 128
    assert known_power_of_two_divisor(end) == 128
    # An odd factor proves nothing past its own power of two.
    start, end = _bounds_graph(4096, 96, torch.int32)
    assert known_power_of_two_divisor(end) == 32
    # A float is no integer, nor is what a cast from one makes; a cast
    # between integer types keeps the power of two.
    start, end = _bounds_graph(4096, 128, torch.float32)
    assert known_power_of_two_divisor(start) == 1
    for source_dtype, divisor in ((torch.int64, 128), (torch.float32, 1)):
        start, _ = _bounds_graph(4096, 128, source_dtype)
        cast = start.graph.call_function(
            torch.ops.prims.convert_element_type.default, (start, torch.int32)
        )
        cast.meta["val"] = torch.empty((), dtype=torch.int32)
        assert known_power_of_two_divisor(cast) == divisor
    assert known_power_of_two_divisor(0) == 1 << 30
    assert known_power_of_two_divisor(True) == 1


@pytest.mark.cuda
@onlyOn(["cuda", "rocm", "xpu"])
@skipIfRefEager("requires explicit block sizes")
@pytest.mark.parametrize(
    ("n", "span", "stride"),
    [(256, 64, 64), (256, 96, 96), (256, 1 << 20, 1 << 20), (250, 64, 64)],
)
def test_block_sparse_walk_values(n, span, stride):
    x = torch.randn(48, n, device=DEVICE)
    blocks = torch.tensor([3, 0, 2], dtype=torch.int32, device=DEVICE)
    if span > n:
        blocks = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    bound = _block_sparse_row_sums._bind_isolated((x, blocks, span, stride))
    out = bound.compile_config(helion.Config(block_sizes=[32, 16]))(
        x, blocks, span, stride
    )
    torch.testing.assert_close(out, _reference(x, blocks, span, stride))


@pytest.mark.cuda
@onlyOn(["cuda", "rocm", "xpu"])
@skipIfRefEager("requires explicit block sizes")
@pytest.mark.parametrize("span", [64, 48])
def test_block_sparse_store_values(span):
    # Blocks 64 apart, 64 wide (whole tiles) or 48 wide (the second 32-wide
    # tile of each block is partial): with 48, columns 48-63 of each listed
    # block must stay zero.
    x = torch.randn(48, 256, device=DEVICE)
    blocks = torch.tensor([3, 0, 2], dtype=torch.int32, device=DEVICE)
    bound = _block_sparse_double._bind_isolated((x, blocks, span, 64))
    out = bound.compile_config(helion.Config(block_sizes=[32, 16]))(x, blocks, span, 64)
    expected = torch.zeros_like(x)
    for block in blocks.tolist():
        columns = slice(block * 64, block * 64 + span)
        expected[:, columns] = x[:, columns] * 2
    torch.testing.assert_close(out, expected)


@pytest.mark.cuda
@onlyOn(["cuda", "rocm", "xpu"])
@skipIfRefEager("requires explicit block sizes")
@pytest.mark.parametrize("variant", sorted(_WIDE_END_INPUTS))
def test_wide_bounds_computed_from_int32_store_nothing(variant):
    # Eager's ``end`` is 0: nothing is stored.  The device code's int64 end
    # narrows to 16 or 64, whose tiles the mask turns off.
    values, dtype, scale = _WIDE_END_INPUTS[variant]
    x = torch.tensor(values, dtype=dtype, device=DEVICE)
    out = torch.zeros(4, 64, device=DEVICE)
    bound = _wide_end_fill._bind_isolated((x, out, scale, variant))
    bound.compile_config(helion.Config(block_sizes=[4]))(x, out, scale, variant)
    assert int(out.count_nonzero()) == 0
