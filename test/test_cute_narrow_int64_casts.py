"""Which conversions between fp32 and int64 go through int32, without a GPU."""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing.cute_cast_kernels import FOLDED_RANKS_CONFIG
from helion._testing.cute_cast_kernels import casts
from helion._testing.cute_cast_kernels import folded_ranks
from helion._testing.cute_cast_kernels import masked
from helion._testing.cute_cast_kernels import nearest
from helion._testing.cute_cast_kernels import nearest_2d
from helion._testing.cute_cast_kernels import rounded
from helion._testing.cute_cast_kernels import shifted
from helion._testing.cute_cast_kernels import uniforms
from helion._testing.cute_cast_kernels import window_mean
from helion._testing.cute_codegen import cpu_bind as _cpu_bind
from helion._testing.cute_codegen import with_index_type
import helion.language as hl
from helion.language import tile_ops

if TYPE_CHECKING:
    from torch.fx import Node

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

CONVERT = torch.ops.prims.convert_element_type.default


def cpu_bind(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    index_dtype: torch.dtype = torch.int32,
) -> BoundKernel:
    return _cpu_bind(with_index_type(kernel, index_dtype), args)


def _nodes(bound: BoundKernel) -> list[Node]:
    return [
        node
        for info in bound.host_function.device_ir.graphs
        for node in info.graph.nodes
    ]


def _conversions(bound: BoundKernel) -> list[tuple[torch.dtype, torch.dtype]]:
    """The (from, to) dtypes of the explicit conversions, in graph order."""
    return [
        (node.args[0].meta["val"].dtype, node.meta["val"].dtype)
        for node in _nodes(bound)
        if node.target is CONVERT
    ]


def _device_code(bound: BoundKernel) -> str:
    return bound.to_triton_code(bound.config_spec.default_config())


def test_an_index_from_a_bounded_float_is_int32() -> None:
    bound = cpu_bind(nearest, (torch.zeros(4, 100), 250))
    assert _conversions(bound) == [(torch.float32, torch.int32)]
    assert "Int64" not in _device_code(bound)


@pytest.mark.parametrize(
    ("index", "scale", "dtype"),
    # An int32 index times a half fits int32 whatever the size is; twice it does
    # not, nor does half of an int64 one.
    [
        (torch.int32, 0.5, torch.int32),
        (torch.int32, 2.0, torch.int64),
        (torch.int64, 0.5, torch.int64),
    ],
)
def test_a_shape_known_at_launch_only_bounds_the_index_by_its_dtype(
    index: torch.dtype, scale: float, dtype: torch.dtype
) -> None:
    @helion.kernel(static_shapes=False)
    def halves(x: torch.Tensor, scale: hl.constexpr) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[(tile.index * scale).to(torch.int64)]
        return out

    bound = cpu_bind(halves, (torch.zeros(64), scale), index)
    assert _conversions(bound) == [(torch.float32, dtype)]
    index_dtypes = {
        node.meta["val"].dtype
        for node in _nodes(bound)
        if node.target is tile_ops.tile_index
    }
    assert index_dtypes == {index}


def test_comparisons_and_numbers_read_the_int32_index() -> None:
    bound = cpu_bind(window_mean, (torch.zeros(50), 120))
    assert torch.int64 not in {
        node.meta["val"].dtype
        for node in _nodes(bound)
        if isinstance(node.meta.get("val"), torch.Tensor)
    }


def test_values_that_may_not_fit_keep_their_conversion() -> None:
    bound = cpu_bind(casts, (torch.zeros(64), torch.zeros(64, dtype=torch.int64)))
    wide, narrow, fp32 = torch.int64, torch.int32, torch.float32
    assert _conversions(bound) == [
        (fp32, wide),  # loaded
        (fp32, wide),  # past 2**31
        (fp32, narrow),  # bounded,
        (narrow, wide),  # and extended for a product past 32 bits
        (wide, fp32),  # n
        (wide, narrow),  # n within its clamps
        (narrow, fp32),
    ]


@pytest.mark.parametrize(
    ("scale", "fits"),
    # The largest product is 63 * scale: 2**31 - 1 is no fp32 value, and the one
    # below it leaves no room for the rounding of the product.
    [(3.4e7, True), (3.5e7, False), (-3.4e7, True), (-3.5e7, False)],
)
def test_the_bound_covers_both_ends_of_int32(scale: float, fits: bool) -> None:
    @helion.kernel(static_shapes=True)
    def scaled(x: torch.Tensor, scale: hl.constexpr) -> torch.Tensor:
        out = torch.empty([64], dtype=torch.int64, device=x.device)
        for tile in hl.tile(64):
            out[tile] = (tile.index * scale).to(torch.int64)
        return out

    first = _conversions(cpu_bind(scaled, (torch.zeros(1), scale)))[0]
    assert first == (torch.float32, torch.int32 if fits else torch.int64)


def test_the_bounds_cover_what_the_operands_and_fills_round_to() -> None:
    bound = cpu_bind(rounded, (torch.zeros(2, dtype=torch.int64),))
    wide, narrow, fp32 = torch.int64, torch.int32, torch.float32
    assert _conversions(bound) == [(fp32, wide), (wide, fp32)]
    assert narrow not in {to for _, to in _conversions(bound)}


def test_broadcast_indices_are_int32() -> None:
    bound = cpu_bind(nearest_2d, (torch.zeros(20, 30), 50))
    assert _conversions(bound) == [(torch.float32, torch.int32)] * 2


def test_tiles_that_share_a_block_are_bounded_by_the_dtype() -> None:
    @helion.kernel(static_shapes=True)
    def two_loops(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        short = torch.empty([64], dtype=torch.int64, device=x.device)
        width = hl.register_block_size(8, 64)
        for tile in hl.tile(64, block_size=width):
            short[tile] = (tile.index * 4096.0).to(torch.int64)
        for tile in hl.tile(x.size(0), block_size=width):
            out[tile] = (tile.index * 4096.0).to(torch.int64).to(torch.float32)
        return out

    # A block of two extents has none of its own.  Taking the short loop's would
    # narrow the long one's index, which passes the greatest int32.
    converted = _conversions(cpu_bind(two_loops, (torch.zeros(1 << 20),)))
    assert torch.int32 not in {to for _, to in converted}


def test_a_long_chain_has_a_twin() -> None:
    @helion.kernel(static_shapes=True)
    def chain(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            at = (tile.index * 0.5).to(torch.int64)
            for _ in hl.static_range(600):
                at = at + 1
            out[tile] = at.to(torch.float32)
        return out

    kinds = _conversions(cpu_bind(chain, (torch.zeros(64),)))
    assert kinds == [(torch.float32, torch.int32), (torch.int32, torch.float32)]


def test_a_tile_that_starts_past_zero_is_bounded_by_its_dtype_alone() -> None:
    # The 24 elements from 40 on would fit int32 if they started at zero.
    wide = _conversions(cpu_bind(shifted, (torch.zeros(64), 8.0e7)))
    assert wide == [(torch.float32, torch.int64)] * 2


def test_what_a_mask_keeps_is_converted_from_int32() -> None:
    bound = cpu_bind(masked, (torch.zeros(64, dtype=torch.int64),))
    wide, narrow, fp32 = torch.int64, torch.int32, torch.float32
    assert _conversions(bound) == [(wide, narrow), (narrow, fp32)] * 2


def test_random_words_are_folded_and_converted_in_int32() -> None:
    bound = cpu_bind(uniforms, (torch.zeros(64, 4), 7))
    conversions = _conversions(bound)
    assert (torch.int32, torch.float32) in conversions
    assert (torch.int64, torch.float32) not in conversions
    # Each signed word is flipped where it is negative, without a select.
    module = ast.parse(bound.to_code(bound.config_spec.default_config()))
    (device,) = (
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "_helion_uniforms"
    )
    fold = re.compile(r"cutlass\.Int32\((\w+)\) \^ \(?cutlass\.Int32\(\1\) >> 31\)?")
    xors = [
        ast.unparse(node)
        for node in ast.walk(device)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitXor)
    ]
    assert len([text for text in xors if fold.fullmatch(text)]) == 4
    assert not any(isinstance(node, ast.IfExp) for node in ast.walk(device))


def test_the_register_emitter_folds_a_sign_in_int32() -> None:
    # It lowers a node from the values of its own operands alone.
    bound = cpu_bind(folded_ranks, (torch.empty((5, 64), dtype=torch.bfloat16), 8))
    source = bound.to_code(helion.Config.from_dict(FOLDED_RANKS_CONFIG))
    assert "row_selected_indices" in source and "sort_rank" not in source
    assert re.search(
        r"cutlass\.Int32\((.+?)\) \^ \(?cutlass\.Int32\(\1\) >> 31", source
    )
