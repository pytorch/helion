"""Which int8 products CuTe sums on the BF16 tensor cores, without a GPU."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.device_ir import NodeArgsGraphInfo
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_int8_kernels import crumb_gemm
from helion._testing.cute_int8_kernels import int8_gemm
from helion._testing.cute_int8_kernels import int8_gemm_scaled
from helion._testing.cute_int8_kernels import nibble_linear
import helion.language as hl
from helion.language import _tracing_ops
from helion.language import matmul_ops

if TYPE_CHECKING:
    from torch.fx import Node

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

CONVERT = torch.ops.prims.convert_element_type.default
BF16 = (torch.bfloat16, torch.float32)
INT8 = (torch.int8, torch.int32)


def _nodes(bound: BoundKernel) -> list[Node]:
    return [
        node
        for info in bound.host_function.device_ir.graphs
        for node in info.graph.nodes
    ]


def _products(bound: BoundKernel) -> list[tuple]:
    """The dtypes of the operands and of the sum of every product in a K loop, and
    the range of K that the loop runs over."""
    graphs = bound.host_function.device_ir.graphs
    return [
        (dot.args[0].meta["val"].dtype, dot.meta["val"].dtype, *call.args[1], end)
        for call in _nodes(bound)
        if call.target is _tracing_ops._for_loop
        for end in call.args[2]
        for dot in graphs[call.args[0]].graph.nodes
        if dot.target is matmul_ops.dot
    ]


def _int32_sums(bound: BoundKernel) -> int:
    """How many sums are converted from fp32 to int32."""
    return sum(
        node.target is CONVERT
        and node.meta["val"].dtype == torch.int32
        and node.args[0].meta["val"].dtype == torch.float32
        for node in _nodes(bound)
    )


def _gemm_args(k: int) -> tuple[torch.Tensor, torch.Tensor]:
    return (torch.zeros(64, k, dtype=torch.int8), torch.zeros(k, 32, dtype=torch.int8))


@pytest.mark.parametrize(
    ("k", "ends"),
    [(1000, [1000]), (1024, [1024]), (1025, [1024, 1025]), (3072, [1024, 2048, 3072])],
)
def test_k_is_cut_where_a_sum_could_pass_what_fp32_holds(
    k: int, ends: list[int]
) -> None:
    bound = cpu_bind(int8_gemm, _gemm_args(k))
    assert _products(bound) == [
        (*BF16, begin, end) for begin, end in zip([0, *ends], ends, strict=False)
    ]
    assert _int32_sums(bound) == len(ends)
    # No tile of K holds elements of two ranges.
    (block,) = [spec for spec in bound.config_spec.block_sizes if spec.max_size >= 512]
    assert block.max_size == 1024


def test_the_products_of_a_loop_get_a_loop_each_and_share_one_sum() -> None:
    a = torch.zeros(64, 4096, dtype=torch.int8)
    b = torch.zeros(1024, 32, dtype=torch.uint8)
    bound = cpu_bind(crumb_gemm, (a, b))
    # 4,096 products of at most 128 * 2 stay below 2**24.
    assert _products(bound) == [(*BF16, 0, 1024)] * 4
    assert _int32_sums(bound) == 1
    seeds = [
        config.config
        for _, config in bound.config_spec.create_config_generation().seed_flat_config_pairs()
    ]
    # The register chain does not store an int32 output.
    assert not any(config.get("cute_register_chain") for config in seeds)
    config = next(c for c in seeds if c.get("cute_collective_compute") == "tcgen05")
    source = bound.to_code(helion.Config.from_dict(config))
    assert source.count("cute.gemm(") == 4
    assert "make_trivial_tiled_mma(cutlass.BFloat16, cutlass.BFloat16" in source


def test_a_float_reader_takes_the_fp32_sum() -> None:
    bound = cpu_bind(int8_gemm_scaled, (*_gemm_args(1024), torch.zeros(32)))
    assert _products(bound) == [(*BF16, 0, 1024)]
    assert _int32_sums(bound) == 0


@pytest.mark.parametrize("capability", [(9, 0), (12, 0)])
def test_other_targets_multiply_int8(capability: tuple[int, int]) -> None:
    bound = cpu_bind(int8_gemm, _gemm_args(1024), capability=capability)
    assert _products(bound) == [(*INT8, 0, 1024)]


@helion.kernel(static_shapes=True)
def _seeded(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(c)
    for rows, columns in hl.tile(out.shape):
        total = c[rows, columns]
        for depth in hl.tile(a.size(1)):
            total = hl.dot(a[rows, depth], b[depth, columns], acc=total)
        out[rows, columns] = total
    return out


@helion.kernel(static_shapes=True)
def _tiles_of_48(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.int32, device=a.device)
    for rows, columns in hl.tile(out.shape):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(a.size(1), block_size=48):
            total = hl.dot(a[rows, depth], b[depth, columns], acc=total)
        out[rows, columns] = total
    return out


@helion.kernel(static_shapes=True)
def _tiles_of_2048_or_more(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.int32, device=a.device)
    long = hl.register_block_size(2048, 4096)
    for rows, columns in hl.tile(out.shape):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(a.size(1), block_size=long):
            total = hl.dot(a[rows, depth], b[depth, columns], acc=total)
        out[rows, columns] = total
    return out


@helion.kernel(static_shapes=True)
def _counts_its_tiles(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.int32, device=a.device)
    for rows, columns in hl.tile(out.shape):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(a.size(1)):
            left = (a[rows, depth] ^ depth.count).to(torch.int8)
            total = hl.dot(left, b[depth, columns], acc=total)
        out[rows, columns] = total
    return out


@helion.kernel(static_shapes=True)
def _numbers_its_tiles(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.int32, device=a.device)
    for rows, columns in hl.tile(out.shape):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(a.size(1)):
            total = hl.dot(
                (a[rows, depth] ^ depth.id).to(torch.int8), b[depth, columns], acc=total
            )
        out[rows, columns] = total
    return out


@helion.kernel(static_shapes=True)
def _shares_its_tiles(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The first loop has no use for the number of a tile, and the second does."""
    plain = torch.empty([a.size(0), b.size(1)], dtype=torch.int32, device=a.device)
    numbered = torch.empty_like(plain)
    size = hl.register_block_size(32, 2048)
    for rows, columns in hl.tile(plain.shape):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(a.size(1), block_size=size):
            total = hl.dot(a[rows, depth], b[depth, columns], acc=total)
        plain[rows, columns] = total
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(a.size(1), block_size=size):
            left = (a[rows, depth] ^ depth.id).to(torch.int8)
            total = hl.dot(left, b[depth, columns], acc=total)
        numbered[rows, columns] = total
    return plain, numbered


@helion.kernel(static_shapes=True)
def _sizes_other_tiles(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.int32, device=a.device)
    size = hl.register_block_size(32, 2048)
    for rows, columns in hl.tile(out.shape):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(a.size(1), block_size=size):
            total = hl.dot(a[rows, depth], b[depth, columns], acc=total)
        for depth in hl.tile(64, block_size=size // 32):
            left = (a[rows, depth] ^ depth.id).to(torch.int8)
            total = hl.dot(left, b[depth, columns], acc=total)
        out[rows, columns] = total
    return out


@helion.kernel(static_shapes=True)
def _sizes_other_tiles_by_a_helper(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.int32, device=a.device)
    numbers = torch.empty([64], dtype=torch.int32, device=a.device)
    size = hl.register_block_size(32, 2048)
    other = helion.cdiv(size, 32)
    for rows, columns in hl.tile(out.shape):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(a.size(1), block_size=size):
            total = hl.dot(a[rows, depth], b[depth, columns], acc=total)
        out[rows, columns] = total
    for tile in hl.tile(64, block_size=other):
        numbers[tile] = tile.id
    return out, numbers


@helion.kernel(static_shapes=True)
def _bounds_its_tiles(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.int32, device=a.device)
    for rows, columns in hl.tile(out.shape):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(a.size(1)):
            total = hl.dot(
                (a[rows, depth] ^ (depth.end - depth.begin)).to(torch.int8),
                b[depth, columns],
                acc=total,
            )
        out[rows, columns] = total
    return out


@helion.kernel(static_shapes=True)
def _numbers_tiles_of_512(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.int32, device=a.device)
    for rows, columns in hl.tile(out.shape):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(a.size(1), block_size=512):
            total = hl.dot(
                (a[rows, depth] ^ depth.id).to(torch.int8), b[depth, columns], acc=total
            )
        out[rows, columns] = total
    return out


@helion.kernel(static_shapes=True)
def _searches_tiles_up_to_128(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.int32, device=a.device)
    short = hl.register_block_size(32, 128)
    for rows, columns in hl.tile(out.shape):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(a.size(1), block_size=short):
            total = hl.dot(a[rows, depth], b[depth, columns], acc=total)
        out[rows, columns] = total
    return out


@helion.kernel(static_shapes=True)
def _wraps_each_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.int32, device=a.device)
    for rows, columns in hl.tile(out.shape):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(a.size(1)):
            x, y = a[rows, depth], b[depth, columns]
            total = hl.dot(x, y, acc=total, out_dtype=torch.int8)
        out[rows, columns] = total
    return out


@helion.kernel(static_shapes=True)
def _read_in_the_loop(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.int32, device=a.device)
    for rows, columns in hl.tile(out.shape):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(a.size(1)):
            total = hl.dot(a[rows, depth], b[depth, columns], acc=total) & 0xFFFF
        out[rows, columns] = total
    return out


# One kernel for each reason to stay in int8, which its id names.
@pytest.mark.parametrize(
    ("kernel", "args"),
    [
        pytest.param(int8_gemm, _gemm_args(17 * 1024), id="too_many_ranges"),
        pytest.param(
            _seeded,
            (*_gemm_args(1024), torch.zeros(64, 32, dtype=torch.int32)),
            id="starts_at_a_tensor",
        ),
        pytest.param(_tiles_of_48, _gemm_args(4096), id="fixed_tiles_cross_a_range"),
        pytest.param(
            _tiles_of_2048_or_more,
            _gemm_args(4096),
            id="registered_tiles_cross_a_range",
        ),
        pytest.param(_counts_its_tiles, _gemm_args(2048), id="a_range_has_fewer_tiles"),
        pytest.param(_numbers_its_tiles, _gemm_args(2048), id="shorter_tiles_go_up"),
        pytest.param(_bounds_its_tiles, _gemm_args(2048), id="shorter_tiles_end_early"),
        pytest.param(
            _shares_its_tiles, _gemm_args(2048), id="another_loop_numbers_them"
        ),
        pytest.param(
            _sizes_other_tiles, _gemm_args(2048), id="another_tile_gets_shorter"
        ),
        pytest.param(
            _sizes_other_tiles_by_a_helper,
            _gemm_args(2048),
            id="another_tile_gets_shorter_by_a_helper",
        ),
        pytest.param(_wraps_each_product, _gemm_args(1024), id="wraps_each_product"),
        pytest.param(_read_in_the_loop, _gemm_args(1024), id="read_in_the_loop"),
        pytest.param(
            helion.kernel(int8_gemm.fn, static_shapes=False),
            _gemm_args(1024),
            id="k_of_unknown_length",
        ),
    ],
)
def test_other_sums_stay_in_int32(kernel: helion.Kernel, args: tuple) -> None:
    products = _products(cpu_bind(kernel, args))
    assert {product[:2] for product in products} == {INT8}


def test_a_provided_tile_is_no_longer_than_a_range() -> None:
    bound = cpu_bind(int8_gemm, _gemm_args(2048))
    source = bound.to_code(helion.Config(block_sizes=[16, 16, 2048]))
    assert "_BLOCK_SIZE_2 = 1024" in source
    plain = source.replace("cutlass.Int32", "")
    loops = re.findall(r"range\(\((\d+)\), \((\d+)\), \(_BLOCK_SIZE_2\)\)", plain)
    assert loops == [("0", "1024"), ("1024", "2048")]


def test_a_provided_tile_may_be_longer_than_the_searched_ones() -> None:
    bound = cpu_bind(_searches_tiles_up_to_128, _gemm_args(2048))
    for provided, kept in ((512, 512), (2048, 1024)):
        # (The registered size is the first of the kernel.)
        source = bound.to_code(helion.Config(block_sizes=[provided, 16, 16]))
        assert f"_BLOCK_SIZE_0 = {kept}\n" in source


def test_a_range_may_number_tiles_of_a_fixed_size() -> None:
    bound = cpu_bind(_numbers_tiles_of_512, _gemm_args(2048))
    assert _products(bound) == [(*BF16, 0, 1024), (*BF16, 1024, 2048)]


def test_one_range_may_count_its_tiles() -> None:
    assert _products(cpu_bind(_counts_its_tiles, _gemm_args(1024))) == [
        (*BF16, 0, 1024)
    ]


@helion.kernel(static_shapes=True)
def _adds_twice(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.int32, device=a.device)
    for rows, columns in hl.tile(out.shape):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(a.size(1)):
            first = hl.dot(a[rows, depth], b[depth, columns], acc=total)
            copied = first
            total = hl.dot(a[rows, depth], b[depth, columns], acc=copied)
        out[rows, columns] = total
    return out


def test_two_products_may_copy_the_sum_between_them() -> None:
    bound = cpu_bind(_adds_twice, _gemm_args(512))
    assert _products(bound) == [(*BF16, 0, 512)] * 2


@helion.kernel(static_shapes=True)
def _branch_on_the_sum(a: torch.Tensor, b: torch.Tensor, flag: int) -> torch.Tensor:
    out = torch.zeros([a.size(0)], dtype=torch.int32, device=a.device)
    for rows in hl.tile(a.size(0)):
        total = hl.zeros([rows, b.size(1)], dtype=torch.int32)
        for depth in hl.tile(a.size(1)):
            total = hl.dot(a[rows, depth], b[depth, :], acc=total)
        if flag > 0:
            out[rows] = total.sum(-1)
    return out


@helion.kernel(static_shapes=True)
def _branch_on_a_float(a: torch.Tensor, b: torch.Tensor, flag: int) -> torch.Tensor:
    out = torch.zeros([a.size(0)], dtype=torch.float32, device=a.device)
    for rows in hl.tile(a.size(0)):
        total = hl.zeros([rows, b.size(1)], dtype=torch.int32)
        for depth in hl.tile(a.size(1)):
            total = hl.dot(a[rows, depth], b[depth, :], acc=total)
        half = total.to(torch.float32)
        if flag > 0:
            out[rows] = half.sum(-1)
    return out


@pytest.mark.parametrize("k", [1024, 2048])
@pytest.mark.parametrize("kernel", [_branch_on_the_sum, _branch_on_a_float])
def test_a_branch_reads_the_new_sum(kernel: helion.Kernel, k: int) -> None:
    bound = cpu_bind(kernel, (*_gemm_args(k), 1))
    assert {product[:2] for product in _products(bound)} == {BF16}
    alive = set(_nodes(bound))
    for info in bound.host_function.device_ir.graphs:
        if isinstance(info, NodeArgsGraphInfo):
            assert alive.issuperset(info.node_args)
    assert "BFloat16" in bound.to_code(bound.config_spec.default_config())


@helion.kernel(static_shapes=True)
def _two_readers(
    a: torch.Tensor, b: torch.Tensor, scaled: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.int32, device=a.device)
    for rows, columns in hl.tile(out.shape):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(a.size(1)):
            total = hl.dot(a[rows, depth], b[depth, columns], acc=total)
        out[rows, columns] = total
        scaled[rows, columns] = total.to(torch.float32) * 0.5
    return out


def test_a_float_reader_after_an_integer_reader_takes_the_fp32_sum() -> None:
    bound = cpu_bind(_two_readers, (*_gemm_args(1024), torch.zeros(64, 32)))
    assert _int32_sums(bound) == 1
    assert not any(
        node.target is CONVERT
        and node.meta["val"].dtype == torch.float32
        and node.args[0].meta["val"].dtype == torch.int32
        for node in _nodes(bound)
    )


def test_groups_with_a_scale_stay_with_the_mma_dataflow_programs() -> None:
    args = (
        torch.zeros(64, 1024, dtype=torch.int8),
        torch.zeros(32, 512, dtype=torch.uint8),
        torch.zeros(32, 4, dtype=torch.float16),
    )
    bound = cpu_bind(helion.kernel(nibble_linear, static_shapes=True), args)
    assert {product[:2] for product in _products(bound)} == {INT8}
    assert bound.config_spec.cute_mma_dag_facts is not None
