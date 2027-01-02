"""Products with fewer columns than the tensor cores compute at once: 8 of 16-bit operands
or 32 of fp32 ones."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import import_example
from helion._testing import skipIfNotCUDA
from helion._testing.cute_dense_tcgen05 import gb300_with_tensor_cores
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only


@helion.kernel(
    backend="cute", static_shapes=True, dot_precision="tf32", autotune_effort="none"
)
def _layer(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[i, k], weight[j, k].T, acc=acc)
        out[i, j] = acc


@helion.kernel(
    backend="cute", static_shapes=True, dot_precision="tf32", autotune_effort="none"
)
def _sum_of_layers(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + x[i, k] @ weight[j, k].T
        out[i, j] = acc


@helion.kernel(
    backend="cute", static_shapes=True, dot_precision="tf32", autotune_effort="none"
)
def _product(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[i, k], y[k, j], acc=acc)
        out[i, j] = acc


@helion.kernel(
    backend="cute", static_shapes=True, dot_precision="tf32", autotune_effort="none"
)
def _sum_of_products(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + x[i, k] @ y[k, j]
        out[i, j] = acc


@helion.kernel(
    backend="cute", static_shapes=True, dot_precision="tf32", autotune_effort="none"
)
def _sum_with_a_bias(
    x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + x[i, k] @ y[k, j]
        out[i, j] = acc + bias[None, j]


@helion.kernel(
    backend="cute", static_shapes=True, dot_precision="tf32", autotune_effort="none"
)
def _sum_stored_twice(
    x: torch.Tensor, y: torch.Tensor, scaled: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + x[i, k] @ y[k, j]
        out[i, j] = acc
        scaled[i, j] = acc * 2


@helion.kernel(
    backend="cute", static_shapes=True, dot_precision="tf32", autotune_effort="none"
)
def _sum_in_tiles_of_16(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile(out.shape, block_size=[16, 16]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + x[i, k] @ y[k, j]
        out[i, j] = acc


@helion.kernel(
    backend="cute", static_shapes=True, dot_precision="tf32", autotune_effort="none"
)
def _layer_in_steps_of_16(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> None:
    step = hl.register_block_size(16, 16)
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1), block_size=step):
            acc = hl.dot(x[i, k], weight[j, k].T, acc=acc)
        out[i, j] = acc


@helion.kernel(
    backend="cute", static_shapes=True, dot_precision="tf32", autotune_effort="none"
)
def _sum_of_dots_in_steps_of_16(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> None:
    step = hl.register_block_size(16, 16)
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1), block_size=step):
            acc = acc + hl.dot(x[i, k], weight[j, k].T)
        out[i, j] = acc


@helion.kernel(
    backend="cute", static_shapes=True, dot_precision="tf32", autotune_effort="none"
)
def _layer_in_steps(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    shortest: int,
    longest: int,
) -> None:
    step = hl.register_block_size(shortest, longest)
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1), block_size=step):
            acc = hl.dot(x[i, k], weight[j, k].T, acc=acc)
        out[i, j] = acc


@helion.kernel(
    backend="cute", static_shapes=True, dot_precision="tf32", autotune_effort="none"
)
def _product_in_steps(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, shortest: int, longest: int
) -> None:
    step = hl.register_block_size(shortest, longest)
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1), block_size=step):
            acc = hl.dot(x[i, k], y[k, j], acc=acc)
        out[i, j] = acc


@helion.kernel(
    backend="cute", static_shapes=True, dot_precision="tf32", autotune_effort="none"
)
def _layer_of_4_columns(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> None:
    columns = hl.register_block_size(4, 4)
    for i, j in hl.tile(out.shape, block_size=[None, columns]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[i, k], weight[j, k].T, acc=acc)
        out[i, j] = acc


_BY_COLUMNS = (
    _layer,
    _layer_in_steps_of_16,
    _layer_of_4_columns,
    _sum_of_dots_in_steps_of_16,
    _sum_of_layers,
)


def _id(value: object) -> str:
    return value.__name__ if callable(value) else str(value)


def _code(
    kernel: Callable[..., None], m: int, n: int, k: int, dtype: torch.dtype
) -> tuple[list[int], str]:
    """The tile and the code of ``kernel`` before it is tuned, on a GB300."""
    x = torch.empty(m, k, dtype=dtype)
    y = torch.empty(*((n, k) if kernel in _BY_COLUMNS else (k, n)), dtype=dtype)
    more = {_sum_with_a_bias: [torch.empty(n)], _sum_stored_twice: [torch.empty(m, n)]}
    with gb300_with_tensor_cores():
        bound = kernel._bind_isolated((x, y, *more.get(kernel, ()), torch.empty(m, n)))
        config = bound.config_spec.default_config()
        return config["block_sizes"], bound.to_code(config)


# (11 cases: each of the four ways to write a product, in both types, an M, N and K that
# are no multiples of a tile, and rows that TMA loads from a copy alone.)
@pytest.mark.parametrize(
    ("kernel", "dtype", "sizes", "columns"),
    [
        (_layer, torch.float32, (8, 8, 1024), 32),
        (_layer, torch.float32, (512, 16, 1000), 32),
        # (Rows of 1004 bytes: TMA loads a copy with longer ones.)
        (_layer, torch.float32, (128, 8, 251), 32),
        (_layer, torch.bfloat16, (100, 5, 1000), 8),
        (_layer, torch.bfloat16, (32, 7, 100), 8),
        (_product, torch.bfloat16, (50000, 2, 64), 8),
        (_sum_of_layers, torch.float32, (4, 3, 256), 32),
        (_sum_of_layers, torch.bfloat16, (300, 3, 2048), 8),
        (_sum_of_products, torch.bfloat16, (64, 6, 512), 8),
        # (A thread adds up a K of 222 one element after another.)
        (_sum_of_products, torch.bfloat16, (168, 5, 222), 8),
        (_sum_of_products, torch.float32, (32, 165, 512), 32),
    ],
    ids=_id,
)
def test_few_columns_start_on_the_tensor_cores(
    kernel: Callable[..., None],
    dtype: torch.dtype,
    sizes: tuple[int, int, int],
    columns: int,
) -> None:
    (rows, width, _), code = _code(kernel, *sizes, dtype)
    assert (rows, width) == (64, columns)
    assert "tcgen05" in code
    assert "cute.nvgpu.cpasync" in code


@pytest.mark.parametrize(
    ("kernel", "dtype", "sizes"),
    [
        # Too short a K for the 64 rows and 8 columns that the tensor cores compute
        (_sum_of_products, torch.bfloat16, (64, 6, 256)),
        (_sum_of_products, torch.float32, (100, 130, 32)),
        (_sum_of_layers, torch.float32, (64, 64, 50)),
        # The bias is loaded for whole tiles, and two stores would skip what they pass.
        (_sum_with_a_bias, torch.bfloat16, (64, 6, 4096)),
        (_sum_stored_twice, torch.bfloat16, (64, 6, 4096)),
        # The kernel fixes its tiles, or its steps along K.
        (_sum_in_tiles_of_16, torch.bfloat16, (64, 6, 4096)),
        (_sum_of_dots_in_steps_of_16, torch.bfloat16, (64, 6, 512)),
        # Threads share out the K of one row or one column.
        (_sum_of_products, torch.bfloat16, (64, 1, 4096)),
        (_sum_of_layers, torch.float32, (64, 1, 4096)),
        (_sum_of_layers, torch.bfloat16, (1, 6, 4096)),
    ],
    ids=_id,
)
def test_these_sums_keep_the_threads(
    kernel: Callable[..., None], dtype: torch.dtype, sizes: tuple[int, int, int]
) -> None:
    _, code = _code(kernel, *sizes, dtype)
    assert "tcgen05" not in code


@pytest.mark.parametrize(
    ("kernel", "dtype", "sizes"),
    [
        # No tensor-core program clips or fills a tile of FP8.
        (_layer, torch.float8_e4m3fn, (65, 8, 128)),
        # The tile of 8 columns needs steps of 32 along K, and 8 columns.
        (_layer_in_steps_of_16, torch.bfloat16, (65, 4, 128)),
        (_layer_of_4_columns, torch.bfloat16, (65, 4, 128)),
        # The pipeline that loads this weight needs a K of one step.
        (_layer, torch.bfloat16, (65, 4, 24)),
    ],
    ids=_id,
)
def test_blocks_that_the_tile_cannot_have_take_another_program(
    kernel: Callable[..., None], dtype: torch.dtype, sizes: tuple[int, int, int]
) -> None:
    """With the tile of 64 rows and 8 columns no config of these compiles, or it has other
    columns than the kernel registers."""
    _, code = _code(kernel, *sizes, dtype)
    assert "tcgen05" not in code


def test_a_tile_passes_the_end_of_a_short_k() -> None:
    """A step of 32 over a K of 24, whose weight has its rows along K."""
    x, y = torch.empty(64, 24), torch.empty(4, 24)
    with gb300_with_tensor_cores():
        bound = _product._bind_isolated(
            (x.bfloat16(), y.bfloat16().T, torch.empty(64, 4))
        )
        config = bound.config_spec.default_config()
        assert config["block_sizes"] == [64, 8, 32]
        assert "tcgen05" in bound.to_code(config)


@pytest.mark.parametrize(
    ("kernel", "rows", "length", "steps"),
    [(_product_in_steps, 64, 24, (16, 32)), (_layer_in_steps, 65, 48, (64, 128))],
    ids=_id,
)
def test_a_kernel_that_registers_its_steps_keeps_its_program(
    kernel: Callable[..., None], rows: int, length: int, steps: tuple[int, int]
) -> None:
    x = torch.empty(rows, length, dtype=torch.bfloat16)
    y = torch.empty(4, length, dtype=torch.bfloat16)
    args = (x, y.T if kernel is _product_in_steps else y, torch.empty(rows, 4), *steps)
    with gb300_with_tensor_cores():
        bound = kernel._bind_isolated(args)
        config = bound.config_spec.default_config()
        assert "tcgen05" not in bound.to_code(config)


@pytest.mark.parametrize(
    ("dtype", "sizes"),
    [(torch.bfloat16, (65, 4, 128)), (torch.float32, (4096, 2, 16))],
    ids=_id,
)
def test_a_weight_that_starts_inside_a_packet_keeps_the_threads(
    dtype: torch.dtype, sizes: tuple[int, int, int]
) -> None:
    """TMA cannot load it, and the small product gets no copy of whole rows."""
    m, n, k = sizes
    weight = torch.empty(n * k + 1, dtype=dtype)[1:].view(n, k)
    args = (torch.empty(m, k, dtype=dtype), weight, torch.empty(m, n))
    with gb300_with_tensor_cores():
        bound = _layer._bind_isolated(args)
        assert "tcgen05" not in bound.to_code(bound.config_spec.default_config())


def test_rows_that_tma_loads_keep_the_program_under_a_key_of_the_kernel() -> None:
    """The sizes and strides of the operands are symbols, whose values the key fixes."""
    example = import_example("aot_example").matmul_custom_key
    kernel = helion.kernel(
        example.fn,
        key=example._key_fn,
        backend="cute",
        static_shapes=False,
        dot_precision="tf32",
        autotune_effort="none",
    )
    with gb300_with_tensor_cores():
        bound = kernel._bind_isolated((torch.empty(512, 500), torch.empty(500, 64)))
        assert "tcgen05" in bound.to_code(bound.config_spec.default_config())


def test_rows_that_tma_cannot_load_keep_the_tiles_of_threads() -> None:
    """A plain sum gets no copy where it has few multiplications. Its tile was 64 x 32 x 16
    all the same."""
    blocks, code = _code(_sum_of_layers, 4, 512, 21, torch.float32)
    assert "tcgen05" not in code
    assert max(blocks) == 16


# (11 cases: both orders of the weight, both types, one row and one column, and an M, N and
# K that are no multiples of a tile, each once.)
@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("kernel", "dtype", "sizes"),
    [
        (_layer, torch.float32, (3, 9, 1000)),
        (_layer, torch.float32, (130, 1, 64)),
        (_layer, torch.float32, (65, 31, 36)),
        (_layer, torch.float32, (128, 8, 251)),
        (_layer, torch.bfloat16, (100, 5, 1000)),
        (_layer, torch.bfloat16, (7, 1, 512)),
        (_layer, torch.bfloat16, (32, 7, 100)),
        (_product, torch.bfloat16, (777, 1, 1001)),
        (_product, torch.float32, (1, 1, 1000)),
        (_sum_of_products, torch.float32, (130, 3, 1001)),
        (_sum_of_layers, torch.bfloat16, (33, 2, 2048)),
    ],
    ids=_id,
)
def test_cuda_a_tile_passes_the_last_row_column_and_step(
    kernel: Callable[..., None], dtype: torch.dtype, sizes: tuple[int, int, int]
) -> None:
    m, n, k = sizes
    turned = kernel in _BY_COLUMNS
    x = torch.randint(-3, 4, (m, k), device=DEVICE).to(dtype)
    y = torch.randint(-3, 4, (n, k) if turned else (k, n), device=DEVICE).to(dtype)
    out = torch.full((m + 1, n + 1), -9.0, device=DEVICE)
    kernel(x, y, out[:-1, :-1])
    want = torch.full_like(out, -9.0)
    want[:-1, :-1] = (x.double() @ (y.T if turned else y).double()).float()
    assert torch.equal(out, want)
