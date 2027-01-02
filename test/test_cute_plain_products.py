"""A kernel that is one plain product gets the form that the tensor cores take, however its
loops and its sum are written (``helion._compiler.cute.plain_products``)."""

from __future__ import annotations

import ast
import contextlib
import functools
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._compiler.cute.tcgen05_config.knobs import _tcgen05_mma_impl_allowed
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import default_cute_mma_support
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import patch_cute_mma_support
from helion._testing.cute_codegen import patch_target_facts
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

    Kernel = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]

pytestmark = pytest.mark.cpu_only

_SUM = "acc = hl.dot(x[i, k], w[k, j], acc=acc)"


def _with_an_accumulator(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[i, k], w[k, j], acc=acc)
        out[i, j] = acc.to(out.dtype)


def _added(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + hl.dot(x[i, k], w[k, j], out_dtype=torch.float32)
        out[i, j] = acc.to(out.dtype)


def _added_in_place(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc += hl.dot(x[i, k], w[k, j])
        out[i, j] = acc.to(out.dtype)


def _with_names(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j])
        for k in hl.tile(x.size(1)):
            rows = x[i, k]
            columns = w[k, j]
            product = hl.dot(rows, columns, None)
            acc = product + acc
        out[i, j] = acc.to(out.dtype)


def _converted(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc += x[i, k].to(torch.float32) @ w[k, j].to(torch.float32)
        out[i, j] = acc.to(out.dtype)


def _converted_by_name(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            rows = x[i, k].to(torch.float32)
            columns = w[k, j].to(torch.float32)
            acc = acc + torch.matmul(rows, columns)
        out[i, j] = acc.to(out.dtype)


def _converted_for_addmm(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            rows, columns = x[i, k], w[k, j]
            acc = torch.addmm(acc, rows.to(torch.float32), columns.to(torch.float32))
        out[i, j] = acc.to(out.dtype)


def _columns_first(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for j, i in hl.tile([w.size(1), x.size(0)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[i, k], w[k, j], acc=acc)
        out[i, j] = acc.to(out.dtype)


def _sizes_from_the_back(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    inner = x.shape[-1]
    for i, j in hl.tile([x.size(-2), w.size(-1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(inner):
            acc = acc + hl.dot(x[i, k], w[k, j])
        out[i, j] = acc.to(out.dtype)


@contextlib.contextmanager
def _gb300() -> Iterator[None]:
    """A GB300 to bind and render for, without one."""
    with (
        gb300_target(),
        patch_cute_mma_support(default_cute_mma_support(tcgen05_tf32=True)),
        patch_target_facts(num_sm=152),
        forbid_cuda_work(),
    ):
        yield


def _bind(
    kernel: Callable[..., None], *tensors: torch.Tensor, **settings: object
) -> BoundKernel[object]:
    wrapped = helion.kernel(backend="cute", static_shapes=True, **settings)(kernel)
    with _gb300():
        return wrapped._bind_isolated(tensors)


def _sum(bound: BoundKernel[object]) -> str:
    """The statement in the loop over K that adds to the accumulator."""
    assert bound.host_function is not None
    root = bound.host_function.body[-1]
    assert isinstance(root, ast.For)
    loop = next(s for s in root.body if isinstance(s, ast.For))
    return ast.unparse(loop.body[-1])


def _kernel_code(bound: BoundKernel[object], config: helion.Config) -> str:
    """The code of the kernel, without its comments, which quote the source."""
    with _gb300():
        code = bound.to_code(config)
    kernel = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    kernel.name = "kernel"
    return ast.unparse(kernel)


def _matrices(
    m: int, k: int, n: int, dtype: torch.dtype = torch.bfloat16
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty(m, k, dtype=dtype),
        torch.empty(k, n, dtype=dtype),
        torch.empty(m, n, dtype=dtype),
    )


# (K = 200 is no multiple of 16, for which no warp MMA had a tile.)
_SIZES = (128, 200, 64)


@functools.cache
def _expected() -> tuple[helion.Config, str]:
    """The default config of the kernel with an accumulator, and its code."""
    bound = _bind(_with_an_accumulator, *_matrices(*_SIZES))
    config = bound.config_spec.default_config()
    return config, _kernel_code(bound, config)


def _products_of_16_bits(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    # (rounded for every tile of K, whose size is the config's)
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + x[i, k] @ w[k, j]
        out[i, j] = acc.to(out.dtype)


def _stored_by_keyword(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + hl.dot(x[i, k], w[k, j])
        out[i, j] = acc.to(dtype=out.dtype, non_blocking=True)


def _one_converted(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + hl.dot(x[i, k].to(torch.float32), w[k, j])
        out[i, j] = acc.to(out.dtype)


@pytest.mark.parametrize(
    "kernel",
    [
        # One way to write the sum, the product, its operands or the loops each.
        _added,
        _added_in_place,
        _with_names,
        _converted,
        _converted_by_name,
        _columns_first,
        _sizes_from_the_back,
        _products_of_16_bits,
        _stored_by_keyword,
        _one_converted,
    ],
)
def test_the_code_is_that_of_a_dot_with_an_accumulator(kernel: Kernel) -> None:
    config, expected = _expected()
    assert "cute.gemm(" in expected
    bound = _bind(kernel, *_matrices(*_SIZES))
    assert _sum(bound) == _SUM
    assert bound.config_spec.tcgen05.search_enabled
    assert _kernel_code(bound, config) == expected


def _with_a_bias(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + x[i, k] @ w[k, j]
        out[i, j] = (acc + 1.0).to(out.dtype)


def _of_every_element(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + x[i, k] @ w[k, j]
        value = torch.relu(0.5 * acc) + out[i, j]
        out[i, j] = value.to(out.dtype)


def _read_ahead(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        start = out[i, j]
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + x[i, k] @ w[k, j]
        out[i, j] = (acc + start).to(out.dtype)


@pytest.mark.parametrize("kernel", [_with_a_bias, _of_every_element, _read_ahead])
def test_a_function_of_every_element_of_the_product(kernel: Kernel) -> None:
    """A bias, a scale, an activation and what the output held before, which may be read
    ahead of the loop."""
    bound = _bind(kernel, *_matrices(*_SIZES))
    assert _sum(bound) == _SUM
    assert bound.config_spec.tcgen05.search_enabled
    code = _kernel_code(bound, bound.config_spec.default_config())
    assert "cute.gemm(" in code


def _sum_of_the_columns(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + x[i, k] @ w[k, j]
        out[i, j] = acc.sum(-1, keepdim=True).to(out.dtype)


def _two_products(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + x[i, k] @ w[k, j]
        for k in hl.tile(x.size(1)):
            acc = acc + x[i, k] @ w[k, j]
        out[i, j] = acc.to(out.dtype)


def _a_sum_ahead(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        rows = x[i, :].to(torch.float32).sum(-1, keepdim=True)
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + x[i, k] @ w[k, j]
        out[i, j] = (acc + rows).to(out.dtype)


def _tiles_of_64(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1), block_size=64):
            acc = acc + x[i, k] @ w[k, j]
        out[i, j] = acc.to(out.dtype)


def _batch(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for b, i, j in hl.tile(out.shape):
        acc = hl.zeros([b, i, j], dtype=torch.float32)
        for k in hl.tile(x.size(2)):
            acc = acc + hl.dot(x[b, i, k], w[b, k, j])
        out[b, i, j] = acc.to(out.dtype)


def _matrix_by_matrix(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for b, i, j in hl.tile(out.shape, block_size=[1, None, None]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(2)):
            acc = acc + hl.dot(x[b.begin, i, k], w[b.begin, k, j])
        out[b.begin, i, j] = acc.to(out.dtype)


@pytest.mark.parametrize(
    ("kernel", "batch"), [(_batch, "b"), (_matrix_by_matrix, "b.begin")]
)
def test_a_batch_of_products(kernel: Kernel, batch: str) -> None:
    x, w, out = (t.expand(8, -1, -1).clone() for t in _matrices(200, 200, 72))
    bound = _bind(kernel, x, w, out)
    assert _sum(bound) == f"acc = hl.dot(x[{batch}, i, k], w[{batch}, k, j], acc=acc)"
    assert bound.config_spec.tcgen05.search_enabled


def _transposed(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(1), w.size(0)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(0)):
            rows = x[k, i].T
            acc = acc + hl.dot(rows, w[j, k].mT)
        out[i, j] = acc.to(out.dtype)


def test_transposed_operands_and_fp32() -> None:
    x, w, out = _matrices(128, 200, 64)
    bound = _bind(_transposed, x.T.contiguous(), w.T.contiguous(), out)
    assert _sum(bound) == "acc = hl.dot(x[k, i].mT, w[j, k].mT, acc=acc)"
    x, w, out = _matrices(512, 200, 256, torch.float32)
    assert _sum(_bind(_added, x, w, out)) == _SUM
    # (also by the columns of both) No tensor core computes in FP32.
    turned = x.T.contiguous(), w.T.contiguous(), out
    assert _sum(_bind(_transposed, *turned)) == (
        "acc = hl.dot(x[k, i].mT, w[j, k].mT, acc=acc)"
    )
    assert "acc=acc" not in _sum(_bind(_added, x, w, out, dot_precision="ieee"))
    assert "acc=acc" not in _sum(_bind(_transposed, *turned, dot_precision="ieee"))


def _stored(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[i, k], w[k, j], acc=acc)
        out[i, j] = acc


def _stored_by_another_name(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[i, k], w[k, j], acc=acc)
        result = acc
        out[i, j] = result


def _stored_transposed(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[i, k], w[k, j], acc=acc)
        out[j, i] = acc.T


def _transposed_by_another_name(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[i, k], w[k, j], acc=acc)
        result = acc
        out[j, i] = result.T


def test_an_fp32_sum_stored_by_another_name() -> None:
    # Nothing is computed between the sum and its store, not even a conversion.
    for dtype in (torch.float32, torch.bfloat16):
        x, w, out = _matrices(512, 200, 256, dtype)
        out = out.to(torch.float32)
        for plain, renamed, args in (
            (_stored, _stored_by_another_name, (x, w, out)),
            (_stored_transposed, _transposed_by_another_name, (x, w, out.T.clone())),
        ):
            stored = _bind(plain, *args)
            config = stored.config_spec.default_config()
            code = _kernel_code(stored, config)
            assert "nvgpu.tcgen05" in code
            assert _kernel_code(_bind(renamed, *args), config) == code


def test_products_that_plain_loops_compute_faster_stay() -> None:
    fp32 = torch.float32
    for m, k, n, dtype, stays in (
        (1, 4096, 512, torch.bfloat16, True),  # one row
        (1024, 1024, 8, torch.bfloat16, False),
        (128, 256, 256, fp32, True),
        (256, 256, 256, fp32, False),
        (1024, 1024, 16, fp32, True),  # no FP32 tile is that narrow
        (1024, 1024, 32, fp32, False),
        (16, 1024, 256, fp32, True),
        (64, 1024, 64, fp32, False),  # one thread adds up a long K
        (128, 100, 128, fp32, False),  # and a K of no whole blocks element by element
        (100, 128, 128, fp32, True),
        (70, 70, 70, fp32, True),
        (2, 2048, 256, fp32, False),
    ):
        bound = _bind(_added, *_matrices(m, k, n, dtype))
        assert ("acc=acc" not in _sum(bound)) == stays, (m, k, n, dtype)


def _scaled(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + 0.5 * hl.dot(x[i, k], w[k, j])
        out[i, j] = acc.to(out.dtype)


def _started_at_the_output(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = out[i, j].to(torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + hl.dot(x[i, k], w[k, j])
        out[i, j] = acc.to(out.dtype)


def _half_of_the_columns(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(100):
            acc = acc + hl.dot(x[i, k], w[k, j])
        out[i, j] = acc.to(out.dtype)


def _dots_of_16_bits(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + hl.dot(x[i, k], w[k, j], out_dtype=torch.float16)
        out[i, j] = acc.to(out.dtype)


def _stored_for_every_tile(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + hl.dot(x[i, k], w[k, j])
            out[i, j] = acc.to(out.dtype)
        out[i, j] = acc.to(out.dtype)


def _beside_a_count(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    count = torch.zeros(1, dtype=torch.int32, device=x.device)
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            before = hl.atomic_add(count, [0], 1)  # noqa: F841
            acc = acc + hl.dot(x[i, k], w[k, j])
        out[i, j] = acc.to(out.dtype)


def _with_options(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + hl.dot(x[i, k], w[k, j], **{"acc": acc})  # noqa: PIE804
        out[i, j] = acc.to(out.dtype)


@pytest.mark.parametrize(
    "kernel",
    [
        # Each leaves out one part of what makes a plain product.
        _scaled,
        _started_at_the_output,
        _half_of_the_columns,
        _dots_of_16_bits,
        _stored_for_every_tile,
        # Not one value for each element, and not one product.
        _sum_of_the_columns,
        _a_sum_ahead,
        _two_products,
        # The kernel says itself after how many products it rounds the sum.
        _tiles_of_64,
        # The rewritten sum would leave these two out.
        _beside_a_count,
        _with_options,
    ],
)
def test_other_kernels_stay_as_they_are(kernel: Kernel) -> None:
    bound = _bind(kernel, *_matrices(*_SIZES))
    assert bound.host_function is not None
    assert _SUM not in ast.unparse(bound.host_function.body[-1])


def test_a_sum_for_each_matrix_of_a_batch_stays() -> None:
    """Its shape is not that of the product, which it takes by a broadcast."""

    def broadcast(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        for b, i, j in hl.tile(out.shape, block_size=[1, None, None]):
            acc = hl.zeros([b, i, j], dtype=torch.float32)
            for k in hl.tile(x.size(2)):
                acc = acc + hl.dot(x[b.begin, i, k], w[b.begin, k, j])
            out[b, i, j] = acc.to(out.dtype)

    x, w, out = (t.expand(8, -1, -1).clone() for t in _matrices(200, 200, 72))
    assert "acc=acc" not in _sum(_bind(broadcast, x, w, out))


def _scaled_by_an_entry(
    x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> None:
    for b, i, j in hl.tile(out.shape, block_size=[1, None, None]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(2)):
            acc = acc + x[b.begin, i, k] @ w[b.begin, k, j]
        out[b.begin, i, j] = (acc * scale[b.begin]).to(out.dtype)


def _scaled_by_a_column(
    x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> None:
    for b, i, j in hl.tile(out.shape, block_size=[1, None, None]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(2)):
            acc = acc + x[b.begin, i, k] @ w[b.begin, k, j]
        out[b.begin, i, j] = (acc * scale[j, b.begin]).to(out.dtype)


def _scaled_by_a_row_of_a_tile(
    x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> None:
    for b, i, j in hl.tile(out.shape, block_size=[1, None, None]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(2)):
            acc = acc + x[b.begin, i, k] @ w[b.begin, k, j]
        out[b.begin, i, j] = (acc * scale[j.begin, j]).to(out.dtype)


@pytest.mark.parametrize(
    "kernel,scale",
    [
        (_scaled_by_an_entry, (4,)),
        (_scaled_by_a_column, (512, 4)),
        (_scaled_by_a_row_of_a_tile, (512, 512)),
    ],
)
def test_a_scale_that_the_epilogues_do_not_take_keeps_its_kernel(
    kernel: Callable[..., None], scale: tuple[int, ...]
) -> None:
    """The epilogues of the tensor cores have no form for ``scale[b.begin]``
    (KNOWN_GAPS.md, cute-batch-tile-scalars-refused), ``scale[j, b.begin]`` and
    ``scale[j.begin, j]``, but a product without an accumulator compiles."""
    x, w, out = (t.expand(4, -1, -1).clone() for t in _matrices(512, 256, 512))
    bound = _bind(kernel, x, w, torch.empty(scale), out)
    assert "acc=acc" not in _sum(bound)
    assert _kernel_code(bound, bound.config_spec.default_config())


def _scaled_by_its_row(
    x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> None:
    for b, i, j in hl.tile(out.shape, block_size=[1, None, None]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(2)):
            acc = acc + x[b.begin, i, k] @ w[b.begin, k, j]
        out[b.begin, i, j] = (acc * scale[b.begin, j]).to(out.dtype)


def test_a_row_of_a_scale_for_each_matrix_of_a_batch_is_taken() -> None:
    x, w, out = (t.expand(4, -1, -1).clone() for t in _matrices(512, 256, 512))
    bound = _bind(_scaled_by_its_row, x, w, torch.empty(4, 512), out)
    assert "acc=acc" in _sum(bound)
    assert "tcgen05" in _kernel_code(bound, bound.config_spec.default_config())


def test_a_module_without_a_name_for_the_dot_keeps_its_kernel() -> None:
    """``from helion.language import tile, zeros`` and a product written as ``@``."""
    with patch(
        "helion._compiler.cute.plain_products._global_reference", return_value=None
    ):
        bound = _bind(_converted, *_matrices(*_SIZES))
    assert "acc=acc" not in _sum(bound)


def test_what_is_no_kernel_is_refused_as_before() -> None:
    def turned(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        for b, i, j in hl.tile(out.shape):
            acc = hl.zeros([b, i, j], dtype=torch.float32)
            for k in hl.tile(x.size(1)):
                acc = acc + hl.dot(x[b, k, i].T, w[b, k, j])
            out[b, i, j] = acc.to(out.dtype)

    def named_by_itself(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        for i, j in hl.tile([x.size(0), w.size(1)]):
            acc = hl.zeros([i, j], dtype=torch.float32)
            for k in hl.tile(x.size(1)):
                rows = rows.to(torch.float32)  # noqa: F821
                acc = acc + hl.dot(rows, w[k, j])
            out[i, j] = acc.to(out.dtype)

    def misspelled(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        for i, j in hl.tile([x.size(0), w.size(1)]):
            acc = hl.zeros([i, j], dtype=torch.float32)
            for k in hl.tile(x.size(1)):
                acc = acc + hl.dot(x[i, k], w[k, j], out_dytpe=torch.float16)
            out[i, j] = acc.to(out.dtype)

    def given_twice(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        for i, j in hl.tile([x.size(0), w.size(1)]):
            acc = hl.zeros([i, j], dtype=torch.float32)
            for k in hl.tile(x.size(1)):
                p = hl.dot(x[i, k], w[k, j], None, None, out_dtype=torch.float16)
                acc = acc + p
            out[i, j] = acc.to(out.dtype)

    def batched_by_name(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        for i, j in hl.tile([x.size(0), w.size(1)]):
            acc = hl.zeros([i, j], dtype=torch.float32)
            for k in hl.tile(x.size(1)):
                acc = acc + torch.bmm(x[i, k], w[k, j])
            out[i, j] = acc.to(out.dtype)

    def matrices_by_name(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        for b, i, j in hl.tile(out.shape):
            acc = hl.zeros([b, i, j], dtype=torch.float32)
            for k in hl.tile(x.size(2)):
                acc = acc + torch.mm(x[b, i, k], w[b, k, j])
            out[b, i, j] = acc.to(out.dtype)

    x, w, out = (t.expand(8, -1, -1).clone() for t in _matrices(200, 200, 72))
    with pytest.raises(exc.DotBatchDimensionMismatch):
        _bind(turned, x.mT, w, out)
    with pytest.raises(exc.TorchOpTracingError):
        _bind(batched_by_name, *_matrices(*_SIZES))
    with pytest.raises(exc.TorchOpTracingError):
        _bind(matrices_by_name, x, w, out)
    with pytest.raises(exc.UndefinedVariable, match="rows is not defined"):
        _bind(named_by_itself, *_matrices(*_SIZES))
    for kernel, message in (
        (misspelled, "unexpected keyword argument 'out_dytpe'"),
        (given_twice, "multiple values for argument 'out_dtype'"),
    ):
        with pytest.raises(exc.TypeInferenceError, match=message):
            _bind(kernel, *_matrices(*_SIZES))


def test_a_tensor_like_an_item_of_a_list_has_no_known_rank() -> None:
    """The pass reads the statements ahead of the loops of every kernel."""

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def add_one(xs: list[torch.Tensor]) -> torch.Tensor:
        y = xs[0]
        y = torch.empty_like(y)
        for i in hl.tile(y.size(0)):
            y[i] = xs[0][i] + 1
        return y

    assert cpu_bind(add_one, ([torch.empty(64)],)).host_function is not None


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("kernel", "dtype", "k", "n"),
    [
        (_added, torch.float32, 1024, 64),
        (_stored_by_another_name, torch.float32, 1024, 64),
        (_converted, torch.bfloat16, 200, 42),
        (_columns_first, torch.float16, 200, 42),
        (_of_every_element, torch.bfloat16, 200, 42),
    ],
)
def test_products_match_eager(
    kernel: Kernel, dtype: torch.dtype, k: int, n: int
) -> None:
    generator = torch.Generator().manual_seed(0)
    x, w = (
        torch.randint(-3, 4, shape, generator=generator).to(DEVICE, dtype)
        for shape in ((300, k), (k, n))
    )
    out = torch.full((300, n), -99.0, dtype=dtype, device=DEVICE)
    bound = helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        dot_precision="tf32",
    )(kernel).bind((x, w, out))
    support = get_cute_mma_support()
    if _tcgen05_mma_impl_allowed() and (
        support.tcgen05_tf32 if dtype is torch.float32 else support.tcgen05_f16bf16
    ):
        assert _sum(bound) == _SUM
    bound(x, w, out)
    # (Whole numbers: every sum is exact in FP32.)
    expected = x.float() @ w.float()
    if kernel is _of_every_element:
        expected = torch.relu(0.5 * expected) - 99.0
    torch.testing.assert_close(out, expected.to(dtype), rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_products_of_16_bits_are_added_in_fp32() -> None:
    if not (get_cute_mma_support().tcgen05_f16bf16 and _tcgen05_mma_impl_allowed()):
        pytest.skip("requires the tensor cores of Blackwell")
    x = torch.ones(300, 1024, dtype=torch.bfloat16, device=DEVICE)
    w = torch.zeros(1024, 64, dtype=x.dtype, device=DEVICE)
    # The first tile of K has 256 + 1, which is 256 in BF16.
    w[0], w[1], w[-1] = 256, 1, -256
    out = torch.full((300, 64), -99.0, dtype=x.dtype, device=DEVICE)
    bound = helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")(
        _products_of_16_bits
    ).bind((x, w, out))
    assert _sum(bound) == _SUM
    bound(x, w, out)
    assert torch.equal(out, torch.ones_like(out))
