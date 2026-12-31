"""Which fp16 sums of matmuls ``widen_accumulators`` carries in fp32."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.device_ir import NodeArgsGraphInfo
from helion._compiler.triton import wide_accumulators
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion.autotuner import BooleanFragment
import helion.language as hl
from helion.language import _tracing_ops

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("inspects the generated code, and reference mode has none"),
    skipUnlessBackends(["triton"]),
]


def _from_zeros(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = hl.dot(a[i, k], b[k, j], acc=acc)
        out[i, j] = acc


def _from_memory(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        start = out[i, j]
        acc = start
        for k in hl.tile(4, 20):
            before = acc
            acc = torch.addmm(before, a[i, k], b[j, k].T)
        out[i, j] = torch.relu(acc) + acc


def _from_zeros_that_are_read(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        zeros = hl.zeros([i, j], dtype=out.dtype)
        acc = zeros
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = torch.maximum(acc, zeros)


def _beside_a_prefetch(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i in hl.tile(a.size(0)):
        acc = out[i, :]
        for k in hl.tile(a.size(1)):
            hl.prefetch(a, [i, k])
            acc = torch.addmm(acc, a[i, k], b[k, :])
        out[i, :] = acc


def _beside_prefetches_ahead(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.full([i, j], 0.1, dtype=torch.float16)
        for k in hl.tile(a.size(1)):
            ahead = k.index + 16
            hl.prefetch(a, [i, ahead], extra_mask=(ahead < a.size(1))[None, :])
            acc = hl.dot(a[i, k], b[k, j], acc=acc)
        out[i, j] = acc


def _beside_stores(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    sums = torch.zeros_like(out)
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = out[i, j]
        hl.atomic_add(sums, [i, j], acc)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
            out[i, j] = 1
        sums[i, j] = acc


def _into_a_factor(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)], block_size=[None, 32]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        a[i, j] = acc


def _beside_a_print(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = out[i, j]
        hl.device_print("the start of", i.index)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = acc


def _beside_an_assertion(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = out[i, j]
        torch._assert_async((acc == acc).all(), "a start of NaN")
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = acc


def _beside_an_op_in_place(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        most = out[i, j]
        most.mul_(2)
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = torch.maximum(most, acc)


def _with_transposed_factors(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([a.size(1), b.size(0)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(0)):
            acc = hl.dot(a[k, i].T, b[j, k].T, acc=acc)
        out[i, j] = acc


def _of_batches(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    lefts, rights, sums = a.view(2, 16, 32), b.view(2, 32, 16), out.view(2, 16, 32)
    for batch, i, j in hl.tile([2, 16, 16], block_size=[1, None, None]):
        acc = sums[batch, i, j]
        for k in hl.tile(32):
            acc = torch.baddbmm(acc, lefts[batch, i, k], rights[batch, k, j])
        sums[batch, i, j] = acc


def _of_the_first_of_a_tile_of_one(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    lefts, sums = a.view(2, 16, 32), out.view(2, 16, 32)
    for batch, i, j in hl.tile([2, 16, 32], block_size=[1, None, None]):
        acc = sums[batch.begin, i, j]
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, lefts[batch.begin, i, k], b[k, j])
        sums[batch, i, j] = acc[None]


def _of_one_tensor(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[k, i].T, a[k, j])
        out[i, j] = acc


def _outside_of_loops(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        out[i, j] = torch.addmm(out[i, j], a[i, :], b[:, j])


def _under_a_test(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = out[i, j]
        if out[0, 0] > 0:
            acc = torch.addmm(acc, a[i, :], b[:, j])
        out[i, j] = acc


def _beside_a_test(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = out[i, j]
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        if out[0, 0] > 0:
            out[i, j] = acc


def _in_two_loops(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(16):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        for rest in hl.tile(16, 32):
            acc = torch.addmm(acc, a[i, rest], b[rest, j])
        out[i, j] = acc


def _in_a_loop_of_steps(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for _step in hl.grid(2):
            for k in hl.tile(a.size(1)):
                acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = acc


def _two_in_a_loop(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
            acc = torch.addmm(acc, a[k, i].T, b[j, k].T)
        out[i, j] = acc


def _beside_one_ahead(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        product = b[i, :] @ b[:, j]
        acc = out[i, j]
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = acc + product


def _beside_another_carry(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        steps = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
            steps = steps + 1
        out[i, j] = acc + steps


def _beside_a_value_from_ahead(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        row = out[i, 0].amax(0).to(torch.int32)
        for k in hl.tile(a.size(1)):
            hl.prefetch(a, [row, k])
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = acc


def _of_a_product_alone(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = acc + a[i, k] @ b[k, j]
        out[i, j] = acc


def _of_the_last_product(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = hl.dot(a[i, k], b[k, j])
        out[i, j] = acc.to(out.dtype)


def _with_an_out_dtype(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = hl.dot(a[i, k], b[k, j], acc=acc, out_dtype=torch.float16)
        out[i, j] = acc


def _scaled_ahead(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc * 2, a[i, k], b[k, j])
        out[i, j] = acc


def _scaled_behind(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j]) * 2
        out[i, j] = acc


def _with_a_computed_factor(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k] * 2, b[k, j])
        out[i, j] = acc


def _with_a_masked_factor(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            rows = hl.load(a, [i, k], extra_mask=(k.index % 3 != 0)[None, :])
            acc = torch.addmm(acc, rows, b[k, j])
        out[i, j] = acc


def _with_a_factor_at_computed_rows(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[31 - i.index, k], b[k, j])
        out[i, j] = acc


def _with_a_factor_of_a_row(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[0, k].expand(i.block_size, -1), b[k, j])
        out[i, j] = acc


def _with_a_factor_that_a_tile_size_picks(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    planes = a.view(4, 8, 32)
    for i, j, part in hl.tile([8, b.size(1), 2]):
        plane = 2 - part.block_size + part.begin
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, planes[plane, i, k], b[k, j])
        hl.atomic_add(out, [i, j], acc)


def _from_a_start_that_a_tile_size_picks(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    planes = out.view(4, 8, 32)
    for i, j, part in hl.tile([8, b.size(1), 2]):
        acc = planes[part.begin, i, j]
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        hl.atomic_add(out, [i, j], acc)


def _from_a_number_that_a_tile_size_picks(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j, part in hl.tile([a.size(0), b.size(1), 2]):
        acc = hl.full([i, j], part.begin, dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        hl.atomic_add(out, [i, j], acc)


def _with_a_factor_that_the_program_stores(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for i in hl.tile(a.size(0)):
        b[i, :] = a[i, :] * i.block_size
        acc = hl.zeros([i, b.size(1)], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, b[i, k], a[k, :])
        out[i, :] = acc


def _with_a_factor_that_the_loop_stores(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    lefts = b.view(b.size(0), b.size(1))
    for i in hl.tile(a.size(0)):
        acc = hl.zeros([i, b.size(1)], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, b[i, k], a[k, :])
            hl.atomic_add(lefts, [i, k], 2)
        out[i, :] = acc


def _from_a_start_that_the_program_stores(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for i in hl.tile(a.size(0)):
        out[i, :] = i.block_size
        acc = out[i, :]
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, :])
        out[i, :] = acc


def _with_a_factor_that_inline_triton_may_store(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for i in hl.tile(a.size(0)):
        hl.inline_triton("tl.store({0}, 1.0)", args=(b,), output_like=None)
        acc = hl.zeros([i, b.size(1)], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, :])
        out[i, :] = acc


def _beside_a_reader_of_the_sum(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
            hl.prefetch(out, [i, j], extra_mask=acc > 0)
        out[i, j] = acc


def _with_a_factor_that_a_tunable_picks(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    first = hl.register_tunable("first", BooleanFragment())
    if first:
        lefts = a
    else:
        lefts = b
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, lefts[i, k], b[k, j])
        out[i, j] = acc


def _with_a_factor_that_a_registered_size_picks(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    rows = hl.register_block_size(8, 32)
    if rows > 8:
        lefts = a
    else:
        lefts = b
    for i, j in hl.tile([a.size(0), b.size(1)], block_size=[rows, None]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, lefts[i, k], b[k, j])
        out[i, j] = acc


def _from_a_computed_start(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = out[i, j] * 2
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = acc


def _over_all_of_k_often(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for _k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, :], b[:, j])
        out[i, j] = acc


def _over_another_tile(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, part in hl.tile([a.size(0), a.size(1)]):
        acc = hl.zeros([i, b.size(1)], dtype=out.dtype)
        for _step in hl.tile(4):
            acc = torch.addmm(acc, a[i, part], b[part, :])
        hl.atomic_add(out, [i, 0], acc)


def _over_k_and_another_tile(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k, _step in hl.tile([a.size(1), 4]):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = acc


def _in_a_tile_of_16(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1), block_size=16):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = acc


def _in_a_tile_of_a_registered_size(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    block = hl.register_block_size(16, 32)
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1), block_size=block):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = acc


def _over_a_part_of_k(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, part in hl.tile([a.size(0), a.size(1)]):
        acc = hl.zeros([i, b.size(1)], dtype=out.dtype)
        for k in hl.tile(part.begin, part.end):
            acc = torch.addmm(acc, a[i, k], b[k, :])
        hl.atomic_add(out, [i, 0], acc)


def _between_loaded_bounds(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(out[0, 0].to(torch.int32)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = acc


def _beside_a_mask_of_a_factor(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        for k in hl.tile(a.size(1)):
            rows = a[i, k]
            hl.prefetch(b, [k, j], extra_mask=(rows.amax(0) > 0)[:, None])
            acc = torch.addmm(acc, rows, b[k, j])
        out[i, j] = acc


def _bound(
    kernel: Callable[..., None],
    static_shapes: bool = True,
    factors: torch.dtype = torch.float16,
    out: torch.dtype = torch.float16,
) -> BoundKernel:
    a = torch.ones(32, 32, dtype=factors)
    # (Debug asserts would cast each load to its own dtype.)
    options = helion.kernel(
        backend="triton", static_shapes=static_shapes, debug_dtype_asserts=False
    )
    with cpu_target():
        # (One tensor for both factors would be one load with dynamic shapes.)
        return cpu_bind(options(kernel), (a, a.clone(), a.to(out, copy=True)))


def _code(kernel: Callable[..., None], *options: object) -> str:
    bound = _bound(kernel, *options)
    with cpu_target():
        return bound.to_triton_code(bound.config_spec.default_config())


# (With dynamic shapes a bound of the loop is a tensor's size, and no number.)
@pytest.mark.parametrize("static_shapes", [True, False])
@pytest.mark.parametrize(
    "kernel",
    [
        _from_zeros,
        _from_memory,
        _from_zeros_that_are_read,
        _beside_a_prefetch,
        _beside_prefetches_ahead,
        _beside_stores,
        _into_a_factor,
        _beside_a_print,
        _beside_an_assertion,
        _beside_an_op_in_place,
        _with_transposed_factors,
        _of_batches,
        _of_the_first_of_a_tile_of_one,
    ],
)
def test_the_sums_that_are_in_fp32(
    kernel: Callable[..., None], static_shapes: bool
) -> None:
    """The loop takes the sum of each pass as it is, and what reads it behind the loop
    gets it rounded."""
    code = _code(kernel, static_shapes).splitlines()
    lines = [line for line in code if not line.lstrip().startswith("#")]
    (loop,) = (n for n, line in enumerate(lines) if "in tl.range(" in line)
    (dot,) = (n for n, line in enumerate(lines) if "tl.dot(" in line)
    assert "out_dtype=tl.float32" in lines[dot]
    total = lines[dot].split("=")[0].strip()
    casts = [n for n, line in enumerate(lines) if f"tl.cast({total}" in line]
    assert [n for n in casts if loop < n < dot] == []
    (rounded,) = (n for n in casts if n > dot)
    assert lines[rounded].endswith(f"tl.cast({total}, tl.float16)")
    indents = [len(lines[n]) - len(lines[n].lstrip()) for n in (rounded, loop, dot)]
    assert indents[0] == indents[1] < indents[2]
    assert not re.search(rf"\b{total}\b", "\n".join(lines[rounded + 1 :]))


# One axis, for each condition of the pass a kernel that only it leaves.
@pytest.mark.parametrize(
    "kernel",
    [
        _outside_of_loops,
        _under_a_test,
        _beside_a_test,
        _in_two_loops,
        _in_a_loop_of_steps,
        _two_in_a_loop,
        _beside_one_ahead,
        _beside_another_carry,
        _beside_a_value_from_ahead,
        _of_a_product_alone,
        _of_the_last_product,
        _with_an_out_dtype,
        _scaled_ahead,
        _scaled_behind,
        _with_a_computed_factor,
        _with_a_masked_factor,
        _with_a_factor_at_computed_rows,
        _with_a_factor_of_a_row,
        _with_a_factor_that_a_tile_size_picks,
        _from_a_start_that_a_tile_size_picks,
        _from_a_number_that_a_tile_size_picks,
        _with_a_factor_that_the_program_stores,
        _with_a_factor_that_the_loop_stores,
        _from_a_start_that_the_program_stores,
        _with_a_factor_that_inline_triton_may_store,
        _beside_a_reader_of_the_sum,
        _with_a_factor_that_a_tunable_picks,
        _with_a_factor_that_a_registered_size_picks,
        _from_a_computed_start,
        _over_all_of_k_often,
        _over_another_tile,
        _over_k_and_another_tile,
        _in_a_tile_of_16,
        _in_a_tile_of_a_registered_size,
        _over_a_part_of_k,
        _between_loaded_bounds,
        _beside_a_mask_of_a_factor,
        _of_one_tensor,
    ],
)
def test_the_sums_that_keep_their_code(kernel: Callable[..., None]) -> None:
    code = _code(kernel)
    with patch.object(wide_accumulators, "widen_accumulators"):
        assert _code(kernel) == code


@pytest.mark.parametrize(
    ("factors", "out"),
    [
        (torch.float16, torch.float32),
        (torch.float32, torch.float16),
        (torch.bfloat16, torch.float16),
    ],
)
def test_other_dtypes_keep_their_code(factors: torch.dtype, out: torch.dtype) -> None:
    code = _code(_from_zeros, True, factors, out)
    with patch.object(wide_accumulators, "widen_accumulators"):
        assert _code(_from_zeros, True, factors, out) == code


def _from_a_start_that_is_read(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([i, j], dtype=out.dtype)
        most = torch.relu(acc)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = torch.maximum(acc, most)


def test_zeros_start_in_fp32() -> None:
    """Gluon looks for them right ahead of the loop (``fresh_accumulator``).  Zeros that
    something else reads stay as they are, and so does another constant: eager rounds it
    to fp16 before it adds to it."""
    for kernel, value, dtype in (
        (_from_zeros, "0.0", "float32"),
        (_from_zeros_that_are_read, "0.0", "float16"),
        (_from_a_start_that_is_read, "0.0", "float16"),
        (_beside_prefetches_ahead, "0.1", "float16"),
    ):
        starts = re.findall(rf", {re.escape(value)}, tl\.(\w+)\)", _code(kernel))
        assert starts == [dtype], kernel


def test_the_graphs_name_the_fp32_start() -> None:
    """Later passes read what a loop starts from in the info of its graph, and what it
    returns in its own metadata."""
    host_function = _bound(_from_memory).host_function
    assert host_function is not None
    graphs = host_function.device_ir.graphs
    (root,) = (info for info in graphs if not isinstance(info, NodeArgsGraphInfo))
    (body,) = (info for info in graphs if isinstance(info, NodeArgsGraphInfo))
    (loop,) = root.graph.find_nodes(op="call_function", target=_tracing_ops._for_loop)
    assert body.node_args == loop.args[3]
    assert [start.meta["val"].dtype for start in body.node_args] == [torch.float32]
    assert [value.dtype for value in loop.meta["val"]] == [torch.float32]


def test_a_factor_from_a_stack_of_tensors_is_left() -> None:
    """The tensor of its load is a pair of a tensor and its pointers."""

    def kernel(
        a: torch.Tensor, like: torch.Tensor, tables: torch.Tensor, out: torch.Tensor
    ) -> None:
        for i, j in hl.tile([a.size(0), like.size(1)]):
            acc = out[i, j]
            for k in hl.tile(a.size(1)):
                b = hl.stacktensor_like(like, tables[0])
                acc = torch.addmm(acc, a[i, k], b[k, j])
            out[i, j] = acc

    a = torch.ones(32, 32, dtype=torch.float16)
    tables = torch.zeros(1, dtype=torch.uint64)
    with cpu_target():
        options = helion.kernel(backend="triton", static_shapes=True)
        bound = cpu_bind(options(kernel), (a, a, tables, a.clone()))
        code = bound.to_triton_code(bound.config_spec.default_config())
    assert "out_dtype=tl.float32" not in code


_store_ones = """
import triton
import triton.language as tl

@triton.jit
def store_ones(addresses):
    tl.store(addresses.to(tl.pointer_type(tl.float16)), 1.0)
"""


def _move(tensor: torch.Tensor, source: torch.Tensor, which: int) -> None:
    if which > 1:
        tensor.set_(source)


def test_a_factor_that_the_program_may_store_is_left() -> None:
    """Two arguments can overlap, the wrapper can pick another tensor in each call or
    point one at the memory of another in some calls, and what a device pointer leads to
    is not known."""

    def kernel(
        a: torch.Tensor,
        b: torch.Tensor,
        out: torch.Tensor,
        aux: torch.Tensor,
        which: int,
        pointers: torch.Tensor,
    ) -> None:
        lefts = a if which else b
        for i in hl.tile(32):
            aux[i, :] = 1
            acc = hl.zeros([i, 32], dtype=torch.float16)
            for k in hl.tile(32):
                acc = torch.addmm(acc, lefts[i, k], b[k, :])
            out[i, :] = acc

    def kernel_of_pointers(
        a: torch.Tensor,
        b: torch.Tensor,
        out: torch.Tensor,
        aux: torch.Tensor,
        which: int,
        pointers: torch.Tensor,
    ) -> None:
        for i in hl.tile(32):
            pointed = hl.stacktensor_like(aux, pointers[0])
            pointed[i, :] = 1
            acc = hl.zeros([i, 32], dtype=torch.float16)
            for k in hl.tile(32):
                acc = torch.addmm(acc, a[i, k], b[k, :])
            out[i, :] = acc

    def kernel_of_raw_triton(
        a: torch.Tensor,
        b: torch.Tensor,
        out: torch.Tensor,
        aux: torch.Tensor,
        which: int,
        pointers: torch.Tensor,
    ) -> None:
        for i in hl.tile(32):
            hl.inline_triton(
                "tl.store({0}.to(tl.pointer_type(tl.float16)), 1.0)",
                args=(pointers[i],),
                output_like=None,
            )
            acc = hl.zeros([i, 32], dtype=torch.float16)
            for k in hl.tile(32):
                acc = torch.addmm(acc, a[i, k], b[k, :])
            out[i, :] = acc

    def kernel_of_a_triton_function(
        a: torch.Tensor,
        b: torch.Tensor,
        out: torch.Tensor,
        aux: torch.Tensor,
        which: int,
        pointers: torch.Tensor,
    ) -> None:
        for i in hl.tile(32):
            hl.triton_kernel(_store_ones, args=(pointers[i],), output_like=None)
            acc = hl.zeros([i, 32], dtype=torch.float16)
            for k in hl.tile(32):
                acc = torch.addmm(acc, a[i, k], b[k, :])
            out[i, :] = acc

    def kernel_of_assembly(
        a: torch.Tensor,
        b: torch.Tensor,
        out: torch.Tensor,
        aux: torch.Tensor,
        which: hl.constexpr,
        pointers: torch.Tensor,
    ) -> None:
        for i in hl.tile(32):
            ones = hl.inline_asm_elementwise(
                "mov.f32 $0, 1.0;"
                if which
                else "st.global.u32 [$1], 0; mov.f32 $0, 1.0;",
                "=f,l",
                [pointers[i].to(torch.int64)],
                torch.float32,
                which,
                1,
            )
            acc = hl.zeros([i, 32], dtype=torch.float16)
            for k in hl.tile(32):
                acc = torch.addmm(acc, a[i, k], b[k, :])
            out[i, :] = acc * ones[:, None]

    def kernel_that_moves_a_tensor(
        a: torch.Tensor,
        b: torch.Tensor,
        out: torch.Tensor,
        aux: torch.Tensor,
        which: int,
        pointers: torch.Tensor,
    ) -> None:
        moved = a.view(32, 32)
        if which > 1:
            moved.set_(aux)
        for i in hl.tile(32):
            moved[i, :] = 1
            acc = hl.zeros([i, 32], dtype=torch.float16)
            for k in hl.tile(32):
                acc = torch.addmm(acc, a[i, k], b[k, :])
            out[i, :] = acc

    def kernel_with_a_helper(
        a: torch.Tensor,
        b: torch.Tensor,
        out: torch.Tensor,
        aux: torch.Tensor,
        which: int,
        pointers: torch.Tensor,
    ) -> None:
        _move(aux, a, which)
        for i in hl.tile(32):
            aux[i, :] = 1
            acc = hl.zeros([i, 32], dtype=torch.float16)
            for k in hl.tile(32):
                acc = torch.addmm(acc, a[i, k], b[k, :])
            out[i, :] = acc

    a, b, out, aux = (torch.ones(32, 32, dtype=torch.float16) for _ in range(4))
    pointers = torch.zeros(32, dtype=torch.uint64)
    options = helion.kernel(
        backend="triton",
        static_shapes=True,
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    for function, stored, which, is_wide in (
        (kernel, aux, 1, True),
        (kernel, a, 1, False),
        (kernel, a.view(32, 32), 1, False),
        (kernel, b.t(), 1, False),
        (kernel_of_pointers, aux, 1, False),
        (kernel_of_raw_triton, aux, 1, False),
        (kernel_of_a_triton_function, aux, 1, False),
        (kernel_of_assembly, aux, True, True),
        (kernel_of_assembly, aux, False, False),
        (kernel_that_moves_a_tensor, aux, 1, False),
        (kernel_with_a_helper, aux, 1, False),
    ):
        with cpu_target():
            bound = cpu_bind(options(function), (a, b, out, stored, which, pointers))
            code = bound.to_triton_code(bound.config_spec.default_config())
        assert ("out_dtype=tl.float32" in code) is is_wide, function
