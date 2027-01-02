"""``hl.dot(..., acc, out_dtype)`` adds the product to ``acc`` in ``out_dtype``.

Where no MMA has the dot's dtypes, a sum of scalar products over K computes it.  Three
lowerings of that sum added it to the accumulator without reading ``out_dtype``: an int16
product did not wrap, and a bf16 product was not rounded.  A fourth, the fragment program
of full slices, gave ``out_dtype`` to the total: it rounded the accumulator as well.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_thread_model import execute_thread_program
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only


# Of ``like`` each kernel takes the dtype of the product.
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tiled(
    x: torch.Tensor, y: torch.Tensor, start: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(start)
    for rows, columns in hl.tile(start.shape):
        total = start[rows, columns]
        for inner in hl.tile(x.size(1)):
            total = hl.dot(
                x[rows, inner], y[inner, columns], acc=total, out_dtype=like.dtype
            )
        out[rows, columns] = total
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _added(
    x: torch.Tensor, y: torch.Tensor, start: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    """The dot has no accumulator: its product took the dtype of what it is added to."""
    out = torch.empty_like(start)
    for rows, columns in hl.tile(start.shape):
        total = start[rows, columns]
        for inner in hl.tile(x.size(1)):
            total = total + hl.dot(
                x[rows, inner], y[inner, columns], out_dtype=like.dtype
            )
        out[rows, columns] = total
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _subtracted(
    x: torch.Tensor, y: torch.Tensor, start: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    """The subtraction takes each tile's product whole, whatever its dtype."""
    out = torch.empty_like(start)
    for rows, columns in hl.tile(start.shape):
        total = start[rows, columns].to(like.dtype)
        for inner in hl.tile(x.size(1)):
            total = total - hl.dot(
                x[rows, inner], y[inner, columns], out_dtype=like.dtype
            )
        out[rows, columns] = total.to(start.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bare(
    x: torch.Tensor, y: torch.Tensor, start: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    """A dot that replaces its carry reduces the whole K extent."""
    out = torch.empty_like(start)
    for rows, columns in hl.tile(start.shape):
        total = hl.zeros([rows, columns], dtype=like.dtype)
        for inner in hl.tile(x.size(1)):
            total = hl.dot(x[rows, inner], y[inner, columns], out_dtype=like.dtype)
        out[rows, columns] = total.to(start.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row(
    x: torch.Tensor, y: torch.Tensor, start: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(start)
    for rows in hl.tile(x.size(0)):
        out[rows, :] = hl.dot(
            x[rows, :], y[:, :], acc=start[rows, :], out_dtype=like.dtype
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _whole(
    x: torch.Tensor, y: torch.Tensor, start: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    """Where ``x`` is square, K has the block of the rows, and no thread axis of its own."""
    out = torch.empty_like(start)
    for _ in hl.grid(1):
        out[:, :] = hl.dot(x[:, :], y[:, :], acc=start[:, :], out_dtype=like.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _whole_and_count(
    x: torch.Tensor,
    y: torch.Tensor,
    start: torch.Tensor,
    like: torch.Tensor,
    count: torch.Tensor,
) -> torch.Tensor:
    """A fragment program has no atomic: each thread loops over K."""
    out = torch.empty_like(start)
    for step in hl.grid(1):
        out[:, :] = hl.dot(x[:, :], y[:, :], acc=start[:, :], out_dtype=like.dtype)
        hl.atomic_add(count, [step], 1.0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _product(x: torch.Tensor, y: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), y.size(1)], dtype=like.dtype, device=x.device)
    for rows, columns in hl.tile(out.shape):
        out[rows, columns] = hl.dot(x[rows, :], y[:, columns], out_dtype=like.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``@`` takes the dtypes that ``hl.dot`` refuses."""
    out = torch.empty([x.size(0), y.size(1)], dtype=x.dtype, device=x.device)
    for rows, columns in hl.tile(out.shape):
        out[rows, columns] = x[rows, :] @ y[:, columns]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomic(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    for rows, columns, inner in hl.tile([x.size(0), y.size(1), x.size(1)]):
        product = hl.dot(x[rows, inner], y[inner, columns], out_dtype=like.dtype)
        hl.atomic_add(out, [rows, columns], product)
    return out


def _tiles(threads: int, inner: int = 32) -> helion.Config:
    return helion.Config(block_sizes=[8, 8, inner], num_threads=[2, 2, threads])


FOLD = helion.Config(block_sizes=[8], num_threads=[4, 8, 0])
INT8 = (torch.int8, torch.int32, torch.int16)
BF16 = (torch.bfloat16, torch.float32, torch.bfloat16)
UINT8 = (torch.bfloat16, torch.float32, torch.uint8)
FP32 = (torch.float32, torch.float32, torch.int16)
HALF_TOTAL = (torch.bfloat16, torch.int32, torch.int32)
FP32_TOTAL = (torch.float32, torch.int32, torch.int32)

# The kernel; the dtypes of the operands, the accumulator and the product; the elements of
# K in one product; the config (None: the default one); and a name that the lowering has in
# the code.  A thread that walks lanes of K completes the sum of each tile (``dot_sum``):
# one sum running on over the K loop, which a dot without a dtype of its own has
# (``dot_acc``), would take the dtype once for all K.
CASES = {
    "threads": (_tiled, INT8, 32, _tiles(32), "dot_product"),
    "lanes": (_tiled, INT8, 32, _tiles(8), "dot_sum"),
    "one thread": (_tiled, INT8, 32, _tiles(1), "dot_sum"),
    "added": (_added, INT8, 32, _tiles(8), "dot_sum"),
    "bare": (_bare, INT8, 64, _tiles(8), "dot_acc"),
    "rounded": (_tiled, BF16, 32, _tiles(8), "dot_sum"),
    "truncated": (_tiled, FP32, 32, _tiles(8), "dot_sum"),
    "integer total": (_tiled, HALF_TOTAL, 32, _tiles(8), "dot_sum"),
    "integer total of fp32": (_tiled, FP32_TOTAL, 32, _tiles(32), "dot_product"),
    "unsigned": (_tiled, UINT8, 32, _tiles(8), "dot_sum"),
    "fold": (_row, INT8, 64, FOLD, "_cute_fold_dot("),
    "fragment": (_whole, BF16, 64, None, "fragment_dot"),
    "unsigned fragment": (_whole, UINT8, 64, None, "fragment_dot"),
    "serial": (_whole_and_count, BF16, 64, None, "serial_dot_acc"),
}


def _args(
    kernel: Kernel, dtypes: tuple[torch.dtype, ...], device: str, extent: int = 64
) -> tuple[torch.Tensor, ...]:
    """Operands of ``extent`` elements along K whose products over it leave the range of
    int16, or are negative fractions."""
    operand_dtype, total_dtype, product_dtype = dtypes
    generator = torch.Generator().manual_seed(0)
    rows, columns = extent if kernel in (_whole, _whole_and_count) else 32, 48

    def operand(*shape: int) -> torch.Tensor:
        values = torch.randint(64, 128, shape, generator=generator).to(operand_dtype)
        return values / 64 if operand_dtype.is_floating_point else values

    start = torch.randint(-999, 999, (rows, columns), generator=generator)
    args = [operand(rows, extent), operand(extent, columns), start.to(total_dtype)]
    if operand_dtype.is_floating_point:
        args[0] = -args[0]
    args.append(torch.empty(1, dtype=product_dtype))
    if kernel is _whole_and_count:
        args.append(torch.zeros(1))
    return tuple(tensor.to(device) for tensor in args)


def _run(
    kernel: Kernel, args: tuple[torch.Tensor, ...], config: helion.Config | None
) -> torch.Tensor:
    bound = kernel.bind(args)
    return bound.compile_config(config or bound.config_spec.default_config())(*args)


@pytest.mark.parametrize("case", CASES)
def test_each_lowering_of_the_fallback_is_reached(case: str) -> None:
    kernel, dtypes, _, config, name = CASES[case]
    bound = cpu_bind(kernel, _args(kernel, dtypes, "cpu"))
    code = bound.to_code(config or bound.config_spec.default_config())
    assert name in code


@pytest.mark.parametrize("kernel", [_tiled, _added])
def test_a_tile_of_many_lanes_a_thread_is_refused(kernel: Kernel) -> None:
    """The sum of a K tile completes ahead of its accumulation for up to 256 lanes."""
    bound = cpu_bind(kernel, _args(kernel, INT8, "cpu", extent=1024))
    assert "dot_product" in bound.to_code(bound.config_spec.default_config())
    assert "dot_sum" in bound.to_code(_tiles(2, inner=512))
    with pytest.raises(exc.BackendUnsupported):
        bound.to_code(_tiles(1, inner=512))


@pytest.mark.parametrize("operand", [torch.float32, torch.bfloat16, torch.float16])
def test_an_atomic_converts_a_negative_tile_sum_to_uint8(operand: torch.dtype) -> None:
    args = _args(_atomic, (operand, torch.int32, torch.uint8), "cpu")
    bound = cpu_bind(_atomic, args)
    code = bound.to_code(bound.config_spec.default_config())
    assert "cutlass.Uint8(cutlass.Int64(dot_sum" in code


_ATOMIC_CASES = [
    (INT8, 1),
    (INT8, 8),
    (HALF_TOTAL, 8),
    (FP32_TOTAL, 1),
    (FP32_TOTAL, 32),
    ((torch.float32, torch.int32, torch.uint8), 8),
    ((torch.float32, torch.int32, torch.float32), 1),
    ((torch.float32, torch.int32, torch.float32), 8),
]


@pytest.mark.parametrize(("dtypes", "threads"), _ATOMIC_CASES)
def test_atomic_adds_one_converted_product_per_tile(
    dtypes: tuple[torch.dtype, ...], threads: int
) -> None:
    x, y, start, like = _args(_atomic, dtypes, "cpu")
    args = (x[:8], y[:, :8].contiguous(), start[:8, :8].contiguous(), like)
    config = _tiles(threads)
    if dtypes == HALF_TOTAL:
        config = helion.Config(**config.config, loop_orders=[[2, 0, 1]])
    code = cpu_bind(_atomic, args).to_code(config)
    expected = _atomic_reference(*args)
    run = execute_thread_program(code, args)
    assert torch.equal(args[2], expected)
    assert len(run.stored) == expected.numel()
    assert all(len(values) == 2 for values in run.stored.values())


def _atomic_reference(
    x: torch.Tensor, y: torch.Tensor, start: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    # The inputs are multiples of 1/64, so all partial sums are exact in fp32.
    expected = start.clone()
    for k in range(0, x.size(1), 32):
        tile = x[:, k : k + 32].float() @ y[k : k + 32].float()
        expected += tile.int().to(like.dtype).int()
    return expected


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_atomic_keeps_linear_float_partials(dtype: torch.dtype) -> None:
    x = torch.full((8, 64), 0.5)
    y = torch.ones((64, 8))
    out = torch.zeros((8, 8), dtype=dtype)
    args = (x, y, out, torch.empty(1, dtype=dtype))
    code = cpu_bind(_atomic, args).to_code(_tiles(1))
    assert "dot_sum" not in code
    run = execute_thread_program(code, args)
    assert torch.equal(out, torch.full_like(out, 32))
    assert all(len(values) == 64 for values in run.stored.values())


def test_promoted_atomic_output_keeps_float_partials() -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        cute_promote_half_atomic_outputs=True,
    )
    def promoted(x, y):
        out = torch.zeros((x.size(0), y.size(1)), device=x.device, dtype=torch.float16)
        for rows, columns, inner in hl.tile([x.size(0), y.size(1), x.size(1)]):
            product = hl.dot(x[rows, inner], y[inner, columns], out_dtype=torch.float32)
            hl.atomic_add(out, [rows, columns], product)
        return out

    args = (torch.full((8, 64), 0.5), torch.ones((64, 8)))
    code = cpu_bind(promoted, args).to_code(_tiles(1))
    assert "dot_sum" not in code
    run = execute_thread_program(code, args)
    assert torch.equal(run.result, torch.full((8, 8), 32, dtype=torch.float16))
    assert all(len(values) == 64 for values in run.stored.values())


@pytest.mark.parametrize("operand", [torch.float32, torch.float64])
def test_atomic_rounds_a_double_product_before_widening(operand: torch.dtype) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def add_rounded(x, y, out, like):
        for rows, columns, inner in hl.tile([x.size(0), y.size(1), x.size(1)]):
            product = hl.dot(x[rows, inner], y[inner, columns], out_dtype=torch.float64)
            hl.atomic_add(out, [rows, columns], product.float().to(like.dtype))
        return out

    x = torch.zeros((8, 32))
    x[:, 0] = 2**24
    x[:, 1] = 1
    out = torch.full((8, 8), -(2**24), dtype=torch.float64)
    args = (x, torch.ones((32, 8)), out, torch.empty(1, dtype=operand))
    code = cpu_bind(add_rounded, args).to_code(_tiles(1))
    run = execute_thread_program(code, args)
    assert torch.equal(out, torch.zeros_like(out))
    assert all(len(values) == 1 for values in run.stored.values())


def test_atomic_converts_a_double_sum_once() -> None:
    out = torch.zeros((8, 8), dtype=torch.int32)
    args = (
        torch.full((8, 64), 0.5),
        torch.ones((64, 8)),
        out,
        torch.empty(1, dtype=torch.float64),
    )
    code = cpu_bind(_atomic, args).to_code(_tiles(1))
    run = execute_thread_program(code, args)
    assert torch.equal(out, torch.full_like(out, 32))
    assert all(len(values) == 2 for values in run.stored.values())


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("dtypes", "threads"), _ATOMIC_CASES)
def test_atomic_converts_the_whole_k_tile_on_device(
    dtypes: tuple[torch.dtype, ...], threads: int
) -> None:
    args = _args(_atomic, dtypes, "cpu")
    expected = _atomic_reference(*args)
    actual = _run(_atomic, tuple(arg.to(DEVICE) for arg in args), _tiles(threads))
    assert torch.equal(actual.cpu(), expected)


def test_a_fragment_rounds_the_product_without_the_mma() -> None:
    for product, takes_mma in ((torch.float32, True), (torch.bfloat16, False)):
        args = _args(_whole, (torch.bfloat16, torch.float32, product), "cpu")
        spec = cpu_bind(_whole, args, capability=(9, 0)).config_spec
        assert bool(spec.cute_fragment_half_mma_root_ids) is takes_mma


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("case", CASES)
def test_a_product_takes_its_dtype_before_the_accumulation(case: str) -> None:
    kernel, dtypes, inner, config, _ = CASES[case]
    args = _args(kernel, dtypes, str(DEVICE))
    x, y, start = args[:3]
    want = torch.zeros_like(start) if kernel is _bare else start
    whole = want.double()
    for first in range(0, x.size(1), inner):
        part = slice(first, first + inner)
        product = x[:, part].double() @ y[part].double()
        whole = whole + product
        if not dtypes[0].is_floating_point:
            product = product.to(torch.int32)
        want = want + product.to(dtypes[2]).to(start.dtype)
    assert not torch.equal(want.double(), whole)
    got = _run(kernel, args, config)
    torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kernel", "product", "config", "name"),
    [
        (_bare, torch.int64, _tiles(8), "dot_acc"),
        (_subtracted, torch.int64, _tiles(8), "dot_sum"),
        (_whole, torch.int32, None, "fragment_dot"),
    ],
)
def test_int8_products_are_summed_as_integers(
    kernel: Kernel, product: torch.dtype, config: helion.Config | None, name: str
) -> None:
    """They were summed in fp32, which is exact below 2**24, for an int64 product
    without an accumulator and in a fragment program."""
    generator = torch.Generator(DEVICE).manual_seed(0)
    x = torch.randint(
        64, 128, (16, 2048), generator=generator, dtype=torch.int8, device=DEVICE
    )
    y = x.T.contiguous()
    start = torch.zeros(16, 16, dtype=torch.int32, device=DEVICE)
    want = (x.double() @ y.double()).int()
    if kernel is _subtracted:
        want = -want
    assert not torch.equal(want.float().double(), want.double())
    args = (x, y, start, torch.empty(1, dtype=product, device=DEVICE))
    bound = kernel.bind(args)
    config = config or bound.config_spec.default_config()
    assert name in bound.to_code(config)
    got = bound.compile_config(config)(*args)
    torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_products_of_int16_are_exact() -> None:
    """They pass 2**24, where fp32 rounds an integer."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(-9_999, 10_000, (32, 64), generator=generator)
    y = torch.randint(-9_999, 10_000, (64, 48), generator=generator)
    want = (x @ y).to(torch.int16)
    got = _matmul(*(tensor.to(DEVICE, torch.int16) for tensor in (x, y)))
    assert torch.equal(got.cpu(), want)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("operand", [torch.int8, torch.float32])
def test_a_negative_product_becomes_unsigned_as_in_eager(operand: torch.dtype) -> None:
    """-5 is no 251 as a uint64, and -1.0 is 255 as a uint8."""
    exact = operand is torch.int8
    x = torch.full((32, 64), -1, dtype=operand, device=DEVICE)
    y = torch.zeros(64, 48, dtype=operand, device=DEVICE)
    y[: 5 if exact else 1] = 1
    like = torch.empty(1, dtype=torch.uint64 if exact else torch.uint8, device=DEVICE)
    want = (x.cpu().to(torch.int64) @ y.cpu().to(torch.int64)).to(like.dtype)
    assert torch.equal(_product(x, y, like).cpu(), want)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_total_has_the_accumulators_dtype() -> None:
    """2048 + 1 is no fp16 value.  A fragment program returned it in ``out_dtype``."""
    ones = torch.ones(16, 16, device=DEVICE) / 16
    start = torch.full([16, 16], 2048.0, dtype=torch.float16, device=DEVICE)
    got = _run(_wide_total, (ones, ones * 16, start), None)
    torch.testing.assert_close(got, start.float(), rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _wide_total(x: torch.Tensor, y: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for _ in hl.grid(1):
        out[:, :] = hl.dot(x[:, :], y[:, :], acc=start[:, :], out_dtype=torch.float32)
    return out
