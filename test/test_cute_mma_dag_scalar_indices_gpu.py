"""Native wrapping and guarded prefetch for scalar table-index recipes."""

from __future__ import annotations

import operator

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing.cute_mma_dag_scalar_entries import EDGE
from helion._testing.cute_mma_dag_scalar_entries import PLANES
from helion._testing.cute_mma_dag_scalar_entries import grid_entry
from helion._testing.cute_mma_dag_scalar_entries import host_entry
from helion._testing.cute_mma_dag_scalar_entries import int_entry
from helion._testing.cute_mma_dag_scalar_entries import literal_entry
from helion._testing.cute_mma_dag_scalar_entries import mirrored_batch
from helion._testing.cute_mma_dag_scalar_entries import operands
from helion._testing.cute_mma_dag_scalar_entries import stored_entry
from helion._testing.cute_mma_dag_scalar_entries import table_entry
from helion._testing.cute_mma_dag_scalar_indices import scalar_index_args
from helion._testing.cute_mma_dag_scalar_indices import scalar_index_config
from helion._testing.cute_mma_dag_scalar_indices import scalar_index_matmul
from helion._testing.cute_mma_dag_scalar_indices import wrap_scalar_index as _wrap


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
@pytest.mark.parametrize(
    "mode,dtype,variant,stages,comparison,scalar_rhs",
    [
        ("warp", torch.int32, "reverse", 1, "", False),
        ("tcgen05", torch.int64, "reverse", 3, "", False),
        ("warp", torch.int64, "wrap", 3, "", False),
        ("tcgen05", torch.int32, "wrap", 1, "", False),
        ("warp", torch.int32, "nested", 3, "", False),
        ("tcgen05", torch.int64, "nested", 1, "", False),
        ("warp", torch.int64, "floor", 3, "", False),
        ("tcgen05", torch.int32, "floor", 1, "", False),
        # Both physical lowerings cover signed extrema, including explicit
        # narrowing before the mixed-width compare and changed-input replay.
        ("warp", torch.int32, "extrema", 3, "", False),
        ("tcgen05", torch.int64, "extrema_narrow", 1, "", False),
        # Every comparison crosses true/false during the prefetch ring; pair
        # widths, owners and overloads rather than taking their full product.
        ("warp", torch.int32, "compare", 3, "eq", False),
        ("tcgen05", torch.int64, "compare", 3, "ne", True),
        ("warp", torch.int64, "compare", 3, "lt", True),
        ("tcgen05", torch.int32, "compare", 3, "le", False),
        ("warp", torch.int32, "compare", 3, "gt", True),
        ("tcgen05", torch.int64, "compare", 3, "ge", False),
    ],
)
def test_typed_index_wrapping_order_and_guarded_replay(
    mode, dtype, variant, stages, comparison, scalar_rhs
):
    if mode == "tcgen05" and torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the tcgen05 fixture targets SM100")
    args = scalar_index_args(
        dtype, variant, DEVICE, comparison=comparison, scalar_rhs=scalar_rhs
    )
    (
        a,
        pages,
        order,
        bounds,
        offsets,
        _variant,
        divisor,
        _comparison,
        _scalar_rhs,
        literal,
    ) = args
    a.copy_(
        (torch.arange(a.numel(), device=DEVICE).reshape(a.shape) % 7 - 3).to(a.dtype)
    )
    pages.copy_(
        (torch.arange(pages.numel(), device=DEVICE).reshape(pages.shape) % 13 - 6).to(
            pages.dtype
        )
    )
    bits = 32 if dtype == torch.int32 else 64
    limit = (1 << (bits - 1)) - 1
    orders = ([4, 2, 0, 3, 1], [1, 3, 4, 0, 2])
    order.copy_(order.new_tensor(orders[0]))
    bounds.copy_(bounds.new_tensor([1, 4]))
    offsets.copy_(offsets.new_tensor([limit - 1, -5]))
    bound = helion.kernel(scalar_index_matmul, backend="cute", static_shapes=True).bind(
        args
    )
    config = scalar_index_config(mode, stages)
    compiled = bound.compile_config(config)
    compiled(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = compiled(*args)
    for iteration, (begin, end) in enumerate([(1, 4), (0, 5), (1024, 1024), (2, 4)]):
        indices = orders[iteration % 2]
        order.copy_(order.new_tensor(indices))
        bounds.copy_(bounds.new_tensor([begin, end]))
        offset_values = [limit - iteration, -5 + iteration]
        if variant == "compare":
            offset_values = [(-1, 1), (2, 2), (-3, 0), (limit, 1)][iteration]
        if variant == "extrema_narrow" and iteration == 1:
            offset_values[0] = 2**32 + 5
        offsets.copy_(offsets.new_tensor(offset_values))
        if iteration == 1:
            a.neg_()
            pages.add_(1)
        expected = torch.zeros((64, 64), dtype=torch.float32, device=DEVICE)
        for step in range(begin, end):
            if variant == "reverse":
                index = _wrap(_wrap(_wrap(begin + end, bits) - 1, bits) - step, bits)
            elif variant == "floor":
                index = (_wrap(offset_values[0] + step, bits) // divisor) % len(indices)
            elif variant in ("extrema", "extrema_narrow"):
                added = _wrap(offset_values[0] + step, bits)
                if variant == "extrema_narrow":
                    added = _wrap(added, 32)
                index = min(
                    max(added, offset_values[1]), _wrap(offset_values[0] - step, bits)
                ) % len(indices)
            elif variant == "compare":
                left = _wrap(offset_values[0] + step, bits)
                right = literal if scalar_rhs else offset_values[1]
                predicate = getattr(operator, comparison)(left, right)
                index = (step + int(predicate)) % len(indices)
            else:
                index = _wrap(
                    _wrap(_wrap(offset_values[0] + step, bits) * 3, bits)
                    - offset_values[1],
                    bits,
                ) % len(indices)
            page = indices[index]
            if variant == "nested":
                page = indices[(page + 1) % len(indices)]
            expected = expected * 0.5 + a.float() @ pages[page].float()
        direct = compiled(*args)
        torch.testing.assert_close(direct, expected, rtol=0, atol=0)
        captured.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)


def _between_sentinel_planes(planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A copy of ``planes`` as a view with one plane of -7 ahead of it and one
    behind: a kernel that takes the plane ahead of the tensor reads or
    writes the buffer, and shows."""
    buffer = planes.new_full((planes.size(0) + 2, *planes.shape[1:]), -7)
    buffer[1:-1] = planes
    return buffer, buffer[1:-1]


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_a_store_at_the_mirrored_batch_reads_its_product_twice():
    """sin(v) + cos(v) of an FP64 product, by the default (an MMA dataflow
    program) and by a generic tile. The buffer around the output stays."""
    torch.manual_seed(0)

    def draw(*shape: int) -> torch.Tensor:
        return torch.randint(-2, 3, shape, device=DEVICE).to(torch.bfloat16)

    a, w = draw(4, 128, 256), draw(4, 256, 512)
    product = torch.bmm(a.double(), w.double())
    expected = (torch.sin(product) + torch.cos(product)).to(torch.bfloat16).flip(0)
    buffer, out = _between_sentinel_planes(torch.empty_like(expected))
    kernel = helion.kernel(
        mirrored_batch, backend="cute", static_shapes=True, fast_math=False
    )
    bound = kernel.bind((a, w, out))
    default = bound.config_spec.default_config()
    for config in (default, helion.Config(block_sizes=[16, 16, 16])):
        assert ("tcgen05" in bound.to_code(config)) == (config is default)
        buffer.fill_(-7)
        bound.compile_config(config)(a, w, out)
        assert torch.equal(out, expected)
        assert (buffer[0] == -7).all() and (buffer[-1] == -7).all()


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
def test_a_scalar_entry_below_zero_counts_from_the_end_on_the_device():
    """An entry below zero indexes the operand, the table and the stored
    tensor from the end of the dim, as a Python int does: an int argument, a
    host statement's value, a grid loop's coordinate and a literal.  Plane
    ``p`` of the operand holds ``p + 1`` and the other operand is the
    identity, so a product names the plane it read."""

    def compiled(kernel, *args):
        bound = helion.kernel(kernel, backend="cute", static_shapes=True).bind(args)
        return bound.compile_config(bound.config_spec.default_config())

    def plane(row: int) -> torch.Tensor:
        return torch.full((EDGE, EDGE), float(row % PLANES + 1), device=DEVICE)

    x, y = operands(DEVICE, values=True)
    _x_buffer, x = _between_sentinel_planes(x)
    order = torch.tensor([3, 1, 4, 0, 2], device=DEVICE)
    by_int = compiled(int_entry, x, y, 0)
    by_host = compiled(host_entry, x, y, 0)
    by_table = compiled(table_entry, x, y, order, 0)
    for value in (-1, -PLANES, 0, PLANES - 1):
        torch.testing.assert_close(by_int(x, y, value), plane(value))
        torch.testing.assert_close(by_host(x, y, value + 1), plane(value))
        torch.testing.assert_close(
            by_table(x, y, order, value), plane(int(order[value]))
        )
    torch.testing.assert_close(compiled(literal_entry, x, y)(x, y), plane(-1))
    # Two iterations below zero: the last two planes.
    torch.testing.assert_close(
        compiled(grid_entry, x, y, -2, 0)(x, y, -2, 0), plane(-2) + plane(-1)
    )
    # The stored plane takes 64 * (1 + 4 + 9); every other plane, and the
    # sentinel planes around the tensor, stay.
    out_buffer, out = _between_sentinel_planes(torch.full_like(x, -7))
    by_store = compiled(stored_entry, x[:3], x[:3], out, 0)
    for value in (-1, -PLANES, 0, PLANES - 1):
        out_buffer.fill_(-7)
        by_store(x[:3], x[:3], out, value)
        expected = torch.full_like(out_buffer, -7)
        expected[1 + value % PLANES] = 896
        torch.testing.assert_close(out_buffer, expected)
