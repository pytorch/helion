"""A load that adds an axis beside a matrix product, ``scale[m, None]``, is the plain load
and the view ``scale[m][:, None]``, which the programs of a product look for."""

from __future__ import annotations

from collections import UserList
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.handed_on_products import PRODUCTS_HANDED_ON
from helion._compiler.cute.new_axes import NEW_AXES_STAY
from helion._compiler.cute.new_axes import a_given_config_is_refused
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import tcgen05_target
from helion.exc import InvalidConfig
import helion.language as hl
from helion.language.memory_ops import load

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

# (The lane without a GPU leaves out the tests that are marked ``cuda`` too.)
pytestmark = [skipUnlessBackends(["cute"]), pytest.mark.cpu_only]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _distances(
    x: torch.Tensor, y: torch.Tensor, xx: torch.Tensor, yy: torch.Tensor
) -> torch.Tensor:
    """Squared distances of rows: a term for each row and one for each column."""
    out = torch.empty([x.size(0), y.size(1)], device=x.device)
    for m, n in hl.tile(out.shape):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[m, k], y[k, n], acc=acc)
        out[m, n] = xx[m, None] + yy[None, n] - 2 * acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled(x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), y.size(1)], device=x.device)
    for m, n in hl.tile(out.shape):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[m, k], y[k, n], acc=acc)
        out[m, n] = acc * scale[m, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_sum_of_products(
    x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """``_scaled`` with the product and the sum as two operations."""
    out = torch.empty([x.size(0), y.size(1)], device=x.device)
    for m, n in hl.tile(out.shape):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc += x[m, k].to(torch.float32) @ y[k, n].to(torch.float32)
        out[m, n] = acc * scale[m, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_by_a_row_of_a_table(
    x: torch.Tensor, y: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    """A factor for each column, which the programs of a product do not take from a table
    of two axes."""
    out = torch.empty([x.size(0), y.size(1)], device=x.device)
    for m, n in hl.tile(out.shape):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[m, k], y[k, n], acc=acc)
        out[m, n] = acc * table[1, None, n]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_by_its_batch(
    x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """One entry of ``scale`` for a whole tile."""
    batches, rows, depth = x.shape
    out = torch.empty([batches, rows, y.size(2)], device=x.device, dtype=x.dtype)
    for b, m, n in hl.tile(out.shape, block_size=[1, None, None]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(depth):
            acc = torch.addmm(acc, x[b.begin, m, k], y[b.begin, k, n])
        out[b.begin, m, n] = (acc * scale[b.begin, None]).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_by_a_column_for_its_batch(
    x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    batches, rows, depth = x.shape
    out = torch.empty([batches, rows, y.size(2)], device=x.device, dtype=x.dtype)
    for b, m, n in hl.tile(out.shape, block_size=[1, None, None]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(depth):
            acc = torch.addmm(acc, x[b.begin, m, k], y[b.begin, k, n])
        out[b.begin, m, n] = (acc * scale[m, b.begin, None]).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_by_a_row_of_its_tile(
    x: torch.Tensor, y: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    batches, rows, depth = x.shape
    out = torch.empty([batches, rows, y.size(2)], device=x.device, dtype=x.dtype)
    for b, m, n in hl.tile(out.shape, block_size=[1, None, None]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(depth):
            acc = torch.addmm(acc, x[b.begin, m, k], y[b.begin, k, n])
        out[b.begin, m, n] = (acc * table[m.begin, m, None]).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_by_a_column_of_one(
    x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    batches, rows, depth = x.shape
    out = torch.empty([batches, rows, y.size(2)], device=x.device, dtype=x.dtype)
    for b, m, n in hl.tile(out.shape, block_size=[1, None, None]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(depth):
            acc = torch.addmm(acc, x[b.begin, m, k], y[b.begin, k, n])
        out[b.begin, m, n] = (acc * scale[b.begin, m.begin, :, None]).to(out.dtype)
    return out


def _scale_batches(
    x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    batches, rows, depth = x.shape
    out = torch.empty([batches, rows, y.size(2)], device=x.device, dtype=x.dtype)
    for b, m, n in hl.tile(out.shape):
        acc = hl.zeros([b, m, n], dtype=torch.float32)
        for k in hl.tile(depth):
            acc = torch.baddbmm(acc, x[b, m, k], y[b, k, n])
        out[b, m, n] = (acc * scale[b, None, None]).to(out.dtype)
    return out


_scaled_batches = helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none"
)(_scale_batches)
# The program that takes the view has no such tile.
_scaled_batches_on_small_tiles = helion.kernel(
    backend="cute",
    static_shapes=True,
    config=helion.Config(block_sizes=[1, 64, 32, 16]),
)(_scale_batches)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_from_row_one(
    x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """The rows from 1 on; the branch keeps the last tile inside the operands."""
    rows, depth = x.shape
    out = torch.zeros([rows, y.size(1)], device=x.device)
    for m, n in hl.tile([1, 0], [rows + 1, y.size(1)]):
        if m.begin + 256 <= rows:
            acc = hl.zeros([m, n], dtype=torch.float32)
            for k in hl.tile(depth):
                acc = torch.addmm(acc, x[m, k], y[k, n])
            out[m, n] = acc * scale[m, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_from_row_one_behind_another_root(
    x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """``_scaled_from_row_one`` behind a loop over the same block from row 0."""
    rows, depth = x.shape
    out = torch.zeros([rows, y.size(1)], device=x.device)
    seen = torch.zeros([rows], device=x.device)
    block = hl.register_block_size(256)
    for m in hl.tile(rows, block_size=block):
        seen[m] = 1.0
    for m, n in hl.tile([1, 0], [rows + 1, y.size(1)], block_size=[block, None]):
        if m.begin + 256 <= rows:
            acc = hl.zeros([m, n], dtype=torch.float32)
            for k in hl.tile(depth):
                acc = torch.addmm(acc, x[m, k], y[k, n])
            out[m, n] = acc * scale[m, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_by_its_column(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), y.size(1)], device=x.device)
    for m, n in hl.tile(out.shape):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[m, k], y[k, n], acc=acc)
        out[m, n] = acc * n.index[None, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _without_a_product(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for m, n in hl.tile(x.shape):
        out[m, n] = x[m, n] * scale[m, None]
    return out


def _new_axes_in_loads(bound: BoundKernel) -> int:
    assert bound.host_function is not None
    return sum(
        node.target is load and None in node.args[1]
        for info in bound.host_function.device_ir.graphs
        for node in info.graph.nodes
    )


def _tensors(kernel: Kernel) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(0)
    batches = (
        (2,) if kernel in (_scaled_batches, _scaled_batches_on_small_tiles) else ()
    )
    x, y = (
        torch.randint(-2, 3, (*batches, *shape), generator=gen).to(torch.bfloat16)
        for shape in ((256, 128), (128, 192))
    )
    if kernel is _distances:
        return x, y, x.float().square().sum(1), y.float().square().sum(0)
    if kernel is _scaled_by_a_row_of_a_table:
        return x, y, torch.randint(1, 5, (3, 192), generator=gen).float()
    return x, y, torch.randint(1, 5, batches or (256,), generator=gen).float()


@pytest.mark.parametrize(
    "kernel", [_distances, _scaled, _scaled_sum_of_products, _scaled_batches]
)
def test_a_factor_for_each_row_keeps_the_tensor_cores(kernel: Kernel) -> None:
    with tcgen05_target():
        bound = kernel.bind(_tensors(kernel))
        assert not _new_axes_in_loads(bound)
        assert not bound.env.bind_facts
        code = bound.to_code(bound.config_spec.default_config())
    assert "tcgen05" in code


def test_a_kernel_that_is_handed_on_has_the_view_too() -> None:
    """The loops that it gets compute the product on the tensor cores for the view alone."""
    with tcgen05_target():
        bound = _scaled_by_a_row_of_a_table.bind(_tensors(_scaled_by_a_row_of_a_table))
        assert bound.env.bind_facts == {PRODUCTS_HANDED_ON}
        assert not _new_axes_in_loads(bound)
        assert "tcgen05" in bound.to_code(bound.config_spec.default_config())


def test_a_kernel_without_a_product_keeps_its_loads() -> None:
    with tcgen05_target():
        bound = _without_a_product.bind((torch.empty(256, 64), torch.empty(256)))
        assert _new_axes_in_loads(bound) == 1


@pytest.mark.parametrize(
    ("kernel", "shape"),
    [
        (_scaled_by_its_batch, (4,)),
        (_scaled_by_a_column_for_its_batch, (256, 4)),
        (_scaled_by_a_row_of_its_tile, (256, 256)),
        (_scaled_by_a_column_of_one, (4, 256, 1)),
    ],
)
def test_a_load_with_more_tiles_than_axes_stays(
    kernel: Kernel, shape: tuple[int, ...]
) -> None:
    """The programs of a product refuse the kernel for ``scale[m, b.begin]`` and for
    ``table[m.begin, m]``, and leave a load that they do not know to other loops, which
    compile."""
    x, y = torch.empty(4, 256, 128), torch.empty(4, 128, 192)
    args = (x.to(torch.bfloat16), y.to(torch.bfloat16), torch.empty(shape))
    with tcgen05_target():
        bound = kernel.bind(args)
        assert _new_axes_in_loads(bound) == 1
        assert bound.to_code(bound.config_spec.default_config())


def test_a_config_of_the_kernel_keeps_compiling() -> None:
    """Under a config that the program of the view refuses, the loads stay."""
    args = _tensors(_scaled_batches_on_small_tiles)
    with tcgen05_target():
        bound = _scaled_batches_on_small_tiles.bind(args)
        assert bound.env.bind_facts == {NEW_AXES_STAY}
        assert _new_axes_in_loads(bound) == 1
        (config,) = bound.kernel.configs
        assert "tcgen05" not in bound.to_code(config)


@pytest.mark.parametrize("kind", [list, UserList])
def test_a_seed_of_the_user_keeps_compiling(
    kind: Callable[[list[helion.Config]], Sequence[helion.Config]],
) -> None:
    """(A sequence of its own class is not read ahead of the search.)"""
    seed = helion.Config(block_sizes=[1, 64, 32, 16])
    kernel = helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="quick",
        autotune_seed_configs=kind([seed]),
    )(_scale_batches)
    with tcgen05_target():
        bound = kernel.bind(_tensors(_scaled_batches))
        assert bound.env.bind_facts == {NEW_AXES_STAY}
        assert "tcgen05" not in bound.to_code(seed)


def test_a_search_under_overrides_keeps_compiling() -> None:
    """Every config of the search has their tile, and the default without one has not."""
    tile = helion.Config(block_sizes=[1, 64, 32, 16])
    kernel = helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="quick",
        autotune_config_overrides=tile.config,
    )(_scale_batches)
    with tcgen05_target():
        bound = kernel.bind(_tensors(_scaled_batches))
        assert bound.env.bind_facts == {NEW_AXES_STAY}
        assert bound.config_spec.default_config()["block_sizes"] != tile["block_sizes"]
        generation = bound.config_spec.create_config_generation(overrides=tile.config)
        pair = generation.default_flat_config_pair()
        assert pair is not None
        assert "tcgen05" not in bound.to_code(pair[1])


@pytest.mark.parametrize(
    ("error", "refused"),
    [(InvalidConfig("no thread is left"), True), (ValueError("a defect"), False)],
)
def test_only_a_refusal_asks_for_the_loads(
    error: Exception, refused: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default of a kernel may be no config; whoever runs it sees any other error."""

    def default_config() -> helion.Config:
        raise error

    args = _tensors(_scaled)
    with tcgen05_target():
        bound = _scaled.bind(args)
        assert not a_given_config_is_refused(bound, args)
        monkeypatch.setattr(bound.config_spec, "default_config", default_config)
        assert a_given_config_is_refused(bound, args) is refused


@pytest.mark.parametrize(
    "kernel", [_scaled_from_row_one, _scaled_from_row_one_behind_another_root]
)
def test_a_root_that_starts_at_a_later_row_keeps_its_loads(kernel: Kernel) -> None:
    args = (
        torch.empty(1024, 256, dtype=torch.bfloat16),
        torch.empty(256, 512, dtype=torch.bfloat16),
        torch.empty(1024),
    )
    with tcgen05_target():
        bound = kernel.bind(args)
        assert NEW_AXES_STAY not in bound.env.bind_facts
        assert _new_axes_in_loads(bound) == 1
        if kernel is _scaled_from_row_one:
            code = bound.to_code(helion.Config(block_sizes=[128, 128, 64]))
            assert "tcgen05" not in code


def test_a_subscript_of_a_tiles_index_stays() -> None:
    """The per-group products of ``ragged_k_gemm`` look for it in a row's address."""
    with tcgen05_target():
        bound = _scaled_by_its_column.bind(_tensors(_scaled_by_its_column)[:2])
        assert _new_axes_in_loads(bound) == 1


@pytest.mark.cuda
@pytest.mark.parametrize(
    "kernel",
    [
        _distances,
        _scaled,
        _scaled_sum_of_products,
        _scaled_by_a_row_of_a_table,
        _scaled_batches,
        _scaled_batches_on_small_tiles,
    ],
)
def test_such_a_product_is_right(kernel: Kernel) -> None:
    args = tuple(tensor.to(DEVICE) for tensor in _tensors(kernel))
    product = args[0].float() @ args[1].float()
    if kernel is _distances:
        want = args[2][:, None] + args[3] - 2 * product
    elif kernel is _scaled_by_a_row_of_a_table:
        want = product * args[2][1]
    elif product.ndim == 3:
        want = (product * args[2][:, None, None]).to(args[0].dtype)
    else:
        want = product * args[2][:, None]
    torch.testing.assert_close(kernel(*args), want, rtol=0, atol=0)
