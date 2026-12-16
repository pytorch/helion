from __future__ import annotations

import ast
import math
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.ast_extension import ExtendedAST
from helion._compiler.cute.promote_output_axis import _fresh_tensors
from helion._compiler.cute.promote_output_axis import promote_partitioned_output_axis
from helion._compiler.device_ir import ForLoopGraphInfo
from helion._compiler.type_info import GridIndexType
from helion._compiler.type_info import IterType
from helion._compiler.type_info import SequenceType
from helion._compiler.type_info import TileIndexType
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_thread_model import execute_thread_program
import helion.language as hl

grouped_gemm_jagged = import_example("grouped_gemm").grouped_gemm_jagged
jagged_dense_bmm = import_example("jagged_dense_bmm").jagged_dense_bmm
moe_matmul_ogs = import_example("moe_matmul_ogs").moe_matmul_ogs

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

CPU_DEVICE = "cpu"

if TYPE_CHECKING:
    from helion._compiler.host_function import HostFunction
    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_columns(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.empty_like(x)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, row, column] = x[batch, row, column] + 1
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_tiled_root(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.empty_like(x)
    for batch in hl.tile(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, row, column] = x[batch, row, column] + 1
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _self_read_columns(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.zeros_like(x)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            previous = out[batch, row, column]
            value = x[batch, row, column]
            out[batch, row, column] = torch.where(value > 0, value, previous)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shifted_self_read(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.zeros_like(x)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            previous = out[batch, row, (column.index + 1) % columns]
            out[batch, row, column] = x[batch, row, column] + previous
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _full_row_self_read(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.ones_like(x)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            previous = out[batch, row, :].sum(dim=-1)
            out[batch, row, column] = x[batch, row, column] + previous[:, None]
    return out


# Tile ``t`` reads column ``t`` of the output, an element of tile
# ``t // block_size``, which the loop has stored by then.
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tile_id_self_read(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.zeros_like(x)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            previous = out[batch, row, column.id]
            out[batch, row, column] = x[batch, row, column] + previous[:, None]
    return out


# Tile ``t`` stores column ``t`` over what tile ``t // block_size`` stored.
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tile_id_store(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.zeros_like(x)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            value = x[batch, row, column]
            out[batch, row, column] = value + 1
            out[batch, row, column.id] = value.sum(-1)
    return out


# A tile's first element is an element of the tile.
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tile_begin_self_read(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.ones_like(x)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            previous = out[batch, row, column.begin]
            out[batch, row, column] = x[batch, row, column] + previous[:, None]
    return out


# ``tile.index`` plus a zero offset is the tile.
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tile_index_store(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.empty_like(x)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, row, column.index + 0] = x[batch, row, column] + 1
    return out


# The column tile at two positions of one square allocation: each store
# alone partitions it, by another dim, and the CTA of tile ``c`` stores
# ``out[b, :, c]`` and ``out[b, c, :]``.
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stores_at_two_positions(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.zeros_like(x)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, row, column] = x[batch, row, column] + 1
            out[batch, column, row] = x[batch, column, row] + 2
    return out


# The load has the tile's first element at the other position: it reads
# what the CTAs of other tiles store.
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _load_at_another_position(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.zeros_like(x)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            previous = out[batch, column.begin, row]
            out[batch, row, column] = x[batch, row, column] + previous[:, None]
    return out


# No square tile grid is needed: two dims of the allocation have the
# promoted tile's extent.
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stores_at_two_positions_of_a_wider_output(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.zeros([batches, columns, columns], dtype=x.dtype, device=x.device)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, row, column] = x[batch, row, column] + 1
            out[batch, column, row] = y[batch, column, row] + 2
    return out


# Two allocations, each with the tile at one position.
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_allocations_at_two_positions(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batches, rows, columns = x.shape
    first = torch.zeros_like(x)
    second = torch.zeros_like(x)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            first[batch, row, column] = x[batch, row, column] + 1
            second[batch, column, row] = x[batch, column, row] + 2
    return first, second


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _write_argument(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, row, column] = x[batch, row, column] + 1
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rebound_output(x: torch.Tensor, storage: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.empty_like(x)
    out.set_(storage)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, row, column] = x[batch, row, (column.index + 1) % columns]
    return out


def _rebind_storage(out: torch.Tensor, storage: torch.Tensor) -> torch.Tensor:
    return out.set_(storage)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _opaque_rebound_output(x: torch.Tensor, storage: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.empty_like(x)
    out = _rebind_storage(out, storage)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, row, column] = x[batch, row, (column.index + 1) % columns]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _host_loop_rebound_output(x: torch.Tensor, storage: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.empty_like(x)
    for _index in range(2):
        out.set_(storage)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, row, column] = x[batch, row, (column.index + 1) % columns]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _after_grids_rebound_output(x: torch.Tensor, storage: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.empty_like(x)
    scratch = torch.empty_like(x)
    for first_batch, first_row, first_column in hl.tile(x.shape):
        scratch[first_batch, first_row, first_column] = (
            x[first_batch, first_row, first_column] + 1
        )
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, row, column] = x[batch, row, (column.index + 1) % columns]
    out.set_(storage)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fresh_two_grid_output(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    scratch = torch.empty_like(x)
    for first_tile in hl.tile(x.shape):
        scratch[first_tile] = x[first_tile] + 1
    for second_tile in hl.tile(x.shape):
        out[second_tile] = x[second_tile] + 2
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fresh_view_output(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    storage = torch.empty_like(x)
    out = storage.view(batches, rows, columns)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, row, column] = x[batch, row, column] + 1
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _registered_output(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.empty_like(x)
    height = hl.register_block_size(1, rows)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns], block_size=[height, None]):
            out[batch, row, column] = x[batch, row, column] + 1
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _specialized_output(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    batches, rows, columns = hl.specialize(x.shape)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, row, column] = x[batch, row, column] + 1
    return out


def _rebind_and_size(out: torch.Tensor, x: torch.Tensor) -> int:
    out.set_(x)
    return x.size(-1)


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _specialized_mutated_output(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.empty_like(x)
    columns = hl.specialize(_rebind_and_size(out, x))
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, row, column] = x[batch, row, (column.index + 1) % columns]
    return out


def specialize(out: torch.Tensor, x: torch.Tensor) -> int:
    return _rebind_and_size(out, x)


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _shadowed_specialized_output(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.empty_like(x)
    columns = specialize(out, x)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, row, column] = x[batch, row, (column.index + 1) % columns]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _write_view(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    storage = torch.empty_like(x)
    out = torch.as_strided(storage, x.shape, [0, 0, 1])
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, row, column] = x[batch, row, column] + 1
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomic_side_effect(x: torch.Tensor, counter: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.empty_like(x)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, row, column] = x[batch, row, column] + 1
            hl.atomic_add(counter, [0], 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _dynamic_columns(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.zeros_like(x)
    for batch in hl.grid(batches):
        width = lengths[batch]
        for row, column in hl.tile([rows, width]):
            out[batch, row, column] = x[batch, row, column] + 1
    return out


def _bind(kernel: Kernel[torch.Tensor], *args: object) -> BoundKernel[torch.Tensor]:
    """Trace and generate source on CPU; no CUDA allocation or launch occurs.

    ``mock_cuda_unavailable`` models one target whatever the host holds: the
    structural detectors read the process's device (``get_cute_mma_support``
    behind the flash search surface), so on a Blackwell host the fp8 attention
    kernel below would otherwise bind to the fused flash surface, whose
    normalization pins the block sizes these renders assert.
    """
    with mock_cuda_unavailable():
        return cpu_bind(kernel, tuple(args))


def _input() -> torch.Tensor:
    return torch.empty((3, 13, 65), device=CPU_DEVICE)


def _host(bound: BoundKernel[torch.Tensor]) -> HostFunction:
    host = bound.host_function
    assert host is not None
    return host


def test_promoted_grid_retains_serial_rows_and_configuration() -> None:
    bound = _bind(_copy_columns, _input())
    ir = _host(bound).device_ir
    assert ir.grid_block_ids == [[0, 2]]
    assert [
        graph.block_ids for graph in ir.graphs if type(graph) is ForLoopGraphInfo
    ] == [[1]]
    assert [axis.block_id for axis in ir.task_families[0].axes] == [0, 2]
    assert bound.config_spec.grid_block_ids == [0, 2]
    assert [item.block_ids for item in bound.config_spec.loop_orders] == [[0, 2]]
    assert len(bound.config_spec.flatten_loops) == 0
    root = next(stmt for stmt in _host(bound).body if isinstance(stmt, ast.For))
    assert isinstance(root.iter, ExtendedAST)
    assert isinstance(root.iter._type_info, IterType)
    assert isinstance(root.iter._type_info.inner, SequenceType)
    grid, tile = root.iter._type_info.inner.unpack()
    assert isinstance(grid, GridIndexType)
    assert isinstance(tile, TileIndexType)
    for graph in ir.graphs:
        graph.graph.lint()
    # Tiled and full-width configurations both generate valid Python source.
    # The final-axis loop becomes a PID axis, while row traversal remains serial.
    for block_columns in (16, 128):
        config = helion.Config(block_sizes=[4, block_columns])
        code = bound.to_code(config)
        ast.parse(code)
        assert "for tile_offset_1 in range" in code
        assert "for tile_offset_2 in range" not in code
        assert "tile_offset_2 = pid_1 * _BLOCK_SIZE_2" in code


def test_self_read_stays_with_its_column_partition() -> None:
    bound = _bind(_self_read_columns, _input())
    assert _host(bound).device_ir.grid_block_ids == [[0, 2]]
    ast.parse(bound.to_code(bound.config_spec.default_config()))


def test_tiled_root_preserves_explicit_device_loop_configuration() -> None:
    bound = _bind(_copy_tiled_root, _input())
    ir = _host(bound).device_ir
    assert ir.grid_block_ids == [[0]]
    assert [
        graph.block_ids for graph in ir.graphs if type(graph) is ForLoopGraphInfo
    ] == [[1, 2]]
    config = helion.Config(
        block_sizes=[1, 4, 16], flatten_loops=[True], loop_orders=[[1, 0]]
    )
    ast.parse(bound.to_code(config))


def test_flat_partition_promotes_one_axis_without_losing_nested_thread_uses() -> None:
    kernel = helion.kernel(
        jagged_dense_bmm.fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = _bind(
        kernel,
        torch.tensor([0, 3, 3, 137]),
        torch.empty((137, 78)),
        torch.empty((3, 78, 128)),
        torch.empty((3, 128)),
    )
    ir = _host(bound).device_ir
    assert ir.grid_block_ids == [[0, 2]]
    assert [info.block_ids for info in ir.graphs if type(info) is ForLoopGraphInfo] == [
        [3],
        [1],
    ]
    config = helion.Config(
        block_sizes=[1, 64, 32, 64],
        num_threads=[0, 4, 32, 1],
        cute_vector_widths=[1] * 4,
        cute_lane_layouts=["blocked"] * 4,
    )
    source = bound.to_code(config)
    ast.parse(source)
    assert "for tile_offset_1 in range" in source
    assert "for tile_offset_2 in range" not in source
    assert "block=(32, 4, 1)" in source
    assert (
        "indices_2 = tile_offset_2 + cutlass.Int32(cute.arch.thread_idx()[0])" in source
    )
    assert "mask_1" in source and "mask_3" in source


def test_non_power_of_two_flat_columns_keep_original_loop() -> None:
    kernel = helion.kernel(
        jagged_dense_bmm.fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = _bind(
        kernel,
        torch.tensor([0, 3, 3, 137]),
        torch.empty((137, 78)),
        torch.empty((3, 78, 70)),
        torch.empty((3, 70)),
    )
    assert _host(bound).device_ir.grid_block_ids == [[0]]


@pytest.mark.parametrize(
    "kernel",
    [
        _shifted_self_read,
        _full_row_self_read,
        _write_view,
        _tile_id_self_read,
        _tile_id_store,
    ],
)
def test_rejects_cross_partition_aliases(kernel: Kernel[torch.Tensor]) -> None:
    bound = _bind(kernel, _input())
    assert _host(bound).device_ir.grid_block_ids == [[0]]


@pytest.mark.parametrize("kernel", [_tile_begin_self_read, _tile_index_store])
def test_elements_of_the_tile_stay_with_its_column_partition(
    kernel: Kernel[torch.Tensor],
) -> None:
    bound = _bind(kernel, _input())
    assert _host(bound).device_ir.grid_block_ids == [[0, 2]]
    ast.parse(bound.to_code(helion.Config(block_sizes=[4, 16])))


def _columns_in_loop_order(
    kernel: Kernel[torch.Tensor], x: torch.Tensor, block: int
) -> torch.Tensor:
    """What the kernel's own loop computes with column tiles of ``block``."""
    begin_read = kernel is _tile_begin_self_read
    out = torch.ones_like(x) if begin_read else torch.zeros_like(x)
    for start in range(0, x.size(2), block):
        previous = out[:, :, start if begin_read else start // block].clone()
        out[:, :, start : start + block] = (
            x[:, :, start : start + block] + previous[:, :, None]
        )
    return out


@pytest.mark.parametrize("kernel", [_tile_id_self_read, _tile_begin_self_read])
def test_scalar_self_read_has_one_result_in_every_cta_order(
    kernel: Kernel[torch.Tensor],
) -> None:
    """The generated code, run thread by thread with the CTAs in launch
    order and in reverse, computes the kernel's loop: no CTA reads what
    another stores.  A promoted ``tile.id`` read differs in every column
    from the second tile on when the CTAs run in reverse."""
    x = torch.randn(3, 13, 65, generator=torch.Generator().manual_seed(0))
    source = _bind(kernel, x).to_code(helion.Config(block_sizes=[4, 16]))
    expected = _columns_in_loop_order(kernel, x, 16)
    for reverse_ctas in (False, True):
        run = execute_thread_program(source, (x,), reverse_ctas=reverse_ctas)
        torch.testing.assert_close(run.result, expected, rtol=0, atol=0)


def _square() -> torch.Tensor:
    return torch.arange(128, dtype=torch.float32).reshape(2, 8, 8)


def test_one_allocation_is_partitioned_at_one_position() -> None:
    """Accesses that have the promoted tile at two positions of one
    allocation each partition it alone, and together let two CTAs touch one
    element: a second store, a load of what another CTA stores, and two
    dims of the tile's extent in an output wider than the tile grid.  The
    axis stays in the loop.  Two allocations may have the tile at two
    positions."""
    x = _square()
    wide = (x[:, :4].clone(), x[:, :, :4].clone())
    for kernel, arguments in (
        (_stores_at_two_positions, (x,)),
        (_load_at_another_position, (x,)),
        (_stores_at_two_positions_of_a_wider_output, wide),
    ):
        bound = _bind(kernel, *arguments)
        assert _host(bound).device_ir.grid_block_ids == [[0]], kernel.name
    bound = _bind(_two_allocations_at_two_positions, x)
    assert _host(bound).device_ir.grid_block_ids == [[0, 2]]


def test_stores_at_two_positions_have_the_loops_result_in_every_cta_order() -> None:
    """The generated code, run thread by thread with the CTAs in launch
    order and in reverse, stores what the kernel's loop stores.  With the
    column axis promoted, 48 of the 64 elements of a batch depend on the
    order of the CTAs."""
    x = _square()
    expected = torch.zeros_like(x)
    for row in range(0, 8, 2):
        for column in range(0, 8, 2):
            rows, columns = slice(row, row + 2), slice(column, column + 2)
            expected[:, rows, columns] = x[:, rows, columns] + 1
            expected[:, columns, rows] = x[:, columns, rows] + 2
    source = _bind(_stores_at_two_positions, x).to_code(
        helion.Config(block_sizes=[2, 2])
    )
    for reverse_ctas in (False, True):
        run = execute_thread_program(source, (x,), reverse_ctas=reverse_ctas)
        torch.testing.assert_close(run.result, expected, rtol=0, atol=0)


def test_rejects_mutated_input_without_alias_specialization() -> None:
    x = _input()
    bound = _bind(_write_argument, x, x)
    assert _host(bound).device_ir.grid_block_ids == [[0]]


@pytest.mark.parametrize(
    "kernel", [_rebound_output, _opaque_rebound_output, _host_loop_rebound_output]
)
@pytest.mark.parametrize("alias", [False, True])
def test_rejects_factory_storage_rebound_to_input(
    kernel: Kernel[torch.Tensor], alias: bool
) -> None:
    x = _input()
    storage = x if alias else torch.empty_like(x)
    bound = _bind(kernel, x, storage)
    host = _host(bound)
    assert host.device_ir.grid_block_ids == [[0]]
    with bound.env, host:
        # Signed-byte packet admission also consumes this shared proof.
        assert not _fresh_tensors(host)


@pytest.mark.parametrize("alias", [False, True])
def test_rejects_storage_rebinding_after_grids(alias: bool) -> None:
    x = _input()
    bound = _bind(_after_grids_rebound_output, x, x if alias else torch.empty_like(x))
    host = _host(bound)
    assert len(host.device_ir.grid_block_ids) == 2
    with bound.env, host:
        assert not _fresh_tensors(host)


def test_keeps_fresh_storage_across_two_grids() -> None:
    bound = _bind(_fresh_two_grid_output, _input())
    host = _host(bound)
    assert len(host.device_ir.grid_block_ids) == 2
    with bound.env, host:
        assert len(_fresh_tensors(host)) == 2


def test_keeps_fresh_view_output_promotion() -> None:
    bound = _bind(_fresh_view_output, _input())
    host = _host(bound)
    assert host.device_ir.grid_block_ids == [[0, 2]]
    with bound.env, host:
        fresh = _fresh_tensors(host)
        assert fresh
        inputs = {t.untyped_storage()._cdata for t in bound.env.input_sources}
        assert all(t.untyped_storage()._cdata not in inputs for t in fresh)


@pytest.mark.parametrize("kernel", [_registered_output, _specialized_output])
def test_host_metadata_dsl_keeps_fresh_output(
    kernel: Kernel[torch.Tensor],
) -> None:
    bound = _bind(kernel, _input())
    host = _host(bound)
    with bound.env, host:
        fresh = _fresh_tensors(host)
        assert fresh
        inputs = {t.untyped_storage()._cdata for t in bound.env.input_sources}
        assert all(t.untyped_storage()._cdata not in inputs for t in fresh)


def test_specialization_keeps_output_promotion() -> None:
    bound = _bind(_specialized_output, _input())
    assert len(_host(bound).device_ir.grid_block_ids[0]) == 2


@pytest.mark.parametrize(
    "kernel", [_specialized_mutated_output, _shadowed_specialized_output]
)
def test_specialize_does_not_hide_opaque_storage_mutation(
    kernel: Kernel[torch.Tensor],
) -> None:
    bound = _bind(kernel, _input())
    host = _host(bound)
    assert len(host.device_ir.grid_block_ids[0]) == 1
    with bound.env, host:
        assert not _fresh_tensors(host)


def test_rejects_noncontiguous_output() -> None:
    x = torch.empty((3, 65, 13), device=CPU_DEVICE).transpose(1, 2)
    bound = _bind(_copy_columns, x)
    assert _host(bound).device_ir.grid_block_ids == [[0]]


def test_rejects_side_effects() -> None:
    bound = _bind(_atomic_side_effect, _input(), torch.zeros(1, device=CPU_DEVICE))
    assert _host(bound).device_ir.grid_block_ids == [[0]]


def test_rejects_device_dependent_grid_extent() -> None:
    bound = _bind(_dynamic_columns, _input(), torch.ones(3, dtype=torch.int32))
    assert _host(bound).device_ir.grid_block_ids == [[0]]


def test_rejects_carried_register_values_without_partial_mutation() -> None:
    with patch(
        "helion._compiler.cute.promote_output_axis.promote_partitioned_output_axis",
        return_value=False,
    ):
        bound = _bind(_copy_columns, _input())
    ir = _host(bound).device_ir
    graph = next(graph for graph in ir.graphs if type(graph) is ForLoopGraphInfo)
    output = next(iter(graph.graph.find_nodes(op="output")))
    value = next(
        node for node in graph.graph.nodes if node.target is torch.ops.aten.add.Tensor
    )
    output.args = ([value],)
    before = ir.semantic_debug_str()
    config_before = bound.config_spec.default_config()
    roots = [stmt for stmt in _host(bound).body if isinstance(stmt, ast.For)]
    with bound.env, _host(bound):
        assert not promote_partitioned_output_axis(_host(bound), ir, roots)
    assert ir.semantic_debug_str() == before
    assert bound.config_spec.default_config() == config_before
    assert ir.grid_block_ids == [[0]]


def test_triton_keeps_original_loop_nest() -> None:
    kernel = helion.kernel(
        _copy_columns.fn, backend="triton", static_shapes=True, autotune_effort="none"
    )
    bound = _bind(kernel, _input())
    assert _host(bound).device_ir.grid_block_ids == [[0]]
    assert [
        graph.block_ids
        for graph in _host(bound).device_ir.graphs
        if type(graph) is ForLoopGraphInfo
    ] == [[1, 2]]


@pytest.mark.parametrize("static_shapes", [False, True])
def test_moe_keeps_gathered_row_order(static_shapes: bool) -> None:
    kernel = helion.kernel(
        moe_matmul_ogs.fn, backend="cute", static_shapes=static_shapes
    )
    bound = _bind(
        kernel,
        torch.empty((128, 256), dtype=torch.bfloat16),
        torch.empty((4, 256, 128), dtype=torch.bfloat16),
        torch.empty(4, dtype=torch.int32),
        torch.empty(5, dtype=torch.int32),
        torch.empty(128, dtype=torch.int32),
        32,
    )
    assert _host(bound).device_ir.grid_block_ids == [[0, 2]]
    assert [
        graph.block_ids
        for graph in _host(bound).device_ir.graphs
        if type(graph) is ForLoopGraphInfo
    ] == [[3], [1]]
    code = bound.to_code(
        helion.Config(
            block_sizes=[64, 32, 64],
            num_threads=[4, 32, 1],
            cute_vector_widths=[1, 1, 1, 1],
        )
    )
    ast.parse(code)
    assert "for tile_offset_1 in range" in code
    assert "for tile_offset_2 in range" not in code
    # Untuned grid block 0 is absent from config.block_sizes. In particular,
    # block ID 2 has size 32, although config.block_sizes[2] is 64.
    assert "block=(32, 4, 1)" in code


@pytest.mark.parametrize("static_shapes", [False, True])
def test_grouped_gemm_keeps_dynamic_row_loop(static_shapes: bool) -> None:
    kernel = helion.kernel(
        grouped_gemm_jagged.fn,
        backend="cute",
        static_shapes=static_shapes,
        cute_segmented_matmul_tiling=False,
    )
    bound = _bind(
        kernel,
        torch.empty((128, 256), dtype=torch.bfloat16),
        torch.empty((256, 128), dtype=torch.bfloat16),
        torch.empty(5, dtype=torch.int32),
    )
    assert _host(bound).device_ir.grid_block_ids == [[0, 2]]
    code = bound.to_code(helion.Config(block_sizes=[16, 32, 16]))
    ast.parse(code)
    assert "for tile_offset_1 in range" in code
    assert "for tile_offset_2 in range" not in code


@pytest.mark.parametrize("static_shapes", [False, True])
def test_grouped_gemm_segmented_rows_use_masked_grid(static_shapes: bool) -> None:
    kernel = helion.kernel(
        grouped_gemm_jagged.fn,
        backend="cute",
        static_shapes=static_shapes,
        cute_segmented_matmul_tiling=True,
    )
    bound = _bind(
        kernel,
        torch.empty((128, 256), dtype=torch.bfloat16),
        torch.empty((256, 128), dtype=torch.bfloat16),
        torch.empty(5, dtype=torch.int32),
    )
    host = _host(bound)
    assert host.device_ir.grid_block_ids == [[0, 1, 2]]
    assert [
        graph.block_ids
        for graph in host.device_ir.graphs
        if type(graph) is ForLoopGraphInfo
    ] == [[3]]
    masks = [
        ast.unparse(keyword.value)
        for node in ast.walk(ast.Module(body=host.body, type_ignores=[]))
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "extra_mask"
    ]
    assert masks == ["_helion_segment_valid[:, None]"] * 2
    code = bound.to_code(helion.Config(block_sizes=[16, 32, 16]))
    ast.parse(code)
    assert "for tile_offset_1 in range" not in code
    assert "for tile_offset_2 in range" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scalar_prelude_rows(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.empty_like(x)
    scale = 1.0 / math.sqrt(float(columns))
    for batch in hl.grid(batches):
        for row in hl.tile(rows):
            out[batch, row, :] = x[batch, row, :] * scale
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _unlisted_prelude_rows(x: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.empty_like(x)
    scale = max(columns, 1) * 0.5
    for batch in hl.grid(batches):
        for row in hl.tile(rows):
            out[batch, row, :] = x[batch, row, :] * scale
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _dot_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.empty([batches, rows, w.size(1)], dtype=x.dtype, device=x.device)
    for batch in hl.grid(batches):
        for row in hl.tile(rows):
            out[batch, row, :] = hl.dot(x[batch, row, :], w[:, :])
    return out


def test_pure_scalar_prelude_keeps_fresh_output() -> None:
    """``1.0 / math.sqrt(float(columns))`` computes a host scalar from shape
    metadata; the row tile (a non-final subscript position) is promoted."""
    bound = _bind(_scalar_prelude_rows, torch.empty((3, 64, 32), device=CPU_DEVICE))
    assert _host(bound).device_ir.grid_block_ids == [[0, 1]]
    code = bound.to_code(bound.config_spec.default_config())
    ast.parse(code)
    assert "for tile_offset_1 in range" not in code
    assert "tile_offset_1 = pid_1 * _BLOCK_SIZE_1" in code


def test_unlisted_prelude_call_declines() -> None:
    """``max`` is outside the pure scalar whitelist (it is admitted only by
    the ``integer_metadata_calls`` proof): the freshness proof declines."""
    bound = _bind(_unlisted_prelude_rows, torch.empty((3, 64, 32), device=CPU_DEVICE))
    assert _host(bound).device_ir.grid_block_ids == [[0]]


def test_dot_body_promotes_the_row_tile() -> None:
    bound = _bind(
        _dot_rows,
        torch.empty((3, 64, 32), device=CPU_DEVICE),
        torch.empty((32, 16), device=CPU_DEVICE),
    )
    assert _host(bound).device_ir.grid_block_ids == [[0, 1]]
    ast.parse(bound.to_code(bound.config_spec.default_config()))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _inner_gather_rows(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.empty_like(x)
    for batch in hl.grid(batches):
        for row in hl.tile(rows):
            column_idx = idx[batch, :]
            out[batch, row, column_idx] = x[batch, row, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _outer_gather_columns(x: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    batches, rows, columns = x.shape
    out = torch.empty_like(x)
    for batch in hl.grid(batches):
        for row, column in hl.tile([rows, columns]):
            out[batch, perm[row], column] = x[batch, row, column]
    return out


def test_gather_after_the_promoted_tile_declines() -> None:
    """``out[batch, row, idx[batch, :]]``: the mixed-radix partition proof
    needs every position after the row tile in range, which a gather does
    not establish (out-of-range values could alias two row tiles), so the
    row tile stays a serial loop."""
    bound = _bind(
        _inner_gather_rows,
        torch.empty((3, 64, 32), device=CPU_DEVICE),
        torch.zeros((3, 32), dtype=torch.int64, device=CPU_DEVICE),
    )
    assert _host(bound).device_ir.grid_block_ids == [[0]]


def test_gather_before_the_promoted_tile_still_promotes() -> None:
    """``out[batch, perm[row], column]``: the column tile's residue modulo
    the row width identifies it whatever the gathered row index is."""
    bound = _bind(
        _outer_gather_columns,
        torch.empty((3, 64, 32), device=CPU_DEVICE),
        torch.zeros((64,), dtype=torch.int64, device=CPU_DEVICE),
    )
    assert _host(bound).device_ir.grid_block_ids == [[0, 2]]
    ast.parse(bound.to_code(bound.config_spec.default_config()))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fp8_attention_grid_form(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    batch: int,
    heads: int,
) -> torch.Tensor:
    """The earlier form of ``examples/fp8_attention.py``: an ``hl.grid``
    batch-head index around a serial query-tile loop.  The body is the one of
    the example's ``_fp8_attention_kernel_pallas`` (the form the Pallas backend
    keeps), names aside."""
    batch_heads = q.size(0)
    seq_len = q.size(1)
    head_dim = q.size(2)
    out = torch.empty(
        [batch, heads, seq_len, head_dim], dtype=torch.float8_e4m3fn, device=q.device
    )
    sm_scale = 1.0 / math.sqrt(float(head_dim))
    sm_scale = sm_scale * 1.44269504
    for bh in hl.grid(batch_heads):
        b = bh // heads
        h = bh % heads
        for tile_m in hl.tile(seq_len):
            m_i = hl.full([tile_m], float("-inf"), dtype=torch.float32)
            l_i = hl.full([tile_m], 0.0, dtype=torch.float32)
            acc = hl.zeros([tile_m, head_dim], dtype=torch.float32)
            q_tile = q[bh, tile_m, :]
            for tile_n in hl.tile(seq_len):
                k_tile = k[bh, tile_n, :]
                qk = hl.dot(q_tile, k_tile.transpose(0, 1))
                qk_scaled = qk * sm_scale
                qk_max = torch.amax(qk_scaled, dim=-1)
                m_new = torch.maximum(m_i, qk_max)
                p = torch.exp2(qk_scaled - m_new[:, None])
                l_ij = torch.sum(p, dim=-1)
                alpha = torch.exp2(m_i - m_new)
                l_i = l_i * alpha + l_ij
                acc = acc * alpha[:, None]
                v_tile = v[bh, :, tile_n]
                acc = hl.dot(p.to(v.dtype), v_tile.t(), acc=acc)
                m_i = m_new
            acc = acc / l_i[:, None]
            out[b, h, tile_m, :] = acc.to(torch.float8_e4m3fn)
    return out


def test_fp8_attention_promotes_its_query_tile() -> None:
    """``hl.grid(bh) { hl.tile(m) {...} }`` with a ``math.sqrt``/``float``
    prelude, ``hl.dot`` bodies and a 4-D fp8 store ``out[b, h, tile_m, :]``
    (the promoted tile at position 2 of a contiguous allocation whose
    unbacked strides are spelled ``Max(1, u)``) launches one CTA per
    (batch-head, query tile)."""
    kernel = _fp8_attention_grid_form
    batch, heads, seq_len, head_dim = 1, 4, 256, 64
    q = torch.empty(
        (batch * heads, seq_len, head_dim), dtype=torch.float8_e4m3fn, device=CPU_DEVICE
    )
    v = torch.empty(
        (batch * heads, head_dim, seq_len), dtype=torch.float8_e4m3fn, device=CPU_DEVICE
    )
    bound = _bind(kernel, q, q, v, batch, heads)
    assert _host(bound).device_ir.grid_block_ids == [[0, 1]]
    code = bound.to_code(helion.Config(block_sizes=[32, 32], num_threads=[0, 1, 0]))
    ast.parse(code)
    assert "for tile_offset_1 in range" not in code
    # 4 batch-heads x 8 query tiles of 32 rows.
    assert "(32,)" in code
