"""A scalar index of a block is no tile.

A SymInt subscript entry is the tile of its block (the block's own size
symbol), a scalar of a block (``tile.begin``, ``tile.id``, ``tile.end``, an
``hl.grid`` index) or a scalar of no block
(``indexing_strategy.block_scalar_origin``).  A scalar selects one element
and adds no dim to the value.  ``CompileEnvironment.get_block_id`` names the
block of a tile and of its scalars alike, so each site that means the tile
has to ask for it: the kernels below put a scalar of a block where such a
site took it for the tile.  CPU binds and renders; the stores run thread by
thread on the CPU.
"""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.cute_mma import analyze_cute_mma_node
from helion._compiler.cute.cute_reshape import kernel_may_rebind_block_ids
from helion._compiler.cute.reduction_emitter import _cute_blocks_share_a_value
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import tcgen05_mma_support
from helion._testing.cute_fixed_token_rank1 import fixed_rank1_cpu_target
from helion._testing.cute_single_token_rank1 import fast_single_rank1
from helion._testing.cute_single_token_rank1 import single_rank1_config
from helion._testing.cute_single_token_rank1 import single_rank1_inputs
from helion._testing.cute_source import transform_kernel
from helion._testing.cute_thread_model import execute_thread_program
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only

_SIMT = {"backend": "cute", "static_shapes": True, "autotune_effort": "none"}


# ---- hl.split values stored and loaded beside a scalar index ----------------


@helion.kernel(**_SIMT)
def _pairs_behind_grid_index(x: torch.Tensor) -> torch.Tensor:
    m, d = x.shape
    out = torch.zeros([3, m, d // 2], dtype=x.dtype, device=x.device)
    for plane in hl.grid(3):
        for tile_m in hl.tile(m):
            lo, hi = hl.split(x[tile_m, :].view(tile_m.block_size, d // 2, 2))
            out[plane, tile_m, :] = lo + hi
    return out


@helion.kernel(**_SIMT)
def _pairs_ahead_of_grid_index(x: torch.Tensor) -> torch.Tensor:
    m, d = x.shape
    out = torch.zeros([m, d // 2, 3], dtype=x.dtype, device=x.device)
    for plane in hl.grid(3):
        for tile_m in hl.tile(m):
            lo, hi = hl.split(x[tile_m, :].view(tile_m.block_size, d // 2, 2))
            out[tile_m, :, plane] = lo + hi
    return out


@helion.kernel(**_SIMT)
def _pairs_behind_tile_begin(x: torch.Tensor) -> torch.Tensor:
    m, d = x.shape
    out = torch.zeros([3, m, d // 2], dtype=x.dtype, device=x.device)
    for plane in hl.tile(3, block_size=1):
        for tile_m in hl.tile(m):
            lo, hi = hl.split(x[tile_m, :].view(tile_m.block_size, d // 2, 2))
            out[plane.begin, tile_m, :] = lo + hi
    return out


@helion.kernel(**_SIMT)
def _pairs_of_a_plane(x: torch.Tensor) -> torch.Tensor:
    planes, m, d = x.shape
    out = torch.zeros([planes, m, d // 2], dtype=x.dtype, device=x.device)
    for plane in hl.grid(planes):
        for tile_m in hl.tile(m):
            pairs = x[plane, tile_m, :].view(tile_m.block_size, d // 2, 2)
            lo, hi = hl.split(pairs)
            out[plane, tile_m, :] = lo + hi
    return out


def _pair_sums(x: torch.Tensor) -> torch.Tensor:
    return x.view(*x.shape[:-1], x.shape[-1] // 2, 2).sum(-1)


@pytest.mark.parametrize(
    "kernel",
    [
        _pairs_behind_grid_index,
        _pairs_ahead_of_grid_index,
        _pairs_behind_tile_begin,
        _pairs_of_a_plane,
    ],
)
def test_split_view_beside_a_scalar_index_keeps_its_coordinates(
    kernel: Kernel[torch.Tensor],
) -> None:
    """The store's ``:`` is addressed by the pair coordinate of the value,
    whose dims are the tile and the slice: a scalar index beside them, ahead
    or behind, is no dim of the value.  Counted as one, the store swept the
    slice with every thread's value (1,488 of 1,536 elements wrong), the
    scalar behind the slice was refused, and a load beside a scalar could
    not be split."""
    generator = torch.Generator().manual_seed(0)
    planes = kernel is _pairs_of_a_plane
    x = torch.randn([3, 16, 64] if planes else [16, 64], generator=generator)
    sums = _pair_sums(x)
    if kernel is _pairs_ahead_of_grid_index:
        expected = sums[:, :, None].expand(16, 32, 3)
    elif planes:
        expected = sums
    else:
        expected = sums[None].expand(3, 16, 32)
    with cpu_target(), mock_cuda_unavailable():
        bound = cpu_bind(kernel, (x,))
        source = bound.to_code(bound.config_spec.default_config())
    run = execute_thread_program(source, (x,))
    torch.testing.assert_close(run.result, expected, rtol=0, atol=0)
    assert all(len(set(values)) == 1 for values in run.stored.values())


@helion.kernel(**_SIMT)
def _interleaved_rows_of_a_column(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, n = a.shape
    for tile_m, tile_n in hl.tile([m, n]):
        rows = hl.arange(tile_m.begin * 2, tile_m.begin * 2 + tile_m.block_size * 2)
        pair = torch.stack([a[tile_m, tile_n.begin], b[tile_m, tile_n.begin]], dim=1)
        out[rows, tile_n.begin] = pair.reshape(1, tile_m.block_size * 2)
    return out


@pytest.mark.parametrize("columns", [1, 2])
def test_affine_row_store_walks_the_column_tile_only(columns: int) -> None:
    """The affine-row store of a reshaped stack walks the column tile.  A
    scalar of that tile is one column: it is the tile only where the tile
    has one element.  Taken for the tile at a column block of 2, every
    thread of the tile stored its own column (96 of 128 elements wrong);
    the store is left to the generic lowering, which has no form for it."""
    generator = torch.Generator().manual_seed(0)
    a = torch.randn([8, 8], generator=generator)
    b = torch.randn([8, 8], generator=generator)
    with cpu_target(), mock_cuda_unavailable():
        bound = cpu_bind(_interleaved_rows_of_a_column, (a, b, torch.zeros([16, 8])))
        config = helion.Config(block_sizes=[1, columns])
        if columns > 1:
            with pytest.raises(helion.exc.BackendUnsupported, match="affine hl.arange"):
                bound.to_code(config)
            return
        source = bound.to_code(config)
    run = execute_thread_program(source, (a, b, torch.zeros([16, 8])))
    expected = torch.zeros([16, 8])
    expected[0::2] = a
    expected[1::2] = b
    torch.testing.assert_close(run.result, expected, rtol=0, atol=0)


@helion.kernel(**_SIMT)
def _rows_across_their_tile(
    src: torch.Tensor, idx: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(src.size(0)):
        n = tile.block_size
        value = src[tile, hl.arange(4)][:, None, :].expand(n, n, 4)
        hl.store(out, [idx[tile], tile.index, hl.arange(4)], value)
    return out


@helion.kernel(**_SIMT)
def _column_rows_at_tile_begin(
    src: torch.Tensor, idx: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(src.size(0)):
        value = src[tile, 0][:, None].expand(tile.block_size, 4)
        hl.store(out, [idx[tile], tile.begin, hl.arange(4)], value)
    return out


@helion.kernel(**_SIMT)
def _column_rows_at_tile_id(
    src: torch.Tensor, idx: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(src.size(0)):
        value = src[tile, 0][:, None].expand(tile.block_size, 4)
        hl.store(out, [idx[tile], tile.id, hl.arange(4)], value)
    return out


@pytest.mark.parametrize("scalar", ["begin", "id"])
def test_a_broadcast_store_sweeps_no_scalar_of_its_tile(scalar: str) -> None:
    """The store that repeats a tile's block for a value broadcast along it
    walks the tile with a loop of its own.  A scalar of the tile at the
    broadcast position is one element and no tile to walk.  Taken for the
    tile by its block, the store ran ``tile_begin + lane`` over the whole
    tile: at a block of 2, 64 of 1,024 elements were wrong with
    ``tile.begin`` and 176 with ``tile.id``.  The store is the generic one,
    as with an integer there; through the tile's index it keeps its loop."""
    src = torch.arange(1.0, 65.0).reshape(16, 4)
    idx = (torch.arange(16) * 3) % 16
    kernel = {"begin": _column_rows_at_tile_begin, "id": _column_rows_at_tile_id}[
        scalar
    ]
    args = (src, idx, torch.zeros([16, 16, 4]))
    with cpu_target(), mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        source = bound.to_code(helion.Config(block_sizes=[2]))
        assert "bcast_lane" not in source
        assert "bcast_lane" not in bound.to_code(helion.Config(block_sizes=[8]))
        swept = cpu_bind(_rows_across_their_tile, args)
        assert "for bcast_lane" in swept.to_code(helion.Config(block_sizes=[8]))
    run = execute_thread_program(source, args)
    expected = torch.zeros([16, 16, 4])
    for row in range(16):
        tile = row // 2
        column = tile * 2 if scalar == "begin" else tile
        expected[idx[row], column, :] = src[row, 0]
    torch.testing.assert_close(run.result, expected, rtol=0, atol=0)


# ---- facts ------------------------------------------------------------------


@helion.kernel(**_SIMT)
def _row_sum_of_a_tile(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = x[tile_m, tile_n] + y[tile_m, :].sum(-1)[:, None]
    return out


@helion.kernel(**_SIMT)
def _row_sum_at_tile_begin(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = x[tile_m, tile_n] + y[tile_m.begin, :].sum()
    return out


@helion.kernel(**_SIMT)
def _row_sum_at_an_integer(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = x[tile_m, tile_n] + y[3, :].sum()
    return out


def _bind_simt(kernel: Kernel[torch.Tensor], *args: torch.Tensor) -> BoundKernel:
    with cpu_target(), mock_cuda_unavailable():
        return cpu_bind(kernel, args)


@pytest.mark.parametrize(
    ("kernel", "shared"),
    [
        (_row_sum_of_a_tile, True),
        (_row_sum_at_tile_begin, False),
        (_row_sum_at_an_integer, False),
    ],
)
def test_a_scalar_index_spans_no_block_of_the_loaded_row(
    kernel: Kernel[torch.Tensor], shared: bool
) -> None:
    """``y[tile_m.begin, :]`` is one row: the reduced row meets the row tile
    in no value, as with ``y[3, :]``, and unlike ``y[tile_m, :]``."""
    bound = _bind_simt(kernel, torch.empty(16, 256), torch.empty(16, 32))
    env = bound.env
    with env, bound.host_function:
        reductions = [info.block_id for info in env.block_sizes if info.reduction]
        assert reductions
        assert [_cute_blocks_share_a_value(env, 0, block) for block in reductions] == [
            shared
        ] * len(reductions)


@helion.kernel(**_SIMT)
def _column_store_behind_a_scalar(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    first = torch.empty([x.size(1), x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = x[tile_m, tile_n] * 2
        first[tile_n, tile_m.begin] = x[tile_m.begin, tile_n]
    return out


@helion.kernel(**_SIMT)
def _column_store_behind_an_integer(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    first = torch.empty([x.size(1), x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = x[tile_m, tile_n] * 2
        first[tile_n, 0] = x[0, tile_n]
    return out


@helion.kernel(**_SIMT)
def _transposed_store_ahead_of_a_scalar(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([*x.shape, x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n, tile_m.begin] = y[tile_n, tile_m]
    return out


@helion.kernel(**_SIMT)
def _transposed_store_ahead_of_an_integer(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([*x.shape, x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n, 0] = y[tile_n, tile_m]
    return out


@pytest.mark.parametrize(
    ("kernel", "rebinds"),
    [
        (_column_store_behind_a_scalar, False),
        (_column_store_behind_an_integer, False),
        (_transposed_store_ahead_of_a_scalar, True),
        (_transposed_store_ahead_of_an_integer, True),
    ],
)
def test_a_scalar_index_is_no_dim_a_stored_value_meets(
    kernel: Kernel[torch.Tensor], rebinds: bool
) -> None:
    """Whether a store binds a dim of its value to another block is read
    from the dims the subscript keeps: a scalar of a block keeps none, as an
    integer keeps none.  Counted as a dim, it shifted the value against the
    subscript: a re-binding was reported for a column store behind a scalar,
    and none for a transposed store ahead of one."""
    bound = _bind_simt(kernel, torch.empty(64, 64), torch.empty(64, 64))
    with bound.env, bound.host_function:
        graphs = bound.host_function.device_ir.graphs
        assert kernel_may_rebind_block_ids(graphs) == rebinds


# ---- exact tile subscripts of a matmul --------------------------------------

_MMA = {
    "backend": "cute",
    "static_shapes": True,
    "ignore_warnings": [helion.exc.FastMathUnused],
}


@helion.kernel(**_MMA)
def _led_matmul_unit_batch(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, lead: hl.constexpr
) -> torch.Tensor:
    batches, m, k = a.shape
    n = b.size(2)
    for tile_b, tile_m, tile_n in hl.tile([batches, m, n], block_size=[1, None, None]):
        batch = tile_b.id if lead == "id" else tile_b.begin
        row = tile_b.end if lead == "end store" else batch
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[batch, tile_m, tile_k], b[batch, tile_k, tile_n])
        out[row, tile_m, tile_n] = acc
    return out


@helion.kernel(**_MMA)
def _led_matmul_free_batch(
    a: torch.Tensor, b: torch.Tensor, lead: hl.constexpr
) -> torch.Tensor:
    batches, m, k = a.shape
    n = b.size(2)
    out = torch.zeros((batches, m, n), dtype=a.dtype, device=a.device)
    for tile_b, tile_m, tile_n in hl.tile([batches, m, n]):
        batch = tile_b.id if lead == "id" else tile_b.begin
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[batch, tile_m, tile_k], b[batch, tile_k, tile_n])
        out[batch, tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(**_MMA)
def _matmul_of_one_row_per_tile(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    batches, m, k = a.shape
    n = b.size(2)
    for tile_b, tile_m, tile_n in hl.tile([batches, m, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_b, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, a[tile_b, tile_m.begin, tile_k], b[tile_b.begin, tile_k, tile_n]
            )
        out[tile_b, tile_m.begin, tile_n] = acc
    return out


@helion.kernel(**_MMA)
def _led_matmul_grid_batch(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, step: hl.constexpr
) -> torch.Tensor:
    batches, m, k = a.shape
    n = b.size(2)
    for batch in hl.grid(0, batches, step):
        for tile_m, tile_n in hl.tile([m, n]):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(
                    acc, a[batch, tile_m, tile_k], b[batch, tile_k, tile_n]
                )
            out[batch, tile_m, tile_n] = acc
    return out


def _tcgen05_target():
    return cpu_render_target(
        mma_support=tcgen05_mma_support(),
        forbid_native=False,
        fake_device_sm_count=148,
        reduction_smem_budget_bytes=232448,
    )


def _operands(batches: int = 4, m: int = 256, k: int = 128, n: int = 256):
    return (
        torch.empty((batches, m, k), dtype=torch.bfloat16),
        torch.empty((batches, k, n), dtype=torch.bfloat16),
    )


@pytest.mark.parametrize("lead", ["begin", "id"])
def test_scalar_lead_of_a_unit_batch_tile_is_the_tile(lead: str) -> None:
    """``tile.begin`` and ``tile.id`` of a tile of one element are that
    element, which the tile's own index addresses: the tensor-core matmul
    keeps the kernel."""
    args = (*_operands(), torch.empty((4, 256, 256)), lead)
    with _tcgen05_target():
        _led_matmul_unit_batch.reset()
        bound = _led_matmul_unit_batch.bind(args)
        assert bound.config_spec.tcgen05.search_enabled
        code = bound.to_code(bound.config_spec.default_config())
    assert "cute.gemm(" in code
    # The A tile of the default config holds one batch.
    assert re.search(r"cute\.local_tile\(tma_tensor_a, \(\d+, 64, 1\)", code)


@pytest.mark.parametrize("step", [1, 2])
def test_grid_index_lead_is_the_one_element_of_its_block(step: int) -> None:
    """An ``hl.grid`` index is the only element its iteration addresses,
    whatever the grid's step: the operands it leads are exact tiles of the
    batch, M and K blocks."""
    args = (*_operands(), torch.empty((4, 256, 256)), step)
    with _tcgen05_target():
        _led_matmul_grid_batch.reset()
        bound = _led_matmul_grid_batch.bind(args)
        host = bound.host_function
        with bound.env, host:
            candidates = [
                analyze_cute_mma_node(node, device_ir=host.device_ir)
                for info in host.device_ir.graphs
                for node in info.graph.nodes
                if node.target is torch.ops.aten.addmm.default
            ]
    (candidate,) = candidates
    assert candidate is not None
    assert candidate.operands.lhs.block_ids == (0, 1, 3)
    assert candidate.operands.rhs.block_ids == (0, 3, 2)


@pytest.mark.parametrize("lead", ["begin", "id"])
def test_scalar_lead_of_a_free_batch_tile_keeps_the_generic_lowering(
    lead: str,
) -> None:
    """A scalar of a tile that a config can make larger than one element is
    one element of several.  The tensor-core lowerings take a batch tile of
    one element alone: the default config (a batch block of 4) renders the
    generic lowering, which addresses the batch by the scalar's own value."""
    args = (*_operands(), lead)
    with _tcgen05_target():
        _led_matmul_free_batch.reset()
        bound = _led_matmul_free_batch.bind(args)
        code = bound.to_code(bound.config_spec.default_config())
    assert "cute.gemm(" not in code
    scalar = "tile_offset_0 // _BLOCK_SIZE_0" if lead == "id" else "tile_offset_0"
    assert re.search(
        rf"\ba\.iterator(\.toint\(\))? \+ cutlass\.Int(32|64)\({re.escape(scalar)}\) \* ",
        code,
    )


def test_scalar_row_of_a_free_tile_is_no_exact_tile() -> None:
    """``a[tile_b, tile_m.begin, tile_k]`` reads one row per M tile.  Taken
    for the tile, the tensor-core matmul computed and stored the whole M
    tile."""
    args = (
        torch.empty((64, 64, 64), dtype=torch.bfloat16),
        torch.empty((64, 64, 64), dtype=torch.bfloat16),
        torch.empty((64, 64, 64)),
    )
    with _tcgen05_target():
        _matmul_of_one_row_per_tile.reset()
        bound = _matmul_of_one_row_per_tile.bind(args)
        assert not bound.config_spec.tcgen05.search_enabled
        code = bound.to_code(bound.config_spec.default_config())
    assert "cute.gemm(" not in code


@helion.kernel(**_MMA)
def _gain_load_matmul(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    scale: torch.Tensor,
    residual: torch.Tensor,
    gain: torch.Tensor,
    form: hl.constexpr,
) -> torch.Tensor:
    batches, m, k = lhs.shape
    n = rhs.shape[2]
    out = torch.empty_like(residual)
    for bi, mi, ni in hl.tile([batches, m, n], block_size=[1, None, None]):
        acc = hl.zeros([bi, mi, ni], dtype=torch.float32)
        for ki in hl.tile(k):
            acc = torch.baddbmm(acc, lhs[bi, mi, ki], rhs[bi, ki, ni])
        address = (bi.index[:, None, None] * m + mi.index[None, :, None]) * 8 + (
            ni.index // (n // 8)
        )[None, None, :]
        if form == "tile":
            row = gain[bi, ni][:, None, :]
        elif form == "int":
            row = gain[1, ni][None, None, :]
        else:
            row = gain[bi.begin, ni][None, None, :]
        out[bi, mi, ni] = (
            acc * torch.exp(scale[address]) + residual[bi, mi, ni].float() * row.float()
        ).to(residual.dtype)
    return out


# One case per kind of subscript entry beside the column tile: the batch
# tile and an integer, which the epilogue addresses, and a scalar of a block
# ahead of the value's only dim, which it declines.  A scalar behind that
# dim ends the bind (KNOWN_GAPS.md, cute-batch-tile-scalars-refused).
@pytest.mark.parametrize(
    ("form", "gain_shape", "fused"),
    [
        ("tile", (2, 64), True),
        ("int", (3, 64), True),
        ("begin first", (2, 64), False),
    ],
)
def test_fragment_epilogue_host_load_scalar_index(
    form: str, gain_shape: tuple[int, int], fused: bool
) -> None:
    """A host load of the epilogue with a scalar SymInt index selects one
    element along that dim and adds no dim to the value: the fragment
    epilogue, which addresses a tile by its begin plus a coordinate of the
    value, leaves such a load to the generic lowering."""
    batches, m, k, n = 2, 256, 64, 64
    args = (
        torch.empty((batches, m, k), dtype=torch.bfloat16),
        torch.empty((batches, k, n), dtype=torch.bfloat16),
        torch.empty((batches * m * 8,), dtype=torch.float32),
        torch.empty((batches, m, n), dtype=torch.bfloat16),
        torch.empty(gain_shape, dtype=torch.bfloat16),
        form,
    )
    with _tcgen05_target():
        _gain_load_matmul.reset()
        bound = _gain_load_matmul.bind(args)
        assert bound.config_spec.tcgen05.search_enabled == fused
        code = bound.to_code(bound.config_spec.default_config())
    assert ("cute.gemm(" in code) == fused
    assert ("tcgen05_epi_load" in code) == fused


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _block_scaled_dot(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    out: torch.Tensor,
    scale_row: hl.constexpr,
) -> torch.Tensor:
    m, groups, _ = a.shape
    n = b.size(2)
    for row, col in hl.tile([m, n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        for group in hl.tile(groups):
            if scale_row == "tile":
                left_scale = sa[row, group].to(torch.float32)
            else:
                left_scale = sa[group.id, row, group].to(torch.float32)
            right_scale = sb[group, col].to(torch.float32)
            for byte in hl.static_range(8):
                a0, a1 = hl.float4_e2m1fn_x2_to_float32(a[row, group, byte])
                b0, b1 = hl.float4_e2m1fn_x2_to_float32(b[group, byte, col])
                acc = acc + (
                    (
                        a0.unsqueeze(2) * b0.unsqueeze(0)
                        + a1.unsqueeze(2) * b1.unsqueeze(0)
                    )
                    * left_scale.unsqueeze(2)
                    * right_scale.unsqueeze(0)
                ).sum(1)
        out[row, col] = acc
    return out


@pytest.mark.parametrize(
    ("scale_row", "scale_shape", "native"),
    [("tile", (73, 5), True), ("id", (5, 73, 5), False)],
)
def test_block_scaled_scale_address_takes_tiles_only(
    scale_row: str, scale_shape: tuple[int, ...], native: bool
) -> None:
    """The native block-scaled plan addresses a scale by the coordinates of
    its row and group tiles.  A scalar of one of those blocks is one element
    for the whole tile and has no coordinate: with ``sa[group.id, row,
    group]`` the kernel has no native plan."""
    args = (
        torch.empty((73, 5, 8), dtype=torch.float4_e2m1fn_x2),
        torch.empty((5, 8, 41), dtype=torch.float4_e2m1fn_x2),
        torch.empty(scale_shape, dtype=torch.float8_e4m3fn),
        torch.empty((5, 41), dtype=torch.float8_e4m3fn),
        torch.empty((73, 41), dtype=torch.bfloat16),
        scale_row,
    )
    with cpu_target():
        bound = _block_scaled_dot._bind_isolated(args)
    assert bound.config_spec.cute_scaled_mma_available == native


class _ZeroStoreAtTileBegin(ast.NodeTransformer):
    """``result[batch_id, 0, value_head, tile_value] = 0.0`` with the value
    tile's begin for the tile: one row of the tile."""

    def __init__(self) -> None:
        self.rewrites = 0

    def visit_Assign(self, node: ast.Assign) -> ast.Assign:
        target = node.targets[0]
        if (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id == "result"
            and isinstance(node.value, ast.Constant)
            and node.value.value == 0.0
        ):
            assert isinstance(target.slice, ast.Tuple)
            target.slice.elts[-1] = ast.Attribute(
                value=target.slice.elts[-1], attr="begin", ctx=ast.Load()
            )
            self.rewrites += 1
        return node


def test_rank1_zero_store_at_a_scalar_leaves_the_plan() -> None:
    """The single-token rank-1 plan zeroes the whole value tile of an
    inactive slot.  A store through a scalar of the value tile zeroes one
    row of it: taken for the tile by its block, it rendered the plan's
    whole-tile zero."""
    transform = _ZeroStoreAtTileBegin()
    zeroing_one_row = transform_kernel(
        fast_single_rank1,
        transform,
        name="_rank1_body_zeroing_one_row",
        filename="<rank1 zero store at tile begin>",
        namespace=fast_single_rank1.fn.__globals__,
        static_shapes=False,
        fast_math=True,
    )
    assert transform.rewrites == 1
    with (
        fixed_rank1_cpu_target(),
        patch("helion.language.loops.use_tileir_tunables", return_value=False),
        patch("helion._compat._is_hip", return_value=False),
    ):
        inputs = single_rank1_inputs(128, torch.int32, 1, 12, None)
        packed, one_row = (
            kernel._bind_isolated((*inputs, 1.0e-6, True, 1, False)).to_code(
                single_rank1_config(16, 8)
            )
            for kernel in (fast_single_rank1, zeroing_one_row)
        )
    assert "rank1_state_offset" in packed
    assert "rank1_state_offset" not in one_row
    assert (
        "cutlass.Int32(tile_offset_0) * cutlass.Int32(result.layout.stride[3]))"
        ".store(cutlass.BFloat16(0.0))"
    ) in one_row
