"""CPU codegen of GEMMs whose M or N extent is one (decode GEMVs and bmms).

The single row or column takes the zero-filled tcgen05 tile a short M or a
small N runs, its block overshooting the extent of one
(``BlockSizeSpec.pads_unit_extent``), and a lowering other than tcgen05's
renders that block over the extent of one as it renders it over two rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.tcgen05_constants import RAGGED_BATCHED_MIN_BLOCK_N
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import batched_gemm
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm_into
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@pytest.fixture(autouse=True)
def _gb300_codegen() -> Iterator[None]:
    with gb300_target(), forbid_cuda_work():
        yield


def _bf16(*shape: int) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.bfloat16)


def _bind(form: str) -> BoundKernel:
    """The four decode forms: a 1x4096x4096 GEMV with a K-major weight as
    written (``gemv``) and transposed (``gemv_t``, out.T = b.T @ a.T: the
    row is the N side), and a 2048 x 1x128x4096 bmm with an N-major b as
    written (``bmm``) and transposed per matrix (``bmm_t``)."""
    if form.startswith("gemv"):
        a = _bf16(1, 4096)
        b = _bf16(4096, 4096).T
        out = _bf16(1, 4096)
        args = (a, b, out) if form == "gemv" else (b.T, a.T, out.T)
        return plain_mm_into._bind_isolated(args)
    a = _bf16(2048, 1, 4096)
    b = _bf16(2048, 4096, 128)
    args = (a, b) if form == "bmm" else (b.mT, a.mT)
    kernel = helion.kernel(batched_gemm, backend="cute", static_shapes=True)
    return kernel._bind_isolated(args)


@pytest.mark.parametrize(
    ("form", "axis", "tile"),
    [
        # A single row is one zero-filled 64-row tile, as two to 63 rows are; a
        # batched one has the 128 rows that a persistent CTA takes.
        ("gemv", 0, 64),
        ("bmm", 1, 128),
        # A single column is one zero-filled 8-column tile, as two to four
        # columns of a 16-bit memory-bound GEMM are; a batched one is the
        # narrowest tile the ragged batched pipeline lowers.
        ("gemv_t", 1, 8),
        ("bmm_t", 2, RAGGED_BATCHED_MIN_BLOCK_N),
    ],
)
def test_a_unit_extent_takes_the_zero_filled_tcgen05_tile(
    form: str, axis: int, tile: int
) -> None:
    bound = _bind(form)
    spec = bound.config_spec
    assert spec.tcgen05.search_enabled
    unit_block = spec.block_sizes[axis]
    assert unit_block.size_hint == 1
    assert unit_block.pads_unit_extent
    # (The 128 rows of a persistent CTA are a seed of the search, whose range ends at 64.)
    assert unit_block.max_size >= tile or tile in {
        seed["block_sizes"][axis] for seed in spec.compiler_seed_configs
    }
    config = spec.default_config()
    if form == "gemv":
        # The register-MMA family is offered for this one row, and its tile
        # (one partial 16-row tile) is the promoted default
        # (``CuteTcgen05DefaultTileHeuristic._single_row_default``); the
        # zero-filled tile is the spec's own default.
        assert config.config["cute_matmul_family"] == "warp_mma"
        assert config.config["block_sizes"][axis] == 16
        config = spec.flat_config(lambda fragment: fragment.default())
    assert config.config["block_sizes"][axis] == tile
    code = bound.to_code(config)
    # The tcgen05 MMA, both operands through TMA.
    assert "make_trivial_tiled_mma" in code
    assert "tma_atom_a" in code and "tma_atom_b" in code


def test_a_unit_extent_fallback_renders_the_two_row_kernel() -> None:
    """The search takes a single row's block to the 64-row tile. A config
    whose tile the tcgen05 pipeline declines (a 16-column N tile of a
    batched GEMM, under ``RAGGED_BATCHED_MIN_BLOCK_N``) runs the SIMT
    lowering over that block, which renders the kernel of two rows: the
    tile's index, masked past the extent, addresses the unit dim of ``a``
    and ``out``. A literal 0 there left the accumulation invariant over the
    block's lane loop, and the lane placement refused it ("acc_1 =
    dot_acc_base + dot_acc depends on its own result and would repeat once
    per lane_1")."""
    config = helion.Config(block_sizes=[1, 64, 16, 16])
    codes = {}
    for m in (1, 2):
        kernel = helion.kernel(batched_gemm, backend="cute", static_shapes=True)
        bound = kernel._bind_isolated((_bf16(64, m, 512), _bf16(64, 512, 128)))
        codes[m] = bound.to_code(config)
    assert "make_trivial_tiled_mma" not in codes[1]
    assert "mask_1 = indices_1 < 1" in codes[1]
    assert "cutlass.Int32(indices_1) * cutlass.Int32(a.layout.stride[1])" in codes[1]
    two_rows = codes[2].replace("indices_1 < 2", "indices_1 < 1")
    assert codes[1] == two_rows.replace("(2 + _BLOCK_SIZE_1", "(1 + _BLOCK_SIZE_1")


@helion.kernel(backend="cute", static_shapes=True)
def _offset_tile(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(y)
    for tile in hl.tile(1, 2, block_size=4):
        out[tile] = y[tile] + x[tile]
    return out


def test_an_unpadded_tile_over_a_unit_extent_broadcasts_it() -> None:
    """A tile over an extent of one that no lowering pads (a fixed block from
    1, ``hl.tile(1, 2, block_size=4)``) reads a one-element ``x`` at its
    literal 0, the singleton broadcast, where its index (from 1) would read
    past it."""
    bound = _offset_tile._bind_isolated(
        (torch.empty(1, dtype=torch.float32), torch.empty(2, dtype=torch.float32))
    )
    code = bound.to_code(bound.config_spec.default_config())
    assert "(x.iterator + cutlass.Int32(0) * cutlass.Int32(x.layout.stride[0]))" in code


@helion.kernel(backend="cute", static_shapes=True)
def _batched_into_n8(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    batch, m, k = a.size()
    for tile_b, tile_m, tile_n in hl.tile(
        [batch, m, b.size(2)], block_size=[1, None, 8]
    ):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _batched_into_n16(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    batch, m, k = a.size()
    for tile_b, tile_m, tile_n in hl.tile(
        [batch, m, b.size(2)], block_size=[1, None, 16]
    ):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _batched_into_n32(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    batch, m, k = a.size()
    for tile_b, tile_m, tile_n in hl.tile(
        [batch, m, b.size(2)], block_size=[1, None, 32]
    ):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_row_block_of_one(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[1, 64]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def test_a_single_column_keeps_its_scalar_lowering_off_the_padded_tile() -> None:
    """A single row or column runs the zero-filled tile only where its block
    may take that tile (a row block fixed at 1 may not; a batched N block
    fixed at 8 may not, ones fixed at 16 and 32 do) and a single column's B
    passes the TensorMap proof of every axis (a contiguous column x.view(-1, 1)
    has two unit strides; strides (1, 3) are 6 bytes)."""
    bound = _mm_row_block_of_one._bind_isolated((_bf16(1, 4096), _bf16(4096, 4096)))
    assert not bound.config_spec.tcgen05.search_enabled
    for column in (
        _bf16(4096).view(-1, 1),
        torch.empty_strided((4096, 1), (1, 3), dtype=torch.bfloat16),
    ):
        bound = plain_mm_into._bind_isolated(
            (_bf16(4096, 4096), column, _bf16(4096, 1))
        )
        assert not bound.config_spec.tcgen05.search_enabled
    kernel = helion.kernel(batched_gemm, backend="cute", static_shapes=True)
    bound = kernel._bind_isolated((_bf16(64, 128, 512), _bf16(64, 512).unsqueeze(-1)))
    assert not bound.config_spec.tcgen05.search_enabled
    args = (_bf16(64, 128, 512), _bf16(64, 1, 512).mT, _bf16(64, 128, 1))
    bound = _batched_into_n8._bind_isolated(args)
    assert not bound.config_spec.tcgen05.search_enabled
    for batched_kernel in (_batched_into_n16, _batched_into_n32):
        bound = batched_kernel._bind_isolated(args)
        assert bound.config_spec.tcgen05.search_enabled
        code = bound.to_code(bound.config_spec.default_config())
        assert "make_trivial_tiled_mma" in code
