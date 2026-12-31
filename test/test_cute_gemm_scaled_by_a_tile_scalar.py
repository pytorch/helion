"""Defaults and seeds for GEMM stores outside the tcgen05 epilogue."""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_codegen import tcgen05_mma_support
import helion.language as hl

pytestmark = pytest.mark.cpu_only

M, K, N = 512, 256, 512
# The generic text's store, at the plane that the source names times the
# output's leading stride, in the index dtype: plane 0, or the end of the M
# tile clamped to the root's.
_INT = r"cutlass\.Int(?:32|64)"
_END = rf"{_INT}\(tile_offset_0 \+ _BLOCK_SIZE_0\)"
_PLANE = {
    "a number": rf"{_INT}\(0\)",
    "the end of the M tile": (
        rf"{_INT}\({_END} if {_END} < {_INT}\(256\) else {_INT}\(256\)\)"
    ),
}
_STORED_AT = r"\(out\.iterator \+ %s \* " + _INT + r"\(out\.layout\.stride\[0\]\) \+ "


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_by_a_row_entry(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``a @ w`` with each tile's value scaled by the table's entry at the
    begin of its M tile."""
    m, k = a.shape
    for tile_m, tile_n in hl.tile([m, w.shape[1]]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = (acc * scale[tile_m.begin]).to(out.dtype)
    return out


def test_a_gemm_scaled_by_a_tile_scalar_uses_lane_indices() -> None:
    require_cute_codegen()
    args = (
        torch.empty([M, K], dtype=torch.bfloat16),
        torch.empty([K, N], dtype=torch.bfloat16),
        torch.empty([M], dtype=torch.float32),
        torch.empty([M, N], dtype=torch.bfloat16),
    )
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _scaled_by_a_row_entry._bind_isolated(args)
        spec = bound.config_spec
        assert not spec.tcgen05.search_enabled
        for config in (spec.default_config(), spec.compiler_seed_configs[0]):
            code = bound.to_code(config)
            assert "scale.iterator" in code and "tile_offset_0" in code
            assert "out.iterator" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _a_plane_of_a_gemm(
    a: torch.Tensor, w: torch.Tensor, out: torch.Tensor, plane: str
) -> torch.Tensor:
    """``out[p] = a @ w``: a GEMM without a batch axis whose value is stored
    into one plane of an output of rank 3, plane 0 or the plane that the end
    of the M tile names."""
    m, k = a.shape
    for tile_m, tile_n in hl.tile([m, w.shape[1]]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], w[tile_k, tile_n])
        if plane == "a number":
            out[0, tile_m, tile_n] = acc.to(out.dtype)
        else:
            out[tile_m.end, tile_m, tile_n] = acc.to(out.dtype)
    return out


@pytest.mark.parametrize("plane", ["a number", "the end of the M tile"])
def test_a_gemm_stored_into_one_plane_keeps_the_plane(plane: str) -> None:
    require_cute_codegen()
    args = (
        torch.empty([256, 256], dtype=torch.bfloat16),
        torch.empty([256, 256], dtype=torch.bfloat16),
        torch.empty([257, 256, 256], dtype=torch.bfloat16),
        plane,
    )
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _a_plane_of_a_gemm._bind_isolated(args)
        spec = bound.config_spec
        assert not spec.tcgen05.search_enabled
        for config in (spec.default_config(), spec.compiler_seed_configs[0]):
            code = bound.to_code(config)
            assert len(re.findall(_STORED_AT % _PLANE[plane], code)) == 1
            assert code.count("out.iterator") == 1


@pytest.mark.parametrize("singleton", [False, True])
def test_strided_destination_keeps_the_direct_store(singleton: bool) -> None:
    """The store has no TMA major, but its indices are the GEMM tiles."""

    @helion.kernel(backend="cute", static_shapes=True)
    def mm(a: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        m, k = a.shape
        for tm, tn in hl.tile([m, w.shape[1]]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, a[tm, tk], w[tk, tn])
            if out.ndim == 3:
                out[tm, 0, tn] = acc.to(out.dtype)
            else:
                out[tm, tn] = acc.to(out.dtype)

    require_cute_codegen()
    args = (
        torch.empty([M, K], dtype=torch.bfloat16),
        torch.empty([K, N], dtype=torch.bfloat16),
        torch.empty([M, 1, 2 * N] if singleton else [M, 2 * N], dtype=torch.bfloat16)[
            ..., ::2
        ],
    )
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = mm._bind_isolated(args)
        spec = bound.config_spec
        assert spec.tcgen05.search_enabled
        for config in (spec.default_config(), spec.compiler_seed_configs[0]):
            code = bound.to_code(config, output_origin_lines=False)
            assert "nvgpu.tcgen05" in code and "cute.gemm(" in code


def test_one_unsupported_store_keeps_both_products_on_ordinary_stores() -> None:
    """The first product alone would take a tcgen05 default, which cannot
    store the second one."""

    @helion.kernel(backend="cute", static_shapes=True)
    def two_products(
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor,
        scale: torch.Tensor,
        out: torch.Tensor,
        scaled: torch.Tensor,
    ) -> None:
        for tm, tn in hl.tile([a.size(0), b.size(1)]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(a.size(1)):
                acc = torch.addmm(acc, a[tm, tk], b[tk, tn])
            out[tm, tn] = acc.to(out.dtype)
            other = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(c.size(1)):
                other = torch.addmm(other, c[tm, tk], d[tk, tn])
            scaled[tm, tn] = (other * scale[tm.begin]).to(scaled.dtype)

    require_cute_codegen()
    args = (
        torch.empty([M, K], dtype=torch.bfloat16),
        torch.empty([K, N], dtype=torch.bfloat16),
        torch.empty([M, K], dtype=torch.bfloat16),
        torch.empty([K, N], dtype=torch.bfloat16),
        torch.empty([M], dtype=torch.float32),
        torch.empty([M, N], dtype=torch.bfloat16),
        torch.empty([M, N], dtype=torch.bfloat16),
    )
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = two_products._bind_isolated(args)
        spec = bound.config_spec
        assert not spec.tcgen05.search_enabled
        code = bound.to_code(spec.default_config())
        assert "out.iterator" in code and "scaled.iterator" in code


def test_an_fp32_product_without_a_tcgen05_store_keeps_its_mma() -> None:
    """It runs as a universal MMA in the launch of a tcgen05 tile."""
    require_cute_codegen()
    args = (
        torch.empty([M, K], dtype=torch.float32),
        torch.empty([K, N], dtype=torch.float32),
        torch.empty([M], dtype=torch.float32),
        torch.empty([M, N], dtype=torch.float32),
    )
    support = default_cute_mma_support(tcgen05_tf32=True)
    with cpu_render_target(mma_support=support):
        bound = _scaled_by_a_row_entry._bind_isolated(args)
        assert not bound.config_spec.tcgen05.search_enabled
        code = bound.to_code(helion.Config(block_sizes=[64, 64, 32]))
    assert "MmaUniversalOp(" in code and "cute.gemm(" in code
    assert "block=(32, 8, 1)" in code


def test_transposed_strided_store_uses_reversed_tile_axes() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def mm(a: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        for tm, tn in hl.tile([a.size(0), w.size(1)]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(a.size(1)):
                acc = torch.addmm(acc, a[tm, tk], w[tk, tn])
            out[tn, tm] = acc.to(out.dtype).T

    require_cute_codegen()
    args = (
        torch.empty([M, K], dtype=torch.bfloat16),
        torch.empty([K, N], dtype=torch.bfloat16),
        torch.empty([N, 2 * M], dtype=torch.bfloat16)[:, ::2],
    )
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = mm._bind_isolated(args)
        spec = bound.config_spec
        assert not spec.tcgen05.search_enabled
        code = bound.to_code(spec.default_config())
    # out[tn, tm]: N's lane walks the rows of out, M's its columns.
    assert (
        "out.iterator + cutlass.Int32(indices_1) * cutlass.Int32(out.layout.stride[0])"
        " + cutlass.Int32(indices_0) * cutlass.Int32(out.layout.stride[1])"
    ) in code
