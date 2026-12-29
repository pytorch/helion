"""A plain GEMM whose stored value is scaled by one entry at a tile's scalar.

``out[tile_m, tile_n] = (acc * scale[tile_m.begin]).to(out.dtype)`` over a
plain contraction was a candidate of the tcgen05 search, whose code
generation refuses the store under every config of it.  So was a plain GEMM
that stores its value into one plane of an output of rank 3,
``out[0, tile_m, tile_n]`` or ``out[tile_m.end, tile_m, tile_n]``.  Both are
bound again without that search (``cute/handed_on_products.py``) and compile
by default.  This module binds and renders them on a CPU; nothing is run.
"""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._compiler.cute.handed_on_products import PRODUCTS_HANDED_ON
from helion._testing import cpu_render_target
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


def test_a_gemm_scaled_by_a_tile_scalar_compiles_by_default() -> None:
    require_cute_codegen()
    args = (
        torch.empty([M, K], dtype=torch.bfloat16),
        torch.empty([K, N], dtype=torch.bfloat16),
        torch.empty([M], dtype=torch.float32),
        torch.empty([M, N], dtype=torch.bfloat16),
    )
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _scaled_by_a_row_entry._bind_isolated(args)
        assert bound.env.bind_facts == {PRODUCTS_HANDED_ON}
        assert not bound.config_spec.tcgen05.search_enabled
        assert bound.to_code(bound.config_spec.default_config())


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
def test_a_gemm_stored_into_one_plane_compiles_by_default(plane: str) -> None:
    """The store is at the plane that the source names."""
    require_cute_codegen()
    args = (
        torch.empty([256, 256], dtype=torch.bfloat16),
        torch.empty([256, 256], dtype=torch.bfloat16),
        torch.empty([257, 256, 256], dtype=torch.bfloat16),
        plane,
    )
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _a_plane_of_a_gemm._bind_isolated(args)
        assert bound.env.bind_facts == {PRODUCTS_HANDED_ON}
        config = helion.Config(block_sizes=[256, 256, 64], num_threads=[8, 8, 1])
        assert bound.to_code(bound.config_spec.default_config())
        code = bound.to_code(bound.config_spec.normalized_config(config))
    assert "cute.gemm(" not in code
    assert len(re.findall(_STORED_AT % _PLANE[plane], code)) == 1
    assert code.count("out.iterator") == 1
