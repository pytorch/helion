"""A plain GEMM whose stored value is scaled by one entry at a tile's scalar.

``out[tile_m, tile_n] = (acc * scale[tile_m.begin]).to(out.dtype)`` over a
plain contraction is a candidate of the tcgen05 search, and the code
generation that its default config selects refuses the store
(KNOWN_GAPS.md, cute-gemm-scaled-by-a-tile-scalar-default-refused).  So is a
plain GEMM that stores its value into one plane of an output of rank 3,
``out[0, tile_m, tile_n]`` or ``out[tile_m.end, tile_m, tile_n]``, the
entry's second kernel.  This module holds the candidates, the refusals and
a config that compiles for each, bound and rendered on a CPU; nothing is
run.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
import torch

import helion
from helion._compiler.cute import cute_mma
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_codegen import tcgen05_mma_support
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

pytestmark = pytest.mark.cpu_only

M, K, N = 512, 256, 512
_REFUSAL = "tcgen05 MMA path does not yet emit per-block-id indices and masks"
_PLANE_REFUSAL = "tcgen05 matmul store requires the exact zero-offset output tile axes"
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


def test_a_gemm_scaled_by_a_tile_scalar_is_refused_under_its_default_pin() -> None:
    """KNOWN_GAPS.md, cute-gemm-scaled-by-a-tile-scalar-default-refused.
    The kernel is a candidate of the tcgen05 search.  Its default config and
    the first seed of the search are refused where the store is generated
    (every seed is: the count is in the entry), so the kernel does not
    compile under its own default.  The default's block sizes under a flat
    ``pid_type`` render the generic lowering: a tile above the pipeline's
    one-CTA tile is not the pipeline's there."""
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
        assert spec.tcgen05.search_enabled
        default = spec.default_config()
        assert list(default.block_sizes) == [256, 256, 64]
        seeds = [
            seed for _flat, seed in ConfigGeneration(spec).seed_flat_config_pairs()
        ]
        for config in (default, seeds[0]):
            with pytest.raises(helion.exc.BackendUnsupported, match=_REFUSAL):
                bound.to_code(config)
        code = bound.to_code(helion.Config(block_sizes=[256, 256, 64], pid_type="flat"))
    assert "nvgpu.tcgen05" not in code and "cute.gemm(" not in code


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
def test_a_gemm_stored_into_one_plane_is_refused_under_its_default_pin(
    plane: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KNOWN_GAPS.md, cute-gemm-scaled-by-a-tile-scalar-default-refused, the
    second kernel.  The store's subscripts are not the contraction's tiles:
    the contraction has no store analysis, and the kernel is a candidate of
    the tcgen05 search all the same.  Its default config and the first seed
    of the search are refused where the store is generated (every seed is:
    the count is in the entry), so the kernel does not compile under its own
    default.  The default's block sizes under a flat ``pid_type`` render the
    generic lowering, which stores the plane that the source names."""
    require_cute_codegen()
    analyses: list[object] = []
    analyze = cute_mma._analyze_mma_output_stores

    def analyzed(*args: Any, **kwargs: Any) -> Any:
        analyses.append(analyze(*args, **kwargs))
        return analyses[-1]

    monkeypatch.setattr(cute_mma, "_analyze_mma_output_stores", analyzed)
    args = (
        torch.empty([256, 256], dtype=torch.bfloat16),
        torch.empty([256, 256], dtype=torch.bfloat16),
        torch.empty([257, 256, 256], dtype=torch.bfloat16),
        plane,
    )
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _a_plane_of_a_gemm._bind_isolated(args)
        spec = bound.config_spec
        assert spec.tcgen05.search_enabled
        assert analyses and all(analysis is None for analysis in analyses)
        default = spec.default_config()
        assert list(default.block_sizes) == [256, 256, 64]
        seeds = [
            seed for _flat, seed in ConfigGeneration(spec).seed_flat_config_pairs()
        ]
        for config in (default, seeds[0]):
            with pytest.raises(helion.exc.BackendUnsupported, match=_PLANE_REFUSAL):
                bound.to_code(config)
        code = bound.to_code(helion.Config(block_sizes=[256, 256, 64], pid_type="flat"))
    assert "nvgpu.tcgen05" not in code and "cute.gemm(" not in code
    assert len(re.findall(_STORED_AT % _PLANE[plane], code)) == 1
    assert code.count("out.iterator") == 1
