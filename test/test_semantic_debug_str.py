from __future__ import annotations

from typing import cast

import pytest
import sympy
import torch

import helion
from helion._testing import skipIfRefEager
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(autotune_effort="none", static_shapes=False)
def _dynamic_shared_dim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, n = a.shape
    out = torch.empty((m,), device=a.device, dtype=a.dtype)
    for tile_m in hl.tile(m):
        x = a[tile_m, :] + b[tile_m, :]
        out[tile_m] = x.sum(dim=1) + x.size(1) + n
    return out


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_device_ir_semantic_debug_str_applies_shape_renames() -> None:
    bound = cpu_bind(
        cast("helion.Kernel[object]", _dynamic_shared_dim),
        (torch.empty(8, 16), torch.empty(8, 16)),
    )
    assert bound.host_function is not None
    ir = bound.host_function.device_ir
    renames: dict[sympy.Basic, sympy.Basic] = {
        sym: sympy.Symbol("canonical_n")
        for sym, renamed in bound.env.debug_shape_renames.items()
        if str(renamed) in ("a_size1", "b_size1")
    }
    assert renames

    without_env = ir.semantic_debug_str()
    assert "a_size1" in without_env or "b_size1" in without_env

    with bound.env:
        assert ir.semantic_debug_str() == without_env
        with bound.env.use_debug_shape_renames(renames):
            renamed = ir.semantic_debug_str()

    assert renamed.count("'canonical_n'") == 2
    assert "a_size1" not in renamed
    assert "b_size1" not in renamed
