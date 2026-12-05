"""CPU codegen of the tcgen05 epilogue subtile of a 16-bit epilogue that reads
two or more auxiliary operands on the CTA pair: a bias row and a residual
take the (128, 32) subtile (at the default (128, 64) one ptxas spills), with
the epilogue-issued residual ring's stages and its TMA box at that subtile.
A residual alone keeps the default subtile. The GPU side is
``test_cute_backend``'s ``test_matmul_mma_tcgen05_bias_residual_takes_the_narrow_subtile``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing.cute_aux import rank_two_aux
from helion._testing.cute_aux import two_residual_aux
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import bias_residual_mm_into
from helion._testing.cute_dense_tcgen05 import cpu_codegen_target

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

_NARROW = "tcgen05_epi_tile = (cute.make_layout(128), cute.make_layout(32))"
_PAIR = {
    "block_sizes": [256, 256, 64],
    "tcgen05_cluster_m": 2,
    "pid_type": "persistent_blocked",
    "tcgen05_persistence_model": "static_persistent",
    "tcgen05_ab_stages": 5,
    "tcgen05_c_stages": 2,
}


@pytest.fixture(autouse=True)
def _cpu_codegen() -> Iterator[None]:
    with cpu_codegen_target(), forbid_cuda_work():
        yield


def _code(bound: BoundKernel, **changes: object) -> str:
    config = {
        key: value
        for key, value in bound.config_spec.default_config().config.items()
        if key not in ("tcgen05_persistence_model", "tcgen05_cta_group")
    }
    return bound.to_code(helion.Config.from_dict({**config, **_PAIR, **changes}))


def _args(m: int, n: int, k: int) -> tuple[torch.Tensor, ...]:
    a = torch.randn(m, k, dtype=torch.bfloat16)
    b = torch.randn(n, k, dtype=torch.bfloat16).t()
    return a, b, torch.randn(m, n, dtype=torch.bfloat16)


@pytest.mark.parametrize("aux_mode", ["epi_tma", "simt"])
def test_bias_and_residual_take_the_narrow_subtile(aux_mode: str) -> None:
    a, b, residual = _args(4096, 768, 512)
    bias = torch.randn(768, dtype=torch.bfloat16)
    bound = bias_residual_mm_into.bind(
        (a, b, bias, residual, torch.empty_like(residual))
    )
    code = _code(bound, tcgen05_aux_load_mode=aux_mode)
    assert _NARROW in code
    if aux_mode == "epi_tma":
        # the ring stages the subtile, and its TMA box matches the stage
        assert "make_smem_layout_epi(cutlass.BFloat16, " in code
        assert "'epi_tile': [128, 32]" in code


def test_a_residual_alone_keeps_the_default_subtile() -> None:
    a, b, residual = _args(4096, 768, 512)
    bound = rank_two_aux.bind((a, b, residual))
    code = _code(bound, tcgen05_aux_load_mode="epi_tma")
    assert _NARROW not in code
    assert "compute_epilogue_tile_shape((256, 256)" in code
    assert "'epi_tile'" not in code


def test_two_residuals_take_the_narrow_subtile_on_both_rings() -> None:
    # two epilogue-issued rings, each staging the (128, 32) subtile; the SMEM
    # model prices the rings at the default subtile, so four AB stages fit
    a, b, residual = _args(4096, 768, 512)
    bound = two_residual_aux.bind((a, b, residual, torch.empty_like(residual)))
    code = _code(bound, tcgen05_aux_load_mode="epi_tma", tcgen05_ab_stages=4)
    assert _NARROW in code
    assert code.count("'epi_tile': [128, 32]") == 2
