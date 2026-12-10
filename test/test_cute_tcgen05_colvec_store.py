"""CPU codegen of the tcgen05 epilogue operands whose layout depends on how
many output rows an epilogue thread holds. A per-row (column-vector)
operand, ``b_col[tile_m, tile_n]`` with ``b_col = b.unsqueeze(1).expand(m,
n)``, is read as one scalar per subtile where each thread holds one row, and
per element where its fragment spans several rows (a 64-row tile, or an
M-major 16-bit store, whose TMEM load atom gives a thread four rows); there
the hoisted fragment of an exact-shape operand is also re-laid out onto the
accumulator carrier. The GPU side is ``test_cute_backend``'s colvec
row-dependent and hoisted-residual tests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import cpu_codegen_target
from helion._testing.cute_dense_tcgen05 import matmul_colvec_transposed
from helion._testing.cute_dense_tcgen05 import matmul_residual_transposed
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_PAIR = {
    "block_sizes": [256, 256, 64],
    "tcgen05_cluster_m": 2,
    "pid_type": "persistent_blocked",
}
_ONE_CTA = {
    "block_sizes": [128, 128, 64],
    "tcgen05_cluster_m": 1,
    "pid_type": "persistent_blocked",
}
# The whole-fragment hoist of an exact-shape operand, and the knobs it needs.
_HOIST = {
    "tcgen05_ab_stages": 3,
    "tcgen05_aux_fragment_hoist": True,
    "tcgen05_aux_load_placement": "pre_acc_wait",
    "tcgen05_aux_load_mode": "simt",
}
# The scalar read of the operand's subtile (``tTR_gAux[(0, 0, 0, subtile)]``).
_SCALAR = "[0, 0, 0, cutlass.Int32(_tcgen05_subtile)]"


def configured(bound: BoundKernel, overrides: dict[str, object]) -> helion.Config:
    """``bound``'s default config with an explicit tile and schedule, which
    replace the default's persistence model and CTA group."""
    config = {
        key: value
        for key, value in bound.config_spec.default_config().config.items()
        if key
        not in ("tcgen05_persistence_model", "tcgen05_cta_group", "tcgen05_ab_stages")
    }
    return helion.Config.from_dict({**config, **overrides})


@pytest.fixture(autouse=True)
def _cpu_codegen() -> Iterator[None]:
    with cpu_codegen_target(), forbid_cuda_work():
        yield


@helion.kernel(backend="cute", static_shapes=True)
def mm_colvec(x: torch.Tensor, w: torch.Tensor, b_col: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + b_col[tile_m, tile_n].to(torch.float32)).to(
            out.dtype
        )
    return out


@helion.kernel(backend="cute", static_shapes=True)
def mm_colvec_transposed_f32(
    x: torch.Tensor, wt: torch.Tensor, b_col: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    out_t = out.t()
    w = wt.t()
    x_t = x.t()
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, w[tile_n, tile_k], x_t[tile_k, tile_m])
        out_t[tile_n, tile_m] = acc + b_col[tile_n, tile_m].to(torch.float32)
    return out


def _transposed_code(kernel: helion.Kernel, config: dict[str, object]) -> str:
    m, n, k = 1024, 1024, 512
    x = torch.randn(m, k, dtype=torch.bfloat16)
    wt = torch.randn(n, k, dtype=torch.bfloat16).t()
    b_col = torch.randn(n, dtype=torch.bfloat16).unsqueeze(1).expand(n, m)
    bound = kernel.bind((x, wt, b_col))
    return bound.to_code(configured(bound, config))


def _store_desc(dtype: str) -> str:
    # (the store's own TMEM copy is built from these, ``kernel_desc``)
    return f"'c_layout': cutlass.utils.layout.LayoutEnum.COL_MAJOR, 'c_dtype': {dtype}"


def test_a_row_major_store_reads_the_row_value_once() -> None:
    """Each epilogue thread holds one output row: one scalar per subtile."""
    m, n, k = 1024, 1024, 512
    x = torch.randn(m, k, dtype=torch.bfloat16)
    w = torch.randn(k, n, dtype=torch.bfloat16)
    b_col = torch.randn(m, dtype=torch.bfloat16).unsqueeze(1).expand(m, n)
    bound = mm_colvec.bind((x, w, b_col))
    code = bound.to_code(configured(bound, _PAIR))
    assert _SCALAR in code


@pytest.mark.parametrize("tile", ["pair", "one_cta"])
def test_an_m_major_16_bit_store_reads_the_operand_per_element(tile: str) -> None:
    """The transposed product stores ``out.t()``, M-major in the kernel's
    frame; its 16-bit D loads TMEM with the 16-row atom, four rows per
    thread, on the CTA pair and on one CTA alike: the operand is read per
    element."""
    code = _transposed_code(
        matmul_colvec_transposed, _PAIR if tile == "pair" else _ONE_CTA
    )
    assert _store_desc("cutlass.BFloat16") in code
    assert _SCALAR not in code


def test_an_m_major_fp32_store_keeps_the_scalar() -> None:
    """An FP32 D loads TMEM with the one-row ``32x32b`` atom, M-major or not,
    so the scalar read stays."""
    code = _transposed_code(mm_colvec_transposed_f32, _PAIR)
    assert _store_desc("cutlass.Float32") in code
    assert _SCALAR in code


@pytest.mark.parametrize("tile", ["pair", "one_cta"])
def test_a_hoisted_residual_under_an_m_major_store_is_relaid_out(tile: str) -> None:
    """The hoisted exact-shape fragment of an M-major 16-bit store spans four
    rows per thread, so its subtile slice is copied onto the accumulator
    carrier's layout before the chain reads it; loaded as it is, its nested
    profile ``(8, (2, 2, 2))`` failed to combine with the carrier."""
    m, n, k = 1024, 1024, 512
    x = torch.randn(m, k, dtype=torch.bfloat16)
    wt = torch.randn(n, k, dtype=torch.bfloat16).t()
    res = torch.randn(m, n, dtype=torch.bfloat16)
    bound = matmul_residual_transposed.bind((x, wt, res))
    base = {**_PAIR, "block_sizes": [256, 128, 64]} if tile == "pair" else _ONE_CTA
    code = bound.to_code(configured(bound, {**base, **_HOIST}))
    assert "tcgen05_aux_rmem_full_0" in code
    assert (
        "tcgen05_aux_rmem_0 = cute.make_rmem_tensor("
        "cute.make_layout(tcgen05_tRS_rAcc.shape), cutlass.BFloat16)"
    ) in code
