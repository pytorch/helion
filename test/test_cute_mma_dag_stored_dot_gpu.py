"""A 16-bit ``torch.mm`` / ``torch.bmm`` stored as it is by ``cute_mma_dag``.

The store writes the fp32 product to the 16-bit tensor and so rounds it once:
bit for bit what a pointwise reader that rounds it, ``.to(torch.float32)``,
writes.
"""

from __future__ import annotations

from typing import Callable

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfFn
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_mma_dag_stored import bmm_read
from helion._testing.cute_mma_dag_stored import bmm_stored
from helion._testing.cute_mma_dag_stored import mm_read
from helion._testing.cute_mma_dag_stored import mm_stored
from helion._testing.cute_mma_dag_stored import rope_pair_qk
from helion._testing.cute_mma_dag_stored import scale_qk_bmm
from helion._testing.cute_mma_dag_stored import seeded_carry_dot
from helion._testing.cute_sm120 import not_sm100
import helion.language as hl

pytestmark = skipUnlessBackends(["cute"])


def _kernel(fn: Callable[..., None]) -> helion.Kernel:
    # Autotuning off, as in helion.inductor's tests: the stored mm is then
    # cute_mma_dag's (an autotuned bind may offer other matmul owners).
    return helion.kernel(fn, backend="cute", static_shapes=True, autotune_effort="none")


def _run(
    fn: Callable[..., None],
    a: torch.Tensor,
    b: torch.Tensor,
    out_shape: tuple[int, ...],
    config: dict[str, object],
) -> torch.Tensor:
    # A fresh output of NaNs, so that a store that skips elements shows.
    out = torch.full(out_shape, float("nan"), device=DEVICE, dtype=torch.bfloat16)
    bound = _kernel(fn).bind((a, b, out))
    bound.set_config(helion.Config(**config))
    bound(a, b, out)
    return out


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((8, 0))
@pytest.mark.parametrize("batched", [False, True])
def test_a_stored_16_bit_matmul_is_the_rounded_product(batched: bool) -> None:
    torch.manual_seed(0)
    if batched:
        a = torch.randn(8, 128, 64, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(8, 64, 128, device=DEVICE, dtype=torch.bfloat16)
        out_shape = (8, 128, 128)
        stored, read = bmm_stored, bmm_read
    else:
        a = torch.randn(512, 64, device=DEVICE, dtype=torch.bfloat16)
        # A column-major b, as nn.Linear's weight.t() reaches a matmul.
        b = torch.randn(256, 64, device=DEVICE, dtype=torch.bfloat16).t()
        out_shape = (512, 256)
        stored, read = mm_stored, mm_read
    # One config for both, in cute_mma_dag="warp": the default on sm100 and
    # sm103, a seed elsewhere.
    out = torch.empty(out_shape, device=DEVICE, dtype=torch.bfloat16)
    spec = _kernel(stored).bind((a, b, out))
    spec = spec.config_spec
    assert spec.cute_mma_dag is not None
    default = spec.default_config()
    warp = next(
        c
        for c in (default, *spec.compiler_seed_configs)
        if c.config.get("cute_mma_dag") == "warp"
    )
    config = {**default.config, **warp.config}
    expected = _run(read, a, b, out_shape, config)
    torch.testing.assert_close(
        expected.float(), torch.matmul(a.float(), b.float()), atol=0.15, rtol=0.02
    )
    assert torch.equal(_run(stored, a, b, out_shape, config), expected)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((8, 0))
def test_tf32_operands_are_rounded() -> None:
    # Truncated positive operands are all too small, and so are their products: the
    # sums are 7e-4 off then, and 1e-5 with rounded operands.
    torch.manual_seed(0)
    a, b = torch.rand(128, 64, device=DEVICE), torch.rand(64, 128, device=DEVICE)
    out = torch.empty(128, 128, device=DEVICE)
    bound = _kernel(mm_stored).bind((a, b, out))
    config = {**bound.config_spec.default_config().config, "cute_mma_dag": "warp"}
    assert "mma_tf32(" in bound.to_code(helion.Config(**config))
    bound.set_config(helion.Config(**config))
    bound(a, b, out)
    exact = a.double() @ b.double()
    assert (out.double() - exact).norm() < 1e-4 * exact.norm()


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((8, 0))
def test_rounding_to_tf32_keeps_nan_and_infinity() -> None:
    # round_tf32 adds half a tf32 step, 0x1000, to finite words alone: 0x7FFFFFFF, the
    # NaN of the GPU's own arithmetic, would wrap around to a zero. The MMA drops the
    # low 13 bits of the sum, those of 0x7F7FFFFF + 0x1000 (an infinity), too.
    words = {
        0x3F800FFF: 1.0,
        0x3F801000: 1 + 2**-10,  # a tie goes away from zero
        0xBF801000: -1 - 2**-10,
        0x7F7FFFFF: float("inf"),
        0x7F800000: float("inf"),
        0xFF800000: float("-inf"),
        0x7FFFFFFF: float("nan"),
        0xFFFFFFFF: float("nan"),
    }
    a, b = torch.zeros(128, 64), torch.ones(64, 128, device=DEVICE)
    a[: len(words), 0] = torch.tensor(list(words)).int().view(torch.float32)
    a, out = a.to(DEVICE), torch.empty(128, 128, device=DEVICE)
    bound = _kernel(mm_stored).bind((a, b, out))
    config = dict(bound.config_spec.default_config().config)
    config.update(cute_mma_dag="warp", cute_mma_dag_loads="lane")
    bound.set_config(helion.Config(**config))
    bound(a, b, out)
    row = torch.tensor(list(words.values()), device=DEVICE)[:, None]
    result, expected = out[: len(words)], row.expand(-1, 128)
    torch.testing.assert_close(result, expected, rtol=0, atol=0, equal_nan=True)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((8, 0))
@pytest.mark.parametrize("m", [56, 49])
def test_one_cta_covers_a_small_ragged_matrix(m: int) -> None:
    # A 64 x 64 tile over each 56 x 56 matrix (N ragged, whole 16-byte
    # packets) and each 49 x 49 one (98-byte rows: element by element). 4100
    # matrices put the last matrix's last rows at the end of the tensors,
    # where a packet read past N would fault.
    torch.manual_seed(0)
    batch = 4100
    a = torch.randn(batch, m, 32, device=DEVICE, dtype=torch.bfloat16)
    b = torch.randn(batch, 32, m, device=DEVICE, dtype=torch.bfloat16)
    out = torch.empty((batch, m, m), device=DEVICE, dtype=torch.bfloat16)
    spec = _kernel(bmm_stored).bind((a, b, out)).config_spec
    assert spec.cute_mma_dag is not None
    config = {
        **spec.default_config().config,
        "block_sizes": [1, 64, 64],
        "cute_mma_dag": "warp",
        "cute_mma_dag_warps": 4,
    }
    stored = _run(bmm_stored, a, b, (batch, m, m), config)
    torch.testing.assert_close(
        stored.float(), torch.bmm(a.float(), b.float()), atol=0.15, rtol=0.02
    )
    assert torch.equal(stored, _run(bmm_read, a, b, (batch, m, m), config))


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((8, 0))
@pytest.mark.parametrize(("k", "a_contiguous"), [(49, "m"), (49, "k"), (8, "m")])
def test_a_k_row_that_is_no_power_of_two_runs_padded(k: int, a_contiguous: str) -> None:
    # Window attention's backward attn.mT @ grad over 7x7 windows: K = 49 on
    # a 64-wide row, the elements past 49 zero-filled; a column-major A (M
    # contiguous) and a row-major one, both 98-byte rows. K = 8, under one
    # 16-element MMA K step, runs on a 16-wide row. 4100 matrices put the
    # last matrix's rows at the tensors' ends, where a K row loaded past the
    # extent would read past them.
    torch.manual_seed(0)
    batch = 4100
    a = torch.randn(batch, 49, k, device=DEVICE, dtype=torch.bfloat16)
    if a_contiguous == "m":
        a = torch.randn(batch, k, 49, device=DEVICE, dtype=torch.bfloat16).mT
    b = torch.randn(batch, k, 32, device=DEVICE, dtype=torch.bfloat16)
    out = torch.empty((batch, 49, 32), device=DEVICE, dtype=torch.bfloat16)
    spec = _kernel(bmm_stored).bind((a, b, out)).config_spec
    assert spec.cute_mma_dag is not None
    config = {
        **spec.default_config().config,
        "block_sizes": [1, 64, 32],
        "cute_mma_dag": "warp",
        "cute_mma_dag_warps": 1,
    }
    stored = _run(bmm_stored, a, b, (batch, 49, 32), config)
    torch.testing.assert_close(
        stored.float(), torch.bmm(a.float(), b.float()), atol=0.15, rtol=0.02
    )
    assert torch.equal(stored, _run(bmm_read, a, b, (batch, 49, 32), config))


def _mm_over_n_tiles(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_m in hl.tile(a.size(0)):
        for tile_n in hl.tile(b.size(1)):
            out[tile_m, tile_n] = torch.mm(torch.exp(a[tile_m, :]), b[:, tile_n])


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((8, 0))
@pytest.mark.parametrize("k", [49, 80])
def test_a_padded_k_row_in_a_tile_loop(k: int) -> None:
    # K = 49 (98-byte rows of A: the synchronous pass) and K = 80 (whole
    # 16-byte packets) on their padded rows inside a loop over N tiles, on
    # the warp MMA; exp(0) = 1 past the extent takes the frontend's zero
    # fill.
    torch.manual_seed(0)
    a = torch.randn(1024, k, device=DEVICE, dtype=torch.bfloat16) * 0.1
    b = torch.randn(k, 512, device=DEVICE, dtype=torch.bfloat16)
    out = torch.full((1024, 512), float("nan"), device=DEVICE, dtype=torch.bfloat16)
    bound = helion.kernel(
        _mm_over_n_tiles,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.FastMathUnused],
    ).bind((a, b, out))
    spec = bound.config_spec
    assert spec.cute_mma_dag is not None
    bound.set_config(
        helion.Config(**{**spec.default_config().config, "cute_mma_dag": "warp"})
    )
    bound(a, b, out)
    torch.testing.assert_close(
        out.float(), torch.exp(a.float()) @ b.float(), atol=0.15, rtol=0.02
    )


def _rope_pair_ref(
    q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kt: torch.Tensor
) -> torch.Tensor:
    b, sq, h, d = q.size()
    half = d // 2
    q1 = q[..., :half].float()
    q2 = q[..., half:].float()
    c = cos[None, :, None, :].float()
    s = sin[None, :, None, :].float()
    o1 = (q1 * c - q2 * s).to(q.dtype)
    o2 = (q2 * c + q1 * s).to(q.dtype)
    qr = torch.cat([o1, o2], dim=-1).permute(0, 2, 1, 3).reshape(b * h, sq, d)
    return torch.bmm(qr, kt)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((8, 0))
def test_ragged_rope_qk_uses_warp_dag() -> None:
    torch.manual_seed(0)
    bf = torch.bfloat16
    qr = torch.randn(1, 200, 4, 64, device=DEVICE, dtype=bf) * 0.25
    # Column-major cos keeps this test on cute_mma_dag now that K-major
    # rope_pair_qk lowers through tcgen05 paired-K operand_prologue.
    cos_r = (torch.randn(32, 200, device=DEVICE, dtype=bf) * 0.5).t()
    sin_r = torch.randn(200, 32, device=DEVICE, dtype=bf) * 0.5
    kt_r = torch.randn(4, 64, 200, device=DEVICE, dtype=bf) * 0.25
    bk_r = helion.kernel(rope_pair_qk, backend="cute", static_shapes=True).bind(
        (qr, cos_r, sin_r, kt_r)
    )
    dc_r = bk_r.config_spec.default_config()
    if torch.cuda.get_device_capability()[0] == 10:
        assert dc_r.config.get("cute_mma_dag") == "warp"
    out_r = bk_r.compile_config(dc_r)(qr, cos_r, sin_r, kt_r)
    torch.testing.assert_close(
        out_r.float(),
        _rope_pair_ref(qr, cos_r, sin_r, kt_r).float(),
        atol=0.1,
        rtol=0.02,
    )


@skipIfNotCUDA()
@skipIfFn(not_sm100, reason="tcgen05 requires SM100")
def test_same_batch_derived_exchange_rope_qk_sm100() -> None:
    torch.manual_seed(0)
    bf = torch.bfloat16
    q = torch.randn(1, 256, 4, 128, device=DEVICE, dtype=bf) * 0.25
    # Column-major cos keeps this test on cute_mma_dag now that K-major
    # rope_pair_qk lowers through tcgen05 paired-K operand_prologue.
    cos = (torch.randn(64, 256, device=DEVICE, dtype=bf) * 0.5).t()
    sin = torch.randn(256, 64, device=DEVICE, dtype=bf) * 0.5
    kt = torch.randn(4, 128, 256, device=DEVICE, dtype=bf) * 0.25
    bk = helion.kernel(rope_pair_qk, backend="cute", static_shapes=True).bind(
        (q, cos, sin, kt)
    )
    ex_seed = next(
        s
        for s in bk.config_spec.compiler_seed_configs
        if s.config.get("cute_mma_dag") == "tcgen05"
        and s.config.get("cute_mma_dag_derived") == "exchange"
    )
    out = bk.compile_config(ex_seed)(q, cos, sin, kt)
    torch.testing.assert_close(
        out.float(), _rope_pair_ref(q, cos, sin, kt).float(), atol=0.1, rtol=0.02
    )


@skipIfNotCUDA()
@skipIfFn(not_sm100, reason="tcgen05 requires SM100")
def test_scale_qk_zero_init_skip_and_wide_n_sm100() -> None:
    torch.manual_seed(0)
    bf = torch.bfloat16
    qs = torch.randn(4, 512, 4, 64, device=DEVICE, dtype=bf) * 0.25
    # Non-K-major ks keeps this test on cute_mma_dag now that K-major
    # scale_qk_bmm lowers through tcgen05 dual-AB operand_prologue.
    ks = (torch.randn(4, 4, 64, 512, device=DEVICE, dtype=bf) * 0.25).permute(
        0, 3, 1, 2
    )
    bks = helion.kernel(scale_qk_bmm, backend="cute", static_shapes=True).bind((qs, ks))
    wide_seed = next(
        s
        for s in bks.config_spec.compiler_seed_configs
        if s.config.get("cute_mma_dag") == "tcgen05"
        and s.config.get("block_sizes") == [128, 256, 64]
    )
    out_s = bks.compile_config(wide_seed)(qs, ks)
    ref_s = torch.einsum("bqhd,bkhd->bhqk", qs.float(), ks.float()).reshape(
        16, 512, 512
    ) * (1.0 / (64.0**0.5))
    torch.testing.assert_close(out_s.float(), ref_s, atol=0.1, rtol=0.02)


@skipIfNotCUDA()
@skipIfFn(not_sm100, reason="tcgen05 requires SM100")
def test_seeded_carry_dot_sm100() -> None:
    bf = torch.bfloat16
    a0 = torch.ones((2, 64, 128), device=DEVICE, dtype=bf)
    b0 = torch.ones((2, 64, 128), device=DEVICE, dtype=bf)
    k_in = torch.ones((2, 1, 64, 128), device=DEVICE, dtype=bf)
    v_in = torch.ones((2, 1, 64, 128), device=DEVICE, dtype=bf)
    bk_sc = helion.kernel(seeded_carry_dot, backend="cute", static_shapes=True).bind(
        (a0, b0, k_in, v_in)
    )
    cfg_sc = next(
        s
        for s in bk_sc.config_spec.compiler_seed_configs
        if s.config.get("cute_mma_dag") == "tcgen05"
    )
    out_sc = bk_sc.compile_config(cfg_sc)(a0, b0, k_in, v_in)
    torch.testing.assert_close(
        out_sc.float(),
        torch.full((2, 128, 128), 128.0, device=DEVICE),
        atol=1e-2,
        rtol=1e-2,
    )
