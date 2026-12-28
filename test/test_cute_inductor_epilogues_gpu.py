"""Runtime numerics of Inductor's pointwise GEMM epilogues (sm_100 GPU).

Each form of ``helion._testing.cute_inductor_epilogues`` (0-d FP32 constants
in either operand order, a repeated operand, boolean masks, ``where`` selects
and steps that read the carrier more than once) runs its default config
against torch on the FP32 accumulator: the
tcgen05 pair at 2048 x 2048, and the masks also on partial tiles. The CPU
side, which pins the rendered chain steps, is ``test_cute_inductor_epilogues``.
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_dense_tcgen05 import BATCHED_BIAS_AXES
from helion._testing.cute_dense_tcgen05 import batched_bias_bmm
from helion._testing.cute_inductor_epilogues import INDUCTOR_EPILOGUES
from helion._testing.cute_inductor_epilogues import InductorEpilogue
from helion._testing.cute_inductor_epilogues import inductor_epilogue_args
import helion.language as hl

pytestmark = [
    skipUnlessBackends(["cute"]),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
        reason="tcgen05 requires an sm_100 GPU",
    ),
]


# One axis, one case per epilogue form.
@pytest.mark.parametrize(
    "epilogue", INDUCTOR_EPILOGUES, ids=[e.name for e in INDUCTOR_EPILOGUES]
)
def test_inductor_epilogue_matches_torch(epilogue: InductorEpilogue) -> None:
    # 2048 x 2048 holds more 128 x 128 tiles than SMs: the pair default.
    args = inductor_epilogue_args(epilogue, 2048, 2048, 256, device=DEVICE, random=True)
    a, b, *aux, out = args
    bound = epilogue.kernel.bind(args)
    config = bound.config_spec.default_config()
    assert config.block_sizes[:2] == [256, 256]
    bound.set_config(config)
    bound(*args)
    expected = epilogue.reference(a.float() @ b.float(), *aux).to(out.dtype)
    torch.testing.assert_close(out, expected, atol=0.25, rtol=1.6e-2)


# The three-group ring's other subtile splits: the 256x128 pair's four
# subtiles per CTA (2/1/1) and the one-CTA 128x256 tile's eight (3/3/2) over
# an M edge the pair would cut.
@pytest.mark.parametrize(
    ("shape", "block_sizes"),
    (((8192, 384, 192), [256, 128]), ((4224, 768, 192), [128, 256])),
)
def test_three_group_ring_splits_match_torch(
    shape: tuple[int, int, int], block_sizes: list[int]
) -> None:
    (epilogue,) = [e for e in INDUCTOR_EPILOGUES if e.name == "gelu_grad"]
    args = inductor_epilogue_args(epilogue, *shape, device=DEVICE, random=True)
    a, b, *aux, out = args
    bound = epilogue.kernel.bind(args)
    config = bound.config_spec.default_config()
    assert config.block_sizes[:2] == block_sizes
    assert config.config["tcgen05_epi_warp_groups"] == 3
    bound.set_config(config)
    bound(*args)
    expected = epilogue.reference(a.float() @ b.float(), *aux).to(out.dtype)
    torch.testing.assert_close(out, expected, atol=0.25, rtol=1.6e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gelu_mm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``gelu(acc)``: a transcendental chain without an auxiliary operand."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = torch.nn.functional.gelu(acc)


def test_two_group_default_without_an_auxiliary_operand_matches_torch() -> None:
    """A transcendental chain that reads no auxiliary operand runs its
    default tile on two epilogue warp groups without the register ring: the
    256x128 pair's four subtiles per CTA, two a group. The accumulator is
    about N(0, 1), where the GELU bends."""
    m, n, k = 12800, 384, 192
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    a = torch.randn((m, k), generator=generator, device=DEVICE).to(torch.bfloat16)
    b = torch.randn((k, n), generator=generator, device=DEVICE) / k**0.5
    b = b.to(torch.bfloat16)
    out = torch.empty((m, n), device=DEVICE, dtype=torch.bfloat16)
    bound = _gelu_mm.bind((a, b, out))
    config = bound.config_spec.default_config()
    assert config.block_sizes[:2] == [256, 128]
    assert config.config["tcgen05_epi_warp_groups"] == 2
    assert "tcgen05_aux_prefetch_subtiles" not in config.config
    bound.set_config(config)
    bound(a, b, out)
    expected = torch.nn.functional.gelu(a.float() @ b.float()).to(out.dtype)
    torch.testing.assert_close(out, expected, atol=2e-3, rtol=1.6e-2)


_MASK_EPILOGUES = [e for e in INDUCTOR_EPILOGUES if "mask" in e.aux]


# Two axes, both needed: the mask forms, and the two store paths a partial
# tile takes (1000 x 1000: the flat register store; 3000 x 2048: the pair's
# hybrid TMA store with SIMT edge tiles), each loading the mask through its
# own Int8 fragment.
@pytest.mark.parametrize("shape", ((1000, 1000, 256), (3000, 2048, 256)))
@pytest.mark.parametrize(
    "epilogue", _MASK_EPILOGUES, ids=[e.name for e in _MASK_EPILOGUES]
)
def test_boolean_mask_on_partial_tiles_matches_torch(
    epilogue: InductorEpilogue, shape: tuple[int, int, int]
) -> None:
    # One element of a Boolean global tensor reads as its Int8 storage, and the
    # DSL rejects rebinding a Boolean TensorSSA across the full/edge branches.
    args = inductor_epilogue_args(epilogue, *shape, device=DEVICE, random=True)
    a, b, *aux, out = args
    bound = epilogue.kernel.bind(args)
    bound.set_config(bound.config_spec.default_config())
    bound(*args)
    expected = epilogue.reference(a.float() @ b.float(), *aux).to(out.dtype)
    torch.testing.assert_close(out, expected, atol=0.25, rtol=1.6e-2)


def test_boolean_mask_with_a_c_input_warp_matches_torch() -> None:
    """The C-input producer warp's SMEM ring would carry a mask at the one-bit
    width of ``cutlass.Boolean``; the mask stays on the GMEM read."""
    (dropout,) = [e for e in INDUCTOR_EPILOGUES if e.name == "dropout"]
    args = inductor_epilogue_args(dropout, 2048, 2048, 256, device=DEVICE, random=True)
    a, b, mask, out = args
    bound = dropout.kernel.bind(args)
    (config,) = [
        seed
        for seed in bound.config_spec.autotune_seed_configs()
        if seed.config.get("tcgen05_warp_spec_c_input_warps") == 1
    ]
    bound.set_config(config)
    bound(*args)
    expected = dropout.reference(a.float() @ b.float(), mask).to(out.dtype)
    torch.testing.assert_close(out, expected, atol=0.25, rtol=1.6e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _residual_row_mask_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    residual: torch.Tensor,
    mask: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``(x @ w + residual) * mask[col]``: a broadcast boolean row beside an
    exact-shape operand."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        keep = mask[cols].to(torch.bool).to(torch.float32)
        out[rows, cols] = ((acc + residual[rows, cols].to(torch.float32)) * keep).to(
            out.dtype
        )


def test_boolean_row_mask_with_the_aux_tma_matches_torch() -> None:
    """The aux-TMA seed stages a broadcast row on partial output tiles; a
    ``cutlass.Boolean`` stage and copy atom are one bit wide against the
    mask's byte storage, so a mask row reads global memory directly."""
    a = torch.randn(3000, 256, device=DEVICE, dtype=torch.bfloat16)
    b = torch.randn(256, 2048, device=DEVICE, dtype=torch.bfloat16)
    residual = torch.randn(3000, 2048, device=DEVICE, dtype=torch.bfloat16)
    mask = torch.rand(2048, device=DEVICE) > 0.3
    out = torch.empty(3000, 2048, device=DEVICE, dtype=torch.bfloat16)
    args = (a, b, residual, mask, out)
    bound = _residual_row_mask_mm.bind(args)
    seeds = [
        seed
        for seed in bound.config_spec.autotune_seed_configs()
        if seed.config.get("tcgen05_aux_load_mode") == "tma"
    ]
    assert seeds
    expected = ((a.float() @ b.float() + residual.float()) * mask.float()).to(out.dtype)
    for seed in seeds:
        bound.set_config(seed)
        bound(*args)
        torch.testing.assert_close(out, expected, atol=0.25, rtol=1.6e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_square_bmm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``acc * acc`` of a batched GEMM: one step reading the carrier twice."""
    batches, m, k = a.shape
    n = b.shape[2]
    for bi, mi, ni in hl.tile([batches, m, n], block_size=[1, None, None]):
        acc = hl.zeros([bi, mi, ni], dtype=torch.float32)
        for ki in hl.tile(k):
            acc = torch.baddbmm(acc, a[bi, mi, ki], b[bi, ki, ni])
        out[bi, mi, ni] = (acc * acc).to(out.dtype)


def test_carrier_read_twice_on_a_batched_flat_tile_matches_torch() -> None:
    """A step reading the carrier on both sides is not hoisted as an
    auxiliary operand (it rendered with an empty carrier name)."""
    a = torch.randn(2, 128, 64, device=DEVICE, dtype=torch.bfloat16) * 0.1
    b = torch.randn(2, 64, 128, device=DEVICE, dtype=torch.bfloat16) * 0.1
    out = torch.empty(2, 128, 128, device=DEVICE, dtype=torch.bfloat16)
    bound = _batched_square_bmm.bind((a, b, out))
    bound.set_config(helion.Config(block_sizes=[128, 128, 64], pid_type="flat"))
    bound(a, b, out)
    acc = torch.bmm(a.float(), b.float())
    torch.testing.assert_close(out, (acc * acc).to(out.dtype), atol=1e-3, rtol=1.6e-2)


# Two axes, both needed: the broadcast of the bias, and the flat pipeline on
# partial tiles against the persistent CTA pair. K = 200 is no whole number of
# MMA steps, so the pair does not leave the bias to its threads.
@pytest.mark.parametrize(
    ("shape", "block_sizes"),
    (((3, 200, 136, 200), [1, 64, 64, 64]), ((3, 512, 256, 200), [1, 256, 256, 64])),
)
@pytest.mark.parametrize("form", BATCHED_BIAS_AXES)
def test_batched_bias_matches_torch(
    form: str, shape: tuple[int, int, int, int], block_sizes: list[int]
) -> None:
    batch, m, n, k = shape
    generator = torch.Generator(device=DEVICE).manual_seed(0)

    def integers(high: int, *size: int) -> torch.Tensor:
        x = torch.randint(-high, high + 1, size, generator=generator, device=DEVICE)
        return x.to(torch.bfloat16)

    # Each sum is an integer below 256, which BF16 represents exactly.
    a = integers(1, batch, m, k) * (integers(2, batch, m, k) == 2)
    b = integers(1, batch, k, n)
    sizes = {"b": batch, "m": m, "n": n}
    bias = integers(9, *(sizes[d] for d in BATCHED_BIAS_AXES[form]))
    out = torch.empty((batch, m, n), dtype=torch.bfloat16, device=DEVICE)
    bound = batched_bias_bmm.bind((a, b, bias, out, form))
    persistent = block_sizes[1] == 256
    config = helion.Config(
        block_sizes=block_sizes,
        pid_type="persistent_blocked" if persistent else "flat",
        tcgen05_cluster_m=2 if persistent else 1,
    )
    assert "tcgen05" in bound.to_code(config)
    bound.set_config(config)
    bound(a, b, bias, out, form)
    view = [sizes[d] if d in BATCHED_BIAS_AXES[form] else 1 for d in "bmn"]
    expected = torch.bmm(a.double(), b.double()) + bias.double().view(view)
    assert expected.abs().max() < 256
    assert torch.equal(out, expected.to(out.dtype))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _general_fx_activations(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor,
    mode: hl.constexpr,
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        pre = acc + bias[tn].to(torch.float32)
        if mode == "elu":
            val = torch.nn.functional.elu(pre, alpha=1.5)
        elif mode == "celu":
            val = torch.nn.functional.celu(pre, alpha=0.5)
        elif mode == "hardsigmoid":
            val = torch.nn.functional.hardsigmoid(pre)
        elif mode == "hardtanh":
            val = torch.nn.functional.hardtanh(pre, -1.5, 2.5)
        elif mode == "logsigmoid":
            val = torch.nn.functional.logsigmoid(pre)
        elif mode == "qat_int8":
            q = torch.round(acc * 16.0).clamp(-128.0, 127.0).to(torch.int8)
            val = q.to(torch.float32) * (1.0 / 16.0) + bias[tn].to(torch.float32)
        else:
            raise AssertionError(f"unexpected mode {mode}")
        out[tm, tn] = val.to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _general_fx_fp32_dags(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor,
    aux: torch.Tensor,
    mode: hl.constexpr,
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        if mode == "pow_diamond":
            val = torch.pow(torch.abs(acc) + 1e-3, 1.5) + acc * bias[tn].to(
                torch.float32
            )
        elif mode == "trig_expm1_rsqrt":
            s = torch.rsqrt(torch.abs(bias[tn].to(torch.float32)) + 1.0)
            val = torch.sin(acc) + torch.expm1(acc * 0.1) * s
        elif mode == "sine_and_cosine":
            val = torch.sin(acc) + 2.0 * torch.cos(acc)
        elif mode == "deep_diamond":
            v = acc
            for _step in hl.static_range(25):
                v = v * 0.99 + 0.01
            val = v + torch.sin(acc) * 0.1
        elif mode == "rich_math":
            a2 = aux[tm, tn]
            bad = torch.isnan(a2) | torch.isinf(a2)
            safe = torch.where(~bad, a2, 0.25)
            val = (
                torch.atan2(acc, safe)
                + torch.copysign(torch.erfc(acc * 0.5), safe)
                + torch.sign(acc)
                + torch.floor(acc)
                + torch.ceil(acc)
                + torch.trunc(acc)
                + torch.log1p(torch.abs(acc))
            )
        else:
            raise AssertionError(f"unexpected mode {mode}")
        out[tm, tn] = val
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _general_fx_fp8_quant_and_fanout(
    x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = w.size()
    out_bf16 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    out_elu = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        pre = acc + scale[tn].to(torch.float32)
        out_bf16[tm, tn] = pre.to(x.dtype)
        out_elu[tm, tn] = torch.nn.functional.elu(pre, alpha=1.5).to(x.dtype)
    return out_bf16, out_elu


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _general_fx_fp8_quant(
    x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=torch.float8_e4m3fn, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        out[tm, tn] = (
            (acc * (torch.abs(scale[tn].to(torch.float32)) + 0.5))
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _general_fx_scalar_where(
    x: torch.Tensor, w: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        keep = torch.where(mask[tm, tn], 1.25, 0.0)
        out[tm, tn] = (acc * keep).to(x.dtype)
    return out


@pytest.mark.parametrize(
    "mode", ["elu", "celu", "hardsigmoid", "hardtanh", "logsigmoid", "qat_int8"]
)
def test_general_fx_epilogue_activations_match_torch(mode: str) -> None:
    torch.manual_seed(17)
    x = torch.randn(256, 64, device=DEVICE, dtype=torch.bfloat16) * 0.25
    w = torch.randn(64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.25
    bias = torch.randn(256, device=DEVICE, dtype=torch.bfloat16) * 0.5
    bound = _general_fx_activations._bind_isolated((x, w, bias, mode))
    cfg = bound.config_spec.default_config()
    assert "cute.gemm(" in bound.to_code(cfg)
    actual = bound.compile_config(cfg)(x, w, bias, mode)
    acc = x.float() @ w.float()
    pre = acc + bias.float()
    if mode == "elu":
        expected = torch.nn.functional.elu(pre, alpha=1.5)
    elif mode == "celu":
        expected = torch.nn.functional.celu(pre, alpha=0.5)
    elif mode == "hardsigmoid":
        expected = torch.nn.functional.hardsigmoid(pre)
    elif mode == "hardtanh":
        expected = torch.nn.functional.hardtanh(pre, -1.5, 2.5)
    elif mode == "logsigmoid":
        expected = torch.nn.functional.logsigmoid(pre)
    else:
        q = torch.round(acc * 16.0).clamp(-128.0, 127.0).to(torch.int8)
        expected = q.float() * (1.0 / 16.0) + bias.float()
    atol = 6.5e-2 if mode == "qat_int8" else 2e-2
    torch.testing.assert_close(actual, expected.to(x.dtype), atol=atol, rtol=2e-2)


@pytest.mark.parametrize(
    "mode",
    [
        "pow_diamond",
        "trig_expm1_rsqrt",
        "sine_and_cosine",
        "deep_diamond",
        "rich_math",
    ],
)
def test_general_fx_epilogue_fp32_dags_match_torch(mode: str) -> None:
    torch.manual_seed(19)
    x = torch.randn(256, 64, device=DEVICE, dtype=torch.bfloat16) * 0.25
    w = torch.randn(64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.25
    bias = torch.randn(256, device=DEVICE, dtype=torch.bfloat16) * 0.5
    aux = torch.randn(256, 256, device=DEVICE, dtype=torch.float32)
    aux[0, 0] = float("nan")
    aux[0, 1] = float("inf")
    aux[0, 2] = float("-inf")
    aux[0, 3] = -0.0
    bound = _general_fx_fp32_dags._bind_isolated((x, w, bias, aux, mode))
    cfg = bound.config_spec.default_config()
    code = bound.to_code(cfg)
    assert "cute.gemm(" in code
    assert ("cute.math.sincos(" in code) == (mode == "sine_and_cosine")
    actual = bound.compile_config(cfg)(x, w, bias, aux, mode)
    acc = x.float() @ w.float()
    if mode == "pow_diamond":
        expected = torch.pow(torch.abs(acc) + 1e-3, 1.5) + acc * bias.float()
    elif mode == "trig_expm1_rsqrt":
        s = torch.rsqrt(torch.abs(bias.float()) + 1.0)
        expected = torch.sin(acc) + torch.expm1(acc * 0.1) * s
    elif mode == "sine_and_cosine":
        expected = torch.sin(acc) + 2.0 * torch.cos(acc)
    elif mode == "deep_diamond":
        v = acc
        for _ in range(25):
            v = v * 0.99 + 0.01
        expected = v + torch.sin(acc) * 0.1
    else:
        bad = torch.isnan(aux) | torch.isinf(aux)
        safe = torch.where(~bad, aux, 0.25)
        expected = (
            torch.atan2(acc, safe)
            + torch.copysign(torch.erfc(acc * 0.5), safe)
            + torch.sign(acc)
            + torch.floor(acc)
            + torch.ceil(acc)
            + torch.trunc(acc)
            + torch.log1p(torch.abs(acc))
        )
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_general_fx_epilogue_fp8_quant_fanout_and_scalar_where() -> None:
    torch.manual_seed(23)
    x = torch.randn(256, 64, device=DEVICE, dtype=torch.bfloat16) * 0.25
    w = torch.randn(64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.25
    scale = torch.randn(256, device=DEVICE, dtype=torch.bfloat16) * 0.5
    mask = torch.rand(256, 256, device=DEVICE) > 0.5
    acc = x.float() @ w.float()

    b_fp8 = _general_fx_fp8_quant._bind_isolated((x, w, scale))
    c_fp8 = b_fp8.config_spec.default_config()
    out_fp8 = b_fp8.compile_config(c_fp8)(x, w, scale)
    ref_fp8 = (
        (acc * (torch.abs(scale.float()) + 0.5))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
    )
    torch.testing.assert_close(out_fp8.float(), ref_fp8.float(), atol=0.125, rtol=0.125)

    b_fo = _general_fx_fp8_quant_and_fanout._bind_isolated((x, w, scale))
    c_fo = b_fo.config_spec.default_config()
    o_pre, o_elu = b_fo.compile_config(c_fo)(x, w, scale)
    pre = acc + scale.float()
    torch.testing.assert_close(o_pre, pre.to(x.dtype), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        o_elu, torch.nn.functional.elu(pre, alpha=1.5).to(x.dtype), atol=2e-2, rtol=2e-2
    )

    b_sw = _general_fx_scalar_where._bind_isolated((x, w, mask))
    c_sw = b_sw.config_spec.default_config()
    o_sw = b_sw.compile_config(c_sw)(x, w, mask)
    ref_sw = (acc * torch.where(mask, 1.25, 0.0)).to(x.dtype)
    torch.testing.assert_close(o_sw, ref_sw, atol=2e-2, rtol=2e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _general_fx_typed_edge_cases(
    x: torch.Tensor,
    w: torch.Tensor,
    lo: torch.Tensor,
    mode: hl.constexpr,
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        if mode == "int8_square":
            q = torch.round(acc * 16.0).clamp(-128.0, 127.0).to(torch.int8)
            qf = q.to(torch.float32)
            val = qf * qf
        elif mode == "int8_wrap_add":
            q = torch.round(acc * 32.0).clamp(-128.0, 127.0).to(torch.int8)
            val = (q + 100).to(torch.float32)
        elif mode == "int32_exp":
            val = torch.exp(acc.to(torch.int32))
        elif mode == "fp8_roundtrip":
            val = acc.to(torch.float8_e4m3fn).to(torch.float32)
        elif mode == "bool_nonzero_and_bitnot":
            # 0.5 -> True (not truncated to 0 -> False), int 2 -> True, ~int32 exact.
            b_f = (acc * 0.5).to(torch.bool).to(torch.float32)
            b_not = torch.logical_not(acc * 0.5).to(torch.float32)
            b_i = (acc.to(torch.int32) * 2).to(torch.bool).to(torch.float32)
            bn = torch.bitwise_not(acc.to(torch.int32)).to(torch.float32)
            val = b_f + b_not * 2.0 + b_i * 4.0 + bn
        elif mode == "scalar_max":
            val = torch.maximum(acc, lo[()])
        else:
            raise AssertionError(mode)
        out[tm, tn] = val
    return out


@pytest.mark.parametrize(
    "mode",
    [
        "int8_square",
        "int8_wrap_add",
        "int32_exp",
        "fp8_roundtrip",
        "bool_nonzero_and_bitnot",
        "scalar_max",
    ],
)
def test_general_fx_epilogue_typed_edge_cases_match_torch(mode: str) -> None:
    # Small dyadic bf16 entries keep tcgen05's FP32 accumulator bit-exact with
    # ``x.float() @ w.float()``, so integer/bool boundaries (0.5 -> True,
    # 0.0 -> False, int8 wraparound, bitwise_not) can be checked at atol=0.
    torch.manual_seed(29)
    x = torch.randint(-2, 3, (256, 64), device=DEVICE).to(torch.bfloat16) * 0.25
    w = torch.randint(-2, 3, (64, 256), device=DEVICE).to(torch.bfloat16) * 0.25
    lo = torch.tensor(0.25, device=DEVICE, dtype=torch.float32)
    bound = _general_fx_typed_edge_cases._bind_isolated((x, w, lo, mode))
    cfg = bound.config_spec.default_config()
    assert "cute.gemm(" in bound.to_code(cfg)
    actual = bound.compile_config(cfg)(x, w, lo, mode)
    acc = x.float() @ w.float()
    if mode == "int8_square":
        qf = torch.round(acc * 16.0).clamp(-128.0, 127.0).to(torch.int8).float()
        expected = qf * qf
    elif mode == "int8_wrap_add":
        q = torch.round(acc * 32.0).clamp(-128.0, 127.0).to(torch.int8)
        expected = (q + 100).float()
    elif mode == "int32_exp":
        expected = torch.exp(acc.to(torch.int32))
    elif mode == "fp8_roundtrip":
        expected = acc.to(torch.float8_e4m3fn).float()
    elif mode == "bool_nonzero_and_bitnot":
        b_f = (acc * 0.5).to(torch.bool).float()
        b_not = torch.logical_not(acc * 0.5).float()
        b_i = (acc.to(torch.int32) * 2).to(torch.bool).float()
        bn = torch.bitwise_not(acc.to(torch.int32)).float()
        expected = b_f + b_not * 2.0 + b_i * 4.0 + bn
    else:
        expected = torch.maximum(acc, lo)
    if mode == "int32_exp":
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    else:
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_general_fx_epilogue_bool_ordered_compare_and_extrema_match_torch() -> None:
    """Two-bool ordered comparisons and maximum/minimum match eager PyTorch
    on tcgen05 (True > False, maximum(True, False) == True, minimum == False)."""
    if not get_cute_mma_support().tcgen05_f16bf16:
        pytest.skip("tcgen05 F16/BF16 MMA is not supported on this machine")

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def _bool_ops_mm(
        x: torch.Tensor, w: torch.Tensor, rhs_mask: torch.Tensor
    ) -> torch.Tensor:
        m, k = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=torch.float32, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            a = acc > 0.0
            b = rhs_mask[tm, tn]
            v = (
                torch.gt(a, b).to(torch.float32) * 1.0
                + torch.lt(a, b).to(torch.float32) * 2.0
                + torch.ge(a, b).to(torch.float32) * 4.0
                + torch.le(a, b).to(torch.float32) * 8.0
                + torch.maximum(a, b).to(torch.float32) * 16.0
                + torch.minimum(a, b).to(torch.float32) * 32.0
            )
            out[tm, tn] = v
        return out

    torch.manual_seed(0)
    x = torch.randn((256, 64), device=DEVICE, dtype=torch.bfloat16) * 0.5
    w = torch.randn((64, 256), device=DEVICE, dtype=torch.bfloat16) * 0.5
    rhs_mask = torch.rand((256, 256), device=DEVICE) > 0.5
    bound = _bool_ops_mm.bind((x, w, rhs_mask))
    cfg = bound.config_spec.default_config()
    code = bound.to_code(cfg)
    assert "tcgen05_tma_store" in code
    got = bound.compile_config(cfg)(x, w, rhs_mask)
    a_ref = (x.float() @ w.float()) > 0.0
    b_ref = rhs_mask
    expected = (
        torch.gt(a_ref, b_ref).float() * 1.0
        + torch.lt(a_ref, b_ref).float() * 2.0
        + torch.ge(a_ref, b_ref).float() * 4.0
        + torch.le(a_ref, b_ref).float() * 8.0
        + torch.maximum(a_ref, b_ref).float() * 16.0
        + torch.minimum(a_ref, b_ref).float() * 32.0
    )
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
