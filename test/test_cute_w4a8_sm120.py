"""SM120 native W4A8 ``hl.dot_scaled`` (``w4a8_sm120``): an NVFP4 weight decoded to MXFP8 in the kernel.

``helion._testing.w4a8_mx.w4a8_mx`` is the canonical source: the planner matches its weight decode,
``decode_nvfp4_weight``, op for op.  CPU tests bind for a modelled RTX 5090 (capability 12.0, 170 SMs, 99 KiB SMEM)
and check which forms and decode spellings take the native plan by default, the wrapper plan and its rendered host
entry.  The ``cuda`` tests run on SM120 hardware against the float64 product of the
dequantized operands.
"""

from __future__ import annotations

import functools

import pytest
import torch

import helion
from helion._compiler.cute.block_scaled_config import block_scaled_workspace_shape
from helion._compiler.cute.sm120_block_scaled_entry import w4a8_entry_source
from helion._compiler.cute.sm120_block_scaled_plan import SM120_KIND
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import skipIfFn
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_offline import compile_sm120_offline
from helion._testing.cute_sm120 import not_sm100
from helion._testing.cute_sm120 import not_sm120
from helion._testing.cute_sm120 import sm120_render_target
from helion._testing.w4a8_mx import decode_nvfp4_weight
from helion._testing.w4a8_mx import decoded_weight
from helion._testing.w4a8_mx import w4a8_inputs
from helion._testing.w4a8_mx import w4a8_mx
from helion._testing.w4a8_mx import w4a8_reference
from helion.autotuner.config_generation import ConfigGeneration
from helion.experimental._w4a8_decode import _CVT_E2M1X2
from helion.experimental._w4a8_decode import W4A8_WEIGHT_RATIO
from helion.experimental._w4a8_decode import ceil_log2
from helion.experimental._w4a8_decode import pow2
import helion.language as hl
from helion.runtime.cute.launch_descriptor import _staged_operands

pytestmark = pytest.mark.cpu_only

_KERNEL = {"backend": "cute", "static_shapes": True, "autotune_effort": "none"}
_w4a8_mx = helion.kernel(**_KERNEL)(w4a8_mx)


@helion.kernel(**_KERNEL)
def _w4a8_mx_fp8(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_row_scale: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``w4a8_mx`` spelled differently: a float8_e4m3fn activation loaded as is, the ratio a literal, the 1-D
    column scale broadcast without a view, no carry."""
    m, _ = a.size()
    n = qdata.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        weight, weight_scale = decode_nvfp4_weight(
            qdata[tile_n, :], scale[tile_n, :], tile_n.block_size, 6.0 / 448.0
        )
        acc = hl.dot_scaled(
            a[tile_m, :], a_scale[tile_m, :], "e4m3", weight.T, weight_scale, "e4m3"
        )
        out[tile_m, tile_n] = (acc * per_row_scale[tile_n]).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _w4a8_mx_columns_first(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_row_scale: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``w4a8_mx`` with the column tile as the first grid axis."""
    m, _ = a.size()
    n = qdata.size(0)
    for tile_n, tile_m in hl.tile([n, m]):
        weight, weight_scale = decode_nvfp4_weight(
            qdata[tile_n, :], scale[tile_n, :], tile_n.block_size
        )
        acc = hl.dot_scaled(
            a[tile_m, :].view(torch.float8_e4m3fn),
            a_scale[tile_m, :],
            "e4m3",
            weight.T,
            weight_scale,
            "e4m3",
        )
        out[tile_m, tile_n] = (acc * per_row_scale[tile_n][None, :]).to(out.dtype)
    return out


# A float module global the kernel reads: Helion reads it at run time, unguarded, so a plan built at bind time must
# not bake its value in.
_GLOBAL_RATIO = 6.0 / 448.0


@helion.kernel(**_KERNEL)
def _global_ratio(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_row_scale: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, _ = a.size()
    n = qdata.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        weight, weight_scale = decode_nvfp4_weight(
            qdata[tile_n, :], scale[tile_n, :], tile_n.block_size, _GLOBAL_RATIO
        )
        acc = hl.dot_scaled(
            a[tile_m, :].view(torch.float8_e4m3fn),
            a_scale[tile_m, :],
            "e4m3",
            weight.T,
            weight_scale,
            "e4m3",
        )
        out[tile_m, tile_n] = (acc * per_row_scale[tile_n][None, :]).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _row_shaped_scale(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_row_scale: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, _ = a.size()
    n = qdata.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        weight, weight_scale = decode_nvfp4_weight(
            qdata[tile_n, :], scale[tile_n, :], tile_n.block_size
        )
        acc = hl.dot_scaled(
            a[tile_m, :].view(torch.float8_e4m3fn),
            a_scale[tile_m, :],
            "e4m3",
            weight.T,
            weight_scale,
            "e4m3",
        )
        # ``per_row_scale[tile_n]`` as an [N tile, 1] column: element [i, j] is scaled by per_row_scale[i].
        out[tile_m, tile_n] = (acc * per_row_scale[tile_n][:, None]).to(out.dtype)
    return out


@helion.kernel(**_KERNEL)
def _other_decode(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_row_scale: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, _ = a.size()
    n = qdata.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        # A shared exponent of max(s16) / 448 instead of 6 * max(s16) / 448: not the canonical decode.
        weight, weight_scale = decode_nvfp4_weight(
            qdata[tile_n, :], scale[tile_n, :], tile_n.block_size, 1.0 / 448.0
        )
        acc = hl.dot_scaled(
            a[tile_m, :].view(torch.float8_e4m3fn),
            a_scale[tile_m, :],
            "e4m3",
            weight.T,
            weight_scale,
            "e4m3",
        )
        out[tile_m, tile_n] = (acc * per_row_scale[tile_n][None, :]).to(out.dtype)
    return out


def _decode_spelled(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    rows: int,
    *,
    commuted: bool = False,
    rounded: bool = True,
    low_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``decode_nvfp4_weight`` spelled out, with variants: ``commuted`` swaps the operands of its products (the same
    values, bit for bit), ``rounded=False`` keeps the multipliers in fp32 and ``low_first=False`` joins the high
    halves first (both other arithmetic)."""
    s16 = scale.view(torch.float8_e4m3fn).to(torch.float32).reshape(rows, -1, 2)
    packed = qdata.to(torch.int32).reshape(rows, -1, 16)
    e = ceil_log2(torch.amax(s16, dim=-1) * W4A8_WEIGHT_RATIO)
    power = pow2(-e).unsqueeze(-1)
    mult = power * s16 if commuted else s16 * power
    if rounded:
        mult = mult.to(torch.float16)
    mult = mult.unsqueeze(-1)
    f16x2 = hl.inline_asm_elementwise(
        _CVT_E2M1X2, "=r,r", [packed], torch.int32, True, 1
    )
    low = (f16x2 & 0xFFFF).to(torch.int16).view(torch.float16).reshape(rows, -1, 2, 8)
    high = (f16x2 >> 16).to(torch.int16).view(torch.float16).reshape(rows, -1, 2, 8)
    low = (mult * low if commuted else low * mult).reshape(rows, -1)
    high = (mult * high if commuted else high * mult).reshape(rows, -1)
    halves = (low, high) if low_first else (high, low)
    weight = hl.join(*halves).reshape(rows, -1).to(torch.float8_e4m3fn)
    return weight, (e + 127).to(torch.uint8)


@helion.kernel(**_KERNEL)
def _spelled(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_row_scale: torch.Tensor,
    out: torch.Tensor,
    commuted: hl.constexpr,
    rounded: hl.constexpr,
    low_first: hl.constexpr,
) -> torch.Tensor:
    """``w4a8_mx`` with its decode spelled ``_decode_spelled(commuted, rounded, low_first)``."""
    m, _ = a.size()
    n = qdata.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        weight, weight_scale = _decode_spelled(
            qdata[tile_n, :],
            scale[tile_n, :],
            tile_n.block_size,
            commuted=commuted,
            rounded=rounded,
            low_first=low_first,
        )
        acc = hl.dot_scaled(
            a[tile_m, :].view(torch.float8_e4m3fn),
            a_scale[tile_m, :],
            "e4m3",
            weight.T,
            weight_scale,
            "e4m3",
        )
        out[tile_m, tile_n] = (acc * per_row_scale[tile_n][None, :]).to(out.dtype)
    return out


def _cpu_inputs(m: int, n: int, k: int, **options: object) -> list[torch.Tensor]:
    return w4a8_inputs(m, n, k, random=False, **options)  # pyrefly: ignore[bad-argument-type]


@onlyBackends(["cute"])
class TestSm120W4a8Plan(TestCase):
    def _bind(self, kernel: object, args: list[torch.Tensor]) -> object:
        with sm120_render_target():
            return kernel._bind_isolated(tuple(args))  # pyrefly: ignore[missing-attribute]

    def _plan(self, bound: object) -> dict[str, object]:
        with sm120_render_target():
            default = bound.config_spec.default_config()  # pyrefly: ignore[missing-attribute]
            source = bound.to_code(default)  # pyrefly: ignore[missing-attribute]
        (plan,) = [p for p in wrapper_plans(source) if p["kind"] == SM120_KIND]
        return plan

    def test_decode_spellings(self) -> None:
        # The planner matches ``decode_nvfp4_weight`` op for op (``w4a8_sm120._decode_operands``); swapping the
        # operands of its products changes no value and still takes the plan.  Other arithmetic (fp32 multipliers,
        # the halves joined high first, another ratio, a ratio read at run time) is in
        # test_unproved_forms_are_not_native.
        bound = self._bind(_spelled, [*_cpu_inputs(300, 208, 192), True, True, True])
        self.assertIs(bound.config_spec.cute_sm120_block_scaled_available, True)
        self.assertEqual(self._plan(bound)["format"], "w4a8")

    def test_canonical_kernel_takes_the_native_plan(self) -> None:
        # M and N not multiples of the 128x128 CTA tile, K not a multiple of its 128-element K.
        m, n, k = 300, 208, 192
        for name, kernel, fp8 in (
            ("uint8 codes viewed as E4M3", _w4a8_mx, False),
            ("float8_e4m3fn codes, other spellings", _w4a8_mx_fp8, True),
            # the bit patterns as they are: ``hl.dot_scaled`` takes uint8 storage for "e4m3"
            ("raw uint8 codes, other spellings", _w4a8_mx_fp8, False),
            ("column tile first in the grid", _w4a8_mx_columns_first, False),
        ):
            with self.subTest(name):
                bound = self._bind(kernel, _cpu_inputs(m, n, k, fp8=fp8))
                spec = bound.config_spec
                self.assertIs(spec.cute_sm120_block_scaled_available, True)
                self.assertIs(spec.default_config().config.get("cute_scaled_mma"), True)
                # The CTA tile K is fixed: no cute_scaled_tile_k to search.
                self.assertEqual(spec.cute_sm120_block_scaled_tile_k, ())
                self.assertNotIn("cute_scaled_tile_k", spec._flat_fields())
                plan = self._plan(bound)
                mp, np_, kp = block_scaled_workspace_shape(m, n, k, 128, 128)
                scales = (mp + np_) * kp // 32
                self.assertEqual(
                    (plan["format"], plan["m"], plan["n"], plan["k"]),
                    ("w4a8", m, n, k),
                )
                self.assertEqual(
                    plan["workspace_bytes"], (scales + 127) // 128 * 128 + n * k
                )
                self.assertEqual(
                    plan["operands"],
                    (
                        *("lhs", "rhs", "lhs_scale", "rhs_scale", "workspace"),
                        *("out", "col_scale"),
                    ),
                )
                self.assertEqual(
                    (plan["lhs_scale_address"], plan["rhs_scale_address"]),
                    ("row * 6 + group * 1", "row * 12 + group * 1"),
                )
                # The GEMM reads the activation and output by TMA and the preparation the weight as 32-bit
                # words: the launcher stages under-aligned bases of those three.
                staged = dict(_staged_operands([plan]))
                self.assertEqual(
                    staged,
                    {
                        plan["lhs_idx"]: False,
                        plan["rhs_idx"]: False,
                        plan["out_idx"]: True,
                    },
                )
                entry = w4a8_entry_source(plan)
                compile(entry, "<entry>", "exec")
                self.assertIn("linear = cutlass.Int64(", entry)
                self.assertIn(
                    f"first = ({(scales + 127) // 128 * 128} + row * {k} + pair * 32) // 4",
                    entry,
                )
                self.assertIn(
                    "_gemm(a3, b3, sfa, sfb, c3, (col_scale,), 170, stream)", entry
                )

    def test_e8m0fnu_activation_scales_take_the_plan(self) -> None:
        # float8_e8m0fnu activation scales: the same bytes as uint8, copied alike by the preparation.
        args = _cpu_inputs(300, 208, 192)
        args[1] = args[1].view(torch.float8_e8m0fnu)
        bound = self._bind(_w4a8_mx, args)
        self.assertIs(bound.config_spec.cute_sm120_block_scaled_available, True)
        self.assertEqual(self._plan(bound)["format"], "w4a8")

    def test_proved_kernel_searches_the_native_plan_alone(self) -> None:
        # The generic CuTe lowering refuses the decode's tile reshapes on every config: the proved kernel offers
        # cute_scaled_mma=True alone, every config of its random population renders the native plan, and an explicit
        # False is invalid.
        bound = self._bind(_w4a8_mx, _cpu_inputs(300, 208, 192))
        with sm120_render_target():
            spec = bound.config_spec  # pyrefly: ignore[missing-attribute]
            self.assertIs(spec.cute_sm120_block_scaled_native_only, True)
            self.assertEqual(spec._flat_fields()["cute_scaled_mma"].choices, (True,))
            for config in ConfigGeneration(spec).random_population(12):
                self.assertIsNot(config.config.get("cute_scaled_mma"), False)
                source = bound.to_code(config)  # pyrefly: ignore[missing-attribute]
                self.assertIn(SM120_KIND, source)
            default = spec.default_config().config
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig, "no generic CuTe lowering"
            ):
                bound.to_code(  # pyrefly: ignore[missing-attribute]
                    helion.Config.from_dict(default | {"cute_scaled_mma": False})
                )

    def test_unproved_forms_are_not_native(self) -> None:
        # A decode that differs from ``decode_nvfp4_weight`` declines at the value it changes (the debug log names
        # it); the other forms decline outside the decode.
        for name, kernel, args, declined_at in (
            # square tiles, so the [N tile, 1] view type-checks
            ("row-shaped scale", _row_shaped_scale, _cpu_inputs(256, 256, 256), None),
            (
                "other decode",
                _other_decode,
                _cpu_inputs(256, 384, 256),
                "the group scale ratio",
            ),
            (
                "fp32 multipliers",
                _spelled,
                [*_cpu_inputs(256, 384, 256), False, False, True],
                "the multipliers",
            ),
            (
                "halves joined high first",
                _spelled,
                [*_cpu_inputs(256, 384, 256), False, True, False],
                "the low halves",
            ),
            (
                "module-global ratio",
                _global_ratio,
                _cpu_inputs(256, 384, 256),
                "the group scale ratio",
            ),
            (
                "fp32 output",
                _w4a8_mx,
                _cpu_inputs(256, 384, 256, out_dtype=torch.float32),
                None,
            ),
        ):
            with self.subTest(name):
                if declined_at is None:
                    bound = self._bind(kernel, args)
                else:
                    with self.assertLogs(
                        "helion._compiler.cute.w4a8_sm120", "DEBUG"
                    ) as logs:
                        bound = self._bind(kernel, args)
                    self.assertIn(f"({declined_at})", "\n".join(logs.output))
                self.assertIs(
                    bound.config_spec.cute_sm120_block_scaled_available, False
                )
                self.assertIsNot(
                    bound.config_spec.default_config().config.get("cute_scaled_mma"),
                    True,
                )


# The GPU tests' plans (kernel, shape, input options, config): both activation code dtypes and output dtypes with
# partial tiles.
_GPU_PLANS = {
    "uint8_codes_bf16_partial_tiles": (_w4a8_mx, (300, 208, 256), {}, {}),
    "float8_codes_fp16_partial_k": (
        _w4a8_mx_fp8,
        (256, 384, 192),
        {"out_dtype": torch.float16, "fp8": True},
        {},
    ),
}


@pytest.mark.parametrize("plan", _GPU_PLANS.values(), ids=_GPU_PLANS.keys())
def test_plan_compiles_for_sm120a(
    plan: tuple[object, tuple[int, int, int], dict[str, object], dict[str, object]],
) -> None:
    # Each plan the GPU tests run, compiled offline for sm_120a as its launch on an RTX 5090 compiles it: the
    # pre-pass and the block-scaled GEMM with the column-scale epilogue (ptxas fails a GEMM whose stage ring
    # overflows the 99 KiB of SMEM).
    kernel, shape, options, config = plan
    module = compile_sm120_offline(
        kernel,
        tuple(_cpu_inputs(*shape, **options)),
        **config,
    )
    assert SM120_KIND in module.source
    assert ".target sm_120a" in module.ptx
    assert {
        mma.split(".")[3] for mma in module.instructions("mma.sync.aligned.kind")
    } == {"kind::mxf8f6f4"}


@onlyBackends(["cute"])
class TestW4a8Reference(TestCase):
    def test_activation_scales_decode_as_ue8m0(self) -> None:
        # Unit activation codes (E4M3 0x38 = 1.0) with scale bytes 127, 128, 0 and 255 in four rows: the factors
        # 1, 2, 2 ** -127 and NaN, the same for uint8 bytes and their float8_e8m0fnu view.
        torch.manual_seed(0)
        args = w4a8_inputs(4, 8, 64)
        args[0] = torch.full_like(args[0], 0x38)
        args[1] = torch.tensor([127, 128, 0, 255], dtype=torch.uint8)[:, None].expand(
            4, 2
        )
        factor = torch.tensor([1.0, 2.0, 2.0**-127, float("nan")], dtype=torch.float64)
        weight_sums = decoded_weight(args[2], args[3]).sum(1)
        expected = ((factor[:, None] * weight_sums).float() * args[4]).to(args[5].dtype)
        for scales in (args[1], args[1].view(torch.float8_e8m0fnu)):
            with self.subTest(dtype=scales.dtype):
                out = w4a8_reference([args[0], scales, *args[2:]])
                self.assertTrue(out[3].isnan().all())
                torch.testing.assert_close(
                    out, expected, rtol=2**-8, atol=0, equal_nan=True
                )


@pytest.mark.cuda
@onlyBackends(["cute"])
@skipIfFn(not_sm120, "needs SM120 hardware")
class TestSm120W4a8Gpu(RefEagerTestDisabled, TestCase):
    def _check(self, kernel: object, args: list[torch.Tensor]) -> None:
        out = args[-1]
        out.fill_(float("nan"))
        bound = kernel.bind(tuple(args))  # pyrefly: ignore[missing-attribute]
        default = bound.config_spec.default_config()
        self.assertIs(default.config.get("cute_scaled_mma"), True)
        self.assertIn(SM120_KIND, bound.to_code(default))
        bound.compile_config(default)(*args)
        expected = w4a8_reference(args).double()
        # Finite references, so the tolerance below is finite too.
        self.assertTrue(expected.isfinite().all())
        # The fp32 epilogue ``acc * cs`` rounded once; the accumulator's own error stays far below an ulp.
        torch.testing.assert_close(
            out.double(),
            expected,
            rtol={torch.bfloat16: 2**-7, torch.float16: 2**-10}[out.dtype],
            atol=2**-14 * expected.abs().max().item(),
        )

    def test_uint8_codes_bf16_partial_tiles(self) -> None:
        torch.manual_seed(0)
        self._check(_w4a8_mx, w4a8_inputs(300, 208, 256, device=DEVICE))

    def test_float8_codes_fp16_partial_k(self) -> None:
        # K % 128 != 0: a partial K tile, zero padded in the decoded weight's TMA and the blocked scales.
        torch.manual_seed(0)
        args = w4a8_inputs(
            256, 384, 192, device=DEVICE, out_dtype=torch.float16, fp8=True
        )
        self._check(_w4a8_mx_fp8, args)

    def test_raw_uint8_codes_match_the_viewed_form(self) -> None:
        # The activation's uint8 bit patterns passed to hl.dot_scaled as they are (``_w4a8_mx_fp8``) give the
        # result of their float8_e4m3fn view (``_w4a8_mx``) bit for bit.
        torch.manual_seed(0)
        args = w4a8_inputs(300, 208, 256, device=DEVICE)
        self._check(_w4a8_mx, args)
        viewed = args[-1].clone()
        self._check(_w4a8_mx_fp8, args)
        self.assertTrue(torch.equal(args[-1], viewed))

    def test_under_aligned_views(self) -> None:
        # Views one element into their storage: the launcher stages the activation, the packed weight and the
        # output through aligned copies; the scales and the column scale are read per element in place.
        torch.manual_seed(0)
        args = w4a8_inputs(300, 208, 256, device=DEVICE)
        for index, tensor in enumerate(args):
            storage = torch.empty(tensor.numel() + 1, dtype=tensor.dtype, device=DEVICE)
            args[index] = storage[1:].view(tensor.shape).copy_(tensor)
        self._check(_w4a8_mx, args)

    def test_e8m0fnu_activation_scales(self) -> None:
        # The same activation scale bytes as float8_e8m0fnu give the uint8 result bit for bit.
        torch.manual_seed(0)
        args = w4a8_inputs(300, 208, 256, device=DEVICE)
        self._check(_w4a8_mx, args)
        from_bytes = args[-1].clone()
        args[1] = args[1].view(torch.float8_e8m0fnu)
        self._check(_w4a8_mx, args)
        self.assertTrue(torch.equal(args[-1], from_bytes))


def _edge_scales(scale: torch.Tensor) -> torch.Tensor:
    """E4M3 weight scale bytes ``scale`` [N >= 6, K / 16] with the group exponent's edges in their first rows, one
    kind per row for every group: all-zero pairs (a zero ratio), the E4M3 subnormals 2 ** -9 and 7 * 2 ** -9 (the
    smallest ratios), the largest E4M3 scale (448), a negative first scale, two negative scales, and a zero second
    scale."""
    edge = scale.clone()
    pairs = edge.view(edge.shape[0], -1, 2)
    pairs[0] = 0
    pairs[1, :, 0], pairs[1, :, 1] = 0x01, 0x07
    pairs[2] = 0x7E
    pairs[3, :, 0] |= 0x80
    pairs[4] |= 0x80
    pairs[5, :, 1] = 0
    return edge


@functools.cache
def _triton(kernel: object) -> helion.Kernel:
    """``kernel``'s source on the Triton backend, once per module."""
    return helion.kernel(
        kernel.fn,
        backend="triton",
        static_shapes=True,
        autotune_effort="none",
    )


@pytest.mark.cuda
@onlyBackends(["cute"])
@skipIfFn(not_sm100, "needs SM100 hardware")
class TestSm120W4a8SourceSm100(RefEagerTestDisabled, TestCase):
    def test_sources_match_the_reference(self) -> None:
        # The sources the native plan replaces on the Triton backend (the in-kernel decode's ``cvt.rn.f16x2.e2m1x2``
        # needs sm_100a or sm_120a; ``test_dot_scaled.py::test_w4a8_mx_matches_its_reference`` runs ``w4a8_mx`` on
        # random scales) against ``w4a8_reference``, which the SM120 GPU tests compare the plan with and whose decode
        # is the host decode ``decoded_weight``: the float8-code variant with an fp16 output, and ``w4a8_mx``
        # with the group exponent's edges in its weight scales (``_edge_scales``), where the in-kernel and the host
        # decode must agree exponent for exponent.  K is a power of two (a full-K Triton tile does not pad).
        torch.manual_seed(0)
        edges = w4a8_inputs(300, 208, 256, device=DEVICE)
        edges[3] = _edge_scales(edges[3])
        for name, kernel, args in (
            (
                "float8 codes, fp16",
                _w4a8_mx_fp8,
                w4a8_inputs(
                    256, 384, 256, device=DEVICE, out_dtype=torch.float16, fp8=True
                ),
            ),
            ("exponent edges", _w4a8_mx, edges),
        ):
            with self.subTest(name):
                args[-1].fill_(float("nan"))
                out = _triton(kernel)(*args)
                expected = w4a8_reference(args).double()
                self.assertTrue(expected.isfinite().all())
                torch.testing.assert_close(
                    out.double(),
                    expected,
                    rtol={torch.bfloat16: 2**-7, torch.float16: 2**-10}[out.dtype],
                    atol=2**-14 * expected.abs().max().item(),
                )
