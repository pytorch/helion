"""SM120 native W4A8 ``hl.dot_scaled`` (``w4a8_sm120``): an NVFP4 weight decoded to MXFP8 in the kernel.

``helion._testing.w4a8_mx.w4a8_mx`` is the canonical source: the planner matches its weight decode,
``decode_nvfp4_weight``, op for op.  CPU tests bind for a modelled RTX 5090 (capability 12.0, 170 SMs, 99 KiB SMEM)
and check which forms and decode spellings take the native plan by default, the plan's knobs (``cute_w4a8_decode``,
``cute_sm120_swizzle``, ``cute_sm120_raster_m``, ``cute_pdl``) and their canonical values, the wrapper plan and its
rendered host entry.  The ``cuda`` tests run on SM120 hardware against the float64 product of the dequantized
operands, and compare every pre-pass and schedule knob value with the "scalar" pre-pass bit for bit.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
from pathlib import Path
import sys
import types
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.block_scaled_config import SM120_W4A8_CHOICES
from helion._compiler.cute.block_scaled_config import block_scaled_workspace_shape
from helion._compiler.cute.block_scaled_config import normalize_block_scaled_config
from helion._compiler.cute.block_scaled_config import w4a8_preparation_grid
from helion._compiler.cute.block_scaled_config import w4a8_workspace_layout
from helion._compiler.cute.pdl_release import generic_release_rendered
from helion._compiler.cute.sm120_block_scaled_entry import make_sm120_entry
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
from helion._testing.cute_sm120 import not_sm100_or_sm120
from helion._testing.cute_sm120 import not_sm120
from helion._testing.cute_sm120 import run_preparation
from helion._testing.cute_sm120 import sm120_plan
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
from helion.experimental.sm120_prepared import blocked_scales
from helion.experimental.sm120_prepared import nvfp4_weight_to_mxfp8
import helion.language as hl
from helion.runtime.cute import source_dependencies
from helion.runtime.cute.launch_descriptor import _staged_operands

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.cpu_only

_KERNEL = {"backend": "cute", "static_shapes": True, "autotune_effort": "none"}
_w4a8_mx = helion.kernel(**_KERNEL)(w4a8_mx)
# M and N not multiples of the 128x128 CTA tile (two M tiles, three N tiles: every swizzle above 1 pads a tile
# count; N * 2 bytes keeps the output rows 16-byte aligned), K not a multiple of the 128-element K tile (padded
# scale groups), and N * K large enough that the "vec_gs" pre-pass loops on up to 192 SMs (1040 "vec" CTAs).
_KNOB_SHAPE = (200, 296, 8256)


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

    def _plan(self, bound: object, **config: object) -> dict[str, object]:
        with sm120_render_target():
            default = bound.config_spec.default_config().config  # pyrefly: ignore[missing-attribute]
            source = bound.to_code(helion.Config.from_dict(default | config))  # pyrefly: ignore[missing-attribute]
        (plan,) = [p for p in wrapper_plans(source) if p["kind"] == SM120_KIND]
        return plan

    def _normalized(self, bound: object, **config: object) -> tuple[object, ...]:
        """(decode, cute_pdl, swizzle, raster_m) of ``config`` after normalization (omitted keys: their
        defaults)."""
        with sm120_render_target():
            normalized = helion.Config.from_dict(
                {"block_sizes": [32, 32], **config}
            ).config
            bound.config_spec.normalize(normalized)  # pyrefly: ignore[missing-attribute]
        return (
            normalized.get("cute_w4a8_decode", "vec"),
            normalized.get("cute_pdl", False),
            normalized.get("cute_sm120_swizzle", 1),
            normalized.get("cute_sm120_raster_m", True),
        )

    def test_decode_spellings(self) -> None:
        # The planner matches ``decode_nvfp4_weight`` op for op (``w4a8_sm120._decode_operands``); swapping the
        # operands of its products changes no value and still takes the plan.  Other arithmetic (fp32 multipliers,
        # the halves joined high first, another ratio, a ratio read at run time) is in
        # test_unproved_forms_are_not_native.  A change of the decode's arithmetic needs the same change in all
        # three CuTe forms of the preparation (``sm120_block_scaled_entry._W4A8_GROUP_SCALE``, ``_w4a8_group_decode``,
        # ``_w4a8_half_group_decode`` and its PTX row ``ptx.scale_e2m1x8_to_e4m3x8``), checked bit for bit by the
        # SM120 GPU tests (test_knobs_match_the_scalar_pre_pass_bitwise and the reference comparisons).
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
                self.assertEqual(spec.cute_sm120_w4a8_shape, (m, n, k))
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
                # The default knobs: the "vec" pre-pass, no PDL, no swizzle, raster along M.
                self.assertEqual(
                    tuple(
                        plan[key] for key in ("decode", "pdl", "swizzle", "raster_m")
                    ),
                    ("vec", False, 1, True),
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
                self.assertIn(
                    "linear = cutlass.Int64(cute.arch.block_idx()[0]) * 256"
                    " + cutlass.Int64(cute.arch.thread_idx()[0])",
                    entry,
                )
                self.assertIn(
                    f"workspace.iterator.toint() + ({(scales + 127) // 128 * 128} + row * {k} + pair * 32"
                    " + half * 16)",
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

    def test_knobs_take_canonical_values(self) -> None:
        bound = self._bind(_w4a8_mx, _cpu_inputs(*_KNOB_SHAPE))
        fields = bound.config_spec._flat_fields()
        # 1040 "vec" CTAs > 4 per SM on 170 SMs: "vec_gs" loops, so it is searched.
        self.assertEqual(w4a8_preparation_grid(*_KNOB_SHAPE, "vec_gs", 170), (520, 2))
        self.assertEqual(
            {key: fields[key].choices for key in SM120_W4A8_CHOICES},
            SM120_W4A8_CHOICES,
        )
        self.assertEqual(
            fields["cute_w4a8_decode"]._active_choices(),
            SM120_W4A8_CHOICES["cute_w4a8_decode"],
        )
        # PDL is the generic ``cute_pdl`` knob (searched on SM120), not a W4A8 key.
        self.assertNotIn("cute_w4a8_pdl", fields)
        self.assertEqual(fields["cute_pdl"].choices, (False, True))
        for name, config, expected in (
            ("defaults", {}, ("vec", False, 1, True)),
            (
                "every knob set",
                {
                    "cute_w4a8_decode": "vec_gs",
                    "cute_pdl": True,
                    "cute_sm120_swizzle": 8,
                    "cute_sm120_raster_m": False,
                },
                ("vec_gs", True, 8, False),
            ),
            # PDL is a knob of every decode (the pre-pass triggers the GEMM's launch as it starts).
            (
                "pdl with the scalar decode",
                {"cute_w4a8_decode": "scalar", "cute_pdl": True},
                ("scalar", True, 1, True),
            ),
        ):
            with self.subTest(name):
                self.assertEqual(self._normalized(bound, **config), expected)
        with self.assertRaisesRegex(
            exc.InvalidConfig, r"cute_sm120_swizzle must be one of \(1, 2, 4, 8\)"
        ) as caught:
            self._normalized(bound, cute_sm120_swizzle=3)
        # A knob's own message: the native-only reason explains cute_scaled_mma's values alone.
        self.assertNotIn("generic CuTe lowering", str(caught.exception))
        with self.assertRaisesRegex(exc.InvalidConfig, "cute_sm120_raster_m"):
            self._normalized(bound, cute_sm120_raster_m=1)
        # The plan carries the canonical knobs.
        plan = self._plan(
            bound,
            cute_w4a8_decode="vec_gs",
            cute_pdl=True,
            cute_sm120_swizzle=4,
            cute_sm120_raster_m=False,
        )
        self.assertEqual(
            tuple(plan[key] for key in ("decode", "pdl", "swizzle", "raster_m")),
            ("vec_gs", True, 4, False),
        )
        # One M tile: without swizzle the raster order is moot; a small grid makes "vec_gs" the "vec" grid, so the
        # search leaves "vec_gs" out (a config may still name it: it normalizes to "vec").
        small = self._bind(_w4a8_mx, _cpu_inputs(64, 296, 256))
        decode = small.config_spec._flat_fields()["cute_w4a8_decode"]
        self.assertEqual(decode.choices, SM120_W4A8_CHOICES["cute_w4a8_decode"])
        self.assertEqual(decode._active_choices(), ("vec", "scalar"))
        for config, expected in (
            ({"cute_sm120_raster_m": False}, ("vec", False, 1, True)),
            (
                {"cute_sm120_raster_m": False, "cute_sm120_swizzle": 2},
                ("vec", False, 2, False),
            ),
            ({"cute_w4a8_decode": "vec_gs"}, ("vec", False, 1, True)),
        ):
            with self.subTest(config=config):
                self.assertEqual(self._normalized(small, **config), expected)
        # Where no proved SM120 W4A8 plan runs (SM100 with or without a native plan, an SM120 plan of another
        # format, no SM120 native plan, a persistent pid) a valid knob is dropped silently, so a config tuned on an
        # RTX 5090 loads anywhere; a value outside the vocabulary raises on every target (dropped when repairing).
        for name, target in (
            ("SM100", {"available": True, "capability": (10, 0)}),
            ("SM100, no native plan", {"available": False, "capability": (10, 0)}),
            (
                "SM120, another format",
                {"available": True, "capability": (12, 0), "sm120_available": True},
            ),
            ("SM120, no native plan", {"available": True, "capability": (12, 0)}),
            (
                "SM120 W4A8, persistent pid",
                {
                    "available": True,
                    "capability": (12, 0),
                    "sm120_available": True,
                    "sm120_w4a8_shape": _KNOB_SHAPE,
                    "pid_type": "persistent_blocked",
                },
            ),
        ):
            with self.subTest(name):
                valid: dict[str, object] = {
                    "cute_w4a8_decode": "scalar",
                    "cute_sm120_swizzle": 2,
                    "cute_sm120_raster_m": False,
                }
                normalize_block_scaled_config(valid, fix_invalid=False, **target)  # pyrefly: ignore[bad-argument-type]
                self.assertFalse(SM120_W4A8_CHOICES.keys() & valid.keys())
                for invalid in (
                    {"cute_w4a8_decode": "bogus"},
                    {"cute_sm120_swizzle": 3},
                ):
                    (key,) = invalid
                    with self.assertRaisesRegex(exc.InvalidConfig, key):
                        normalize_block_scaled_config(
                            dict(invalid),
                            fix_invalid=False,
                            **target,  # pyrefly: ignore[bad-argument-type]
                        )
                    repaired = dict(invalid)
                    normalize_block_scaled_config(
                        repaired,
                        fix_invalid=True,
                        **target,  # pyrefly: ignore[bad-argument-type]
                    )
                    self.assertNotIn(key, repaired)

    def test_pre_pass_renders_each_knob(self) -> None:
        plan = self._plan(self._bind(_w4a8_mx, _cpu_inputs(*_KNOB_SHAPE)))
        variants = {
            (decode, pdl): w4a8_entry_source(plan | {"decode": decode, "pdl": pdl})
            for decode in ("vec", "vec_gs", "scalar")
            for pdl in (False, True)
        }
        for (decode, pdl), entry in variants.items():
            with self.subTest(decode=decode, pdl=pdl):
                compile(entry, "<entry>", "exec")
                self.assertEqual(
                    "cute.arch.griddepcontrol_launch_dependents()" in entry, pdl
                )
                self.assertEqual("ptx.stg_v4_b32(" in entry, decode != "scalar")
                self.assertEqual(
                    "out[first + i] = decoded[i]" in entry, decode == "scalar"
                )
                self.assertEqual(
                    "for iteration in cutlass.range(2, unroll=1):" in entry,
                    decode == "vec_gs",
                )
                ctas = {"vec": 1040, "vec_gs": 520, "scalar": 650}[decode]
                self.assertIn(f".launch(grid=({ctas}, 1, 1), block=(256, 1, 1)", entry)

    def test_entry_wiring(self) -> None:
        """The host entry of a non-default plan builds its GEMM with the plan's schedule, and the modules the
        exec'd entry calls into are declared cache dependencies of its wrapper kind (the disk key's helper walk
        does not reach into an exec'd entry)."""
        pytest.importorskip("cutlass")
        from helion._compiler.cute.sm120_block_scaled_runtime import Sm120Schedule

        bound = self._bind(_w4a8_mx, _cpu_inputs(256, 384, 256))
        plan = self._plan(
            bound, cute_sm120_swizzle=4, cute_sm120_raster_m=False, cute_pdl=True
        )
        entry = make_sm120_entry(plan)
        # ``@cute.jit`` wraps the exec'd function; its globals are the entry namespace.
        namespace = inspect.unwrap(entry).__globals__  # pyrefly: ignore[bad-argument-type]
        self.assertEqual(
            namespace["_gemm"].schedule,
            Sm120Schedule(swizzle_size=4, raster_along_m=False, pdl=True),
        )
        declared = {
            *source_dependencies.wrapper_dependencies()[SM120_KIND],
            *source_dependencies._COMMON_DEPENDENCIES,
        }
        root = Path(helion.__file__).parent
        used = set()
        for value in namespace.values():
            module = (
                value
                if isinstance(value, types.ModuleType)
                else sys.modules.get(
                    getattr(value, "__module__", None) or type(value).__module__
                )
            )
            if module is not None and module.__name__.startswith("helion."):
                used.add(Path(module.__file__).relative_to(root).as_posix())
        self.assertIn("_compiler/cute/device/ptx.py", used)
        self.assertLessEqual(used, declared)

    def test_pdl_stays_out_of_the_replaced_kernel(self) -> None:
        # The whole-root host entry replaces the generic kernel's launch: ``cute_pdl`` reaches only the plan (its
        # "pdl"), so the generic kernel gets no griddepcontrol, no PDL launch attribute and no early release, and
        # the finalist preference has nothing to credit.
        bound = self._bind(_w4a8_mx, _cpu_inputs(256, 384, 256))
        with sm120_render_target():
            default = bound.config_spec.default_config().config
            source = bound.to_code(
                helion.Config.from_dict(default | {"cute_pdl": True})
            )
        (plan,) = [p for p in wrapper_plans(source) if p["kind"] == SM120_KIND]
        self.assertIs(plan["pdl"], True)
        self.assertNotIn("griddepcontrol", source)
        self.assertNotIn("_helion_cute_use_pdl", source)
        self.assertFalse(generic_release_rendered(source))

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


# The GPU tests' plans (kernel, arguments, config): both activation code dtypes and output dtypes with partial tiles,
# then on ``_KNOB_SHAPE`` the "scalar" reference pre-pass and the five knob settings
# ``test_knobs_match_the_scalar_pre_pass_bitwise`` runs (every decode with and without PDL, every swizzle and both
# raster orders once).
_GPU_PLANS = {
    "uint8_codes_bf16_partial_tiles": (_w4a8_mx, (300, 208, 256), {}, {}),
    "float8_codes_fp16_partial_k": (
        _w4a8_mx_fp8,
        (256, 384, 192),
        {"out_dtype": torch.float16, "fp8": True},
        {},
    ),
    **{
        f"{decode}_pdl_{pdl}_swizzle_{swizzle}_raster_m_{raster_m}": (
            _w4a8_mx,
            _KNOB_SHAPE,
            {},
            {
                "cute_w4a8_decode": decode,
                "cute_pdl": pdl,
                "cute_sm120_swizzle": swizzle,
                "cute_sm120_raster_m": raster_m,
            },
        )
        for decode, pdl, swizzle, raster_m in (
            ("scalar", False, 1, True),
            ("vec", False, 4, False),
            ("vec", True, 2, True),
            ("vec_gs", False, 8, True),
            ("vec_gs", True, 1, False),
            ("scalar", True, 1, True),
        )
    },
}


@pytest.mark.parametrize("plan", _GPU_PLANS.values(), ids=_GPU_PLANS.keys())
def test_plan_compiles_for_sm120a(
    plan: tuple[object, tuple[int, int, int], dict[str, object], dict[str, object]],
) -> None:
    # Each plan the GPU tests run, compiled offline for sm_120a as its launch on an RTX 5090 compiles it: the
    # pre-pass of its decode and the block-scaled GEMM with the column-scale epilogue (ptxas fails a GEMM whose stage
    # ring overflows the 99 KiB of SMEM).  The decode and PDL knobs reach the compiled kernels: the vectorized decodes
    # store 16-byte rows, and with PDL the pre-pass releases the GEMM, which waits for it.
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
    vector = config.get("cute_w4a8_decode", "vec") != "scalar"
    assert ("st.global.v4.b32" in module.instructions("st.global")) == vector
    pdl = bool(config.get("cute_pdl"))
    assert module.instructions("griddepcontrol") == (
        {"griddepcontrol.launch_dependents", "griddepcontrol.wait"} if pdl else set()
    )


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


@contextlib.contextmanager
def _poisoned_workspace(nbytes: int) -> Iterator[None]:
    """Fill every ``nbytes``-byte uint8 tensor the host code allocates (the plan workspace) with 0xFF bytes, NaN as
    E4M3 and as UE8M0, ahead of the pre-pass: a byte it leaves unwritten, or the GEMM reads early, shows."""
    empty = torch.empty

    def poisoned(*size: object, **kwargs: object) -> torch.Tensor:
        tensor = empty(*size, **kwargs)  # pyrefly: ignore[no-matching-overload]
        if (
            tensor.dtype == torch.uint8
            and tensor.dim() == 1
            and tensor.numel() == nbytes
        ):
            tensor.fill_(0xFF)
        return tensor

    with patch.object(torch, "empty", poisoned):
        yield


@pytest.mark.sm120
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

    def test_knobs_match_the_scalar_pre_pass_bitwise(self) -> None:
        # Every pre-pass (decode x ``cute_pdl``) and every swizzle / raster value once against the "scalar"
        # pre-pass: the decodes do the same arithmetic and the schedule only reorders whole output tiles, so the
        # outputs are equal bit for bit.  Swizzles 2 / 8 along M pad the three N tiles, 4 along N the two M tiles
        # (the padded tiles read nothing past the operands: every GEMM load is a bounds-checked TMA).
        torch.manual_seed(0)
        args = w4a8_inputs(*_KNOB_SHAPE, device=DEVICE)
        bound = _w4a8_mx.bind(tuple(args))
        spec = bound.config_spec
        reference = helion.Config.from_dict(
            spec.default_config().config | {"cute_w4a8_decode": "scalar"}
        )
        out = args[-1]

        def run(config: helion.Config) -> None:
            # A NaN output and a workspace of 0xFF bytes per call: an output element, a decoded weight byte or a
            # blocked scale the pre-pass leaves unwritten, or the GEMM reads before the pre-pass writes it, is NaN.
            (plan,) = [
                p
                for p in wrapper_plans(bound.to_code(config))
                if p["kind"] == SM120_KIND
            ]
            fn = bound.compile_config(config)
            out.fill_(float("nan"))
            with _poisoned_workspace(cast("int", plan["workspace_bytes"])):
                fn(*args)
            torch.cuda.synchronize()

        run(reference)
        expected = out.clone()
        torch.testing.assert_close(
            expected.double(),
            w4a8_reference(args).double(),
            rtol=2**-7,
            atol=2**-14 * expected.abs().max().item(),
        )
        for decode, pdl, swizzle, raster_m in (
            ("vec", False, 4, False),
            ("vec", True, 2, True),
            ("vec_gs", False, 8, True),
            ("vec_gs", True, 1, False),
            ("scalar", True, 1, True),
        ):
            config = helion.Config.from_dict(
                spec.default_config().config
                | {
                    "cute_w4a8_decode": decode,
                    "cute_pdl": pdl,
                    "cute_sm120_swizzle": swizzle,
                    "cute_sm120_raster_m": raster_m,
                }
            )
            with self.subTest(
                decode=decode, pdl=pdl, swizzle=swizzle, raster_m=raster_m
            ):
                (plan,) = [
                    p
                    for p in wrapper_plans(bound.to_code(config))
                    if p["kind"] == SM120_KIND
                ]
                self.assertEqual(
                    (plan["decode"], plan["pdl"], plan["swizzle"], plan["raster_m"]),
                    (decode, pdl, swizzle, raster_m),
                )
                if decode == "vec_gs":
                    self.assertGreater(
                        w4a8_preparation_grid(*_KNOB_SHAPE, decode, plan["num_sm"])[1],
                        1,
                    )
                run(config)
                self.assertTrue(torch.equal(out, expected))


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


@pytest.mark.cuda
@onlyBackends(["cute"])
@skipIfFn(not_sm100_or_sm120, "needs SM100 or SM120 hardware")
class TestSm120W4a8PrePassGpu(RefEagerTestDisabled, TestCase):
    def test_pre_pass_is_the_host_decode(self) -> None:
        # The plan's pre-pass (its host entry without the GEMM, which needs SM120; the pre-pass's
        # ``cvt.rn.f16x2.e2m1x2`` needs sm_100a or sm_120a) under every decode, with and without PDL, writes the
        # activation's blocked scales, the decoded E4M3 weight and its blocked group scales byte for byte as the host
        # functions of ``helion.experimental.sm120_prepared`` lay them out (``blocked_scales``, and
        # ``nvfp4_weight_to_mxfp8``, the decode of ``predecode_w4a8_weight``, which the pre-decoded plan reads in
        # their place), with the group exponent's edges in the weight scales (``_edge_scales``).  On
        # ``_KNOB_SHAPE`` "vec_gs" loops on the plan's 170 SMs.
        m, n, k = _KNOB_SHAPE
        torch.manual_seed(0)
        a, a_scale, qdata, scale, column, out = w4a8_inputs(m, n, k, device=DEVICE)
        scale = _edge_scales(scale)
        weight, group_scales = nvfp4_weight_to_mxfp8(qdata, scale)
        lhs_count, rhs_count, weight_offset = w4a8_workspace_layout(m, n, k)
        roles = {
            "lhs": a,
            "rhs": qdata,
            "lhs_scale": a_scale,
            "rhs_scale": scale,
            "out": out,
            "col_scale": column,
        }
        cpu = _cpu_inputs(m, n, k)
        for decode in ("scalar", "vec", "vec_gs"):
            for pdl in (False, True):
                with self.subTest(decode=decode, pdl=pdl):
                    plan = sm120_plan(
                        _w4a8_mx,
                        cpu,
                        cute_w4a8_decode=decode,
                        cute_pdl=pdl,
                    )
                    self.assertEqual((plan["decode"], plan["pdl"]), (decode, pdl))
                    workspace = torch.full(
                        (cast("int", plan["workspace_bytes"]),),
                        0xEE,
                        dtype=torch.uint8,
                        device=DEVICE,
                    )
                    operands = dict(roles, workspace=workspace)
                    run_preparation(
                        plan,
                        [
                            operands[role]
                            for role in cast("tuple[str, ...]", plan["operands"])
                        ],
                    )
                    self.assertTrue(
                        torch.equal(workspace[:lhs_count], blocked_scales(a_scale))
                    )
                    self.assertTrue(
                        torch.equal(
                            workspace[lhs_count : lhs_count + rhs_count],
                            blocked_scales(group_scales),
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            workspace[weight_offset:].view(n, k),
                            weight.view(torch.uint8),
                        )
                    )
